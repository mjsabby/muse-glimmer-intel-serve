#include "gpu/flash_attention.h"

#include <algorithm>
#include <cmath>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <utility>

namespace muse::gpu::flash
{
    namespace
    {
        namespace es = sycl::ext::intel::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using bf16 = sycl::ext::oneapi::bfloat16;

        // Work is cut into at least this many threads if there are keys enough;
        // it is what the card runs at once with 256 registers each. One group
        // alone is bound by memory, and does better with fewer, longer slices.
        constexpr int64_t BUSY = 1024, SLICES = 512;
        constexpr int64_t SLICE_KEYS = 64; // not worth a thread below this
        // Slices interleave with this period. Whatever 32K keys a launch gets,
        // every slice then has a share of them: contiguous slices would leave
        // most of the card idle while a long context streams in from RAM.
        constexpr int64_t SPAN = 32768;

        constexpr int TILE = 8;            // rows of a matrix-engine tile
        constexpr int SIDES = LANES / TILE; // tiles that make up a thread's queries
        constexpr int CHUNKS = DIM / 16;   // 16-dim steps in a head
        constexpr int AHEAD = 32;          // prefetch distance, keys
        constexpr float LOW = -1e30f;      // below any score, and finite

        // f(0), f(1), ... f(N - 1) with compile-time indices: registers cannot
        // be addressed by a loop counter without going through memory.
        template <int N, class F> ESIMD_INLINE void each(F &&f)
        {
            [&]<int... I>(std::integer_sequence<int, I...>) {
                (f(std::integral_constant<int, I>{}), ...);
            }(std::make_integer_sequence<int, N>{});
        }

        // Reduce every row of an 8 x 16 tile, by maximum or by sum.
        template <bool MAX> ESIMD_INLINE es::simd<float, 8> fold_rows(es::simd<float, 128> s)
        {
            const auto op = [](auto a, auto b) {
                if constexpr (MAX)
                    return es::max(a, b);
                else
                    return a + b;
            };
            es::simd<float, 64> a;
            each<4>([&](auto p) {
                constexpr int P = p;
                es::simd<float, 16> x = s.template replicate_vs_w_hs<2, 16, 8, 1>(P * 32),
                                    y = s.template replicate_vs_w_hs<2, 16, 8, 1>(P * 32 + 8);
                a.template select<16, 1>(P * 16) = op(x, y);
            });
            es::simd<float, 32> b;
            each<2>([&](auto p) {
                constexpr int P = p;
                es::simd<float, 16> x = a.template replicate_vs_w_hs<4, 8, 4, 1>(P * 32),
                                    y = a.template replicate_vs_w_hs<4, 8, 4, 1>(P * 32 + 4);
                b.template select<16, 1>(P * 16) = op(x, y);
            });
            es::simd<float, 16> x = b.template replicate_vs_w_hs<8, 4, 2, 1>(0),
                                y = b.template replicate_vs_w_hs<8, 4, 2, 1>(2);
            es::simd<float, 16> c = op(x, y);
            es::simd<float, 8> even = c.template select<8, 2>(0), odd = c.template select<8, 2>(1);
            return op(even, odd);
        }

        // Which (head, row) each of a group's lanes holds. Lanes past the last
        // one are idle.
        struct Lanes
        {
            es::simd<int, LANES> head, row;
            es::simd_mask<LANES> idle;

            ESIMD_INLINE Lanes(int group, int per_kv, int share, int rows)
            {
                es::simd<int, LANES> col(group % per_kv * int(LANES), 1);
                head = col / rows;
                row = col - head * rows;
                idle = head >= share;
                head += group / per_kv * share;
                head.merge(0, idle);
                row.merge(0, idle);
            }
        };

        ESIMD_INLINE es::simd<float, 128> load_tile(const float *p)
        {
            es::simd<uint64_t, 64> t = es::block_load<uint64_t, 64>(
                reinterpret_cast<const uint64_t *>(p));
            return t.bit_cast_view<float>();
        }

        // 16 rows of the cache as a matrix-engine operand: keys turned on their
        // side (so that a row of queries times this is a row of scores), values
        // as they lie.
        ESIMD_INLINE es::simd<bf16, 256> load_keys(const uint32_t *k, unsigned height,
                                                   unsigned pitch, int chunk, int slot)
        {
            es::simd<uint32_t, 128> t = es::load_2d<uint32_t, 8, 16, 1, true, false>(
                k, DIM * 2 - 1, height, pitch, chunk * 8, slot);
            return t.bit_cast_view<bf16>();
        }
        ESIMD_INLINE es::simd<bf16, 256> load_values(const uint16_t *v, unsigned height,
                                                     unsigned pitch, int chunk, int slot)
        {
            es::simd<uint16_t, 256> t = es::load_2d<uint16_t, 16, 16, 1, false, true>(
                v, DIM * 2 - 1, height, pitch, chunk * 16, slot);
            return t.bit_cast_view<bf16>();
        }

        // The softmax is the usual online one: a running maximum and sum, with
        // everything accumulated so far rescaled when the maximum moves. It
        // works in powers of two, which is what the hardware exponential does.
        //
        // S = Q K^T and O += P V^T both run on the matrix engines, 16 keys at a
        // time, and nothing but the KV rows is read from memory in between. That
        // is the whole point: as separate matmuls and softmax kernels S and P
        // went through the cache four times a step, which was most of the time.
        //
        // The matrix engines take bf16, so P is rounded on the way in. FINE
        // feeds them the remainder as well: 2e-6 off the exact sum instead of
        // 1e-3, for twice the value products. A decode step waits for memory
        // and gets that free of charge.
        template <bool FINE>
        void attend_n(sycl::queue &queue, const Block &b, const State &st, const Keys &keys,
                      int64_t from64, int64_t to64, bool fresh)
        {
            const int groups = int(b.groups()), slices = int(b.slices()), run = int(b.run());
            const int share = int(b.share), per_kv = groups / int(b.heads / b.share);
            const int rows = int(b.rows), ld = int(b.ld), pos0 = int(b.pos0);
            const int window = b.window > 0 ? int(b.window) : 1 << 30;
            const int first = int(b.first()), from = int(from64), to = int(to64);
            const int slot0 = int(keys.slot), cap = int(keys.cap);
            const unsigned height = unsigned(cap) - 1, pitch = unsigned(keys.pitch) * 2 - 1;
            const float scale = b.scaling * 1.44269504088896340736f; // to base 2
            const bool ahead = groups >= 4; // else memory is the limit already
            const uint16_t *q = b.q, *k = keys.k, *v = keys.v;
            const State s = st;

            const size_t threads = size_t(groups) * size_t(slices);
            size_t wg = 32;
            while (threads % wg)
                wg /= 2;
            queue.parallel_for(
                sycl::nd_range<1>(threads, wg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    // Slices vary slowest: neighbours read the same keys.
                    const int id = int(it.get_global_id(0));
                    const int group = id % groups, slice = id / groups;
                    const Lanes lane(group, per_kv, share, rows);
                    es::simd<int, LANES> pos = lane.row + pos0;
                    es::simd<int, LANES> old = pos - window + 1; // the first key it sees
                    es::simd<int, LANES> oldest = old;
                    oldest.merge(1 << 30, lane.idle);
                    pos.merge(-1, lane.idle);
                    const int lo = std::max(from, es::hmin<int>(oldest) & -int(STEP));
                    const int hi = std::min(to, es::hmax<int>(pos) + 1);
                    // keys in [all0, all1) are in sight of every lane
                    const int all0 = es::hmax<int>(old), all1 = es::hmin<int>(pos) + 1;

                    // Each matrix-engine tile is a variable of its own, updated
                    // in place. As one big array the compiler copies tiles in
                    // and out of it, and runs out of registers doing so.
                    es::simd<bf16, 128> Q[CHUNKS * SIDES];
                    {
                        es::simd<int, LANES> base = (lane.head * int(DIM) * ld + lane.row) * 2;
                        each<CHUNKS * SIDES>([&](auto i) {
                            constexpr int I = i, C = I / SIDES, SIDE = I % SIDES;
                            es::simd<int, 16> dim(C * 16, 1);
                            dim *= ld * 2;
                            each<TILE / 2>([&](auto p) {
                                constexpr int P = p;
                                es::simd<uint32_t, 32> at;
                                at.template select<16, 1>(0) = dim + int(base[SIDE * TILE + P * 2]);
                                at.template select<16, 1>(16) =
                                    dim + int(base[SIDE * TILE + P * 2 + 1]);
                                es::simd<uint16_t, 32> x = es::gather<uint16_t, 32>(q, at);
                                Q[I].template select<32, 1>(P * 32) =
                                    x.template bit_cast_view<bf16>();
                            });
                        });
                    }

                    const int at = slice * groups + group;
                    float *acc = s.acc + size_t(at) * size_t(LANES * DIM);
                    es::simd<float, 128> O[SIDES * CHUNKS];
                    es::simd<float, LANES> top, sum;
                    if (fresh)
                    {
                        each<SIDES * CHUNKS>([&](auto i) { O[int(i)] = 0.f; });
                        top = LOW;
                        sum = 0.f;
                    }
                    else
                    {
                        each<SIDES * CHUNKS>([&](auto i) {
                            constexpr int I = i;
                            O[I] = load_tile(acc + I * 128);
                        });
                        top = es::block_load<float, LANES>(s.max + at * int(LANES));
                        sum = es::block_load<float, LANES>(s.sum + at * int(LANES));
                    }

                    const uint32_t *kp =
                        reinterpret_cast<const uint32_t *>(k + group / per_kv * int(DIM));
                    const uint16_t *vp = v + group / per_kv * int(DIM);
                    const uint32_t *vp32 = reinterpret_cast<const uint32_t *>(vp);
                    es::properties cached{es::cache_hint_L1<es::cache_hint::cached>,
                                          es::cache_hint_L2<es::cache_hint::cached>};

                    const int period = run * slices;
                    for (int a = first + (lo - first) / period * period + slice * run; a < hi;
                         a += period)
                    {
                        const int stop = std::min(a + run, hi);
                        for (int j = std::max(a, lo); j < stop; j += int(STEP))
                        {
                            int slot = slot0 + (j - from);
                            if (slot >= cap)
                                slot -= cap;
                            // Neighbouring threads want the same rows, so each
                            // of four fetches a quarter of them.
                            if (ahead && j + AHEAD < stop)
                                each<4>([&](auto x) {
                                    constexpr int X = x;
                                    if ((id & 3) != X)
                                        return;
                                    es::prefetch_2d<uint32_t, 16, 16, 1>(
                                        kp, DIM * 2 - 1, height, pitch, X * 16, slot + AHEAD,
                                        cached);
                                    es::prefetch_2d<uint32_t, 16, 16, 1>(
                                        vp32, DIM * 2 - 1, height, pitch, X * 16, slot + AHEAD,
                                        cached);
                                });

                            // Scores. Two loads in flight at a time, all that
                            // the registers have room for.
                            es::simd<float, 128> S[SIDES];
                            each<SIDES>([&](auto g) { S[int(g)] = 0.f; });
                            {
                                es::simd<bf16, 256> x = load_keys(kp, height, pitch, 0, slot),
                                                    y = load_keys(kp, height, pitch, 1, slot);
                                each<CHUNKS / 2>([&](auto c) {
                                    constexpr int C = 2 * c;
                                    each<SIDES>([&](auto g) {
                                        constexpr int G = g;
                                        S[G] = xmx::dpas<8, TILE, float>(S[G], x, Q[C * SIDES + G]);
                                    });
                                    if constexpr (C + 2 < CHUNKS)
                                        x = load_keys(kp, height, pitch, C + 2, slot);
                                    each<SIDES>([&](auto g) {
                                        constexpr int G = g;
                                        S[G] = xmx::dpas<8, TILE, float>(S[G], y,
                                                                         Q[(C + 1) * SIDES + G]);
                                    });
                                    if constexpr (C + 3 < CHUNKS)
                                        y = load_keys(kp, height, pitch, C + 3, slot);
                                });
                            }

                            const bool edge = j < all0 || j + int(STEP) > all1;
                            es::simd<int, 16> key(j, 1);
                            es::simd<float, LANES> peak;
                            each<SIDES>([&](auto g) {
                                constexpr int G = g;
                                S[G] *= scale;
                                if (edge)
                                    each<TILE>([&](auto r) {
                                        constexpr int R = r;
                                        S[G].template select<16, 1>(R * 16).merge(
                                            es::simd<float, 16>(-INFINITY),
                                            key > int(pos[G * TILE + R]) ||
                                                key < int(old[G * TILE + R]));
                                    });
                                peak.template select<TILE, 1>(G * TILE) = fold_rows<true>(S[G]);
                            });

                            es::simd<float, LANES> next = es::max(top, peak);
                            if ((next > top).any())
                            {
                                es::simd<float, LANES> f = es::exp2(top - next);
                                sum *= f;
                                top = next;
                                each<SIDES * CHUNKS>([&](auto i) {
                                    constexpr int I = i;
                                    each<TILE>([&](auto r) {
                                        constexpr int R = r;
                                        O[I].template select<16, 1>(R * 16) *=
                                            float(f[I / CHUNKS * TILE + R]);
                                    });
                                });
                            }

                            es::simd<bf16, 128> P[SIDES], rest[FINE ? SIDES : 1];
                            each<SIDES>([&](auto g) {
                                constexpr int G = g;
                                each<TILE>([&](auto r) {
                                    constexpr int R = r;
                                    es::simd<float, 16> p = es::exp2(es::simd<float, 16>(
                                        S[G].template select<16, 1>(R * 16) -
                                        float(top[G * TILE + R])));
                                    S[G].template select<16, 1>(R * 16) = p;
                                    es::simd<bf16, 16> rounded = p;
                                    P[G].template select<16, 1>(R * 16) = rounded;
                                    if constexpr (FINE)
                                    {
                                        es::simd<float, 16> back = rounded;
                                        rest[G].template select<16, 1>(R * 16) =
                                            es::simd<bf16, 16>(es::simd<float, 16>(p - back));
                                    }
                                });
                                sum.template select<TILE, 1>(G * TILE) += fold_rows<false>(S[G]);
                            });

                            const auto add = [&]<int C>(std::integral_constant<int, C>,
                                                        es::simd<bf16, 256> &x) {
                                each<SIDES>([&](auto g) {
                                    constexpr int G = g, I = G * CHUNKS + C;
                                    O[I] = xmx::dpas<8, TILE, float>(O[I], x, P[G]);
                                    if constexpr (FINE)
                                        O[I] = xmx::dpas<8, TILE, float>(O[I], x, rest[G]);
                                });
                            };
                            es::simd<bf16, 256> x = load_values(vp, height, pitch, 0, slot),
                                                y = load_values(vp, height, pitch, 1, slot);
                            each<CHUNKS / 2>([&](auto c) {
                                constexpr int C = 2 * c;
                                add(std::integral_constant<int, C>{}, x);
                                if constexpr (C + 2 < CHUNKS)
                                    x = load_values(vp, height, pitch, C + 2, slot);
                                add(std::integral_constant<int, C + 1>{}, y);
                                if constexpr (C + 3 < CHUNKS)
                                    y = load_values(vp, height, pitch, C + 3, slot);
                            });
                        }
                    }

                    each<SIDES * CHUNKS>([&](auto i) {
                        constexpr int I = i;
                        es::block_store<uint64_t, 64>(
                            reinterpret_cast<uint64_t *>(acc + I * 128),
                            O[I].template bit_cast_view<uint64_t>());
                    });
                    es::block_store(s.max + at * int(LANES), top);
                    es::block_store(s.sum + at * int(LANES), sum);
                });
        }

        // Part of a finished softmax over 8 queries and 16 dims.
        struct Partial
        {
            es::simd<float, TILE> top = LOW, sum = 0.f;
            es::simd<float, 128> acc = 0.f;

            ESIMD_INLINE void add(es::simd<float, TILE> t, es::simd<float, TILE> l,
                                  es::simd<float, 128> o)
            {
                es::simd<float, TILE> m = es::max(top, t), f = es::exp2(top - m),
                                      g = es::exp2(t - m);
                sum = sum * f + l * g;
                each<TILE>([&](auto r) {
                    constexpr int R = r;
                    acc.template select<16, 1>(R * 16) =
                        acc.template select<16, 1>(R * 16) * float(f[R]) +
                        o.template select<16, 1>(R * 16) * float(g[R]);
                });
                top = m;
            }
        };

        constexpr int64_t round_up(int64_t n, int64_t to) { return (n + to - 1) / to * to; }
        constexpr int64_t quotient_up(int64_t n, int64_t by) { return (n + by - 1) / by; }
    }

    int64_t Block::groups() const { return heads / share * quotient_up(share * rows, LANES); }

    int64_t Block::first() const
    {
        return window > 0 ? std::max<int64_t>(0, pos0 - window + 1) / STEP * STEP : 0;
    }

    int64_t Block::slices() const
    {
        const int64_t most = std::clamp<int64_t>(BUSY / groups(), 1, SLICES);
        return std::min(most, quotient_up(pos0 + rows - first(), SLICE_KEYS));
    }

    int64_t Block::run() const
    {
        const int64_t keys = std::min(pos0 + rows - first(), SPAN);
        return round_up(quotient_up(keys, slices()), STEP);
    }

    int64_t state_groups(int64_t heads, int64_t share, int64_t rows)
    {
        return std::max(BUSY, heads / share * quotient_up(share * rows, LANES));
    }

    void attend(sycl::queue &q, const Block &b, const State &s, const Keys &keys, int64_t from,
                int64_t to, bool fresh)
    {
        if (b.rows == 1)
            attend_n<true>(q, b, s, keys, from, to, fresh);
        else
            attend_n<false>(q, b, s, keys, from, to, fresh);
    }

    void finish(sycl::queue &queue, const Block &b, const State &st)
    {
        // A thread merges one 8-query, 16-dim tile over up to 64 slices, and
        // hands its part to the first of its work-group. A wide block has one
        // slice, nothing to merge and tiles by the thousand, so there a thread
        // takes a whole group's 16.
        constexpr int MERGE = 64, TILES = SIDES * CHUNKS, WORDS = 128 + 2 * TILE;
        const int groups = int(b.groups()), slices = int(b.slices());
        const int share = int(b.share), per_kv = groups / int(b.heads / b.share);
        const int rows = int(b.rows), ld = int(b.ld);
        const int parts = int(quotient_up(slices, MERGE));
        const int span = slices > 1 || groups < 64 ? 1 : TILES;
        float *out = b.out;
        const State s = st;
        queue.parallel_for(
            sycl::nd_range<1>(size_t(groups) * TILES / span * parts, parts),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<SLICES / MERGE * WORDS * 4>();
                const int part = int(it.get_local_id(0));
                const int tile0 = int(it.get_group(0)) * span, group = tile0 / TILES;
                const Lanes lane(group, per_kv, share, rows);
                for (int tile = tile0; tile < tile0 + span; ++tile)
                {
                    const int side = tile % TILES / CHUNKS, chunk = tile % CHUNKS;
                    Partial p;
                    for (int i = part * MERGE; i < std::min(slices, (part + 1) * MERGE); ++i)
                    {
                        const int at = i * groups + group;
                        p.add(es::block_load<float, TILE>(s.max + at * int(LANES) + side * TILE),
                              es::block_load<float, TILE>(s.sum + at * int(LANES) + side * TILE),
                              load_tile(s.acc + (size_t(at) * TILES + side * CHUNKS + chunk) * 128));
                    }
                    if (parts > 1)
                    {
                        const uint32_t mine = uint32_t(part * WORDS * 4);
                        es::slm_block_store<float, TILE>(mine, p.top);
                        es::slm_block_store<float, TILE>(mine + TILE * 4, p.sum);
                        each<2>([&](auto h) {
                            constexpr int H = h;
                            es::slm_block_store<float, 64>(
                                mine + (2 * TILE + H * 64) * 4,
                                es::simd<float, 64>(p.acc.template select<64, 1>(H * 64)));
                        });
                        es::barrier();
                        if (part)
                            return;
                        for (int i = 1; i < parts; ++i)
                        {
                            const uint32_t at = uint32_t(i * WORDS * 4);
                            es::simd<float, 128> o;
                            each<2>([&](auto h) {
                                constexpr int H = h;
                                o.template select<64, 1>(H * 64) =
                                    es::slm_block_load<float, 64>(at + (2 * TILE + H * 64) * 4);
                            });
                            p.add(es::slm_block_load<float, TILE>(at),
                                  es::slm_block_load<float, TILE>(at + TILE * 4), o);
                        }
                    }

                    es::simd<int, 16> dim(chunk * 16, 1);
                    dim *= ld * 4;
                    each<TILE>([&](auto r) {
                        constexpr int R = r;
                        const int l = side * TILE + R;
                        if (lane.idle[l])
                            return;
                        es::simd<uint32_t, 16> at =
                            dim + (int(lane.head[l]) * int(DIM) * ld + int(lane.row[l])) * 4;
                        es::simd<float, 16> y =
                            p.acc.template select<16, 1>(R * 16) * (1.f / float(p.sum[R]));
                        es::scatter<float, 16>(out, at, y);
                    });
                }
            });
    }
}
