// The flash attention kernel against a float64 softmax, on random data.
//
// The tiny-model gates compare logits, four layers and a softcap away from the
// kernel, and a tiny context never reaches most of its cases. Here it is on its
// own: every shape the engine asks for, windows, rings that wrap, two KV heads,
// lanes left idle, and keys that arrive in pieces.
//
//   flash-attention-test            the gate
//   flash-attention-test --bench    how fast it is, by shape
#include "gpu/flash_attention.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <vector>

using namespace muse::gpu;
using bf16 = sycl::ext::oneapi::bfloat16;

namespace
{
    constexpr int64_t D = flash::DIM;

    struct Case
    {
        int64_t rows, pos0, window = 0;
        int64_t heads = 16, share = 16;
        int64_t ld = 0;  // 0: rows
        int64_t cap = 0; // 0: the whole context
    };

    // One set of device buffers, big enough for every case.
    struct Rig
    {
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
        int64_t keys, cols;
        std::vector<uint16_t> hk, hv, hq; // [2 KV heads] [keys][2 D], [cols][D]
        uint16_t *k, *v, *qb;
        float *out;
        flash::State st;
        std::mt19937 rng{7};

        Rig(int64_t keys_, int64_t cols_) : keys(keys_), cols(cols_)
        {
            const size_t nk = size_t(keys * 2 * D), nq = size_t(cols * D);
            hk.resize(nk);
            hv.resize(nk);
            hq.resize(nq);
            // The model normalizes queries and keys to RMS 1 and scales the
            // queries by 3.87, so scores span about +-40.
#pragma omp parallel
            {
                std::normal_distribution<float> normal;
#pragma omp for schedule(static)
                for (int64_t part = 0; part < 256; ++part)
                {
                    std::mt19937 r{unsigned(part)};
                    normal.reset();
                    const auto fill = [&](std::vector<uint16_t> &x, float scale) {
                        const size_t n = x.size() / 256;
                        for (size_t i = size_t(part) * n; i < size_t(part + 1) * n; ++i)
                            x[i] = sycl::bit_cast<uint16_t>(bf16(normal(r) * scale));
                    };
                    fill(hk, 1.f);
                    fill(hv, 1.f);
                    fill(hq, 3.87f);
                }
            }
            k = sycl::malloc_device<uint16_t>(nk, q);
            v = sycl::malloc_device<uint16_t>(nk, q);
            qb = sycl::malloc_device<uint16_t>(nq, q);
            out = sycl::malloc_device<float>(nq, q);
            const size_t groups = size_t(flash::state_groups(16, 16, cols / 16));
            st.acc = sycl::malloc_device<float>(groups * size_t(flash::LANES * D), q);
            st.max = sycl::malloc_device<float>(groups * size_t(flash::LANES), q);
            st.sum = sycl::malloc_device<float>(groups * size_t(flash::LANES), q);
        }
        ~Rig()
        {
            for (void *p : {(void *)k, (void *)v, (void *)qb, (void *)out, (void *)st.acc,
                            (void *)st.max, (void *)st.sum})
                sycl::free(p, q);
        }

        flash::Block block(const Case &c) const
        {
            return {qb,     out,      c.rows, c.ld ? c.ld : c.rows,           c.heads, c.share,
                    c.pos0, c.window, float(1.0 / std::sqrt(double(D)))};
        }

        // Lay the case out the way the engine does: queries dim-major, keys in a
        // ring of `cap` rows. Rows that no query may use are filled with huge
        // values, which a masking mistake cannot miss.
        void load(const Case &c)
        {
            const flash::Block b = block(c);
            const int64_t KV = c.heads / c.share, end = c.pos0 + c.rows;
            const int64_t cap = c.cap ? c.cap : (end + 15) / 16 * 16;
            std::vector<uint16_t> x(size_t(c.heads * D * b.ld), 0);
            for (int64_t h = 0; h < c.heads; ++h)
                for (int64_t t = 0; t < c.rows; ++t)
                    for (int64_t d = 0; d < D; ++d)
                        x[size_t((h * D + d) * b.ld + t)] = hq[size_t((h * c.rows + t) * D + d)];
            q.memcpy(qb, x.data(), x.size() * 2).wait();
            std::vector<uint16_t> rk(size_t(cap * KV * D), sycl::bit_cast<uint16_t>(bf16(900.f))),
                rv(rk);
            const int64_t oldest = c.window ? std::max<int64_t>(0, c.pos0 - c.window + 1) : 0;
#pragma omp parallel for schedule(static)
            for (int64_t j = oldest; j < end; ++j)
            {
                std::memcpy(&rk[size_t(j % cap * KV * D)], &hk[size_t(j * 2 * D)], size_t(KV * D) * 2);
                std::memcpy(&rv[size_t(j % cap * KV * D)], &hv[size_t(j * 2 * D)], size_t(KV * D) * 2);
            }
            q.memcpy(k, rk.data(), rk.size() * 2);
            q.memcpy(v, rv.data(), rv.size() * 2).wait();
        }

        // `cuts`: where one launch ends and the next begins.
        void run(const Case &c, std::vector<int64_t> cuts = {})
        {
            const flash::Block b = block(c);
            const int64_t end = c.pos0 + c.rows, cap = c.cap ? c.cap : (end + 15) / 16 * 16;
            cuts.push_back(end);
            int64_t from = b.first();
            bool fresh = true;
            for (int64_t to : cuts)
            {
                flash::attend(q, b, st, {k, v, c.heads / c.share * D, cap, from % cap}, from, to,
                              fresh);
                from = to;
                fresh = false;
            }
            flash::finish(q, b, st);
        }

        std::vector<float> result(const Case &c)
        {
            std::vector<float> y(size_t(c.heads * D * block(c).ld));
            q.memcpy(y.data(), out, y.size() * 4).wait();
            return y;
        }

        // Largest error over a sample of queries, against float64.
        double error(const Case &c, const std::vector<float> &y)
        {
            const int64_t ld = block(c).ld;
            const auto f = [](uint16_t u) { return double(float(sycl::bit_cast<bf16>(u))); };
            std::vector<int64_t> pick(size_t(std::min<int64_t>(48, c.heads * c.rows)));
            if (int64_t(pick.size()) == c.heads * c.rows)
                for (size_t i = 0; i < pick.size(); ++i)
                    pick[i] = int64_t(i);
            else
                for (auto &p : pick)
                    p = int64_t(rng() % uint64_t(c.heads * c.rows));
            double worst = 0;
#pragma omp parallel for schedule(dynamic) reduction(max : worst)
            for (size_t i = 0; i < pick.size(); ++i)
            {
                const int64_t h = pick[i] / c.rows, t = pick[i] % c.rows, hi = c.pos0 + t;
                const int64_t lo = c.window ? std::max<int64_t>(0, hi - c.window + 1) : 0;
                const int64_t kv = h / c.share * D;
                std::vector<double> s(size_t(hi - lo + 1)), o(size_t(D), 0.0), qv(static_cast<size_t>(D));
                for (int64_t d = 0; d < D; ++d)
                    qv[size_t(d)] = f(hq[size_t(pick[i] * D + d)]);
                double top = -INFINITY, sum = 0;
                for (int64_t j = lo; j <= hi; ++j)
                {
                    double a = 0;
                    for (int64_t d = 0; d < D; ++d)
                        a += qv[size_t(d)] * f(hk[size_t(j * 2 * D + kv + d)]);
                    s[size_t(j - lo)] = a / std::sqrt(double(D));
                    top = std::max(top, s[size_t(j - lo)]);
                }
                for (int64_t j = lo; j <= hi; ++j)
                {
                    const double p = std::exp(s[size_t(j - lo)] - top);
                    sum += p;
                    for (int64_t d = 0; d < D; ++d)
                        o[size_t(d)] += p * f(hv[size_t(j * 2 * D + kv + d)]);
                }
                for (int64_t d = 0; d < D; ++d)
                {
                    const double e = std::fabs(double(y[size_t((h * D + d) * ld + t)]) - o[size_t(d)] / sum);
                    worst = std::max(worst, std::isfinite(e) ? e : 1e30);
                }
            }
            return worst;
        }
    };

    int bench(Rig &r)
    {
        printf("  rows     keys  groups x slices       time   ps/(head,row,key)   KV read\n");
        for (int64_t rows : {1, 2, 4, 16, 64, 256, 1024, 2048})
            for (int64_t pos0 : {2048, 16384, 131072, 524288})
            {
                if (pos0 + rows > r.keys || rows * pos0 > int64_t(2048) * 131072)
                    continue;
                const Case c{rows, pos0};
                const flash::Block b = r.block(c);
                r.load(c);
                // back to back, as a forward runs them, and long enough for the
                // card to leave its idle clock
                const auto chain = [&](int n) {
                    const auto t = std::chrono::steady_clock::now();
                    for (int i = 0; i < n; ++i)
                        r.run(c);
                    r.q.wait();
                    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t)
                               .count() / n;
                };
                const int n = std::clamp(int(0.02 / chain(4)), 2, 2000);
                chain(n);
                const double best = std::min({chain(n), chain(n), chain(n)});
                const double keys = double(pos0) + double(rows);
                printf("  %4ld  %7ld    %4ld x %-4ld   %9.1f us   %12.2f   %8.0f GB/s\n", long(rows),
                       long(pos0), long(b.groups()), long(b.slices()), best * 1e6,
                       best * 1e12 / (16 * double(rows) * keys), keys * 512 / best / 1e9);
            }
        return 0;
    }
}

int main(int argc, char **argv)
{
    Rig r(int64_t(1) << 19, 2048 * 16);
    if (argc > 1 && std::string(argv[1]) == "--bench")
        return bench(r);

    const Case cases[] = {
        // a whole context, 30B shard shape: decode, verification, prefill
        {1, 0},
        {1, 1},
        {1, 100},
        {1, 2047},
        {1, 40000},
        {1, 500000},
        {16, 0},
        {16, 5},
        {16, 4000},
        {16, 70001},
        {16, 500000},
        {2, 777},
        {5, 3000, 0, 16, 16, 8},
        {100, 1234, 0, 16, 16, 128},
        {256, 0},
        {600, 33000, 0, 16, 16, 1024},
        {2048, 0},
        {2048, 6000},
        // a sliding window, in a ring that wraps
        {1, 5000, 2048, 16, 16, 0, 4096},
        {16, 5000, 2048, 16, 16, 0, 4096},
        {16, 100, 2048, 16, 16, 0, 4096},
        {300, 9999, 2048, 16, 16, 512, 4096},
        {2048, 2048, 2048, 16, 16, 0, 4096},
        {2048, 12288, 2048, 16, 16, 0, 4096},
        {16, 333, 40, 16, 16, 0, 64},
        {1, 333, 7, 16, 16, 0, 16},
        // two KV heads, and lanes left over
        {1, 3000, 0, 32, 16},
        {16, 3000, 0, 32, 16},
        {1, 900, 0, 4, 2},
        {3, 900, 0, 4, 2, 4},
        {7, 900, 40, 4, 2, 8, 64},
        {5, 20, 0, 3, 3, 8},
    };
    int bad = 0;
    double fine = 0, coarse = 0;
    for (const Case &c : cases)
    {
        r.load(c);
        r.run(c);
        const auto y = r.result(c);
        const double e = r.error(c, y);
        // Decode carries its probabilities whole; the rest round them to bf16.
        const double limit = c.rows == 1 ? 1e-5 : 6e-3;
        (c.rows == 1 ? fine : coarse) = std::max(c.rows == 1 ? fine : coarse, e);

        // In pieces, the way rows arrive from system RAM: the same bits.
        const int64_t first = r.block(c).first(), end = c.pos0 + c.rows;
        std::vector<int64_t> cuts;
        for (int64_t at = first + 16; at < end && cuts.size() < 24;
             at += 16 * (1 + int64_t(r.rng() % uint64_t(1 + (end - first) / 128))))
            cuts.push_back(at);
        r.run(c, cuts);
        const auto z = r.result(c);
        bool same = true;
        for (int64_t i = 0; i < c.heads * D; ++i)
            same &= !std::memcmp(&y[size_t(i * r.block(c).ld)], &z[size_t(i * r.block(c).ld)],
                                 size_t(c.rows) * 4);
        if (!(e <= limit) || !same)
        {
            ++bad;
            printf("rows %ld pos %ld window %ld heads %ld/%ld cap %ld: error %.2e%s%s\n",
                   long(c.rows), long(c.pos0), long(c.window), long(c.heads), long(c.share),
                   long(c.cap), e, e <= limit ? "" : " TOO LARGE",
                   same ? "" : ", differs when cut up");
        }
    }
    printf("%zu shapes, %d bad; largest error %.1e decoding, %.1e in blocks\n",
           std::size(cases), bad, fine, coarse);
    return bad != 0;
}
