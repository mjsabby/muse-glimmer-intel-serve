// Muse Glimmer 30B on Intel Arc — SYCL + oneDNN engine.
//
// This is a candidate under the referee stack, not an oracle. Its op order is
// `src/bf16exec.hpp`'s, op for op and rounding for rounding, because that is
// the thing it is gated against; where a GPU reduction cannot reproduce a CPU
// reduction order (the GEMMs, the attention softmax) the gate is the logit
// envelope rather than bitwise equality. Any change here that alters *which*
// values are materialized at BF16 — as opposed to the order a sum is taken in
// — is a contract change and has to be made in the twin first.
//
// ---------------------------------------------------------------------------
// Two layout decisions, both measured on this box (Arc Pro B70, oneDNN 3.11.2)
// rather than assumed:
//
// 1. Weights stay in checkpoint order, W[out, in] row-major, and are never
//    transposed. oneDNN is driven as Y[out, T] = W[out, in] * X[in, T], which
//    makes the *weight* the natural row-major operand. The obvious alternative
//    — Y[T, out] = X[T, in] * W^T, reading the weight through a transposed
//    stride — measured 133-153 TFLOP/s against this form's 173, and
//    pre-transposing the weights instead would cost a 55 GiB shuffle at load
//    for the same 173. So: no transpose, full speed.
//
// 2. Every activation is therefore dim-major, [dim, T], with the allocated
//    block as the leading dimension. This is also the better layout for the
//    elementwise kernels: a work-item per token means adjacent lanes touch
//    adjacent addresses. It costs nothing at decode, where T = 1 makes
//    dim-major and row-major the same bytes.
#include "gpu/gpu_engine.h"

#include "bf16exec.hpp"
#include "dflash.hpp"
#include "gpu/flash_attention.h"
#include "vision.hpp"
#include "muse_glimmer.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#if ORACLE_GPU_DNNL
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#endif

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <unordered_map>
#include <execinfo.h> // backtrace() for the post-load allocation seal
#include <stdexcept>

namespace muse::gpu
{
    namespace
    {

        // ------------------------------------------------------------- scalars
        //
        // Bit-identical to muse::bf16::f32_to_bf16 / bf16_to_f32. Written out
        // rather than reused because these have to be device code.

        // BF16 -> f32 is exact: the 16 bits become the high half of the f32.
        // Both spellings below produce that value bit for bit; the hardware
        // one is a single conversion where the memcpy form measured as real
        // instructions inside kernels that run it once per weight byte.
        inline float bf2f(uint16_t v)
        {
            return float(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(v));
        }
        // f32 -> BF16, round to nearest even, NaN canonicalized.
        //
        // The hardware conversion does the same rounding in one instruction.
        // The hand-rolled form below is what it replaced, and it is kept in
        // the comment because the difference is worth remembering: a memcpy, a
        // NaN branch and three integer ops per element is nothing in a kernel
        // that runs it once per output, and it is the entire workload in one
        // that runs it once per weight byte. The Q8 decode GEMV measured
        // 235 GB/s with it and 500 without.
        //
        //   uint32_t u; memcpy(&u, &f, 4);
        //   if (f != f) return 0x7fc0;
        //   return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
        //
        // Every bitwise gate against the twin still passes, which is the
        // check that the two roundings agree on the values this engine sees.
        inline uint16_t f2bf(float f)
        {
            return sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(f));
        }
        // one BF16 materialization, value back in f32 — the twin's
        // `bf16_to_f32(f32_to_bf16(x))` idiom, which appears once per
        // nn.Linear output and once per elementwise op
        inline float rb(float f) { return bf2f(f2bf(f)); }

        // The same round trip through the hardware's bf16 conversion.
        //
        // Bit-identical to rb() for every value the engine ever rounds: both
        // are round-to-nearest-even, and the only divergence is the NaN
        // payload, which a weight or an activation does not carry. What it
        // costs is the difference: rb() is a memcpy, a NaN branch and three
        // integer ops per element, and inside a kernel that touches one
        // element per weight byte that is not a rounding, it is the workload.
        // Measured on the Q8 decode GEMV at 6656x19968: 235 GB/s with the
        // hand-rolled pair, 500 with this one. Same bytes, same result.
        inline float rb_hw(float f) { return rb(f); }
        inline uint16_t f2bf_hw(float f) { return f2bf(f); }
        inline float bf2f_hw(uint16_t v) { return bf2f(v); }

        // host-side bf16 round-trip (device code uses rb())
        inline float bf16_rt(float f) { return bf2f(muse::bf16::f32_to_bf16(f)); }

        constexpr int SG = 32; // sub-group width used by every reduction kernel

        [[noreturn]] void die(const std::string &m) { throw std::runtime_error("gpu: " + m); }

        // Free VRAM is only reported if this is set before the driver starts.
        void want_sysman() { setenv("ZES_ENABLE_SYSMAN", "1", 0); }

        // --------------------------------------------------------- device side

        // A weight, in whichever tier it was loaded at. Q8_0 keeps the int8
        // quants and the per-32 f16 scales in SEPARATE arrays rather than
        // llama.cpp's interleaved 34-byte block: the GEMV reads a whole row of
        // quants contiguously and touches the scales 32x less often, and an
        // interleaved layout would break both accesses.
        struct QW
        {
            const uint16_t *w = nullptr; // bf16 weights, or null in the Q8 tier
            const int8_t *qs = nullptr;  // int8 quants
            const uint16_t *d = nullptr; // f16 scales
            // VNNI-packed for the int8 matrix engines: quants as one contiguous
            // 512-byte [k/4][16][4] tile per (16-output, 32-input) pair, and
            // scales transposed to [block][out] so a tile's 16 scales are
            // contiguous. Set only for the drafter, whose GEMMs are 16 rows.
            bool vnni = false;
            bool q8() const { return qs != nullptr; }
        };

        // llama.cpp quantize_row_q8_0_ref, so the quantized weights are the
        // same bits a Q8_0 GGUF would carry: per 32 elements, d = amax/127 in
        // f16, q = round(x/d).
        constexpr int64_t QK8 = 32;
        // f32 -> f16, via the compiler's IEEE conversion rather than a
        // hand-rolled one.
        //
        // The hand-rolled version flushed SUBNORMALS to zero, and that is not a
        // corner case here: up to 1.25% of Q8_0 blocks in this checkpoint have
        // a scale below f16's smallest normal (6.1e-5). Flushing them zeroed
        // ~1% of every weight matrix, which does not look like a bug from the
        // outside -- the model still runs and still puts the right token first
        // -- it just quietly loses most of its accuracy (logits differed from
        // bf16 by 9.98 on a scale of 11).
        inline uint16_t f32_to_f16(float f)
        {
            _Float16 h = static_cast<_Float16>(f);
            uint16_t b;
            std::memcpy(&b, &h, 2);
            return b;
        }

        // One tensor-parallel shard. Shards map onto physical cards by
        // `gpu`; two shards may share a card (that is how the 1-GPU vs 2-GPU
        // bitwise gate runs on the tiny model).
        struct Dev
        {
            sycl::device dev;
            int gpu = 0;
            sycl::queue q;
#if ORACLE_GPU_DNNL
            dnnl::engine eng;
            dnnl::stream strm;
            // Matmul primitives are keyed by shape: building one JITs, so it
            // must be cached. The memory OBJECTS are cached with it and their
            // handles swapped per call — constructing three dnnl::memory
            // wrappers per GEMM costs ~1100 constructions per decode token and
            // showed up as decode being ~6x off the card's bandwidth while no
            // individual kernel was slow.
            struct Prim
            {
                dnnl::matmul prim;
                dnnl::memory a, b, c;
                std::unordered_map<int, dnnl::memory> args;
            };
            std::map<std::array<int64_t, 5>, Prim> prims;
            std::map<std::array<int64_t, 18>, Prim> bprims;
#endif
            // scratch, all dim-major [dim, block]
            float *h = nullptr, *xf = nullptr, *qf = nullptr, *kf = nullptr, *vf = nullptr;
            float *gf = nullptr, *of = nullptr, *g1 = nullptr, *u1 = nullptr;
            uint16_t *xb = nullptr, *qb = nullptr, *kb = nullptr, *ob = nullptr, *g1b = nullptr;
            float *logits = nullptr;
            int32_t *ids = nullptr;
            uint16_t *pack = nullptr; // one packed activation column, for k_gemv1
            float *xfer = nullptr;    // contiguous [H, n] staging, for --trace-dir
            // All-reduce exchange buffer: `nshard` slots of [H, block], slot k
            // holding shard k's partial. Shard s packs straight into its own
            // slot, so the reduction reads a uniform array and needs no extra
            // local copy.
            float *peer = nullptr;
            uint16_t *deq = nullptr; // Q8 prefill: one weight expanded to bf16
            int8_t *aq = nullptr;    // int8 DPAS: quantized activations
            float *ad = nullptr;     // int8 DPAS: activation scales [block][rows]
            flash::State fs{};       // flash attention: the softmax so far, per slice
            // System-RAM tier: rows past the resident prefix come in through a
            // ring of fixed-size units, by way of the card's copy queue. `sent`
            // and `done` count units across the whole forward.
            std::optional<sycl::queue> cq;
            uint16_t *rk = nullptr, *rv = nullptr;
            std::vector<sycl::event> filled, freed;
            int64_t sent = 0, done = 0;
            // Each shard saves only the columns its DFlash encoder consumes.
            std::vector<uint16_t *> taps;
        };

        // One layer's weights, split across the tensor-parallel shards. Every
        // array below is indexed by shard.
        //
        // The split follows the shapes: q/gate/mlp_gate/mlp_up are sharded on
        // their OUTPUT dim (contiguous row slices, no communication), o_proj
        // and mlp_down on their INPUT dim (so each shard produces a partial
        // [H, n] that must be all-reduced). Norms are replicated because they
        // are 13 KB and a broadcast is not free.
        //
        // Split K/V with the GQA groups when they divide evenly. The tiny
        // single-KV-head model still replicates K/V across its two shards.
        struct GpuLayer
        {
            std::vector<uint16_t *> input_ln, post_attn_ln, pre_ff_ln, post_ff_ln; // replicated
            std::vector<uint16_t *> kc, vc;                                        // KV cache
            std::vector<QW> k_, v_;
            std::vector<QW> q, gate, mlp_gate, mlp_up;     // row-sharded
            std::vector<QW> o, mlp_down;                   // col-sharded
            int64_t cap = 0;
            // A global layer's rows from `res` on live in pinned system RAM,
            // hk/hv[row - res], and kc/vc hold only the first `res`.
            std::vector<uint16_t *> hk, hv;
            int64_t res = INT64_MAX;
        };

        struct DConv
        {
            const uint16_t *base = nullptr, *projection = nullptr;
        };

        // One drafter layer, sharded like the target's: outputs row-split,
        // inputs col-split (partial sums, all-reduced), norms and the KV
        // projections replicated.
        struct DLayer
        {
            std::vector<DConv> attention_conv, mlp_conv;
            std::vector<float *> cached_k, cached_v;
            std::vector<uint16_t *> input_ln, post_attn_ln, q_norm, k_norm; // replicated
            std::vector<QW> k, v;                                           // replicated
            std::vector<QW> q, mlp_gate, mlp_up;                            // row-sharded
            std::vector<QW> o, mlp_down;                                    // col-sharded
        };

        // One vision-tower layer. LayerNorms carry a bias as well as a weight
        // (this is not the text stack's RMSNorm), and every projection has a
        // bias. Biases on the COLUMN-sharded projections are replicated and
        // added after the all-reduce -- adding them per shard would add them
        // `nshard` times.
        struct VLayer
        {
            std::vector<uint16_t *> n1w, n1b, n2w, n2b;   // replicated
            std::vector<uint16_t *> qw, kw, vw, fc1w;     // row-sharded
            std::vector<uint16_t *> qb, kb, vb, fc1b;     // row-sharded bias
            std::vector<uint16_t *> ow, fc2w;             // column-sharded
            std::vector<uint16_t *> ob, fc2b;             // replicated bias
        };

        // =====================================================================
        // Kernels
        //
        // Convention: activation element (token t, dim i) lives at i * ld + t,
        // where `ld` is the allocated block. Grouped variants (per attention
        // head) index (t, g, d) at (g * D + d) * ld + t.
        // =====================================================================

        // RMSNorm, all three flavours. The sum of squares accumulates in f64
        // exactly as the twin does — the B70 emulates fp64 and it is slow, but
        // this is O(rows*dim) against the GEMMs' O(rows*dim*out), and dropping
        // to f32 here moves the logits.
        enum class NK
        {
            Centered,
            Plain,
            Weightless
        };

        // out is BF16. `groups` = 1 normalizes the whole row (dim = hidden);
        // groups = n_heads normalizes each head's head_dim slice (QK-norm).
        void k_rmsnorm(sycl::queue &q, const float *X, const uint16_t *W, uint16_t *out,
                       int64_t n, int64_t groups, int64_t D, int64_t ld, double eps, NK kind)
        {
            const int64_t rows = n * groups;
            q.submit([&](sycl::handler &h) {
                h.parallel_for(
                    sycl::nd_range<1>(size_t(rows) * SG, SG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                        const int64_t row = int64_t(it.get_group(0));
                        const int64_t t = row % n, g = row / n;
                        auto sg = it.get_sub_group();
                        const int lane = int(sg.get_local_id()[0]);

                        double ss = 0;
                        for (int64_t i = lane; i < D; i += SG)
                        {
                            const double v = double(X[(g * D + i) * ld + t]);
                            ss += v * v;
                        }
                        ss = sycl::reduce_over_group(sg, ss, sycl::plus<double>());
                        const double rs = 1.0 / sycl::sqrt(ss / double(D) + eps);

                        for (int64_t i = lane; i < D; i += SG)
                        {
                            const int64_t off = (g * D + i) * ld + t;
                            double v = double(X[off]) * rs;
                            if (kind == NK::Centered)
                                v = v * (1.0 + double(bf2f(W[i])));
                            else if (kind == NK::Plain)
                                v = v * double(bf2f(W[i]));
                            out[off] = f2bf(float(v));
                        }
                    });
            });
        }

        // Wide RMSNorm: one work-group (not one sub-group) per row.
        //
        // The narrow kernel above gives a row to a single 32-lane sub-group.
        // That is right for prefill, where there are hundreds of rows to fill
        // the card with, and badly wrong for decode, where there is exactly
        // ONE row: 6656 elements walked 32 at a time by one sub-group measured
        // 68 us, and the model does 4 of these per layer, 208 per token.
        // Spreading the row over WG threads and reducing in two levels cuts the
        // dependent-load chain by WG/SG.
        //
        // It is a different summation order, so it is NOT interchangeable with
        // the narrow kernel — the caller picks by shape, and the choice must be
        // a pure function of (rows, D) so that a rerun cannot pick differently.
        constexpr int NORM_WG = 256;
        void k_rmsnorm_wide(sycl::queue &q, const float *X, const uint16_t *W, uint16_t *out,
                            int64_t n, int64_t groups, int64_t D, int64_t ld, double eps,
                            NK kind)
        {
            const int64_t rows = n * groups;
            q.submit([&](sycl::handler &h) {
                sycl::local_accessor<double, 1> part(sycl::range<1>(NORM_WG / SG), h);
                h.parallel_for(
                    sycl::nd_range<1>(size_t(rows) * NORM_WG, NORM_WG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                        const int64_t row = int64_t(it.get_group(0));
                        const int64_t t = row % n, g = row / n;
                        auto sg = it.get_sub_group();
                        const int lid = int(it.get_local_id(0));

                        double ss = 0;
                        for (int64_t i = lid; i < D; i += NORM_WG)
                        {
                            const double v = double(X[(g * D + i) * ld + t]);
                            ss += v * v;
                        }
                        ss = sycl::reduce_over_group(sg, ss, sycl::plus<double>());
                        if (sg.get_local_id()[0] == 0)
                            part[sg.get_group_id()[0]] = ss;
                        sycl::group_barrier(it.get_group());
                        double tot = 0;
                        for (int k = 0; k < NORM_WG / SG; ++k)
                            tot += part[k];
                        const double rs = 1.0 / sycl::sqrt(tot / double(D) + eps);

                        for (int64_t i = lid; i < D; i += NORM_WG)
                        {
                            const int64_t off = (g * D + i) * ld + t;
                            double v = double(X[off]) * rs;
                            if (kind == NK::Centered)
                                v = v * (1.0 + double(bf2f(W[i])));
                            else if (kind == NK::Plain)
                                v = v * double(bf2f(W[i]));
                            out[off] = f2bf(float(v));
                        }
                    });
            });
        }

        // Pick by shape only: never by a runtime measurement, so that two runs
        // of the same prompt cannot take different kernels. Wide only pays off
        // when the row is long and there are too few rows to fill the card.
        void k_rmsnorm_auto(sycl::queue &q, const float *X, const uint16_t *W, uint16_t *out,
                            int64_t n, int64_t groups, int64_t D, int64_t ld, double eps,
                            NK kind)
        {
            if (D >= 1024 && n * groups <= 64)
                k_rmsnorm_wide(q, X, W, out, n, groups, D, ld, eps, kind);
            else
                k_rmsnorm(q, X, W, out, n, groups, D, ld, eps, kind);
        }

        // f32-out variant, used for the embedding norm (the twin keeps `h` in
        // f32 holding BF16-representable values).
        void k_rmsnorm_f32(sycl::queue &q, const float *X, float *out, int64_t n, int64_t D,
                           int64_t ld, double eps)
        {
            q.submit([&](sycl::handler &h) {
                h.parallel_for(sycl::nd_range<1>(size_t(n) * SG, SG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                                   const int64_t t = int64_t(it.get_group(0));
                                   auto sg = it.get_sub_group();
                                   const int lane = int(sg.get_local_id()[0]);
                                   double ss = 0;
                                   for (int64_t i = lane; i < D; i += SG)
                                   {
                                       const double v = double(X[i * ld + t]);
                                       ss += v * v;
                                   }
                                   ss = sycl::reduce_over_group(sg, ss, sycl::plus<double>());
                                   const double rs = 1.0 / sycl::sqrt(ss / double(D) + eps);
                                   for (int64_t i = lane; i < D; i += SG)
                                       out[i * ld + t] = rb(float(double(X[i * ld + t]) * rs));
                               });
            });
        }

        // embedding gather: table is [V, H] row-major, out is dim-major f32.
        // The table is in system RAM, so walk it a row at a time: adjacent lanes
        // then share a cache line instead of each fetching one over the bus.
        void k_embed(sycl::queue &q, const uint16_t *table, const int32_t *ids, float *out,
                     int64_t n, int64_t H, int64_t ld)
        {
            q.submit([&](sycl::handler &h) {
                h.parallel_for(sycl::range<2>(size_t(n), size_t(H)), [=](sycl::id<2> id) {
                    const int64_t t = int64_t(id[0]), i = int64_t(id[1]);
                    out[i * ld + t] = bf2f(table[int64_t(ids[t]) * H + i]);
                });
            });
        }

        // Every elementwise kernel below takes (dim, n, ld) and touches only the
        // live columns. Running them over the whole allocated block instead is
        // correct but pointless work: at decode n is 1 while the block may be
        // 512, so it inflates these kernels by the block width.
        void k_scale_bf16(sycl::queue &q, uint16_t *x, int64_t dim, int64_t n, int64_t ld,
                          float s)
        {
            q.parallel_for(sycl::range<2>(size_t(dim), size_t(n)), [=](sycl::id<2> id) {
                const int64_t o = int64_t(id[0]) * ld + int64_t(id[1]);
                x[o] = f2bf(bf2f(x[o]) * s);
            });
        }

        // RoPE, rotate-half over the full head_dim, with the twin's rounding:
        // each product is materialized at BF16 before the add.
        void k_rope(sycl::queue &q, uint16_t *qb, uint16_t *kb, int64_t n, int64_t nq,
                    int64_t nkv, int64_t D, int64_t ld, const float *cos, const float *sin,
                    int64_t pos0)
        {
            const int64_t half = D / 2;
            q.submit([&](sycl::handler &h) {
                h.parallel_for(
                    sycl::range<3>(size_t(n), size_t(nq + nkv), size_t(half)),
                    [=](sycl::id<3> id) {
                        const int64_t t = int64_t(id[0]), hh = int64_t(id[1]),
                                      j = int64_t(id[2]);
                        uint16_t *p;
                        int64_t base;
                        if (hh < nq)
                        {
                            p = qb;
                            base = hh * D;
                        }
                        else
                        {
                            p = kb;
                            base = (hh - nq) * D;
                        }
                        const float cj = cos[(pos0 + t) * half + j];
                        const float sj = sin[(pos0 + t) * half + j];
                        const int64_t lo_off = (base + j) * ld + t;
                        const int64_t hi_off = (base + j + half) * ld + t;
                        const float lo = bf2f(p[lo_off]), hi = bf2f(p[hi_off]);
                        p[lo_off] = f2bf(rb(lo * cj) + rb(-hi * sj));
                        p[hi_off] = f2bf(rb(hi * cj) + rb(lo * sj));
                    });
            });
        }

        // Append this block's k/v to the ring. Activations are dim-major and
        // the cache is row-major [cap, KD] (a key vector must be contiguous for
        // the attention dot), so this is also the transpose.
        void k_kv_append(sycl::queue &q, const uint16_t *kb, const float *vf, uint16_t *kc,
                         uint16_t *vc, int64_t n, int64_t KD, int64_t ld, int64_t pos0,
                         int64_t cap)
        {
            q.submit([&](sycl::handler &h) {
                h.parallel_for(sycl::range<2>(size_t(n), size_t(KD)), [=](sycl::id<2> id) {
                    const int64_t t = int64_t(id[0]), i = int64_t(id[1]);
                    const int64_t slot = (pos0 + t) % cap;
                    kc[slot * KD + i] = kb[i * ld + t];
                    vc[slot * KD + i] = f2bf(vf[i * ld + t]);
                });
            });
        }

        // Copy `bytes` (a multiple of 16) from VRAM to pinned system RAM with a
        // kernel: 22 GB/s, and it leaves the copy engine to the KV stream. A
        // memcpy() this small would also make the driver do it on the host,
        // blocking the submitting thread until the card catches up.
        void k_send_home(sycl::queue &q, const uint16_t *src, uint16_t *host, size_t bytes)
        {
            const auto *from = reinterpret_cast<const sycl::vec<uint32_t, 4> *>(src);
            auto *to = reinterpret_cast<sycl::vec<uint32_t, 4> *>(host);
            q.parallel_for(sycl::range<1>(bytes / 16), [=](sycl::id<1> i) { to[i] = from[i]; });
        }

        // Flash-style attention: S and P never materialize at BF16, matching
        // `--attn flash` and the twin's online-softmax loop. One sub-group per
        // (token, query head); each lane carries head_dim/SG accumulators.
        template <int NA, bool PART>
        void k_attention_na(sycl::queue &q, const uint16_t *qb, const uint16_t *kc,
                         const uint16_t *vc, float *out, int64_t n, int64_t nq, int64_t D,
                         int64_t KD, int64_t ld, int64_t pos0, int64_t groups, int64_t cap,
                         int64_t window, float scaling, int64_t head0)
        {
            const int64_t rows = n * nq;
            q.submit([&](sycl::handler &h) {
                h.parallel_for(
                    sycl::nd_range<1>(size_t(rows) * SG, SG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                        const int64_t row = int64_t(it.get_group(0));
                        const int64_t t = row % n, hh = row / n;
                        auto sg = it.get_sub_group();
                        const int lane = int(sg.get_local_id()[0]);

                        // head0 is zero for a shard-local KV cache.
                        const int64_t qpos = pos0 + t, g = (head0 + hh) / groups;
                        const int64_t lo = window > 0 ? sycl::max<int64_t>(0, qpos - window + 1) : 0;

                        // NA = head_dim / SG, and it is a COMPILE-TIME constant
                        // for a reason: as a runtime bound (`na`, counted by a
                        // loop over D) these arrays cannot live in registers,
                        // and every key paid a private-memory round trip for
                        // its accumulators. Same arithmetic, same order; only
                        // the storage class changes. Worth +7.5% on decode at
                        // 16 K, which was more than every scheduling change
                        // tried around it put together.
                        // PART covers head_dim < the sub-group width (the tiny
                        // models): the spare lanes carry a zero query and read
                        // element 0, so they contribute nothing and never index
                        // past the row.
                        const bool on = !PART || lane < D;
                        const int64_t li = on ? lane : 0;
                        float acc[NA], qv[NA];
                        #pragma unroll
                        for (int a = 0; a < NA; ++a)
                        {
                            acc[a] = 0.f;
                            qv[a] = on ? bf2f(qb[(hh * D + li + a * SG) * ld + t]) : 0.f;
                        }

                        float mx = -INFINITY, sum = 0.f;
                        int64_t slot = lo % cap;
                        for (int64_t j = lo; j <= qpos; ++j, slot = slot + 1 < cap ? slot + 1 : 0)
                        {
                            const uint16_t *kp = kc + slot * KD + g * D;
                            float part = 0.f;
                            #pragma unroll
                            for (int a = 0; a < NA; ++a)
                                part += qv[a] * bf2f(kp[li + a * SG]);
                            const float s =
                                sycl::reduce_over_group(sg, part, sycl::plus<float>()) * scaling;

                            const float m2 = sycl::max(mx, s);
                            const float corr = sycl::exp(mx - m2);
                            const float e = sycl::exp(s - m2);
                            sum = sum * corr + e;
                            const uint16_t *vp = vc + slot * KD + g * D;
                            #pragma unroll
                            for (int a = 0; a < NA; ++a)
                                acc[a] = acc[a] * corr + e * bf2f(vp[li + a * SG]);
                            mx = m2;
                        }
                        const float inv = 1.0f / sum;
                        if (on)
                        #pragma unroll
                            for (int a = 0; a < NA; ++a)
                                out[(hh * D + li + a * SG) * ld + t] = acc[a] * inv;
                    });
            });
        }


        // head_dim is 1, 2 or 4 sub-group widths on every configuration this
        // engine supports; anything else would need a different lane mapping
        // and should say so rather than silently drop the tail.
        inline void k_attention(sycl::queue &q, const uint16_t *qb, const uint16_t *kc,
                                const uint16_t *vc, float *out, int64_t n, int64_t nq,
                                int64_t D, int64_t KD, int64_t ld, int64_t pos0,
                                int64_t groups, int64_t cap, int64_t window, float scaling,
                                int64_t head0)
        {
            if (D == 4 * SG)
                k_attention_na<4, false>(q, qb, kc, vc, out, n, nq, D, KD, ld, pos0, groups,
                                         cap, window, scaling, head0);
            else if (D == 2 * SG)
                k_attention_na<2, false>(q, qb, kc, vc, out, n, nq, D, KD, ld, pos0, groups,
                                         cap, window, scaling, head0);
            else if (D == SG)
                k_attention_na<1, false>(q, qb, kc, vc, out, n, nq, D, KD, ld, pos0, groups,
                                         cap, window, scaling, head0);
            else if (D < SG)
                k_attention_na<1, true>(q, qb, kc, vc, out, n, nq, D, KD, ld, pos0, groups,
                                        cap, window, scaling, head0);
            else
                throw std::runtime_error(
                    "attention: head_dim must be 1, 2 or 4 x the sub-group width, or below it");
        }

        // Tiled prefill attention.
        //
        // IDENTICAL ARITHMETIC to k_attention: the same keys in the same order,
        // the same per-key sub-group dot, the same online-softmax update. The
        // only thing that changes is where K and V are read FROM. A work-group
        // takes BQ consecutive queries of one head and stages each key tile in
        // local memory, so the tile is fetched from global memory once per BQ
        // queries instead of once per query.
        //
        // That is the whole cost at depth. The untiled kernel re-reads the
        // cache per (query, head): at T=2048 that is ~894 GB per forward
        // against a card that streams 599 GB/s, and the profile showed
        // attention at 49% of prefill, which is exactly what those numbers
        // predict. Dividing the traffic by BQ moves it off the critical path.
        //
        // Because the arithmetic is unchanged, this kernel is bitwise
        // interchangeable with the untiled one and the gates check that
        // (chunk-invariance and decode-vs-prefill both cross the boundary).
        void k_attention_tiled(sycl::queue &q, const uint16_t *qb, const uint16_t *kc,
                               const uint16_t *vc, float *out, int64_t n, int64_t nq, int64_t D,
                               int64_t KD, int64_t ld, int64_t pos0, int64_t groups, int64_t cap,
                               int64_t window, float scaling, int64_t head0, int64_t BQ,
                               int64_t BK)
        {
            const int64_t qtiles = (n + BQ - 1) / BQ;
            const size_t wg = size_t(BQ) * SG;
            q.submit([&](sycl::handler &h) {
                sycl::local_accessor<uint16_t, 1> ks(sycl::range<1>(size_t(BK * D)), h);
                sycl::local_accessor<uint16_t, 1> vs(sycl::range<1>(size_t(BK * D)), h);
                h.parallel_for(
                    sycl::nd_range<1>(size_t(qtiles * nq) * wg, wg),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                        const int64_t gid = int64_t(it.get_group(0));
                        const int64_t qt = gid % qtiles, hh = gid / qtiles;
                        auto sg = it.get_sub_group();
                        const int lane = int(sg.get_local_id()[0]);
                        const int64_t sgi = int64_t(sg.get_group_id()[0]);
                        const int64_t lid = int64_t(it.get_local_id(0));

                        const int64_t t = qt * BQ + sgi;
                        const bool live = t < n;
                        const int64_t qpos = pos0 + t;
                        const int64_t g = (head0 + hh) / groups;
                        const int64_t my_lo =
                            window > 0 ? sycl::max<int64_t>(0, qpos - window + 1) : 0;

                        // Key range for the WHOLE group, so every sub-group runs
                        // the same tile loop and the barriers stay aligned.
                        const int64_t t_lo = qt * BQ;
                        const int64_t t_hi = sycl::min<int64_t>(t_lo + BQ - 1, n - 1);
                        const int64_t hi_g = pos0 + t_hi;
                        const int64_t lo_g =
                            window > 0 ? sycl::max<int64_t>(0, pos0 + t_lo - window + 1) : 0;

                        constexpr int MAXACC = 16;
                        float acc[MAXACC], qv[MAXACC];
                        int na = 0;
                        for (int64_t i = lane; i < D; i += SG, ++na)
                        {
                            acc[na] = 0.f;
                            qv[na] = live ? bf2f(qb[(hh * D + i) * ld + t]) : 0.f;
                        }
                        float mx = -INFINITY, sum = 0.f;

                        // Loader indices, computed ONCE. The obvious flat loop
                        // (`e / D`, `e % D`, `(jt+jj) % cap` per element) costs
                        // three integer divisions per element, and Xe has no
                        // hardware integer divide — that alone made the first
                        // version of this kernel slower than the untiled one it
                        // replaced. Everything below is add-and-compare.
                        const int64_t my_d = lid % D;
                        const int64_t my_row0 = lid / D;
                        const int64_t row_step = int64_t(wg) / D;

                        for (int64_t jt = lo_g; jt <= hi_g; jt += BK)
                        {
                            const int64_t jn = sycl::min<int64_t>(BK, hi_g - jt + 1);
                            int64_t slot = jt % cap; // one modulo per tile
                            slot += my_row0;
                            if (slot >= cap)
                                slot -= cap;
                            for (int64_t jj = my_row0; jj < jn; jj += row_step)
                            {
                                ks[size_t(jj * D + my_d)] = kc[slot * KD + g * D + my_d];
                                vs[size_t(jj * D + my_d)] = vc[slot * KD + g * D + my_d];
                                slot += row_step;
                                if (slot >= cap)
                                    slot -= cap;
                            }
                            sycl::group_barrier(it.get_group());

                            if (live)
                            {
                                for (int64_t jj = 0; jj < jn; ++jj)
                                {
                                    const int64_t j = jt + jj;
                                    // sub-group-uniform: my_lo and qpos depend
                                    // only on t
                                    if (j < my_lo || j > qpos)
                                        continue;
                                    float part = 0.f;
                                    for (int a = 0, i = lane; a < na; ++a, i += SG)
                                        part += qv[a] * bf2f(ks[size_t(jj * D + i)]);
                                    const float sc =
                                        sycl::reduce_over_group(sg, part, sycl::plus<float>()) *
                                        scaling;
                                    const float m2 = sycl::max(mx, sc);
                                    const float corr = sycl::exp(mx - m2);
                                    const float ex = sycl::exp(sc - m2);
                                    sum = sum * corr + ex;
                                    for (int a = 0, i = lane; a < na; ++a, i += SG)
                                        acc[a] = acc[a] * corr + ex * bf2f(vs[size_t(jj * D + i)]);
                                    mx = m2;
                                }
                            }
                            sycl::group_barrier(it.get_group());
                        }
                        if (live)
                        {
                            const float inv = 1.0f / sum;
                            for (int a = 0, i = lane; a < na; ++a, i += SG)
                                out[(hh * D + i) * ld + t] = acc[a] * inv;
                        }
                    });
            });
        }

        // Flat helpers. The drafter's buffers are packed row-major, so its
        // elementwise steps are plain 1-D sweeps rather than the target's
        // (dim, token, leading-dimension) form.
        void k_round(sycl::queue &q, const float *src, uint16_t *dst, int64_t n)
        {
            q.parallel_for(sycl::range<1>(size_t(n)),
                           [=](sycl::id<1> i) { dst[i] = f2bf(src[i]); });
        }
        void k_swiglu_flat(sycl::queue &q, const float *g1, const float *u1, uint16_t *out,
                           int64_t n)
        {
            q.parallel_for(sycl::range<1>(size_t(n)), [=](sycl::id<1> i) {
                const float g = rb(g1[i]);
                const float sl = rb(g / (1.0f + sycl::exp(-g)));
                out[i] = f2bf(sl * rb(u1[i]));
            });
        }
        void k_embed_rm(sycl::queue &q, const uint16_t *table, const int32_t *ids, float *out,
                        int64_t n, int64_t H)
        {
            q.parallel_for(sycl::range<2>(size_t(n), size_t(H)), [=](sycl::id<2> id) {
                const int64_t t = int64_t(id[0]), i = int64_t(id[1]);
                out[t * H + i] = bf2f(table[int64_t(ids[t]) * H + i]);
            });
        }
        void k_sum_flat(sycl::queue &q, const float *src, float *dst, int64_t nsh, int64_t slot,
                        int64_t n)
        {
            q.parallel_for(sycl::range<1>(size_t(n)), [=](sycl::id<1> i) {
                float acc = src[i];
                for (int64_t k = 1; k < nsh; ++k)
                    acc += src[k * slot + int64_t(i)];
                dst[i] = acc;
            });
        }
        // rope over row-major [rows, heads*D], row r sitting at position pos0+r
        void k_drope(sycl::queue &q, float *X, int64_t rows, int64_t nh, int64_t D,
                     const float *cosT, const float *sinT, int64_t pos0)
        {
            const int64_t half = D / 2;
            q.parallel_for(sycl::range<3>(size_t(rows), size_t(nh), size_t(half)),
                           [=](sycl::id<3> id) {
                               const int64_t r = int64_t(id[0]), hh = int64_t(id[1]),
                                             j = int64_t(id[2]);
                               float *p = X + (r * nh + hh) * D;
                               const int64_t pos = pos0 + r;
                               const float cj = cosT[pos * half + j], sj = sinT[pos * half + j];
                               const float lo = p[j], hi = p[j + half];
                               p[j] = rb(rb(lo * cj) + rb(-hi * sj));
                               p[j + half] = rb(rb(hi * cj) + rb(lo * sj));
                           });
        }

        // weight-less RMSNorm over row-major rows (the vision projection tail
        // uses the SAME norm the text embedding does)
        void k_dnorm_wl(sycl::queue &q, const float *X, float *out, int64_t rows, int64_t D,
                        double eps)
        {
            q.submit([&](sycl::handler &h) {
                h.parallel_for(sycl::nd_range<1>(size_t(rows) * SG, SG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                                   const int64_t r = int64_t(it.get_group(0));
                                   auto sg = it.get_sub_group();
                                   const int lane = int(sg.get_local_id()[0]);
                                   double ss = 0;
                                   for (int64_t i = lane; i < D; i += SG)
                                   {
                                       const double v = double(X[r * D + i]);
                                       ss += v * v;
                                   }
                                   ss = sycl::reduce_over_group(sg, ss, sycl::plus<double>());
                                   const double rs = 1.0 / sycl::sqrt(ss / double(D) + eps);
                                   for (int64_t i = lane; i < D; i += SG)
                                       out[r * D + i] = rb(float(double(X[r * D + i]) * rs));
                               });
            });
        }

        // ------------------------------------------------------------- Q8_0
        //
        // Decode GEMV over Q8_0 weights, "variant A": dequantize in-register
        // into the ordinary f32 fma structure, one scale per 32-element block.
        // Quants are read 32 bytes per lane as 8 dwords and unpacked with
        // shifts -- byte-at-a-time loads measured 166 GB/s against this form's
        // ~330, which was the difference between Q8 being a win and a wash.
        // BLOCKDOT is a template parameter, not a flag: as a runtime branch inside
        // the unrolled inner loop it cost 12x (16.2 -> 1.31 tok/s), because both
        // arms stay in the loop body and the accumulators spill.
        template <bool BLOCKDOT>
        sycl::event k_gemv_q8(sycl::queue &q, const int8_t *W, const uint16_t *D,
                              const uint16_t *X, float *Y, int64_t in, int64_t out,
                              int64_t ldy)
        {
            // 16 rows per work-group and 16-byte vector loads. The loads are
            // the whole story: eight 4-byte reads per 32-element block measured
            // 395 GB/s on the 6656->9984 shape against 528 for two 16-byte
            // ones, with byte-for-byte the same arithmetic in the same order.
            // A Q8 weight row is a multiple of 32 bytes by construction, so
            // every row is 16-byte aligned.
            constexpr int RPG = 8;
            const int64_t nblk = in / QK8;
            const int64_t groups = (out + RPG - 1) / RPG;
            return q.submit([&](sycl::handler &h) {
                h.parallel_for(
                    sycl::nd_range<1>(size_t(groups) * RPG * SG, RPG * SG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                        auto sg = it.get_sub_group();
                        const int64_t o =
                            int64_t(it.get_group(0)) * RPG + int64_t(sg.get_group_id()[0]);
                        if (o >= out)
                            return;
                        const int lane = int(sg.get_local_id()[0]);
                        const sycl::vec<uint32_t, 4> *w =
                            reinterpret_cast<const sycl::vec<uint32_t, 4> *>(W + o * in);
                        const sycl::half *dd =
                            reinterpret_cast<const sycl::half *>(D + o * nblk);
                        float part = 0.f;
                        for (int64_t b = lane; b < nblk; b += SG)
                        {
                            const sycl::vec<uint32_t, 4> wb[2] = {w[b * 2], w[b * 2 + 1]};
                            const uint16_t *xb = X + b * QK8;
                            const float sc = float(dd[b]);
                            // Two arithmetics, and the choice is a real one.
                            //
                            // `blockdot` sums the block first and scales once,
                            // which is what llama.cpp's Q8_0 dot does -- and
                            // it is 24% faster here. But prefill cannot do it:
                            // it dequantizes to a BF16 tile so the matrix
                            // engines can run, which materializes bf16(q*d) per
                            // element. Taking the fast form at decode makes
                            // decode disagree with prefill INSIDE ONE TIER, so
                            // a token this engine generates would not be
                            // reproduced by prefilling the same sequence. The
                            // default therefore matches prefill; the fast form
                            // is behind MUSE_GPU_Q8_BLOCKDOT for anyone who
                            // wants llama.cpp-exact dot semantics instead.
                            float acc = 0.f;
#pragma unroll
                            for (int u = 0; u < QK8 / 4; ++u)
                            {
                                const uint32_t v = wb[u / 4][u % 4];
#pragma unroll
                                for (int k = 0; k < 4; ++k)
                                {
                                    const float qv = float(int8_t((v >> (8 * k)) & 0xff));
                                    const float xv = bf2f_hw(xb[u * 4 + k]);
                                    if constexpr (BLOCKDOT)
                                        acc += qv * xv;
                                    else
                                        part += rb_hw(qv * sc) * xv;
                                }
                            }
                            if constexpr (BLOCKDOT)
                                part += acc * sc;
                            else
                                (void)acc;
                        }
                        const float s = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                        if (lane == 0)
                            Y[o * ldy] = s;
                    });
            });
        }

        // Q8_0 GEMM for a FEW rows: Y[M, out] = X[M, in] . dequant(W)[out, in]^T,
        // both activations and output row-major.
        //
        // The drafter's GEMMs are 16 rows wide. Sending them through the
        // prefill dequantize-to-scratch path reads the quants, writes a full
        // bf16 copy of the weight and reads it back -- 4.75x the traffic of
        // just reading the quants -- which is why a Q8 drafter cost 25% of
        // speculative throughput.
        //
        // Reading the weight once is necessary but not sufficient. The naive
        // form (one sub-group per output row, walking the whole input) then
        // re-reads the ACTIVATIONS once per output row: `out * M * in` element
        // loads, 2.1 GB per matrix at the MLP shape. That dominated, and the
        // first version of this kernel was barely faster than dequantizing.
        //
        // So: a work-group owns SGPW output rows and stages a tile of the
        // activations in local memory, which every one of its sub-groups reads
        // instead of going back to cache. Global activation traffic drops by
        // SGPW. Lanes cover ELEMENTS within the tile (not blocks), so both the
        // quant reads and the SLM reads are contiguous across the sub-group.
        template <int MMAX, int SGPW, int TILE>
        void k_gemm_q8_smallm(sycl::queue &q, const int8_t *W, const uint16_t *Dsc,
                              const uint16_t *X, float *Y, int64_t M, int64_t in, int64_t out)
        {
            const int64_t groups = (out + SGPW - 1) / SGPW;
            q.submit([&](sycl::handler &h) {
                sycl::local_accessor<uint16_t, 1> xs(sycl::range<1>(size_t(MMAX * TILE)), h);
                h.parallel_for(
                    sycl::nd_range<1>(size_t(groups) * SGPW * SG, SGPW * SG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                        auto sg = it.get_sub_group();
                        const int64_t o =
                            int64_t(it.get_group(0)) * SGPW + int64_t(sg.get_group_id()[0]);
                        const int lane = int(sg.get_local_id()[0]);
                        const int64_t lid = int64_t(it.get_local_id(0));
                        const bool live = o < out;
                        const int8_t *w = W + (live ? o : 0) * in;
                        const sycl::half *dd =
                            reinterpret_cast<const sycl::half *>(Dsc + (live ? o : 0) * (in / QK8));

                        float acc[MMAX];
#pragma unroll
                        for (int r = 0; r < MMAX; ++r)
                            acc[r] = 0.f;

                        for (int64_t t0 = 0; t0 < in; t0 += TILE)
                        {
                            const int64_t tn = sycl::min<int64_t>(TILE, in - t0);
                            // stage X[0..M, t0..t0+tn) cooperatively
                            for (int64_t e = lid; e < MMAX * tn; e += int64_t(SGPW) * SG)
                            {
                                const int64_t r = e / tn, c = e % tn;
                                xs[size_t(r * TILE + c)] =
                                    (int64_t(r) < M) ? X[r * in + t0 + c] : 0;
                            }
                            sycl::group_barrier(it.get_group());

                            if (live)
                                for (int64_t c = lane; c < tn; c += SG)
                                {
                                    // per-element dequantization, exactly as
                                    // k_dequant_q8 does it, so the tier stays
                                    // internally consistent
                                    const float wv =
                                        rb(float(w[t0 + c]) * float(dd[(t0 + c) / QK8]));
#pragma unroll
                                    for (int r = 0; r < MMAX; ++r)
                                        acc[r] += wv * bf2f(xs[size_t(r * TILE + c)]);
                                }
                            sycl::group_barrier(it.get_group());
                        }
                        if (!live)
                            return;
#pragma unroll
                        for (int r = 0; r < MMAX; ++r)
                        {
                            const float sres =
                                sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                            if (lane == 0 && int64_t(r) < M)
                                Y[int64_t(r) * out + o] = sres;
                        }
                    });
            });
        }

        // ------------------------------------------- Q8_0 on the matrix engines
        //
        // Q8_0's block is 32 and the int8 DPAS K is 32, so there is exactly one
        // DPAS per block and the accumulator is flushed and scaled every block
        // -- which is what per-block scales require, and why oneDNN (whose int8
        // path takes only per-tensor or per-column scales) cannot express this.
        //
        // This needs QUANTIZED ACTIVATIONS: DPAS operand types must match, so
        // s8 x s8. That is llama.cpp's MMQ shape and a looser contract than
        // dequantize-to-bf16 -- the activations lose precision too. It is
        // therefore gated on the envelope, and only the drafter uses it.
        //
        // Measured at the drafter's shape (M=16, 6656->9984): 0.154 ms against
        // bf16-on-DPAS 0.231 and dequantize-to-bf16 1.955.
        constexpr int TM = 8, TN = 16, TK = 32;

        // bf16 activations -> int8 per (row, 32-block). Scales come out
        // transposed to [block][rows] so a block's row scales are contiguous.
        void k_quant_act(sycl::queue &q, const uint16_t *X, int8_t *xq, float *xd, int64_t rows,
                         int64_t in)
        {
            const int64_t nblk = in / TK;
            q.parallel_for(sycl::range<2>(size_t(rows), size_t(nblk)), [=](sycl::id<2> id) {
                const int64_t r = int64_t(id[0]), b = int64_t(id[1]);
                const uint16_t *xr = X + r * in + b * TK;
                float amax = 0.f;
                for (int k = 0; k < TK; ++k)
                    amax = sycl::max(amax, sycl::fabs(bf2f(xr[k])));
                const float d = amax / 127.f, idv = d != 0.f ? 1.f / d : 0.f;
                xd[b * rows + r] = d;
                int8_t *o = xq + r * in + b * TK;
                for (int k = 0; k < TK; ++k)
                    o[k] = int8_t(sycl::rint(bf2f(xr[k]) * idv));
            });
        }

        // Y[M, out] = X[M, in] . dequant(W)[out, in]^T, M <= 16, on int8 DPAS.
        // `M` is the live row count; `MPAD` is the row count the activations
        // were quantized at (always the DPAS tile height, 16). They differ
        // whenever the drafter's block is smaller than 16, and the scale array
        // is strided by MPAD -- reading it with M instead silently produced
        // wrong tokens on a block-4 model while looking correct on a block-16
        // one.
        void k_gemm_q8_dpas(sycl::queue &q, const int8_t *Wp, const uint16_t *Wd,
                            const int8_t *xq, const float *xd, float *Y, int64_t M,
                            int64_t MPAD, int64_t in, int64_t out)
        {
            namespace m = sycl::ext::oneapi::experimental::matrix;
            constexpr int SGW = 16, WGSZ = 128, SGPW = WGSZ / SGW;
            const int64_t nblk = in / TK, ntile = out / TN;
            const int64_t wgs = (ntile + SGPW - 1) / SGPW;
            q.submit([&](sycl::handler &h) {
                h.parallel_for(
                    sycl::nd_range<1>(size_t(wgs) * WGSZ, WGSZ),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SGW)]] {
                        auto sg = it.get_sub_group();
                        const int64_t gsg =
                            int64_t(it.get_group(0)) * SGPW + int64_t(sg.get_group_id()[0]);
                        // clamp rather than return: joint_matrix in divergent
                        // control flow is not safe, so every sub-group runs and
                        // only the store is guarded
                        const bool live = gsg < ntile;
                        const int64_t t = live ? gsg : 0;

                        // the accumulator's element coordinates never change;
                        // fetching them per block cost 3x
                        int crow[8], ccol[8];
                        {
                            m::joint_matrix<sycl::sub_group, int32_t, m::use::accumulator, TM,
                                            TN> mz;
                            m::joint_matrix_fill(sg, mz, 0);
                            auto wz = sycl::ext::oneapi::detail::get_wi_data(sg, mz);
                            for (int i = 0; i < wz.length(); ++i)
                            {
                                auto [r, c] = wz[i].get_coord();
                                crow[i] = int(r);
                                ccol[i] = int(c);
                            }
                        }
                        float facc[2][8];
#pragma unroll
                        for (int u = 0; u < 2; ++u)
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                facc[u][i] = 0.f;

                        for (int64_t b = 0; b < nblk; ++b)
                        {
                            m::joint_matrix<sycl::sub_group, int8_t, m::use::b, TK, TN,
                                            m::layout::ext_intel_packed> mb;
                            m::joint_matrix_load(
                                sg, mb,
                                sycl::address_space_cast<sycl::access::address_space::global_space,
                                                         sycl::access::decorated::no>(
                                    Wp + (t * nblk + b) * TK * TN),
                                TN * 4);
                            const sycl::half *wsc =
                                reinterpret_cast<const sycl::half *>(Wd) + b * out + t * TN;
                            const float *xsc = xd + b * MPAD;
#pragma unroll
                            for (int u = 0; u < 2; ++u)
                            {
                                m::joint_matrix<sycl::sub_group, int8_t, m::use::a, TM, TK,
                                                m::layout::row_major> ma;
                                m::joint_matrix<sycl::sub_group, int32_t, m::use::accumulator, TM,
                                                TN> mc;
                                m::joint_matrix_fill(sg, mc, 0);
                                m::joint_matrix_load(
                                    sg, ma,
                                    sycl::address_space_cast<
                                        sycl::access::address_space::global_space,
                                        sycl::access::decorated::no>(xq + (u * TM) * in + b * TK),
                                    in);
                                m::joint_matrix_mad(sg, mc, ma, mb, mc);
                                auto wi = sycl::ext::oneapi::detail::get_wi_data(sg, mc);
#pragma unroll
                                for (int i = 0; i < 8; ++i)
                                    facc[u][i] += float(int32_t(wi[i])) * float(wsc[ccol[i]]) *
                                                  xsc[u * TM + crow[i]];
                            }
                        }
                        if (!live)
                            return;
#pragma unroll
                        for (int u = 0; u < 2; ++u)
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                            {
                                const int64_t r = u * TM + crow[i];
                                if (r < M)
                                    Y[r * out + t * TN + ccol[i]] = facc[u][i];
                            }
                    });
            });
        }

        // Prefill stays on the matrix engines: oneDNN has no grouped-scale
        // path on this stack (measured -- see docs), so the weight is expanded
        // to bf16 in a scratch tile and the ordinary DPAS GEMM runs on it. That
        // costs a write and a re-read of the tile, which is why Q8 is a decode
        // and memory tier rather than a prefill one.
        sycl::event k_dequant_q8(sycl::queue &q, const int8_t *W, const uint16_t *D,
                                 uint16_t *out, int64_t in, int64_t out_rows)
        {
            const int64_t nblk = in / QK8;
            // One 32-element block per work-item. Two per item measured the
            // same (316 vs 320 GB/s), so the simpler form stays: at a 1:2
            // read:write ratio this is the pattern's rate, not the thread
            // count's.
            return q.parallel_for(sycl::range<2>(size_t(out_rows), size_t(nblk)),
                                  [=](sycl::id<2> id) {
                const int64_t o = int64_t(id[0]), b = int64_t(id[1]);
                const sycl::half *dd = reinterpret_cast<const sycl::half *>(D + o * nblk);
                const float sc = float(dd[b]);
                const int8_t *wb = W + o * in + b * QK8;
                uint16_t *ob = out + o * in + b * QK8;
                // Vector loads and stores, hardware bf16 conversion. Both
                // matter and for the same reason: this kernel runs once per
                // weight ELEMENT over the whole matrix, so a byte-at-a-time
                // read and a hand-rolled rounding are not details, they are
                // the workload. Byte loads measured 108 GB/s here — the same
                // trap the decode GEMV hit, and the dequantize pass is 74% of
                // Q8 prefill, so it was most of the tier's cost.
                //
                // Alignment holds by construction: `in` is a multiple of 32,
                // so a row starts 32-byte aligned and each block adds 32 more.
                const sycl::vec<uint32_t, 4> *wv =
                    reinterpret_cast<const sycl::vec<uint32_t, 4> *>(wb);
                sycl::vec<uint32_t, 4> *ov = reinterpret_cast<sycl::vec<uint32_t, 4> *>(ob);
                const sycl::vec<uint32_t, 4> w0 = wv[0], w1 = wv[1];
                sycl::vec<uint32_t, 4> o0, o1, o2, o3;
#pragma unroll
                for (int u = 0; u < 8; ++u)
                {
                    const uint32_t packed = (u < 4) ? w0[u] : w1[u - 4];
                    // four int8 quants -> four bf16, packed two per dword in
                    // the order they appear
                    uint32_t lo = 0, hi = 0;
#pragma unroll
                    for (int k = 0; k < 2; ++k)
                        lo |= uint32_t(f2bf_hw(float(int8_t((packed >> (8 * k)) & 0xff)) * sc))
                              << (16 * k);
#pragma unroll
                    for (int k = 2; k < 4; ++k)
                        hi |= uint32_t(f2bf_hw(float(int8_t((packed >> (8 * k)) & 0xff)) * sc))
                              << (16 * (k - 2));
                    sycl::vec<uint32_t, 4> &dst = (u < 2) ? o0 : (u < 4) ? o1 : (u < 6) ? o2 : o3;
                    dst[(u % 2) * 2] = lo;
                    dst[(u % 2) * 2 + 1] = hi;
                }
                ov[0] = o0;
                ov[1] = o1;
                ov[2] = o2;
                ov[3] = o3;
            });
        }

        // -------------------------------------------------------------- vision
        //
        // LayerNorm: mean and variance, then weight and bias. Not RMSNorm --
        // the tower is a ViT and centres its activations.
        void k_layernorm(sycl::queue &q, const float *X, const uint16_t *W, const uint16_t *Bs,
                         float *out, int64_t rows, int64_t dim, double eps)
        {
            q.submit([&](sycl::handler &h) {
                h.parallel_for(sycl::nd_range<1>(size_t(rows) * SG, SG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                                   const int64_t r = int64_t(it.get_group(0));
                                   auto sg = it.get_sub_group();
                                   const int lane = int(sg.get_local_id()[0]);
                                   const float *x = X + r * dim;
                                   double sum = 0;
                                   for (int64_t i = lane; i < dim; i += SG)
                                       sum += double(x[i]);
                                   sum = sycl::reduce_over_group(sg, sum, sycl::plus<double>());
                                   const double mean = sum / double(dim);
                                   double var = 0;
                                   for (int64_t i = lane; i < dim; i += SG)
                                   {
                                       const double d = double(x[i]) - mean;
                                       var += d * d;
                                   }
                                   var = sycl::reduce_over_group(sg, var, sycl::plus<double>());
                                   const double rs = 1.0 / sycl::sqrt(var / double(dim) + eps);
                                   float *y = out + r * dim;
                                   for (int64_t i = lane; i < dim; i += SG)
                                       y[i] = rb(float((double(x[i]) - mean) * rs *
                                                           double(bf2f(W[i])) +
                                                       double(bf2f(Bs[i]))));
                               });
            });
        }

        // add a bias row and round, the tail of every vision nn.Linear
        void k_bias(sycl::queue &q, float *Y, const uint16_t *B, int64_t rows, int64_t out)
        {
            q.parallel_for(sycl::range<2>(size_t(rows), size_t(out)), [=](sycl::id<2> id) {
                const int64_t r = int64_t(id[0]), o = int64_t(id[1]);
                Y[r * out + o] = rb(Y[r * out + o] + bf2f(B[o]));
            });
        }

        void k_gelu(sycl::queue &q, float *X, int64_t n)
        {
            q.parallel_for(sycl::range<1>(size_t(n)), [=](sycl::id<1> i) {
                const float v = X[i];
                // erf-exact GELU, matching fmath::gelu rather than the tanh
                // approximation -- the reference uses the exact one
                X[i] = rb(0.5f * v * (1.0f + sycl::erf(v * 0.70710678118654752f)));
            });
        }

        // patch embedding + the bilinear position table, whose four corners and
        // weights are resolved on the host (pos_taps) and uploaded
        void k_pos_add(sycl::queue &q, float *X, const uint16_t *table, const int32_t *idx,
                       const float *wgt, int64_t N, int64_t H)
        {
            q.parallel_for(sycl::range<2>(size_t(N), size_t(H)), [=](sycl::id<2> id) {
                const int64_t t = int64_t(id[0]), d = int64_t(id[1]);
                float acc = 0.f;
                for (int k = 0; k < 4; ++k)
                    acc += bf2f(table[int64_t(idx[t * 4 + k]) * H + d]) * wgt[t * 4 + k];
                X[t * H + d] = rb(X[t * H + d] + acc);
            });
        }

        // gather rows: dst[t] = src[map[t]]
        void k_gather_rows(sycl::queue &q, const float *src, float *dst, const int32_t *map,
                           int64_t N, int64_t H)
        {
            q.parallel_for(sycl::range<2>(size_t(N), size_t(H)), [=](sycl::id<2> id) {
                const int64_t t = int64_t(id[0]), d = int64_t(id[1]);
                dst[t * H + d] = src[int64_t(map[t]) * H + d];
            });
        }
        // scatter rows: dst[map[t]] = src[t]
        void k_scatter_rows(sycl::queue &q, const float *src, float *dst, const int32_t *map,
                            int64_t N, int64_t H)
        {
            q.parallel_for(sycl::range<2>(size_t(N), size_t(H)), [=](sycl::id<2> id) {
                const int64_t t = int64_t(id[0]), d = int64_t(id[1]);
                dst[int64_t(map[t]) * H + d] = src[t * H + d];
            });
        }

        // 2-D rope: cos/sin are per TOKEN and shared by every head, and the
        // rotation uses cos[j+half]/sin[j+half] on the upper half rather than
        // reusing the lower half's -- the frequency layout is [fw|fh|fw|fh].
        void k_vrope(sycl::queue &q, float *Q, float *K, const float *cosv, const float *sinv,
                     int64_t N, int64_t nh, int64_t D, int64_t Hs)
        {
            const int64_t half = D / 2;
            q.submit([&](sycl::handler &h) {
                h.parallel_for(sycl::range<3>(size_t(N), size_t(nh), size_t(half)),
                               [=](sycl::id<3> id) {
                                   const int64_t t = int64_t(id[0]), hh = int64_t(id[1]),
                                                 j = int64_t(id[2]);
                                   const float *co = cosv + t * D, *si = sinv + t * D;
                                   float *pq = Q + t * Hs + hh * D;
                                   float *pk = K + t * Hs + hh * D;
                                   for (float *p : {pq, pk})
                                   {
                                       const float lo = p[j], hi = p[j + half];
                                       p[j] = rb(rb(lo * co[j]) + rb(-hi * si[j]));
                                       p[j + half] =
                                           rb(rb(hi * co[j + half]) + rb(lo * si[j + half]));
                                   }
                               });
            });
        }

        // Bidirectional attention inside each cu_seqlens segment (a window, or
        // a whole image for the full-attention layers). One sub-group per
        // (token, head); `seg` maps a token to its segment.
        void k_vattn(sycl::queue &q, const float *Q, const float *K, const float *V, float *O,
                     float *sc, const int32_t *seg, const int32_t *cu, int64_t N, int64_t nh,
                     int64_t D, int64_t Hs, int64_t maxseg, float scaling)
        {
            const int64_t rows = N * nh;
            q.submit([&](sycl::handler &h) {
                h.parallel_for(
                    sycl::nd_range<1>(size_t(rows) * SG, SG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                        const int64_t gid = int64_t(it.get_group(0));
                        const int64_t i = gid % N, hh = gid / N;
                        auto sg = it.get_sub_group();
                        const int lane = int(sg.get_local_id()[0]);
                        const int64_t s = seg[i];
                        const int64_t a = cu[s], b = cu[s + 1];
                        const float *qv = Q + i * Hs + hh * D;
                        float *row = sc + gid * maxseg;

                        float mx = -INFINITY;
                        for (int64_t j = a + lane; j < b; j += SG)
                        {
                            const float *kv = K + j * Hs + hh * D;
                            float acc = 0.f;
                            for (int64_t d = 0; d < D; ++d)
                                acc += qv[d] * kv[d];
                            const float v = rb(rb(acc) * scaling);
                            row[j - a] = v;
                            mx = sycl::max(mx, v);
                        }
                        mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
                        float sum = 0.f;
                        for (int64_t j = a + lane; j < b; j += SG)
                        {
                            const float e = sycl::exp(row[j - a] - mx);
                            row[j - a] = e;
                            sum += e;
                        }
                        sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                        sycl::group_barrier(sg);

                        float *o = O + i * Hs + hh * D;
                        for (int64_t d = lane; d < D; d += SG)
                        {
                            float acc = 0.f;
                            for (int64_t j = a; j < b; ++j)
                                acc += rb(row[j - a] / sum) * V[j * Hs + hh * D + d];
                            o[d] = rb(acc);
                        }
                    });
            });
        }

        void k_pixel_shuffle(sycl::queue &q, const float *X, float *out,
                             const vision::ShuffleEntry *tok, int64_t M, int64_t H, int64_t mu)
        {
            q.parallel_for(sycl::range<3>(size_t(M), size_t(H), size_t(mu)),
                           [=](sycl::id<3> id) {
                               const int64_t r = int64_t(id[0]), d = int64_t(id[1]),
                                             k = int64_t(id[2]);
                               const auto [first, stride] = tok[r * mu + k];
                               const float *x = X + first * H + d;
                               float v = x[0];
                               if (stride)
                                   v = (v + x[H] + x[stride * H] + x[(stride + 1) * H]) * 0.25f;
                               out[r * H * mu + d * mu + k] = v;
                           });
        }

        // ------------------------------------------------------------- DFlash
        //
        // The drafter's RMSNorm is NOT the target's. It rounds BEFORE the
        // weight multiply -- `w[i] * bf16(x[i] * rs)` against the target's
        // `bf16(x[i] * rs * w[i])` -- and every one of its norms is PLAIN
        // (weight around 1), including the ones whose names match the target's
        // zero-centered sandwich norms. Same trap as in the target, one level
        // down, so it gets its own kernel rather than a flag on the other one.
        void k_dnorm(sycl::queue &q, const float *X, const uint16_t *W, float *out, int64_t rows,
                     int64_t D, int64_t ldx, int64_t ldo, double eps)
        {
            q.submit([&](sycl::handler &h) {
                h.parallel_for(sycl::nd_range<1>(size_t(rows) * SG, SG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                                   const int64_t r = int64_t(it.get_group(0));
                                   auto sg = it.get_sub_group();
                                   const int lane = int(sg.get_local_id()[0]);
                                   double ss = 0;
                                   for (int64_t i = lane; i < D; i += SG)
                                   {
                                       const double v = double(X[r * ldx + i]);
                                       ss += v * v;
                                   }
                                   ss = sycl::reduce_over_group(sg, ss, sycl::plus<double>());
                                   const double rs = 1.0 / sycl::sqrt(ss / double(D) + eps);
                                   for (int64_t i = lane; i < D; i += SG)
                                   {
                                       const float t = rb(float(double(X[r * ldx + i]) * rs));
                                       out[r * ldo + i] = rb(bf2f(W[i]) * t);
                                   }
                               });
            });
        }

        // Bidirectional sliding-window attention over [context ++ block].
        //
        // Not the target's kernel: there is no causal constraint at all, only
        // |q_pos - kv_pos| <= sliding_window, and the softmax is the ordinary
        // materialized max/exp/sum rather than an online update -- which is
        // what the reference does, so it is what the twin does.
        // Split each (block row, head) across four sub-groups. Keep the
        // original softmax reduction order but round each probability once,
        // not once per value dimension.
        void k_dattn(sycl::queue &q, const float *Q, const float *K, const float *V, float *O,
                     float *sc, int64_t B, int64_t S, int64_t nqs, int64_t nkv, int64_t D,
                     int64_t pos0, int64_t window, float scaling, int64_t head0,
                     int64_t groups, int64_t kbase)
        {
            const int64_t NKV = nkv;
            const int64_t nq = nqs;
            const int64_t rows = B * nq;
            constexpr int WG = 4 * SG;
            q.submit([&](sycl::handler &h) {
                h.parallel_for(
                    sycl::nd_range<1>(size_t(rows) * WG, WG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                        const int64_t gid = int64_t(it.get_group(0));
                        const int64_t i = gid % B, hh = gid / B;
                        auto sg = it.get_sub_group();
                        const int lid = int(it.get_local_id(0));
                        const int64_t g = (head0 + hh) / groups, qpos = pos0 + i;
                        // The context is truncated to the drafter's window, so
                        // a key ROW is no longer its absolute position: row j
                        // sits at kbase + j.
                        int64_t lo = 0, hi = S - 1;
                        if (window > 0)
                        {
                            lo = sycl::max<int64_t>(0, qpos - window - kbase);
                            hi = sycl::min<int64_t>(S - 1, qpos + window - kbase);
                        }
                        const float *qv = Q + (i * nq + hh) * D;
                        float *row = sc + gid * S;

                        for (int64_t j = lo + lid; j <= hi; j += WG)
                        {
                            const float *kv = K + (j * NKV + g) * D;
                            float acc = 0.f;
                            for (int64_t d = 0; d < D; ++d)
                                acc += qv[d] * kv[d];
                            row[j] = rb(rb(acc) * scaling);
                        }
                        sycl::group_barrier(it.get_group());
                        if (sg.get_group_id()[0] == 0)
                        {
                            float mx = -INFINITY;
                            for (int64_t j = lo + lid; j <= hi; j += SG)
                                mx = sycl::max(mx, row[j]);
                            mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
                            float sum = 0.f;
                            for (int64_t j = lo + lid; j <= hi; j += SG)
                            {
                                const float e = sycl::exp(row[j] - mx);
                                row[j] = e;
                                sum += e;
                            }
                            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                            for (int64_t j = lo + lid; j <= hi; j += SG)
                                row[j] = rb(row[j] / sum);
                        }
                        sycl::group_barrier(it.get_group());
                        float *o = O + (i * nq + hh) * D;
                        for (int64_t d = lid; d < D; d += WG)
                        {
                            float a = 0.f;
                            for (int64_t j = lo; j <= hi; ++j)
                                a += row[j] * V[(j * NKV + g) * D + d];
                            o[d] = rb(a);
                        }
                    });
            });
        }

        // h = round(h + mix), the drafter's plain residual (no sandwich norm)
        void k_dresid(sycl::queue &q, float *h, const float *mix, int64_t n)
        {
            q.parallel_for(sycl::range<1>(size_t(n)),
                           [=](sycl::id<1> i) { h[i] = rb(h[i] + mix[i]); });
        }

        // DFlash-2: both sides use coefficients projected from the normalized
        // input. The output convolution runs on the reduced (full-width) mix.
        void k_dconv(sycl::queue &q, const float *x, const uint16_t *base, const float *delta,
                     uint16_t *input, float *residual, int64_t B, int64_t H, int64_t K, int64_t G)
        {
            const int64_t side = residual ? 1 : 0, groups = H / G;
            q.parallel_for(sycl::range<2>(size_t(B), size_t(H)), [=](sycl::id<2> id) {
                const int64_t t = id[0], i = id[1];
                float y = 0;
                for (int64_t k = 0; k < K && k <= t; ++k)
                {
                    const int64_t j = ((t * 2 + side) * K + k) * groups + i / G;
                    const float coeff = rb(bf2f(base[(side * K + k) * H + i]) + rb(delta[j]));
                    y = rb(y + rb(coeff * rb(x[(t - k) * H + i])));
                }
                if (residual)
                    residual[t * H + i] = rb(residual[t * H + i] + y);
                else
                    input[t * H + i] = f2bf(y);
            });
        }

        // A global top-K must be in the union of the tile top-Ks. Reduce
        // before the PCIe copy, including the K=1 legacy drafter. Ties always
        // prefer the lowest vocabulary id, even across shard boundaries.
        constexpr int DRAFT_TILE = SG * 16;
        using DraftCandidate = dflash::Candidate<float>;

        void k_draft_topk(sycl::queue &q, const float *logits, DraftCandidate *out,
                          int64_t rows, int64_t width, int64_t offset, int64_t K)
        {
            const int64_t tiles = (width + DRAFT_TILE - 1) / DRAFT_TILE;
            q.submit([&](sycl::handler &h) {
                h.parallel_for(
                    sycl::nd_range<1>(size_t(rows * tiles) * SG, SG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                        auto sg = it.get_sub_group();
                        const int lane = int(it.get_local_id(0));
                        const int64_t group = it.get_group(0), r = group / tiles;
                        const int64_t base = (group % tiles) * DRAFT_TILE;
                        float scores[DRAFT_TILE / SG];
#pragma unroll
                        for (int i = 0; i < DRAFT_TILE / SG; ++i)
                        {
                            const int64_t v = base + lane + i * SG;
                            scores[i] = v < width ? logits[r * width + v] : -INFINITY;
                        }
                        for (int64_t k = 0; k < K; ++k)
                        {
                            float best = -INFINITY;
                            int idx = DRAFT_TILE;
#pragma unroll
                            for (int i = 0; i < DRAFT_TILE / SG; ++i)
                                if (scores[i] > best)
                                {
                                    best = scores[i];
                                    idx = lane + i * SG;
                                }
                            const float peak = sycl::reduce_over_group(sg, best, sycl::maximum<float>());
                            const int winner = sycl::reduce_over_group(
                                sg, best == peak ? idx : DRAFT_TILE, sycl::minimum<int>());
                            if (!lane)
                                out[group * K + k] = {peak, winner == DRAFT_TILE ? 0 :
                                                             int32_t(offset + base + winner)};
#pragma unroll
                            for (int i = 0; i < DRAFT_TILE / SG; ++i)
                                if (lane + i * SG == winner)
                                    scores[i] = -INFINITY;
                        }
                    });
            });
        }

        // Context rows are independent of the noise block. Restore the reused
        // prefix and save only new target rows; the anchor and masks never
        // enter the ring. A window touches each ring slot at most once.
        void k_draft_cache(sycl::queue &q, float *K, float *V, float *kc, float *vc,
                           int64_t base, int64_t rows, int64_t kept, int64_t cap, int64_t dim)
        {
            q.parallel_for(sycl::range<2>(size_t(rows), size_t(dim)), [=](sycl::id<2> id) {
                const int64_t t = id[0], i = id[1];
                const int64_t src = t * dim + i, slot = (base + t) % cap * dim + i;
                if (t < kept)
                {
                    K[src] = kc[slot];
                    V[src] = vc[slot];
                }
                else
                {
                    kc[slot] = K[src];
                    vc[slot] = V[src];
                }
            });
        }

        // output gate from the PRE-attention normed input: one BF16
        // materialization per nn.Linear output, then one per elementwise op
        void k_out_gate(sycl::queue &q, const float *of, const float *gf, uint16_t *ob,
                        int64_t dim, int64_t n, int64_t ld)
        {
            q.parallel_for(sycl::range<2>(size_t(dim), size_t(n)), [=](sycl::id<2> id) {
                const int64_t i = int64_t(id[0]) * ld + int64_t(id[1]);
                const float pv = rb(of[i]);
                const float gt = rb(gf[i]);
                const float sg = rb(1.0f / (1.0f + sycl::exp(-gt)));
                ob[i] = f2bf(pv * sg);
            });
        }

        // h = bf16(h + bf16(x)); h stays f32 but holds BF16-representable values
        void k_residual(sycl::queue &q, float *h, const uint16_t *xb, int64_t dim, int64_t n,
                        int64_t ld)
        {
            q.parallel_for(sycl::range<2>(size_t(dim), size_t(n)), [=](sycl::id<2> id) {
                const int64_t i = int64_t(id[0]) * ld + int64_t(id[1]);
                h[i] = rb(h[i] + bf2f(xb[i]));
            });
        }

        // Prefill stores neighboring tokens contiguously. Load eight together,
        // then transpose just the partial sums in local memory to retain the
        // original 32-lane f64 reduction for each token.
        void k_sandwich_norm(sycl::queue &q, const float *x, const uint16_t *w, uint16_t *out,
                             int64_t n, int64_t H, int64_t ld, double eps, float *residual = nullptr)
        {
            if (n <= 64 || H < 1024)
            {
                k_rmsnorm_auto(q, x, w, out, n, 1, H, ld, eps, NK::Centered);
                if (residual)
                    k_residual(q, residual, out, H, n, ld);
                return;
            }
            constexpr int T = 8, WG = T * SG;
            q.submit([&](sycl::handler &h) {
                sycl::local_accessor<double, 1> part(sycl::range<1>(T * (SG + 1)), h);
                sycl::local_accessor<double, 1> scale(sycl::range<1>(T), h);
                h.parallel_for(
                    sycl::nd_range<1>(size_t((n + T - 1) / T) * WG, WG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                        auto sg = it.get_sub_group();
                        const int lid = it.get_local_id(0), col = lid % T, lane = lid / T;
                        const int64_t t = it.get_group(0) * T + col;
                        double ss = 0;
                        if (t < n)
                            for (int64_t i = lane; i < H; i += SG)
                            {
                                const double v = x[i * ld + t];
                                ss += v * v;
                            }
                        part[col * (SG + 1) + lane] = ss;
                        sycl::group_barrier(it.get_group());
                        const int r = sg.get_group_id()[0], l = sg.get_local_id()[0];
                        ss = sycl::reduce_over_group(sg, part[r * (SG + 1) + l], sycl::plus<double>());
                        if (!l)
                            scale[r] = 1.0 / sycl::sqrt(ss / double(H) + eps);
                        sycl::group_barrier(it.get_group());
                        const double rs = scale[col];
                        if (t < n)
                            for (int64_t i = lane; i < H; i += SG)
                            {
                                const int64_t idx = i * ld + t;
                                const float v = float(double(x[idx]) * rs * (1.0 + double(bf2f(w[i]))));
                                if (residual)
                                    residual[idx] = rb(residual[idx] + rb(v));
                                else
                                    out[idx] = f2bf(v);
                            }
                    });
            });
        }

        void k_swiglu(sycl::queue &q, const float *g1, const float *u1, uint16_t *out,
                      int64_t dim, int64_t n, int64_t ld)
        {
            q.parallel_for(sycl::range<2>(size_t(dim), size_t(n)), [=](sycl::id<2> id) {
                const int64_t i = int64_t(id[0]) * ld + int64_t(id[1]);
                const float g = rb(g1[i]);
                const float s = rb(g / (1.0f + sycl::exp(-g)));
                out[i] = f2bf(s * rb(u1[i]));
            });
        }

        void k_softcap(sycl::queue &q, float *z, int64_t n, float mult, float cap,
                       float *transposed = nullptr, int64_t rows = 1)
        {
            q.parallel_for(sycl::range<1>(size_t(n)), [=](sycl::id<1> i) {
                float v = rb(z[i]);
                v = rb(v * mult);
                if (cap != 0.f)
                {
                    v = rb(v / cap);
                    v = rb(sycl::tanh(v));
                    v = rb(v * cap);
                }
                if (transposed)
                    transposed[(i[0] % rows) * (n / rows) + i[0] / rows] = v;
                else
                    z[i] = v;
            });
        }

        // Hand-written GEMV for the latency-bound decode path, and the fallback
        // whenever oneDNN is off. Y[out] = W[out, in] * X[in]; one sub-group
        // per output row, so the weight row is read contiguously — which is the
        // whole game, decode being weight-bandwidth-bound.
        //
        // `ldx`/`ldy` are load-bearing and not always 1. Activation buffers are
        // allocated [dim, block] with the *allocated* block as leading
        // dimension, so a single token's column is strided by `block` even when
        // only one column is live. Assuming a lone column is contiguous is
        // wrong for every decode step and for the last-token head GEMM.
        // Gather one token's column out of a dim-major buffer into a packed
        // vector. Decode reads the activation with stride `ld` — 256 bytes at
        // block 128 — so every 2-byte element costs a cache line. Packing it
        // once per GEMV is O(in) and makes the inner loop contiguous.
        void k_compact(sycl::queue &q, const uint16_t *src, uint16_t *dst, int64_t n_elem,
                       int64_t ld)
        {
            q.parallel_for(sycl::range<1>(size_t(n_elem)),
                           [=](sycl::id<1> i) { dst[i] = src[int64_t(i) * ld]; });
        }

        // Pack / unpack the live [dim, n] sub-block of a dim-major buffer into a
        // contiguous [dim * n] staging buffer. Used for the cross-card handoff:
        // a 2D copy of the strided region degenerates at decode into `dim`
        // separate 4-byte transfers (n = 1), which measured slower than every
        // GEMM in the model put together.
        // Capture a [dim, n] block of the dim-major residual stream into rows
        // [off, off+n) of a ROW-major [cap, dim] bf16 buffer -- the DFlash taps.
        //
        // bf16 and row-major, both deliberately. `h` only ever holds
        // bf16-representable values (every residual rounds), so the narrowing
        // is exact; and row-major makes the context projection a plain
        // bf16 x bf16 GEMM. Storing them as f32 with a transposed stride made
        // it an f32 x bf16 matmul, which oneDNN can only serve from a
        // reference kernel: 435 ms per drafting round against a 0.4 ms
        // bandwidth budget, 98% of the drafter's cost.
        void k_pack2d_at(sycl::queue &q, const float *src, uint16_t *dst, int64_t dim, int64_t n,
                         int64_t ld, int64_t off, int64_t cap)
        {
            q.parallel_for(sycl::range<2>(size_t(dim), size_t(n)), [=](sycl::id<2> id) {
                const int64_t i = int64_t(id[0]), t = int64_t(id[1]);
                dst[((off + t) % cap) * dim + i] = f2bf(src[i * ld + t]);
            });
        }

        // Gather this shard's W tap rows into a contiguous [W, Hs] buffer.
        //
        // The gather is what keeps the context projection a single clean GEMM.
        // Reading the ring directly would mean splitting every round's range at
        // the wrap point into runs whose lengths change every round -- and
        // oneDNN JITs per shape, so that trades the memory back for JIT churn.
        // Copying 27 MB once per tap is cheaper than either.
        void k_gather_ring(sycl::queue &q, const uint16_t *src, uint16_t *dst, int64_t W,
                           int64_t Hs, int64_t cap, int64_t base)
        {
            q.parallel_for(sycl::range<2>(size_t(W), size_t(Hs)), [=](sycl::id<2> id) {
                const int64_t t = int64_t(id[0]), i = int64_t(id[1]);
                dst[t * Hs + i] = src[((base + t) % cap) * Hs + i];
            });
        }

        sycl::event k_pack2d(sycl::queue &q, const float *src, float *dst, int64_t dim,
                             int64_t n, int64_t ld)
        {
            return q.parallel_for(sycl::range<2>(size_t(dim), size_t(n)), [=](sycl::id<2> id) {
                const int64_t i = int64_t(id[0]), t = int64_t(id[1]);
                dst[i * n + t] = src[i * ld + t];
            });
        }
        void k_unpack2d(sycl::queue &q, const float *src, float *dst, int64_t dim, int64_t n,
                        int64_t ld)
        {
            q.parallel_for(sycl::range<2>(size_t(dim), size_t(n)), [=](sycl::id<2> id) {
                const int64_t i = int64_t(id[0]), t = int64_t(id[1]);
                dst[i * ld + t] = src[i * n + t];
            });
        }

        // Sum the shards' packed partials and scatter the total back into a
        // dim-major [dim, n] buffer with leading dimension `ld`.
        //
        // The loop runs in SHARD ORDER on every shard, so all shards compute
        // bit-identical totals. That matters more than it looks: the norms
        // after an all-reduce are replicated, so if two shards disagreed by one
        // ulp here their residual streams would diverge and stay diverged.
        void k_sum_shards(sycl::queue &q, const float *src, float *dst, int64_t nsh,
                          int64_t slot, int64_t dim, int64_t n, int64_t ld,
                          const std::vector<sycl::event> &copies)
        {
            q.parallel_for(sycl::range<2>(size_t(dim), size_t(n)), copies, [=](sycl::id<2> id) {
                const int64_t i = int64_t(id[0]), t = int64_t(id[1]);
                float acc = src[i * n + t];
                for (int64_t k = 1; k < nsh; ++k)
                    acc += src[k * slot + i * n + t];
                dst[i * ld + t] = acc;
            });
        }

        // Decode GEMV: Y[out] = W[out, in] * X[in], X packed. One sub-group per
        // output row with 8 bf16 per lane per step, so a sub-group pulls 512
        // contiguous bytes at a time instead of 64. Decode is weight-bandwidth
        // bound, so this loop's job is to keep enough loads in flight to
        // saturate; the scalar version measured ~12x off the card's 1704 GB/s.
        void k_gemv1(sycl::queue &q, const uint16_t *W, const uint16_t *X, float *Y, int64_t in,
                     int64_t out, int64_t ldy)
        {
            constexpr int VEC = 8;
            constexpr int RPG = 4; // output rows per work-group
            const int64_t groups = (out + RPG - 1) / RPG;
            q.submit([&](sycl::handler &h) {
                h.parallel_for(
                    sycl::nd_range<1>(size_t(groups) * RPG * SG, RPG * SG),
                    [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                        auto sg = it.get_sub_group();
                        const int64_t o =
                            int64_t(it.get_group(0)) * RPG + int64_t(sg.get_group_id()[0]);
                        if (o >= out)
                            return;
                        const int lane = int(sg.get_local_id()[0]);
                        const uint16_t *w = W + o * in;

                        const int64_t rounds = in / (int64_t(SG) * VEC);
                        float part = 0.f;
                        for (int64_t r = 0; r < rounds; ++r)
                        {
                            const int64_t i = r * int64_t(SG) * VEC + int64_t(lane) * VEC;
#pragma unroll
                            for (int k = 0; k < VEC; ++k)
                                part += bf2f(w[i + k]) * bf2f(X[i + k]);
                        }
                        for (int64_t i = rounds * int64_t(SG) * VEC + lane; i < in; i += SG)
                            part += bf2f(w[i]) * bf2f(X[i]);

                        const float s = sycl::reduce_over_group(sg, part, sycl::plus<float>());
                        if (lane == 0)
                            Y[o * ldy] = s;
                    });
            });
        }

        void k_gemv(sycl::queue &q, const uint16_t *W, const uint16_t *X, float *Y, int64_t n,
                    int64_t in, int64_t out, int64_t ldx, int64_t ldy)
        {
            const int64_t rows = out * n;
            q.submit([&](sycl::handler &h) {
                h.parallel_for(sycl::nd_range<1>(size_t(rows) * SG, SG),
                               [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                                   const int64_t row = int64_t(it.get_group(0));
                                   const int64_t t = row % n, o = row / n;
                                   auto sg = it.get_sub_group();
                                   const int lane = int(sg.get_local_id()[0]);
                                   const uint16_t *w = W + o * in;
                                   float part = 0.f;
                                   for (int64_t i = lane; i < in; i += SG)
                                       part += bf2f(w[i]) * bf2f(X[i * ldx + t]);
                                   const float s =
                                       sycl::reduce_over_group(sg, part, sycl::plus<float>());
                                   if (lane == 0)
                                       Y[o * ldy + t] = s;
                               });
            });
        }

        // =====================================================================

        class SyclEngine final : public Engine
        {
        public:
            // Selects the cards AND enables peer access between them.
            //
            // The ordering is load-bearing and not obvious: the Level-Zero V2
            // adapter establishes its cross-device mappings when the spanning
            // context is CREATED, so peer access has to be enabled before that.
            // Enabling it afterwards is not an error — it just silently leaves
            // the mappings absent, and every cross-card copy then crawls
            // through a fallback (measured here: 0.4 GB/s against 28 for host
            // staging and 48 for a properly mapped peer copy). This function
            // runs before ctx_ because `used_` is declared before it.
            static std::vector<sycl::device> pick_devices(int want)
            {
                want_sysman();
                auto all = sycl::device::get_devices(sycl::info::device_type::gpu);
                const int n = want > 0 ? std::min<int>(want, int(all.size())) : 1;
                std::vector<sycl::device> devs(all.begin(), all.begin() + n);
                for (int i = 0; i < n; ++i)
                    for (int j = 0; j < n; ++j)
                        if (i != j &&
                            devs[size_t(i)].ext_oneapi_can_access_peer(
                                devs[size_t(j)], sycl::ext::oneapi::peer_access::access_supported))
                            devs[size_t(i)].ext_oneapi_enable_peer_access(devs[size_t(j)]);
                return devs;
            }

            SyclEngine(const Config &c, const Weights &w, const EngineOptions &opt)
                : cfg_(&c), opt_(opt), used_(pick_devices(opt.gpus)),
                  ctx_(used_.empty() ? sycl::context() : sycl::context(used_))
            {
                if (used_.empty())
                    die("no Level-Zero GPU visible (check ONEAPI_DEVICE_SELECTOR and /dev/dri)");
                ngpu_ = int(used_.size());
                dev_bytes_.assign(size_t(ngpu_), 0);
                nshard_ = opt.shards > 0 ? opt.shards : ngpu_;

                // The tensor-parallel split has to divide the tensors it cuts.
                // Checked here rather than discovered as a wrong logit later.
                const int64_t ns = nshard_;
                if (c.num_attention_heads % ns || c.intermediate_size % ns || c.vocab_size % ns)
                    die("cannot split " + std::to_string(ns) + " ways: needs " +
                        std::to_string(c.num_attention_heads) + " q heads, " +
                        std::to_string(c.intermediate_size) + " intermediate and " +
                        std::to_string(c.vocab_size) + " vocab all divisible");

                // Scratch is sized by the block, and speculative verification
                // forwards a WHOLE drafter block at once -- which can be wider
                // than the prefill chunk (a 6-token prompt clamps the chunk to
                // 6, while the drafter's block is 16). Sizing to the max keeps
                // one set of buffers for both.
                block_ = std::max<int64_t>(opt.block, opt.spec_block);
                max_seq_ = opt.max_seq;
                // Tile geometry for the prefill attention. BQ queries share one
                // staged key tile; BK is whatever keeps both tiles inside 32 KiB
                // of local memory (the card has 128 KiB, but smaller tiles leave
                // room for more concurrent work-groups).
                attn_bq_ = 8;
                attn_bk_ = std::clamp<int64_t>(8192 / c.head_dim, 8, 64);
                // the tile loader gives each thread one (row, dim) slot, so the
                // work-group must cover head_dim exactly
                tiled_attn_ = (attn_bq_ * SG) % c.head_dim == 0 &&
                              c.head_dim <= attn_bq_ * SG;
                if (const char *e = getenv("MUSE_GPU_ATTN"); e && std::string(e) == "plain")
                    tiled_attn_ = false;

                flash_prefill_ = opt.flash_prefill;
                flash_decode_ = opt.flash_decode;
                nq_ = c.num_attention_heads / nshard_;
                kv_split_ = c.num_key_value_heads % ns == 0 ? ns : 1;
                q8_ = opt.q8;
                q8_asst_ = opt.q8_assistant;
                if (const char *e = getenv("MUSE_GPU_Q8_BLOCKDOT"); e && *e && *e != '0')
                    q8_blockdot_ = true;
                tap_layers_ = opt.tap_layers;
                // The drafter's attention is sliding-window, so it never reads
                // taps further back than `tap_window`. Holding them in a
                // window+chunk ring -- exactly what the KV cache already does --
                // makes the drafter's context cost CONSTANT instead of
                // 5*max_seq*H*2 bytes per shard, which was what capped context
                // at ~8K with a BF16 drafter.
                tap_cap_ = opt.tap_window > 0
                               ? std::min(opt.tap_window + block_, opt.max_seq)
                               : opt.max_seq;
                spec_block_ = std::max<int64_t>(1, opt.spec_block);
                // One kernel serves both flash tiers and its shape is fixed (see
                // flash_attention.h). Anything else runs the exact ones.
                share_ = std::min(c.kv_groups(), nq_);
                if ((flash_prefill_ || flash_decode_) &&
                    (c.head_dim != flash::DIM || nq_ % share_))
                {
                    std::fprintf(stderr,
                                 "[gpu] flash attention needs head_dim %lld and whole KV groups "
                                 "(this split has head_dim %lld, %lld q heads per shard): using "
                                 "the exact kernels\n",
                                 (long long)flash::DIM, (long long)c.head_dim, (long long)nq_);
                    flash_prefill_ = flash_decode_ = false;
                }
                for (int64_t li = 0; li < c.num_hidden_layers; ++li)
                    if (!c.layer_is_sliding(li))
                        globals_.push_back(li);
                if (globals_.empty())
                    die("this target has no global attention layer");
                // Staging geometry. Both are overridable so a gate can force
                // ring wraps on a context a tiny model gets through in seconds.
                if (const char *e = getenv("MUSE_GPU_KV_UNIT"); e && *e)
                    kv_unit_ = std::max<int64_t>(1, atoll(e) / KV_ALIGN) * KV_ALIGN;
                if (const char *e = getenv("MUSE_GPU_KV_RING"); e && *e)
                    ring_units_ = std::max<int64_t>(1, atoll(e));
                if (const char *e = getenv("MUSE_GPU_DECODE_GEMV"); e && *e && *e != '0')
                    decode_gemv_ = true;
                trace_dir_ = getenv("MUSE_GPU_TRACE");
                // direct card-to-card by default; MUSE_GPU_XFER=host selects
                // the pinned-host staging path (same speed, one hop longer)
                p2p_ = true;
                if (const char *e = getenv("MUSE_GPU_XFER"); e && std::string(e) == "host")
                    p2p_ = false;
                if (const char *e = getenv("MUSE_GPU_XFER"); e && std::string(e) == "serial")
                    xfer_serial_ = true;
                if (const char *e = getenv("MUSE_GPU_PROFILE"); e && *e && *e != '0')
                    prof_on_ = true;
                if (const char *e = getenv("MUSE_GPU_KTIME"); e && *e && *e != '0')
                    ktime_ = true;
                // k_attention carries head_dim/SG accumulators per lane in a
                // fixed-size array; over the bound it would silently drop the
                // tail of every head instead of failing.
                if (c.head_dim > int64_t(SG) * 16)
                    die("head_dim " + std::to_string(c.head_dim) + " exceeds the attention "
                        "kernel's per-lane accumulator bound (" + std::to_string(SG * 16) + ")");

                // One context spanning every card in use. Without it the
                // shards' USM pointers live in different contexts and the
                // cross-card memcpy the all-reduce depends on is invalid.
                shards_.resize(size_t(nshard_));
                for (int i = 0; i < nshard_; ++i)
                {
                    Dev &d = shards_[size_t(i)];
                    d.gpu = i % ngpu_;
                    d.dev = used_[size_t(d.gpu)];
                    d.q = ktime_ ? sycl::queue(ctx_, d.dev,
                                               {sycl::property::queue::in_order{},
                                                sycl::property::queue::enable_profiling{}})
                                 : sycl::queue(ctx_, d.dev, sycl::property::queue::in_order{});
#if ORACLE_GPU_DNNL
                    d.eng = dnnl::sycl_interop::make_engine(d.dev, ctx_);
                    d.strm = dnnl::sycl_interop::make_stream(d.eng, d.q);
#endif
                }

                peer_probe("before weight upload");

                auto t0 = std::chrono::steady_clock::now();
                upload_weights(w);
                alloc_scratch();
                // after alloc_scratch: the check drives the real gemm(), which
                // uses the packing scratch on its n == 1 path
                self_check();
                peer_probe("after weights + scratch");
                for (auto &d : shards_)
                    d.q.wait();
                map_peers();
                tbytes_ = wbytes_;
                tim_.upload_s =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

                if (opt.verbose)
                {
                    std::fprintf(stderr,
                                 "[gpu] %d shard(s) on %d card(s), %s, %.2f GiB weights "
                                 "(%.2f/shard), %.2f GiB KV, upload %.1f s\n",
                                 nshard_, ngpu_, q8_ ? "Q8_0" : "BF16",
                                 double(wbytes_) / 1073741824.0,
                                 double(wbytes_) / 1073741824.0 / nshard_,
                                 double(kvbytes_) / 1073741824.0, tim_.upload_s);
                }
            }

            ~SyclEngine() override
            {
                for (void *p : {static_cast<void *>(host_ring_), static_cast<void *>(embed_)})
                    if (p)
                        sycl::free(p, ctx_);
                for (Rope *r : {&rope_, &drope_})
                    if (r->stage)
                        sycl::free(r->stage, ctx_);
                for (const auto &l : layers_)
                    for (const auto *side : {&l.hk, &l.hv})
                        for (uint16_t *p : *side)
                            if (p)
                                sycl::free(p, ctx_);
                for (const auto &r : saved_)
                    for (char *p : r.mem)
                        sycl::free(p, ctx_);
                for (const auto &p : owned_)
                    if (p.second >= 0 && p.first)
                        sycl::free(p.first, shards_[size_t(p.second)].q);
            }

            void prefill(const std::vector<int64_t> &ids, float *logits_last) override
            {
                const int64_t T = int64_t(ids.size());
                auto t0 = std::chrono::steady_clock::now();
                for (int64_t p = 0; p < T; p += block_)
                {
                    const int64_t n = std::min(block_, T - p);
                    forward_block(ids.data() + p, p, n, (p + n >= T) ? logits_last : nullptr);
                }
                tim_.prefill_s +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                tim_.prefill_tokens += T;
            }

            void decode_step(int64_t id, float *logits_last) override
            {
                if (prof_on_ && tim_.decode_tokens == 0)
                    for (int i = 0; i < S_NSTAGE; ++i)
                        stage_s_[i] = 0; // report decode alone, not prefill+decode
                auto t0 = std::chrono::steady_clock::now();
                forward_block(&id, len_, 1, logits_last);
                tim_.decode_s +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                tim_.decode_tokens += 1;
            }

            void append(const std::vector<int64_t> &ids, float *logits_last) override
            {
                const int64_t T = int64_t(ids.size());
                if (len_ + T > max_seq_)
                    die("append of " + std::to_string(T) + " past cache length " +
                        std::to_string(len_) + " exceeds --max-seq " + std::to_string(max_seq_));
                auto t0 = std::chrono::steady_clock::now();
                for (int64_t p = 0; p < T; p += block_)
                {
                    const int64_t n = std::min(block_, T - p);
                    forward_block(ids.data() + p, len_, n, (p + n >= T) ? logits_last : nullptr);
                }
                tim_.prefill_s +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                tim_.prefill_tokens += T;
            }

            void verify(const std::vector<int64_t> &ids, float *logits_all) override
            {
                const int64_t n = int64_t(ids.size());
                if (n < 1 || n > max_seq_ - len_)
                    die("verification block outside --max-seq");
                if (n > spec_block_)
                    die("verify over " + std::to_string(n) + " rows, scratch holds " +
                        std::to_string(spec_block_));
                auto t0 = std::chrono::steady_clock::now();
                forward_block(ids.data(), len_, n, nullptr, logits_all);
                tim_.decode_s +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                tim_.decode_tokens += n;
            }

            int64_t cache_len() const override { return len_; }
            void reset_cache() override { len_ = draft_end_ = 0; }
            void set_cache_len(int64_t n) override
            {
                if (n < 0 || n > max_seq_)
                    die("set_cache_len(" + std::to_string(n) + ") outside [0, " +
                        std::to_string(max_seq_) + "]");
                len_ = n;
                draft_end_ = std::min(draft_end_, n);
            }

            bool save_rings(int slot) override
            {
                if (slot < 0)
                    die("save_rings(" + std::to_string(slot) + ")");
                if (size_t(slot) >= saved_.size())
                    saved_.resize(size_t(slot) + 1);
                Rings &r = saved_[size_t(slot)];
                if (r.mem.empty())
                {
                    size_t bytes = 0;
                    each_ring(0, [&](uint16_t *, size_t row, int64_t cap, int64_t keep) {
                        bytes += row * size_t(std::min(cap, keep));
                    });
                    if (host_ram_missing(int64_t(bytes) * nshard_) > 0)
                        return false;
                    for (int sh = 0; sh < nshard_; ++sh)
                    {
                        char *p = sycl::malloc_host<char>(bytes, ctx_);
                        if (!p)
                        {
                            for (char *q : r.mem)
                                sycl::free(q, ctx_);
                            r.mem.clear();
                            return false;
                        }
                        r.mem.push_back(p);
                    }
                }
                r.pos = len_;
                copy_rings(r, true);
                return true;
            }

            void load_rings(int slot) override
            {
                if (slot < 0 || size_t(slot) >= saved_.size() || saved_[size_t(slot)].pos < 0)
                    die("no rings saved in slot " + std::to_string(slot));
                const Rings &r = saved_[size_t(slot)];
                copy_rings(r, false);
                set_cache_len(r.pos);
            }

            int64_t sliding_window() const override { return cfg_->sliding_window; }
            int64_t spec_block() const override { return dlayers_.empty() ? 0 : dcfg_.block_size; }

            // ------------------------------------------------------- prewarm
            //
            // Everything this engine allocates, it allocates at load: the
            // weights, the KV rings, and one fixed-size scratch set per shard.
            // What is NOT allocated at load is everything the *libraries*
            // create lazily — an oneDNN primitive per distinct matmul shape,
            // its kernel binary, its workspace — and those are invisible to
            // dalloc()'s seal because they come out of oneDNN's own allocator.
            //
            // So the seal alone is not the guarantee; the seal plus this is.
            // prewarm() drives every shape a served request can produce, at
            // the deepest position the engine was built for, and it does it
            // while the process is still starting up. A configuration that
            // cannot serve fails here.
            //
            // Cost is one full-depth forward per width bucket plus a decode;
            // at 131072 context that is a few seconds, paid once.
            void prewarm() override
            {
                const Config &c = *cfg_;
                const int64_t V = c.vocab_size;
                const int64_t saved_len = len_;

                place_kv();
                // The forwards below attend over KV rows nothing has written.
                // Uninitialized VRAM is not guaranteed finite, and a NaN
                // propagating out of the first softmax would make every
                // downstream timing and any post-prewarm probe meaningless.
                zero_kv();

                std::vector<float> sink(size_t(V) * size_t(std::max<int64_t>(1, spec_block_)));
                const auto t0 = std::chrono::steady_clock::now();

                // Every prefill width a tail chunk can land in. forward_block
                // rounds its GEMMs up to these, so this list is exhaustive
                // rather than representative.
                std::vector<int64_t> widths;
                const int64_t widest = std::min(block_, max_seq_);
                for (int64_t b = 2; b <= widest;)
                {
                    const int64_t w = std::min(widest, prefill_bucket(b, block_));
                    widths.push_back(w);
                    b = w + 1;
                }

                // No shape depends on depth, only the number of keys does. So
                // warm each width where a forward is cheap, and spend one at the
                // very end of the context, on the widest block, to prove the
                // depth itself and the way there through system RAM. (At 1M that
                // is seconds; running every width there took half a minute.)
                for (int64_t w : widths)
                {
                    std::vector<int64_t> ids(size_t(w), 0);
                    const int64_t pos = std::clamp<int64_t>(2 * widest, 0, max_seq_ - w);
                    len_ = pos;
                    forward_block(ids.data(), pos, w, sink.data());
                }
                // ...the first chunk of every request, and the last one the
                // context can hold
                for (int64_t pos : {int64_t(0), max_seq_ - widest})
                {
                    std::vector<int64_t> ids(size_t(widest), 0);
                    len_ = pos;
                    forward_block(ids.data(), pos, widest, sink.data());
                }

                // Decode: n == 1 collapses the leading dimension to 1 and
                // takes the GEMV tier, so it shares no shape with the above.
                {
                    int64_t one = 0;
                    len_ = std::max<int64_t>(0, max_seq_ - 1);
                    forward_block(&one, len_, 1, sink.data());
                }
                pace_stream(sink.data());

                if (!dlayers_.empty())
                {
                    // The drafter buckets its own context width; warm each
                    // bucket, plus the verification pass over a full block.
                    const int64_t cap = std::min(draft_cap_, max_seq_ - spec_block_);
                    for (int64_t w = 1;; w = std::min(cap, std::max<int64_t>(64, w * 2)))
                    {
                        draft_end_ = 0;
                        draft(w, 0, w);
                        if (w == cap)
                            break;
                    }
                    std::vector<int64_t> blk(size_t(spec_block_), 0);
                    len_ = std::max<int64_t>(0, max_seq_ - spec_block_);
                    forward_block(blk.data(), len_, spec_block_, nullptr, sink.data());
                }

                if (vmaxn_ > 0)
                {
                    // A square-ish grid at the bound patch count: the tower's
                    // window segmentation and its merge shapes both scale with
                    // it, and the projector's is the widest matmul in the
                    // tower.
                    const int64_t mu = vcfg_.merge_size;
                    int64_t h = std::max<int64_t>(mu, int64_t(std::sqrt(double(vmaxn_))));
                    h -= h % mu;
                    int64_t w = (h > 0) ? (vmaxn_ / h) : mu;
                    w -= w % mu;
                    if (h > 0 && w > 0)
                    {
                        std::vector<double> px(size_t(h * w) *
                                               size_t(vcfg_.patch_dim()), 0.0);
                        vision_features(px.data(), {{1, h, w}});
                    }
                }

                len_ = saved_len;
                reset_cache();
                zero_kv();
                staged_bytes_ = 0;
                // prewarm's own forwards are not the user's tokens
                tim_ = Timings{tim_.upload_s, 0, 0, 0, 0};
                if (opt_.verbose)
                {
                    std::fprintf(stderr, "[gpu] prewarm %.2f s (widths",
                                 std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - t0).count());
                    for (int64_t w : widths)
                        std::fprintf(stderr, " %lld", (long long)w);
                    std::fprintf(stderr, " + decode, to depth %lld)\n", (long long)max_seq_);
                    const auto fm = free_mem();
                    for (size_t i = 0; i < fm.size(); ++i)
                        if (fm[i] > 0)
                            std::fprintf(stderr, "[gpu] card %zu: %.2f GiB free after prewarm\n",
                                         i, double(fm[i]) / 1073741824.0);
                        else
                            std::fprintf(stderr, "[gpu] card %zu: free memory unavailable "
                                                 "(set ZES_ENABLE_SYSMAN=1)\n", i);
                }
            }

            std::vector<int64_t> free_mem() const override
            {
                std::vector<int64_t> out;
                for (int g = 0; g < ngpu_; ++g)
                    out.push_back(card_free(g));
                return out;
            }
            const Timings &timings() const override { return tim_; }

            void report_profile(std::FILE *f) const override
            {
                std::fprintf(f, "  weights   %8.2f GiB, %d shard(s) on %d card(s)\n",
                             double(wbytes_) / 1073741824.0, nshard_, ngpu_);
                std::fprintf(f, "  kv cache  %8.2f GiB\n", double(kvbytes_) / 1073741824.0);
                if (kvhost_)
                    std::fprintf(f, "  kv in RAM %8.2f GiB past position %lld, %.2f GB staged\n",
                                 double(kvhost_) / 1073741824.0, (long long)kv_res_,
                                 double(staged_bytes_) / 1e9);
                std::fprintf(f, "  upload    %8.2f s\n", tim_.upload_s);
                if (tim_.prefill_tokens)
                    std::fprintf(f, "  prefill   %8.3f s  %8ld tok  %9.2f tok/s\n",
                                 tim_.prefill_s, long(tim_.prefill_tokens),
                                 double(tim_.prefill_tokens) / tim_.prefill_s);
                if (dt_ctx_ + dt_layers_ + dt_head_ > 0)
                    std::fprintf(f, "  drafter   ctx %.3f s  layers %.3f s  head %.3f s\n",
                                 dt_ctx_, dt_layers_, dt_head_);
                if (tim_.decode_tokens)
                    std::fprintf(f, "  decode    %8.3f s  %8ld tok  %9.2f tok/s\n", tim_.decode_s,
                                 long(tim_.decode_tokens),
                                 double(tim_.decode_tokens) / tim_.decode_s);
                if (ktime_ && !kt_ev_.empty())
                {
                    for (auto &k : kt_ev_)
                    {
                        k.e.wait();
                        const auto a = k.e.get_profiling_info<
                            sycl::info::event_profiling::command_start>();
                        const auto b = k.e.get_profiling_info<
                            sycl::info::event_profiling::command_end>();
                        kt_ns_ += int64_t(b - a);
                        kt_bytes_ += double(k.in) * double(k.out) * 1.03125;
                        kt_calls_++;
                        auto &e2 = kt_shape_[{k.in, k.out}];
                        e2.first += int64_t(b - a);
                        e2.second += 1;
                    }
                    kt_ev_.clear();
                }
                if (ktime_ && kt_deq_ns_)
                    std::fprintf(f,
                                 "  q8 prefill: dequant %.3f s (%.2f GB, %.1f GB/s), "
                                 "gemm %.3f s (%.2f TFLOP, %.1f TFLOP/s)\n",
                                 double(kt_deq_ns_) / 1e9, kt_deq_bytes_ / 1e9,
                                 kt_deq_bytes_ / (double(kt_deq_ns_) / 1e9) / 1e9, kt_gemm_s_,
                                 kt_gemm_flop_ / 1e12, kt_gemm_flop_ / kt_gemm_s_ / 1e12);
                if (ktime_ && kt_calls_)
                {
                    std::fprintf(f,
                                 "  q8 gemv   %8.3f s device over %ld calls, %.2f GB, "
                                 "%.1f GB/s\n",
                                 double(kt_ns_) / 1e9, long(kt_calls_), kt_bytes_ / 1e9,
                                 kt_bytes_ / (double(kt_ns_) / 1e9) / 1e9);
                    for (const auto &kv : kt_shape_)
                    {
                        const double b =
                            double(kv.first.first) * double(kv.first.second) * 1.03125;
                        std::fprintf(f,
                                     "    %6lld x %-6lld  %5ld calls  %7.3f ms each  "
                                     "%7.1f GB/s\n",
                                     (long long)kv.first.first, (long long)kv.first.second,
                                     long(kv.second.second),
                                     double(kv.second.first) / double(kv.second.second) / 1e6,
                                     b * double(kv.second.second) /
                                         (double(kv.second.first) / 1e9) / 1e9);
                    }
                }
                if (prof_on_)
                {
                    static const char *nm[S_NSTAGE] = {"norm", "qkv+gate", "attn",
                                                       "o_proj+resid", "mlp", "head", "xfer"};
                    double tot = 0;
                    for (int i = 0; i < S_NSTAGE; ++i)
                        tot += stage_s_[i];
                    std::fprintf(f, "  --- stage attribution (queue-serialized) ---\n");
                    for (int i = 0; i < S_NSTAGE; ++i)
                        if (stage_s_[i] > 0)
                            std::fprintf(f, "  %-14s %8.3f s  %5.1f%%\n", nm[i], stage_s_[i],
                                         100.0 * stage_s_[i] / tot);
                    std::fprintf(f, "  %-14s %8.3f s\n", "total", tot);
                    if (ar_calls_)
                        std::fprintf(f,
                                     "  all-reduce: %ld calls  pack %.3f s  exchange %.3f s "
                                     "(%.2f GB, %.1f GB/s)  sum %.3f s\n",
                                     ar_calls_, ar_pack_s_, ar_xchg_s_, ar_bytes_ / 1e9,
                                     ar_bytes_ / ar_xchg_s_ / 1e9, ar_sum_s_);
                }
            }

        private:
            // ------------------------------------------------------------ alloc

            int64_t card_free(int gpu) const
            {
                try
                {
                    return int64_t(used_[size_t(gpu)]
                                       .get_info<sycl::ext::intel::info::device::free_memory>());
                }
                catch (...)
                {
                    // SYSMAN turned off; 0 means "unknown", and callers print
                    // that rather than a fabricated number
                    return 0;
                }
            }

            void seal_allocs(int mode) override
            {
                place_kv();
                sealed_ = mode;
                post_seal_bytes_ = 0;
                if (opt_.verbose && mode)
                    std::fprintf(stderr, "[gpu] allocations sealed (mode %d) at %.2f GiB\n", mode,
                                 double(wbytes_ + kvbytes_) / 1073741824.0);
            }

            template <class T> T *dalloc(int dev, size_t count)
            {
                auto &d = shards_[size_t(dev)];
                if (sealed_)
                {
                    post_seal_bytes_ += int64_t(count * sizeof(T));
                    const std::string msg =
                        "allocation of " + std::to_string(count * sizeof(T) / 1048576) +
                        " MiB on shard " + std::to_string(dev) + " AFTER the load seal";
                    // A byte count alone does not tell you which surface grew,
                    // and by the time it is reported the call stack is gone.
                    // Printing it here is the difference between "something
                    // allocates" and a one-line fix.
                    void *bt[16];
                    const int nbt = backtrace(bt, 16);
                    char **sym = backtrace_symbols(bt, nbt);
                    if (sealed_ >= 2)
                    {
                        if (sym)
                        {
                            for (int i = 1; i < nbt; ++i)
                                std::fprintf(stderr, "[seal]     %s\n", sym[i]);
                            free(sym);
                        }
                        die(msg + " (mode 2: refusing — this would be a mid-request OOM)");
                    }
                    std::fprintf(stderr, "[seal] %s\n", msg.c_str());
                    if (sym)
                    {
                        for (int i = 1; i < nbt && i < 6; ++i)
                            std::fprintf(stderr, "[seal]     %s\n", sym[i]);
                        free(sym);
                    }
                }
                // Stop short of the last byte. The driver hands out memory it then
                // needs to run anything at all, and from there it does not fail,
                // it hangs. (4 us a query; 0 is "unknown".)
                const int64_t bytes = int64_t(count * sizeof(T)), free = card_free(d.gpu);
                T *p = free && free < bytes + (int64_t(64) << 20)
                           ? nullptr
                           : sycl::malloc_device<T>(count, d.q);
                if (!p)
                    die("device " + std::to_string(dev) + ": out of memory allocating " +
                        std::to_string(count * sizeof(T) / 1048576) + " MiB");
                owned_.emplace_back(static_cast<void *>(p), dev);
                dev_bytes_[size_t(d.gpu)] += int64_t(count * sizeof(T));
                return p;
            }

            uint16_t *up(int dev, const uint16_t *src, size_t count)
            {
                uint16_t *p = dalloc<uint16_t>(dev, count);
                shards_[size_t(dev)].q.memcpy(p, src, count * 2).wait();
                wbytes_ += int64_t(count * 2);
                return p;
            }

            // Gather columns [c0, c0+cn) out of a row-major [rows, cols] tensor
            // and upload. o_proj [H, QD] and mlp_down [H, I] are the
            // column-sharded pair, and a column range of a row-major tensor is
            // `rows` strided segments, not a slice.
            uint16_t *up_cols(int s, const uint16_t *src, int64_t rows, int64_t cols, int64_t c0,
                              int64_t cn)
            {
                stage_.resize(static_cast<size_t>(rows * cn));
                for (int64_t r = 0; r < rows; ++r)
                    std::memcpy(stage_.data() + r * cn, src + r * cols + c0, size_t(cn) * 2);
                return up(s, stage_.data(), static_cast<size_t>(rows * cn));
            }

            // Upload one [out, in] matrix in whatever tier is active. Q8_0 is
            // quantized here, from the same BF16 checkpoint the bf16 tier
            // binds, with llama.cpp's quantize_row_q8_0_ref semantics.
            // VNNI-packed Q8_0, for the int8 DPAS path. Quants become one
            // contiguous 512-byte [k/4][16][4] tile per (16-output, 32-input)
            // pair, and scales are transposed to [block][out]. Both layouts are
            // what joint_matrix_load and the per-block scaling want; producing
            // them at load costs nothing at run time.
            QW up_w_vnni(int sh, const uint16_t *src, int64_t out, int64_t in)
            {
                if (in % TK || out % TN)
                    die("int8 DPAS Q8 needs in % 32 == 0 and out % 16 == 0 (got " +
                        std::to_string(out) + "x" + std::to_string(in) + ")");
                const int64_t nblk = in / TK, ntile = out / TN;
                qbuf_.resize(static_cast<size_t>(out * in));
                dbuf8_.resize(static_cast<size_t>(nblk * out));
#pragma omp parallel for schedule(static)
                for (int64_t o = 0; o < out; ++o)
                    for (int64_t b = 0; b < nblk; ++b)
                    {
                        const uint16_t *row = src + o * in + b * TK;
                        float amax = 0.f;
                        for (int k = 0; k < TK; ++k)
                            amax = std::max(amax, std::fabs(muse::bf16::bf16_to_f32(row[k])));
                        const float d = amax / 127.f;
                        const float id = d != 0.f ? 1.f / d : 0.f;
                        dbuf8_[size_t(b * out + o)] = f32_to_f16(d);
                        const int64_t t = o / TN, n = o % TN;
                        int8_t *dst = qbuf_.data() + (t * nblk + b) * TK * TN;
                        for (int k = 0; k < TK; ++k)
                            dst[(k / 4) * TN * 4 + n * 4 + (k % 4)] =
                                int8_t(std::lround(muse::bf16::bf16_to_f32(row[k]) * id));
                    }
                int8_t *dq = dalloc<int8_t>(sh, size_t(out * in));
                uint16_t *dd = dalloc<uint16_t>(sh, size_t(nblk * out));
                shards_[size_t(sh)].q.memcpy(dq, qbuf_.data(), qbuf_.size()).wait();
                shards_[size_t(sh)].q.memcpy(dd, dbuf8_.data(), dbuf8_.size() * 2).wait();
                wbytes_ += int64_t(out * in) + int64_t(nblk * out) * 2;
                return QW{nullptr, dq, dd, true};
            }

            QW up_cols_w_vnni(int sh, const uint16_t *src, int64_t rows, int64_t cols,
                              int64_t c0, int64_t cn)
            {
                stage_.resize(static_cast<size_t>(rows * cn));
                for (int64_t r = 0; r < rows; ++r)
                    std::memcpy(stage_.data() + r * cn, src + r * cols + c0, size_t(cn) * 2);
                return up_w_vnni(sh, stage_.data(), rows, cn);
            }

            QW up_w(int sh, const uint16_t *src, int64_t out, int64_t in)
            {
                if (!q8_)
                    return QW{up(sh, src, size_t(out * in)), nullptr, nullptr, false};
                if (in % QK8)
                    die("Q8_0 needs the input dim divisible by 32 (got " +
                        std::to_string(in) + ")");
                const int64_t nblk = in / QK8;
                qbuf_.resize(static_cast<size_t>(out * in));
                dbuf8_.resize(static_cast<size_t>(out * nblk));
                // 25 G elements for the 30B, so this is not a place for a
                // serial loop: rows are independent and write disjoint output.
#pragma omp parallel for schedule(static)
                for (int64_t o = 0; o < out; ++o)
                    for (int64_t b = 0; b < nblk; ++b)
                    {
                        const uint16_t *row = src + o * in + b * QK8;
                        float amax = 0.f;
                        for (int64_t i = 0; i < QK8; ++i)
                            amax = std::max(amax, std::fabs(muse::bf16::bf16_to_f32(row[i])));
                        const float d = amax / 127.f;
                        const float id = d != 0.f ? 1.f / d : 0.f;
                        dbuf8_[size_t(o * nblk + b)] = f32_to_f16(d);
                        for (int64_t i = 0; i < QK8; ++i)
                            qbuf_[size_t(o * in + b * QK8 + i)] = int8_t(
                                std::lround(muse::bf16::bf16_to_f32(row[i]) * id));
                    }
                int8_t *dq = dalloc<int8_t>(sh, size_t(out * in));
                uint16_t *dd = dalloc<uint16_t>(sh, size_t(out * nblk));
                shards_[size_t(sh)].q.memcpy(dq, qbuf_.data(), qbuf_.size()).wait();
                shards_[size_t(sh)].q.memcpy(dd, dbuf8_.data(), dbuf8_.size() * 2).wait();
                wbytes_ += int64_t(out * in) + int64_t(out * nblk) * 2;
                return QW{nullptr, dq, dd, false};
            }

            QW up_cols_w(int sh, const uint16_t *src, int64_t rows, int64_t cols, int64_t c0,
                         int64_t cn)
            {
                stage_.resize(static_cast<size_t>(rows * cn));
                for (int64_t r = 0; r < rows; ++r)
                    std::memcpy(stage_.data() + r * cn, src + r * cols + c0, size_t(cn) * 2);
                return up_w(sh, stage_.data(), rows, cn);
            }

            void upload_weights(const Weights &w)
            {
                const Config &c = *cfg_;
                auto v = muse::bf16::bind(w);
                const int64_t H = c.hidden_size, I = c.intermediate_size, V = c.vocab_size;
                const int64_t QD = c.q_dim(), KD = c.kv_dim() / kv_split_;
                const int64_t L = c.num_hidden_layers, ns = nshard_;
                const int64_t QDs = QD / ns, Is = I / ns, Vs = V / ns;

                // One copy of the embedding table, in pinned system RAM, that
                // every card reads directly. It is 2.5 GiB, and a forward wants
                // 13 KiB of it per token: a card's worth of VRAM for that is
                // 410 000 positions of KV cache spent on 1 ms per prefill block.
                check_host_ram(V * H * 2, "the embedding table");
                embed_ = sycl::malloc_host<uint16_t>(size_t(V * H), ctx_);
                if (!embed_)
                    die("could not pin " + std::to_string(V * H * 2 >> 20) +
                        " MiB of system RAM for the embedding table");
                std::memcpy(embed_, v.embed, size_t(V * H) * 2);
                lm_head_.assign(size_t(ns), QW{});
                final_norm_.assign(size_t(ns), nullptr);
                for (int64_t sh = 0; sh < ns; ++sh)
                {
                    final_norm_[size_t(sh)] = up(int(sh), v.final_norm, size_t(H));
                    // vocab-parallel head: shard sh owns rows [sh*Vs, (sh+1)*Vs).
                    // The multiplier and softcap are elementwise and commute
                    // with the split, so no reduction is needed here.
                    lm_head_[size_t(sh)] = up_w(int(sh), v.lm_head + sh * Vs * H, Vs, H);
                }

                layers_.resize(size_t(L));
                for (int64_t li = 0; li < L; ++li)
                {
                    const auto &t = v.layers[size_t(li)];
                    GpuLayer &g = layers_[size_t(li)];
                    g.cap = c.layer_is_sliding(li) ? std::min(c.sliding_window + block_, max_seq_)
                                                   : max_seq_;
                    // flash attention reads keys a whole step at a time, and a
                    // step must not straddle the end of the ring
                    if (flash_prefill_ || flash_decode_)
                        g.cap = round_up(g.cap, flash::STEP);
                    for (auto *arr : {&g.input_ln, &g.post_attn_ln, &g.pre_ff_ln, &g.post_ff_ln,
                                      &g.kc, &g.vc, &g.hk, &g.hv})
                        arr->assign(size_t(ns), nullptr);
                    for (auto *arr : {&g.k_, &g.v_, &g.q, &g.gate, &g.mlp_gate, &g.mlp_up, &g.o,
                                      &g.mlp_down})
                        arr->assign(size_t(ns), QW{});

                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        const int d = int(sh);
                        const size_t k = size_t(sh);
                        g.input_ln[k] = up(d, t.input_ln, size_t(H));
                        g.post_attn_ln[k] = up(d, t.post_attn_ln, size_t(H));
                        g.pre_ff_ln[k] = up(d, t.pre_ff_ln, size_t(H));
                        g.post_ff_ln[k] = up(d, t.post_ff_ln, size_t(H));
                        const int64_t kv_offset = (sh % kv_split_) * KD * H;
                        g.k_[k] = up_w(d, t.k + kv_offset, KD, H);
                        g.v_[k] = up_w(d, t.v + kv_offset, KD, H);
                        // row shards: contiguous slices of a row-major [out, in]
                        g.q[k] = up_w(d, t.q + sh * QDs * H, QDs, H);
                        g.gate[k] = up_w(d, t.gate + sh * QDs * H, QDs, H);
                        g.mlp_gate[k] = up_w(d, t.mlp_gate + sh * Is * H, Is, H);
                        g.mlp_up[k] = up_w(d, t.mlp_up + sh * Is * H, Is, H);
                        // column shards: partial sums, all-reduced after the GEMM
                        g.o[k] = up_cols_w(d, t.o, H, QD, sh * QDs, QDs);
                        g.mlp_down[k] = up_cols_w(d, t.mlp_down, H, I, sh * Is, Is);

                        // the global layers wait for place_kv()
                        if (c.layer_is_sliding(li))
                            alloc_kv(g, d, g.cap);
                    }
                }
                stage_.clear();
                stage_.shrink_to_fit();
                qbuf_.clear();
                qbuf_.shrink_to_fit();
                dbuf8_.clear();
                dbuf8_.shrink_to_fit();
            }

            static int64_t round_up(int64_t n, int64_t to) { return (n + to - 1) / to * to; }

            // ------------------------------------------------------------ rope
            //
            // cos/sin for every position stay on the HOST, and each forward
            // uploads the rows it is about to use: 512 bytes per token, against
            // 512 MiB per card for the whole table at a 1M context, all of it
            // read once and by 16 rows at a time.
            struct Rope
            {
                int64_t half = 0, rows = 0;     // head_dim / 2, window length
                std::vector<uint16_t> cos, sin; // bf16 [max_seq, half]
                float *stage = nullptr;         // pinned [2, rows, half]
                std::vector<float *> c, s;      // the window, per shard
            };

            void build_rope(Rope &r, const Config &c, int64_t rows)
            {
                r.half = c.head_dim / 2;
                r.rows = std::min(rows, max_seq_);
                r.cos.resize(size_t(max_seq_ * r.half));
                r.sin.resize(size_t(max_seq_ * r.half));
                // The twin builds cos/sin through the stock f32 chain; reuse
                // the oracle's builder so the two engines cannot drift on rope.
                constexpr int64_t STEP = 4096;
#pragma omp parallel for schedule(static)
                for (int64_t t0 = 0; t0 < max_seq_; t0 += STEP)
                {
                    const auto t = muse::build_rope_table(c, std::min(STEP, max_seq_ - t0), false,
                                                          prec::Dtype::BF16, t0);
                    for (size_t i = 0; i < t.cos.size(); ++i)
                    {
                        r.cos[size_t(t0 * r.half) + i] = muse::bf16::f32_to_bf16(float(t.cos[i]));
                        r.sin[size_t(t0 * r.half) + i] = muse::bf16::f32_to_bf16(float(t.sin[i]));
                    }
                }
                r.stage = sycl::malloc_host<float>(size_t(2 * r.rows * r.half), ctx_);
                if (!r.stage)
                    die("could not pin the rope staging buffer");
                for (int i = 0; i < nshard_; ++i)
                {
                    r.c.push_back(dalloc<float>(i, size_t(r.rows * r.half)));
                    r.s.push_back(dalloc<float>(i, size_t(r.rows * r.half)));
                }
            }

            // Positions [first, first + n) become rows [0, n) of the window.
            // Every entry point drains the queues before it returns, so the
            // stage is free again by the next call.
            void load_rope(Rope &r, int64_t first, int64_t n)
            {
                if (n > r.rows || first < 0 || first + n > max_seq_)
                    die("rope window outside --max-seq");
                const size_t len = size_t(n * r.half), at = size_t(first * r.half);
                float *s = r.stage + r.rows * r.half;
                for (size_t i = 0; i < len; ++i)
                {
                    r.stage[i] = muse::bf16::bf16_to_f32(r.cos[at + i]);
                    s[i] = muse::bf16::bf16_to_f32(r.sin[at + i]);
                }
                for (int i = 0; i < nshard_; ++i)
                {
                    shards_[size_t(i)].q.memcpy(r.c[size_t(i)], r.stage, len * 4);
                    shards_[size_t(i)].q.memcpy(r.s[size_t(i)], s, len * 4);
                }
            }

            // ------------------------------------------------- KV in system RAM
            //
            // Only the global layers' cache grows with context, and at 1M
            // positions it is 6.5 GiB per card that a BF16 target with a
            // drafter does not have. So each global layer keeps its first
            // `kv_res_` rows in VRAM and the rest in pinned system RAM, and
            // attention reads the rest through a small VRAM ring.
            //
            // By POSITION, not by layer: a conversation shorter than kv_res_
            // never touches the bus, whatever --max-seq is.
            //
            // The ring is what hides the bus. PCIe 5.0 x8 moves 28 GB/s and one
            // global layer comes round every four, so the rows of the next one
            // are copied in while the three sliding layers between them
            // compute.
            //
            // The trap is that a card has ONE copy engine, and the all-reduce
            // needs it 104 times a forward. Streaming on a second queue makes
            // the engine time-slice between the two, and every all-reduce then
            // waits ~340 us: a 22 ms forward took 57. (A low-priority second
            // queue avoids that and deadlocks instead: once a kernel WAITS on a
            // low-priority copy, neither ever runs again.) So both go through
            // one in-order queue, and stage_pump() puts in behind each
            // all-reduce only as many bytes as will be gone before the next.
            // Measured cost of that: nothing. docs/gpu.md has the table.
            //
            // None of this can change a result. How attention cuts up the keys
            // follows from the block's shape and position alone, and it carries
            // its sums from one launch to the next exactly, so any placement is
            // bit-identical to any other, and the gates check it.

            static constexpr int64_t KV_ALIGN = 256; // of kv_res_ and of a unit
            // Units attention collects before it launches: 32K keys, so that
            // every slice of a decode step gets a stretch worth starting for.
            static constexpr int64_t STAGE_GROUP = 4;
            static constexpr size_t KV_COPY = size_t(4) << 20;
            static constexpr double MiB = 1048576.0, GiB = 1073741824.0;

            // Rows a global layer's cache holds.
            int64_t kv_rows() const { return layers_[size_t(globals_[0])].cap; }
            int64_t kv_width() const { return cfg_->kv_dim() / kv_split_; }

            void alloc_kv(GpuLayer &g, int sh, int64_t rows)
            {
                const size_t n = size_t(rows * kv_width());
                for (auto *side : {&g.kc, &g.vc})
                {
                    (*side)[size_t(sh)] = dalloc<uint16_t>(sh, n);
                    shards_[size_t(sh)].q.memset((*side)[size_t(sh)], 0, n * 2);
                }
                kvbytes_ += int64_t(n) * 4;
            }

            // How many leading positions fit in VRAM beside everything already
            // allocated and `reserve`. A card the driver will not report on falls
            // back to this engine's own books.
            int64_t fit_kv(int64_t rows, int64_t reserve)
            {
                const auto free = free_mem();
                const int64_t row = int64_t(globals_.size()) * kv_width() * 4;
                const int64_t ring = ring_units_ * kv_unit_ * kv_width() * 4;
                if (const char *e = getenv("MUSE_GPU_KV_RESERVE_MIB"); e && *e)
                    reserve = atoll(e) << 20;
                int64_t fit = rows;
                for (int g = 0; g < ngpu_; ++g)
                {
                    const int64_t n = (nshard_ + ngpu_ - 1 - g) / ngpu_; // shards on this card
                    int64_t have = free[size_t(g)];
                    if (have <= 0)
                        have = int64_t(used_[size_t(g)]
                                           .get_info<sycl::info::device::global_mem_size>()) -
                               dev_bytes_[size_t(g)] - int64_t(0.35 * GiB);
                    have = (have - reserve) / std::max<int64_t>(1, n);
                    if (have < rows * row)
                        fit = std::min(fit, std::max<int64_t>(0, have - ring) / row);
                }
                return fit;
            }

            // Runs LAST, once the drafter and the tower have claimed theirs: only
            // then is it known what is left to divide up, or whether it will do.
            // Idempotent.
            void place_kv()
            {
                if (kv_placed_)
                    return;
                kv_placed_ = true;
                const int64_t rows = kv_rows(), KD = kv_width();
                int64_t res = rows;
                if (opt_.kv_resident == KV_AUTO)
                    res = fit_kv(rows, kv_reserve_);
                else if (opt_.kv_resident == KV_VRAM)
                {
                    const int64_t fit = fit_kv(rows, kv_reserve_ / 2);
                    if (fit < rows)
                        die("out of memory: " + std::to_string(fit) + " of the KV cache's " +
                            std::to_string(rows) + " positions fit in VRAM");
                }
                else if (opt_.kv_resident == KV_HOST)
                    res = 0;
                else if (opt_.kv_resident > 0)
                    res = opt_.kv_resident;
                else
                    die("kv_resident must be a position count, KV_VRAM, KV_AUTO or KV_HOST");
                if (res < rows)
                    res = std::max(KV_ALIGN, opt_.kv_resident > 0 ? round_up(res, KV_ALIGN)
                                                                  : res / KV_ALIGN * KV_ALIGN);
                kv_res_ = std::min(res, rows);

                const int64_t spill = rows - kv_res_;
                if (spill > 0)
                {
                    if (!flash_prefill_ || !flash_decode_)
                        die("only " + std::to_string(kv_res_) + " of " + std::to_string(rows) +
                            " KV positions fit in VRAM, and the exact attention tiers cannot read "
                            "the rest from system RAM: use --flash-prefill --flash-decode, or a "
                            "smaller --max-seq");
                    const int64_t need =
                        spill * KD * 4 * int64_t(globals_.size()) * int64_t(nshard_);
                    check_host_ram(need, "the KV cache (sized by --max-seq)");
                }

                for (int64_t li : globals_)
                {
                    GpuLayer &g = layers_[size_t(li)];
                    for (int sh = 0; sh < nshard_; ++sh)
                    {
                        alloc_kv(g, sh, kv_res_);
                        if (!spill)
                            continue;
                        g.res = kv_res_;
                        for (auto *side : {&g.hk, &g.hv})
                        {
                            uint16_t *p = sycl::malloc_host<uint16_t>(size_t(spill * KD), ctx_);
                            if (!p)
                                die("could not pin " + std::to_string(spill * KD * 2 >> 20) +
                                    " MiB of system RAM for the KV cache");
                            (*side)[size_t(sh)] = p;
                            kvhost_ += spill * KD * 2;
                        }
                    }
                }
                if (spill > 0)
                {
                    // Never more ring than one forward carries, and never less
                    // than one launch reads.
                    const int64_t units =
                        (spill + kv_unit_ - 1) / kv_unit_ * int64_t(globals_.size());
                    ring_units_ = std::max(std::min(units, ring_units_), STAGE_GROUP);
                    const size_t n = size_t(ring_units_ * kv_unit_ * KD);
                    for (int sh = 0; sh < nshard_; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        d.cq.emplace(ctx_, d.dev, sycl::property::queue::in_order{});
                        d.rk = dalloc<uint16_t>(sh, n);
                        d.rv = dalloc<uint16_t>(sh, n);
                        d.q.memset(d.rk, 0, n * 2);
                        d.q.memset(d.rv, 0, n * 2);
                        d.filled.resize(size_t(ring_units_));
                        d.freed.resize(size_t(ring_units_));
                        kvring_ += int64_t(n) * 4;
                    }
                }
                for (auto &d : shards_)
                    d.q.wait();
                zero_host_kv();
                if (opt_.verbose)
                {
                    if (spill > 0)
                        std::fprintf(stderr,
                                     "[gpu] KV: positions 0-%lld in VRAM (%.2f GiB/shard), "
                                     "%lld-%lld in system RAM (%.2f GiB), %.0f MiB/shard "
                                     "staging ring\n",
                                     (long long)kv_res_,
                                     double(kv_res_ * KD * 4 * int64_t(globals_.size())) / GiB,
                                     (long long)kv_res_, (long long)rows, double(kvhost_) / GiB,
                                     double(kvring_) / nshard_ / MiB);
                    else
                        std::fprintf(stderr, "[gpu] KV: all %lld positions in VRAM\n",
                                     (long long)rows);
                }
            }

            KvPlacement kv_placement() const override
            {
                if (!kv_placed_)
                    return {};
                const int64_t rows = kv_rows();
                return {rows, kv_res_,
                        kv_res_ * kv_width() * 4 * int64_t(globals_.size()) * nshard_, kvhost_,
                        kvring_};
            }

            // Pinned pages cannot be reclaimed, so running the machine out of
            // them is not an allocation failure but the OOM killer, later. How
            // much too little there is for `need` more bytes, keeping 4 GiB free;
            // `avail` says what there is.
            static int64_t host_ram_missing(int64_t need, int64_t *avail = nullptr)
            {
                int64_t have = 0;
                if (FILE *f = std::fopen("/proc/meminfo", "r"))
                {
                    char line[256];
                    long long kb = 0;
                    while (std::fgets(line, sizeof line, f))
                        if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1)
                            have = int64_t(kb) * 1024;
                    std::fclose(f);
                }
                if (avail)
                    *avail = have;
                return have > 0 ? need + (int64_t(4) << 30) - have : 0;
            }

            static void check_host_ram(int64_t need, const char *what)
            {
                int64_t avail = 0;
                if (host_ram_missing(need, &avail) > 0)
                {
                    char m[256];
                    std::snprintf(m, sizeof m,
                                  "%s needs %.1f GiB of system RAM, and of the %.1f GiB available "
                                  "4 are kept free",
                                  what, double(need) / GiB, double(avail) / GiB);
                    die(m);
                }
            }

            // ---- rings put aside
            //
            // A rewind of more than `block_` tokens finds the rows it needs
            // overwritten in every ring, though all the global layers' rows are
            // still there. What is missing is 0.2 GiB; computing it again means
            // the whole prompt again, and at the far end of a 1M context that is
            // a quarter of an hour because an answer ran past 2048 tokens.
            struct Rings
            {
                int64_t pos = -1;
                std::vector<char *> mem; // one pinned block per shard
            };

            // f(ring, bytes per row, rows it holds, rows a position needs) for
            // everything on a shard that is a window long.
            template <class F> void each_ring(int sh, F &&f) const
            {
                for (size_t li = 0; li < layers_.size(); ++li)
                    if (cfg_->layer_is_sliding(int64_t(li)))
                        for (uint16_t *ring : {layers_[li].kc[size_t(sh)], layers_[li].vc[size_t(sh)]})
                            f(ring, size_t(kv_width()) * 2, layers_[li].cap, cfg_->sliding_window);
                if (opt_.tap_window > 0)
                    for (uint16_t *tap : shards_[size_t(sh)].taps)
                        f(tap, size_t(cfg_->hidden_size / nshard_) * 2, tap_cap_, opt_.tap_window);
            }

            // The rows just before r.pos, from every ring to r.mem or back.
            void copy_rings(const Rings &r, bool save)
            {
                for (int sh = 0; sh < nshard_; ++sh)
                {
                    sycl::queue &q = shards_[size_t(sh)].q;
                    char *mem = r.mem[size_t(sh)];
                    each_ring(sh, [&](uint16_t *ring, size_t row, int64_t cap, int64_t keep) {
                        for (int64_t p = std::max<int64_t>(0, r.pos - std::min(cap, keep)), n;
                             p < r.pos; p += n)
                        {
                            n = std::min(cap - p % cap, r.pos - p);
                            char *at = reinterpret_cast<char *>(ring) + size_t(p % cap) * row;
                            const size_t bytes = size_t(n) * row;
                            save ? q.memcpy(mem, at, bytes) : q.memcpy(at, mem, bytes);
                            mem += bytes;
                        }
                    });
                }
                for (auto &d : shards_)
                    d.q.wait();
            }

            void zero_host_kv()
            {
                if (kv_res_ >= kv_rows())
                    return;
                const int64_t n = (kv_rows() - kv_res_) * kv_width(), STEP = int64_t(1) << 22;
                std::vector<uint16_t *> all;
                for (int64_t li : globals_)
                    for (const auto *side : {&layers_[size_t(li)].hk, &layers_[size_t(li)].hv})
                        all.insert(all.end(), side->begin(), side->end());
                const int64_t parts = (n + STEP - 1) / STEP, jobs = int64_t(all.size()) * parts;
#pragma omp parallel for schedule(dynamic)
                for (int64_t i = 0; i < jobs; ++i)
                {
                    const int64_t off = i % parts * STEP;
                    std::memset(all[size_t(i / parts)] + off, 0,
                                size_t(std::min(STEP, n - off)) * 2);
                }
            }

            void zero_kv()
            {
                for (const auto &l : layers_)
                    for (int i = 0; i < nshard_; ++i)
                    {
                        const size_t n = size_t(std::min(l.cap, l.res) * kv_width()) * 2;
                        shards_[size_t(i)].q.memset(l.kc[size_t(i)], 0, n);
                        shards_[size_t(i)].q.memset(l.vc[size_t(i)], 0, n);
                    }
                for (auto &d : shards_)
                    d.q.wait();
                zero_host_kv();
            }

            // How much of the stream fits behind each all-reduce: time the bus,
            // time a few forwards that stage nothing, and keep what the one can
            // carry during a layer of the other. pace_for() divides it up.
            //
            // Narrow blocks only. A wide one spends so much longer per layer
            // that the bus is idle most of the time anyway, so it can use the
            // widest pace measured here.
            void pace_stream(float *sink)
            {
                pace_.clear();
                if (kv_res_ >= kv_rows())
                    return;
                using clock = std::chrono::steady_clock;
                const auto secs = [](clock::time_point t) {
                    return std::chrono::duration<double>(clock::now() - t).count();
                };
                const int64_t KD = kv_width();
                const size_t side = size_t(std::min({ring_units_ * kv_unit_, kv_rows() - kv_res_,
                                                     int64_t(1) << 18}) * KD) * 2;
                const GpuLayer &l = layers_[size_t(globals_[0])];
                double bus = 0;
                for (int rep = 0; rep < 3; ++rep)
                {
                    const auto t = clock::now();
                    for (int sh = 0; sh < nshard_; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        for (size_t off = 0; off < side; off += KV_COPY)
                            d.cq->memcpy(reinterpret_cast<char *>(d.rk) + off,
                                         reinterpret_cast<const char *>(l.hk[size_t(sh)]) + off,
                                         std::min(KV_COPY, side - off));
                    }
                    for (auto &d : shards_)
                        d.cq->wait();
                    bus = std::max(bus, double(side) / secs(t));
                }
                const double unit = double(kv_unit_ * KD) * 4;
                for (int64_t w : {int64_t(1), int64_t(16), int64_t(64)})
                {
                    if (w > block_ || prefill_bucket(w, block_) != w || w > kv_res_)
                        continue;
                    std::vector<int64_t> ids(size_t(w), 0);
                    double best = 1e9;
                    for (int rep = 0; rep < 3; ++rep)
                    {
                        const auto t = clock::now();
                        forward_block(ids.data(), std::min(kv_res_ - w, int64_t(4096)), w, sink);
                        best = std::min(best, secs(t));
                    }
                    pace_[w] = best / double(cfg_->num_hidden_layers) * bus / unit;
                }
                if (opt_.verbose)
                {
                    std::fprintf(stderr, "[gpu] KV stream: %.1f GB/s per card, MiB in a layer's "
                                         "time:", bus / 1e9 * double((nshard_ + ngpu_ - 1) / ngpu_));
                    for (const auto &[w, u] : pace_)
                        std::fprintf(stderr, "  %lld rows %.0f", (long long)w, u * unit / MiB);
                    std::fprintf(stderr, "\n");
                }
            }

            // Units to send behind the all-reduce after attention and behind the
            // one after the MLP, for this forward.
            //
            // A layer is two stretches of work, each ending in an all-reduce:
            // the MLP is 62% of a decode layer, everything from its reduction
            // to the next attention's is 28%. A copy that is late holds up the
            // all-reduce queued behind it, so if the rows can be had with a
            // margin on both, leave one. If they cannot, the bus sets the pace
            // of the whole forward: whatever an all-reduce then loses, the next
            // global layer does not wait, and a gap left empty is lost for good.
            std::pair<int64_t, int64_t> pace_for(int64_t width) const
            {
                const auto it = pace_.upper_bound(width);
                if (it == pace_.begin())
                    return {};
                const double layer = std::prev(it)->second;
                const double between = layer * double(layers_.size()) / double(globals_.size());
                if (double(st_units_) > 0.76 * between)
                    return {int64_t(std::ceil(0.62 * layer)), int64_t(std::ceil(0.28 * layer))};
                return {std::llround(0.55 * layer), std::llround(0.21 * layer)};
            }

            // ---- one forward's staging
            //
            // Every global layer reads the same span, so unit u of the g-th
            // global layer is simply number g * st_units_ + u of the forward,
            // and lands in ring slot (number % ring_units_).

            void stage_begin(int64_t pos0, int64_t end)
            {
                st_pos0_ = pos0;
                st_end_ = end;
                st_units_ = end > kv_res_ ? (end - kv_res_ + kv_unit_ - 1) / kv_unit_ : 0;
                for (auto &d : shards_)
                    d.sent = d.done = 0;
            }

            // Put up to `limit` more units per shard in flight, as far as the
            // ring has room and no further than the first `layers` global
            // layers.
            //
            // Between layers `limit` is what fits before the next all-reduce.
            // Inside a global layer's attention it is as much as possible, but
            // only of THAT layer: the next one's units would get in line ahead
            // of this layer's own all-reduce and hold it up by a whole ring.
            void stage_pump(int64_t limit, int64_t layers)
            {
                const int64_t total = st_units_ * layers, KD = kv_width();
                for (int sh = 0; sh < nshard_ && total; ++sh)
                {
                    Dev &d = shards_[size_t(sh)];
                    for (int64_t k = 0; k < limit && d.sent < total &&
                                        d.sent < d.done + ring_units_; ++k, ++d.sent)
                    {
                        const GpuLayer &l = layers_[size_t(globals_[size_t(d.sent / st_units_)])];
                        const size_t slot = size_t(d.sent % ring_units_);
                        const int64_t from = d.sent % st_units_ * kv_unit_;
                        // this forward's own rows are not in system RAM yet;
                        // stage_wait() adds them once they are computed
                        const int64_t rows = std::min(kv_unit_, st_pos0_ - kv_res_ - from);
                        if (rows <= 0)
                            continue;
                        const size_t bytes = size_t(rows * KD) * 2;
                        const std::pair<uint16_t *, const uint16_t *> sides[] = {
                            {d.rk, l.hk[size_t(sh)]}, {d.rv, l.hv[size_t(sh)]}};
                        bool first = d.sent >= ring_units_;
                        for (const auto &[dst, src] : sides)
                            for (size_t off = 0; off < bytes; off += KV_COPY)
                            {
                                d.filled[slot] = d.cq->submit([&](sycl::handler &h) {
                                    // whoever read this slot last must be done;
                                    // the queue is in order, so once is enough
                                    if (first)
                                        h.depends_on(d.freed[slot]);
                                    h.memcpy(reinterpret_cast<char *>(
                                                 dst + int64_t(slot) * kv_unit_ * KD) + off,
                                             reinterpret_cast<const char *>(src + from * KD) + off,
                                             std::min(KV_COPY, bytes - off));
                                });
                                first = false;
                            }
                        staged_bytes_ += int64_t(bytes) * 2;
                    }
                }
            }

            // Make unit u of the g-th global layer readable by the kernels
            // submitted next, including any rows this forward just computed
            // (still in kb/vf), which also go home to system RAM from here.
            void stage_wait(int64_t g, int64_t u, int64_t B)
            {
                const int64_t num = g * st_units_ + u, KD = kv_width();
                while (shards_[0].sent <= num)
                    stage_pump(1, g + 1);
                const GpuLayer &l = layers_[size_t(globals_[size_t(g)])];
                const int64_t slot = num % ring_units_, a = kv_res_ + u * kv_unit_;
                const int64_t lo = std::max(a, st_pos0_), n = std::min(a + kv_unit_, st_end_) - lo;
                for (int sh = 0; sh < nshard_; ++sh)
                {
                    Dev &d = shards_[size_t(sh)];
                    if (st_pos0_ > a)
                        d.q.ext_oneapi_submit_barrier({d.filled[size_t(slot)]});
                    if (n <= 0)
                        continue;
                    const int64_t at = slot * kv_unit_ + lo - a, t = lo - st_pos0_;
                    k_kv_append(d.q, d.kb + t, d.vf + t, d.rk, d.rv, n, KD, B, at,
                                ring_units_ * kv_unit_);
                    k_send_home(d.q, d.rk + at * KD, l.hk[size_t(sh)] + (lo - kv_res_) * KD,
                                size_t(n * KD) * 2);
                    k_send_home(d.q, d.rv + at * KD, l.hv[size_t(sh)] + (lo - kv_res_) * KD,
                                size_t(n * KD) * 2);
                }
            }

            // Everything submitted so far is finished with units [u, u + n).
            void stage_free(int64_t g, int64_t u, int64_t n)
            {
                const int64_t num = g * st_units_ + u;
                for (auto &d : shards_)
                {
                    const auto e = d.q.ext_oneapi_submit_barrier();
                    for (int64_t i = 0; i < n; ++i)
                        d.freed[size_t((num + i) % ring_units_)] = e;
                    d.done = num + n;
                }
                stage_pump(ring_units_, g + 1);
            }

            void alloc_scratch()
            {
                const Config &c = *cfg_;
                const int64_t H = c.hidden_size, I = c.intermediate_size;
                const int64_t QD = c.q_dim(), KD = c.kv_dim() / kv_split_, V = c.vocab_size;
                const int64_t B = block_, ns = nshard_;
                const int64_t QDs = QD / ns, Is = I / ns, Vs = V / ns;

                // one prefill block, or the drafter's whole window plus its block
                build_rope(rope_, c, std::max(block_, tap_layers_.empty()
                                                          ? 0
                                                          : tap_cap_ + spec_block_));

                for (int i = 0; i < nshard_; ++i)
                {
                    Dev &d = shards_[size_t(i)];
                    // Replicated residual stream and shard-local KV projections.
                    d.h = dalloc<float>(i, size_t(B * H));
                    d.xf = dalloc<float>(i, size_t(B * H));
                    d.xb = dalloc<uint16_t>(i, size_t(B * H));
                    d.kf = dalloc<float>(i, size_t(B * KD));
                    d.kb = dalloc<uint16_t>(i, size_t(B * KD));
                    d.vf = dalloc<float>(i, size_t(B * KD));
                    // sharded widths
                    d.qf = dalloc<float>(i, size_t(B * QDs));
                    d.qb = dalloc<uint16_t>(i, size_t(B * QDs));
                    d.gf = dalloc<float>(i, size_t(B * QDs));
                    d.of = dalloc<float>(i, size_t(B * QDs));
                    d.ob = dalloc<uint16_t>(i, size_t(B * QDs));
                    d.g1 = dalloc<float>(i, size_t(B * Is));
                    d.u1 = dalloc<float>(i, size_t(B * Is));
                    d.g1b = dalloc<uint16_t>(i, size_t(B * Is));
                    d.logits = dalloc<float>(i, size_t(Vs * spec_block_));
                    d.ids = dalloc<int32_t>(i, size_t(B));
                    // widest GEMV input: H for q/k/v/gate/mlp/head, QDs for
                    // o_proj, Is for mlp_down
                    d.pack = dalloc<uint16_t>(i, size_t(std::max({H, QDs, Is, KD})));
                    if (q8_)
                    {
                        // Only verification heads multiple target rows. The
                        // last-row head uses a GEMV that never expands weights.
                        deq_cap_ = std::max({Is, QDs, KD, H, spec_block_ > 1 ? Vs : 0}) * H;
                        d.deq = dalloc<uint16_t>(i, size_t(deq_cap_));
                    }
                    if (q8_asst_)
                    {
                        // 16 rows of quantized activations, widest drafter input
                        const int64_t wid = std::max({H, I / ns, QD / ns});
                        d.aq = dalloc<int8_t>(i, size_t(16 * wid));
                        d.ad = dalloc<float>(i, size_t((wid / 32 + 1) * 16));
                    }
                    d.xfer = dalloc<float>(i, size_t(std::max(B * H, Vs * spec_block_)));
                    if (flash_prefill_ || flash_decode_)
                    {
                        const size_t lanes =
                            size_t(flash::state_groups(nq_, share_, B) * flash::LANES);
                        d.fs = {dalloc<float>(i, lanes * size_t(flash::DIM)),
                                dalloc<float>(i, lanes), dalloc<float>(i, lanes)};
                    }
                    d.taps.assign(tap_layers_.size(), nullptr);
                    for (auto &tap : d.taps)
                    {
                        tap = dalloc<uint16_t>(i, size_t(tap_cap_ * (H / ns)));
                        d.q.memset(tap, 0, size_t(tap_cap_ * (H / ns)) * 2);
                    }
                    d.peer = dalloc<float>(i, size_t(ns * B * H));
                    // The GEMM width is bucketed up (see forward_block's NG),
                    // so a block narrower than its bucket feeds the pad
                    // columns of these three to the matrix engines. Their
                    // outputs are never read, but uninitialized VRAM is not
                    // guaranteed to hold finite bf16, and there is no reason
                    // to hand the hardware a page of NaNs on the first block.
                    d.q.memset(d.xb, 0, size_t(B * H) * 2);
                    d.q.memset(d.ob, 0, size_t(B * QDs) * 2);
                    d.q.memset(d.g1b, 0, size_t(B * Is) * 2);
                    d.q.wait();
                }
                if (ns > 1 && !p2p_)
                {
                    // pinned: pageable host memory would halve the transfer
                    host_ring_ = sycl::malloc_host<float>(size_t(ns * B * H), ctx_);
                    if (!host_ring_)
                        die("could not pin the all-reduce staging ring");
                }
            }

            // Copy one float across every link, while nothing else is running.
            //
            // The driver maps a peer's buffer when it is first read, and that
            // needs the card's copy engine. If the first read is a whole block's
            // all-reduce with a layer already queued behind it, the mapping
            // waits for copies that wait for the mapping, and the card is reset
            // after five seconds. prewarm() happens to come in gently enough.
            void map_peers()
            {
                if (nshard_ < 2 || !p2p_)
                    return;
                const int64_t slot = block_ * cfg_->hidden_size;
                for (int64_t r = 0; r < nshard_; ++r)
                    for (int64_t sh = 0; sh < nshard_; ++sh)
                        if (r != sh)
                            shards_[size_t(r)]
                                .q.memcpy(shards_[size_t(r)].peer + sh * slot,
                                          shards_[size_t(sh)].peer + sh * slot, sizeof(float))
                                .wait();
            }

            // At a full bucket the GEMM can write straight into the exchange
            // slot. A ragged tail still needs a separate pack.
            float *partial(int64_t sh, int64_t n, int64_t ld)
            {
                auto &d = shards_[size_t(sh)];
                return nshard_ > 1 && n == ld ? d.peer + sh * block_ * cfg_->hidden_size : d.xf;
            }

            // Sum the shards' partial residual streams and leave the total on
            // every shard. Called after o_proj and after mlp_down, the two
            // column-sharded GEMMs — 2 per layer, 104 per token at 52 layers.
            //
            // Two rules, both load-bearing on this hardware:
            //  * no kernel ever dereferences peer USM. The exchange is a
            //    copy-engine memcpy between cards in one shared context, which
            //    is the only cross-card access the Arc driver tolerates.
            //  * the sum runs in shard order on every shard (k_sum_shards), so
            //    all shards hold bit-identical totals. The norms that follow
            //    are replicated, so any disagreement here would compound.
            void all_reduce(int64_t n, int64_t ld)
            {
                const int64_t ns = nshard_, H = cfg_->hidden_size;
                if (ns == 1)
                    return; // xf is already the whole sum
                const int64_t slot = block_ * H;         // per-shard slot stride
                const size_t bytes = size_t(n * H) * 4;  // live payload
                const auto t_ar_ = std::chrono::steady_clock::now();

                // Pack the live [H, n] block straight into this shard's own
                // slot: it is contiguous only when n == ld, and a strided
                // cross-card copy degenerates badly (see docs/gpu.md).
                // The pack events, so the transport can depend on them
                // DEVICE-side. Waiting here instead costs a host round trip per
                // all-reduce, and there are 104 of them per decode token: the
                // pattern measured 19.0 us with host syncs against 11.3 with
                // cross-queue dependencies, which is ~0.8 ms of a 38 ms step.
                std::vector<sycl::event> pk(static_cast<size_t>(ns));
                for (int64_t sh = 0; sh < ns; ++sh)
                {
                    Dev &d = shards_[size_t(sh)];
                    pk[size_t(sh)] = n == ld ? d.q.ext_oneapi_submit_barrier()
                                             : k_pack2d(d.q, d.xf, d.peer + sh * slot, H, n, ld);
                }
                if (prof_on_ || !p2p_)
                    for (int64_t sh = 0; sh < ns; ++sh)
                        shards_[size_t(sh)].q.wait();
                const auto tp = std::chrono::steady_clock::now();

                // Transport: direct card-to-card, concurrent by default, with
                // pinned-host staging available via MUSE_GPU_XFER=host. Both
                // land at ~27 GB/s, which is the PCIe link, so the choice is
                // about robustness rather than speed.
                std::vector<sycl::event> ev;
                if (p2p_)
                {
                    // PULL, not push: issued on the DESTINATION's queue, which
                    // is how both sibling repos do it.
                    //
                    // CONCURRENT, both legs in flight at once. This used to be
                    // serialized, because concurrent pulls were bimodal on this
                    // driver — the same 13.6 MB disjoint exchange measured
                    // 0.56 ms on one run and 639 ms on the next. Re-measured
                    // (200 reps at 1, 6, 13 and 26 MiB) that pathology is gone
                    // and concurrency is the *steadier* of the two:
                    //
                    //   13 MiB/leg   median   min     max
                    //   serialized   0.963   0.962   5.862 ms   28.3 GB/s
                    //   concurrent   0.551   0.551   0.555 ms   49.4 GB/s
                    //
                    // 1.75x, bit-for-bit the same bytes, and the outliers are
                    // now on the serialized path. It matters because the
                    // exchange is 33% of prefill: 104 all-reduces per block at
                    // 52 layers, 5.5 MB per token. MUSE_GPU_XFER=serial keeps
                    // the old behaviour for anyone whose driver disagrees.
                    for (int64_t r = 0; r < ns; ++r)
                        for (int64_t sh = 0; sh < ns; ++sh)
                            if (r != sh)
                            {
                                const float *src = shards_[size_t(sh)].peer + sh * slot;
                                float *dst = shards_[size_t(r)].peer + sh * slot;
                                // while KV is streaming in, take a place in the
                                // same line rather than fight it for the engine
                                Dev &to = shards_[size_t(r)];
                                auto e = (st_units_ ? *to.cq : to.q).submit(
                                    [&](sycl::handler &h) {
                                        // the source shard's pack, expressed as
                                        // a dependency rather than a host wait;
                                        // our own, because on the copy queue
                                        // nothing else says that the last sum is
                                        // done reading what this overwrites
                                        h.depends_on(pk[size_t(sh)]);
                                        if (st_units_)
                                            h.depends_on(pk[size_t(r)]);
                                        h.memcpy(dst, src, bytes);
                                    });
                                if (xfer_serial_)
                                    e.wait();
                                ev.push_back(e);
                            }
                    if (prof_on_)
                        for (int64_t sh = 0; sh < ns; ++sh)
                        {
                            shards_[size_t(sh)].q.wait();
                            if (st_units_)
                                ev[size_t(sh)].wait();
                        }
                }
                else
                {
                    for (int64_t sh = 0; sh < ns; ++sh)
                        ev.push_back(shards_[size_t(sh)].q.memcpy(
                            host_ring_ + sh * slot, shards_[size_t(sh)].peer + sh * slot, bytes));
                    for (auto &e : ev)
                        e.wait();
                    ev.clear();
                    for (int64_t sh = 0; sh < ns; ++sh)
                        for (int64_t r = 0; r < ns; ++r)
                            if (r != sh)
                                ev.push_back(shards_[size_t(r)].q.memcpy(
                                    shards_[size_t(r)].peer + sh * slot, host_ring_ + sh * slot,
                                    bytes));
                    for (auto &e : ev)
                        e.wait();
                }
                const auto tx = std::chrono::steady_clock::now();

                for (int64_t sh = 0; sh < ns; ++sh)
                {
                    Dev &d = shards_[size_t(sh)];
                    // Also wait for outgoing reads before the next GEMM can
                    // overwrite this shard's slot, without a host round trip.
                    k_sum_shards(d.q, d.peer, d.xf, ns, slot, H, n, ld, ev);
                }
                if (prof_on_)
                {
                    for (int64_t sh = 0; sh < ns; ++sh)
                        shards_[size_t(sh)].q.wait();
                    const auto te = std::chrono::steady_clock::now();
                    ar_pack_s_ += std::chrono::duration<double>(tp - t_ar_).count();
                    ar_xchg_s_ += std::chrono::duration<double>(tx - tp).count();
                    ar_sum_s_ += std::chrono::duration<double>(te - tx).count();
                    ar_bytes_ += double(bytes) * double(ns - 1) * double(ns);
                    ar_calls_++;
                }
            }

            // ----------------------------------------------------------- gemm
            //
            // Y[out, n] = W[out, in] * X[in, n], every operand dim-major with
            // leading dimension `block_`. See the header comment for why the
            // weight is the natural-layout operand rather than the transposed
            // one.
#if ORACLE_GPU_DNNL
            Dev::Prim make_prim(Dev &d, const dnnl::memory::desc &a_md,
                                const dnnl::memory::desc &b_md, const dnnl::memory::desc &c_md,
                                bool accumulate = false)
            {
                // Without this oneDNN is free to use atomic split-K reductions,
                // whose summation order varies between runs. The target's
                // shapes happened not to, but the drafter's did: speculative
                // decoding diverged run to run (accepted-per-round differing
                // from round 10 on) with everything else identical. Determinism
                // is a stated contract here, so it is set on every primitive
                // rather than relied upon per shape.
                dnnl::primitive_attr attr;
                attr.set_deterministic(true);
                if (accumulate)
                {
                    dnnl::post_ops po;
                    po.append_sum(1.0f);
                    attr.set_post_ops(po);
                }
                dnnl::matmul::primitive_desc pd(d.eng, a_md, b_md, c_md, attr);
                Dev::Prim p{dnnl::matmul(pd), dnnl::memory(a_md, d.eng, nullptr),
                            dnnl::memory(b_md, d.eng, nullptr),
                            dnnl::memory(c_md, d.eng, nullptr), {}};
                p.args = {{DNNL_ARG_SRC, p.a}, {DNNL_ARG_WEIGHTS, p.b}, {DNNL_ARG_DST, p.c}};
                return p;
            }

            // dnnl::memory is a handle with shared semantics, so the copies
            // sitting in `args` see the swapped pointers.
            void execute_prim(Dev &d, Dev::Prim &p, const void *W, const void *X, void *Y)
            {
                p.a.set_data_handle(const_cast<void *>(W));
                p.b.set_data_handle(const_cast<void *>(X));
                p.c.set_data_handle(Y);
                p.prim.execute(d.strm, p.args);
            }
#endif

            // `ldx`/`ldy` are REQUIRED, never defaulted. They used to default to
            // the allocated block, which silently desynchronized from the
            // per-block leading dimension the moment decode started collapsing
            // it to 1 — the GEMMs addressed a stride the rest of the kernels no
            // longer used, and decode produced a stuck token with no error.
            // Tier-aware. Q8_0 takes the hand-written GEMV at decode (where the
            // halved byte count is the whole point) and expands to bf16 for
            // prefill (where oneDNN's DPAS path is, and where oneDNN has no
            // grouped-scale entry to take instead).
            void gemm(int dev, const QW &w, const uint16_t *X, float *Y, int64_t n, int64_t in,
                      int64_t out, int64_t ldx, int64_t ldy)
            {
                Dev &d = shards_[size_t(dev)];
                if (w.q8())
                {
                    if (n == 1)
                    {
                        if (ldx != 1)
                        {
                            k_compact(d.q, X, d.pack, in, ldx);
                            X = d.pack;
                        }
                        auto ev = q8_blockdot_
                                      ? k_gemv_q8<true>(d.q, w.qs, w.d, X, Y, in, out, ldy)
                                      : k_gemv_q8<false>(d.q, w.qs, w.d, X, Y, in, out, ldy);
                        if (ktime_)
                        {
                            // KEEP the event, do not wait on it. Waiting here
                            // drains the pipeline after every GEMV, so the
                            // device timestamps then measure kernels that each
                            // start from an idle GPU — which reported 336 GB/s
                            // for a kernel that does 500 when the queue is
                            // allowed to run.
                            kt_ev_.push_back({ev, in, out});
                        }
                        return;
                    }
                    if (int64_t(out * in) > deq_cap_)
                        die("Q8 prefill scratch too small for a " + std::to_string(out) + "x" +
                            std::to_string(in) + " weight");
                    auto de = k_dequant_q8(d.q, w.qs, w.d, d.deq, in, out);
                    if (ktime_)
                    {
                        de.wait();
                        kt_deq_ns_ += int64_t(
                            de.get_profiling_info<sycl::info::event_profiling::command_end>() -
                            de.get_profiling_info<sycl::info::event_profiling::command_start>());
                        kt_deq_bytes_ += double(in) * double(out) * 3.03125; // 1 read + 2 written
                        const auto g0 = std::chrono::steady_clock::now();
                        gemm_bf16(dev, d.deq, X, Y, n, in, out, ldx, ldy);
                        d.q.wait();
                        kt_gemm_s_ += std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - g0).count();
                        kt_gemm_flop_ += 2.0 * double(in) * double(out) * double(n);
                        return;
                    }
                    gemm_bf16(dev, d.deq, X, Y, n, in, out, ldx, ldy);
                    return;
                }
                gemm_bf16(dev, w.w, X, Y, n, in, out, ldx, ldy);
            }

            void gemm_bf16(int dev, const uint16_t *W, const uint16_t *X, float *Y, int64_t n,
                           int64_t in, int64_t out, int64_t ldx, int64_t ldy)
            {
                Dev &d = shards_[size_t(dev)];
                // A one-column matmul ignores a nonzero B-handle offset on
                // oneDNN 3.11.2. Pack the last-token view of a prefill, but
                // decode already supplies a contiguous, offset-zero allocation.
                if (n == 1 && ldx != 1)
                {
                    k_compact(d.q, X, d.pack, in, ldx);
                    X = d.pack;
                    ldx = 1;
                }
#if ORACLE_GPU_DNNL
                if (!opt_.no_dnnl)
                {
                    const std::array<int64_t, 5> key{out, in, n, ldx, ldy};
                    auto it = d.prims.find(key);
                    if (it == d.prims.end())
                    {
                        using dt = dnnl::memory::data_type;
                        using dims = dnnl::memory::dims;
                        auto p = make_prim(d, {{out, in}, dt::bf16, dims{in, 1}},
                                           {{in, n}, dt::bf16, dims{ldx, 1}},
                                           {{out, n}, dt::f32, dims{ldy, 1}});
                        it = d.prims.emplace(key, std::move(p)).first;
                    }
                    execute_prim(d, it->second, W, X, Y);
                    return;
                }
#endif
                if (n == 1)
                    k_gemv1(d.q, W, X, Y, in, out, ldy);
                else
                    k_gemv(d.q, W, X, Y, n, in, out, ldx, ldy);
            }

#if ORACLE_GPU_DNNL
            // Batched matmul with explicit strides. Dims and strides are
            // {batch, rows, cols} triples.
            void bmm(int sh, const void *A, dnnl::memory::data_type ta,
                     const std::array<int64_t, 3> &ad, const std::array<int64_t, 3> &as,
                     const void *B, dnnl::memory::data_type tb,
                     const std::array<int64_t, 3> &bd, const std::array<int64_t, 3> &bs, void *C,
                     const std::array<int64_t, 3> &cd, const std::array<int64_t, 3> &cs,
                     bool accumulate)
            {
                Dev &d = shards_[size_t(sh)];
                const std::array<int64_t, 18> key{
                    ad[0], ad[1], ad[2], bd[0], bd[1], bd[2],
                    as[0], as[1], as[2], bs[0], bs[1], bs[2], cs[0], cs[1], cs[2],
                    int64_t(ta), int64_t(tb), int64_t(accumulate)};
                auto it = d.bprims.find(key);
                if (it == d.bprims.end())
                {
                    using dims = dnnl::memory::dims;
                    auto p = make_prim(d, {{ad[0], ad[1], ad[2]}, ta, dims{as[0], as[1], as[2]}},
                                       {{bd[0], bd[1], bd[2]}, tb, dims{bs[0], bs[1], bs[2]}},
                                       {{cd[0], cd[1], cd[2]}, dnnl::memory::data_type::f32,
                                        dims{cs[0], cs[1], cs[2]}}, accumulate);
                    it = d.bprims.emplace(key, std::move(p)).first;
                }
                execute_prim(d, it->second, A, B, C);
            }

            // Y[rows, out] = X[rows, in] . W[out, in]^T, everything row-major.
            // The drafter's shapes are small (16 rows), so the layout that
            // matches the reference beats the one tuned for 2048-token GEMMs.
            // Tier-aware overload, for the one row-major call that reaches a
            // tier-carrying weight: the drafter heads through the TARGET's
            // lm_head. The drafter's and the tower's own weights stay bf16.
            void gemm_rm(int sh, const QW &w, const uint16_t *X, float *Y, int64_t rows,
                         int64_t in, int64_t out)
            {
                if (!w.q8())
                {
                    gemm_rm(sh, w.w, X, Y, rows, in, out);
                    return;
                }
                Dev &d = shards_[size_t(sh)];
                if (w.vnni)
                {
                    if (rows > 2 * TM)
                        die("VNNI Q8 weights are for the <=16-row path only");
                    k_quant_act(d.q, X, d.aq, d.ad, 2 * TM, in);
                    k_gemm_q8_dpas(d.q, w.qs, w.d, d.aq, d.ad, Y, rows, 2 * TM, in, out);
                    return;
                }
                if (rows <= q8_smallm_)
                {
                    // reads the weight once instead of expanding it
                    k_gemm_q8_smallm<16, 16, 256>(d.q, w.qs, w.d, X, Y, rows, in, out);
                    return;
                }
                if (int64_t(out * in) > deq_cap_)
                    die("Q8 scratch too small for a " + std::to_string(out) + "x" +
                        std::to_string(in) + " weight");
                k_dequant_q8(d.q, w.qs, w.d, d.deq, in, out);
                gemm_rm(sh, d.deq, X, Y, rows, in, out);
            }

            void gemm_rm(int sh, const uint16_t *W, const uint16_t *X, float *Y, int64_t rows,
                         int64_t in, int64_t out)
            {
                using dt = dnnl::memory::data_type;
                bmm(sh, X, dt::bf16, {1, rows, in}, {rows * in, in, 1}, W, dt::bf16,
                    {1, in, out}, {in * out, 1, in}, Y, {1, rows, out}, {rows * out, out, 1},
                    false);
            }
#endif

            // All-reduce over a contiguous per-shard buffer of `count` floats,
            // chunked through the existing exchange slots so the context
            // projection (which is n*H and grows with the prompt) does not need
            // a staging buffer of its own.
            template <class F> void all_reduce_buf(int64_t count, F get)
            {
                const int64_t ns = nshard_;
                if (ns == 1)
                    return;
                const int64_t slot = block_ * cfg_->hidden_size;
                for (int64_t off = 0; off < count; off += slot)
                {
                    const int64_t m = std::min(slot, count - off);
                    for (int64_t sh = 0; sh < ns; ++sh)
                        shards_[size_t(sh)].q.memcpy(shards_[size_t(sh)].peer + sh * slot,
                                                     get(int(sh)) + off, size_t(m) * 4);
                    for (int64_t sh = 0; sh < ns; ++sh)
                        shards_[size_t(sh)].q.wait();
                    for (int64_t r = 0; r < ns; ++r)
                        for (int64_t sh = 0; sh < ns; ++sh)
                            if (r != sh)
                                shards_[size_t(r)]
                                    .q.memcpy(shards_[size_t(r)].peer + sh * slot,
                                              shards_[size_t(sh)].peer + sh * slot, size_t(m) * 4)
                                    .wait();
                    for (int64_t sh = 0; sh < ns; ++sh)
                        k_sum_flat(shards_[size_t(sh)].q, shards_[size_t(sh)].peer,
                                   get(int(sh)) + off, ns, slot, m);
                }
            }

            // Round a variable row count up to a power-of-two bucket.
            //
            // oneDNN JITs a primitive per shape, and the drafter's context
            // length grows by a few tokens every speculative round -- so every
            // round was a fresh JIT, which cost more than the entire model
            // forward it was serving (539-990 ms per round against a ~68 ms
            // target forward). Bucketing collapses that to ~log2(max_seq)
            // distinct shapes, all cached after the first use.
            //
            // The extra rows are computed and thrown away. That is free of
            // consequence: every output row of a GEMM is independent, the KV
            // rows past the live length are never read back, and the context
            // rows past `n` are never copied forward.
            static int64_t row_bucket(int64_t n, int64_t cap)
            {
                int64_t b = 64;
                while (b < n)
                    b <<= 1;
                return std::min(b, cap);
            }

            // A compact verify block and one extra width per octave keep
            // oneDNN's shape set bounded without padding 1536 tokens to 2048.
            static int64_t prefill_bucket(int64_t n, int64_t cap)
            {
                if (n == 1)
                    return 1;
                if (n <= 16)
                    return std::min<int64_t>(16, cap);
                int64_t b = 64;
                while (b < n)
                {
                    if (b >= 128 && n <= b + b / 2)
                        return std::min(b + b / 2, cap);
                    b *= 2;
                }
                return std::min(b, cap);
            }

            // Greedy speculative decoding.
            //
            // Per round: one drafter forward proposes block_size-1 tokens, then
            // ONE target forward over [bonus ++ candidates] verifies them all
            // at once. The acceptance rule is HF's ordinary assisted-decoding
            // one -- compare the target's argmax at each verified position with
            // the candidate, stop at the first mismatch, and take the target's
            // own argmax there as the next bonus token. So a round always
            // yields at least one token, and at most block_size.
            //
            // Unlike the oracle's loop, which re-runs the whole target forward
            // over the full candidate sequence each round, this keeps the KV
            // cache and forwards only the new rows. Rolling back after a
            // partial accept is just `len_`: the rejected positions get
            // overwritten by the next round's block.
            SpecResult spec_decode(const std::vector<int64_t> &prompt, int64_t anchor,
                                   int64_t rounds) override
            {
                if (dlayers_.empty())
                    die("spec_decode() before bind_drafter()");
                const int64_t V = cfg_->vocab_size, B = dcfg_.block_size;
                SpecResult out;
                std::vector<int64_t> seq = prompt;
                std::vector<float> lg(static_cast<size_t>(B * V));
                int64_t bonus = anchor;

                const auto t0 = std::chrono::steady_clock::now();
                for (int64_t r = 0; r < rounds; ++r)
                {
                    const int64_t n_ctx = int64_t(seq.size());
                    const auto td0 = std::chrono::steady_clock::now();
                    DraftResult d = draft(n_ctx, bonus, n_ctx);
                    for (auto &sh : shards_)
                        sh.q.wait();
                    const auto td1 = std::chrono::steady_clock::now();
                    out.draft_s += std::chrono::duration<double>(td1 - td0).count();

                    // the block the target verifies: the bonus token, then the
                    // drafter's proposals
                    std::vector<int64_t> blk;
                    blk.push_back(bonus);
                    blk.insert(blk.end(), d.tokens.begin(), d.tokens.end());

                    len_ = n_ctx; // roll the cache back to the accepted prefix
                    const auto tv0 = std::chrono::steady_clock::now();
                    forward_block(blk.data(), n_ctx, int64_t(blk.size()), nullptr, lg.data());
                    out.verify_s +=
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0)
                            .count();

                    auto argmax_row = [&](int64_t row) {
                        const float *p = &lg[size_t(row * V)];
                        int64_t best = 0;
                        for (int64_t v = 1; v < V; ++v)
                            if (p[v] > p[best])
                                best = v;
                        return best;
                    };
                    // row i of the block predicts the token at position i+1, so
                    // candidate j is checked against row j's argmax
                    int64_t m = 0;
                    while (m < int64_t(d.tokens.size()) && argmax_row(m) == d.tokens[size_t(m)])
                        ++m;

                    seq.push_back(bonus);
                    out.tokens.push_back(bonus);
                    for (int64_t i = 0; i < m; ++i)
                    {
                        seq.push_back(d.tokens[size_t(i)]);
                        out.tokens.push_back(d.tokens[size_t(i)]);
                    }
                    bonus = argmax_row(m);
                    len_ = int64_t(seq.size());
                    out.drafted += int64_t(d.tokens.size());
                    out.accepted += m;
                    out.per_round.push_back(int(m));
                    ++out.rounds;
                }
                out.tokens.push_back(bonus);
                out.seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                return out;
            }

            // ============================================================ vision
            //
            // The tower is 50 layers of ViT at hidden 1536 and runs once per
            // image; on CPU that is seconds, which is why it is worth moving.
            //
            // Everything that is an INDEX rather than an arithmetic result is
            // computed on the host by the already-gated code in vision.hpp --
            // the window permutation, the cu_seqlens segment bounds, the
            // bilinear position taps, the 2-D rope table, the pixel-shuffle
            // source map. Those are the parts with the fiddly conventions (the
            // w/h flip and +1, the [fw|fh|fw|fh] frequency layout, the
            // channel-major merge), and reimplementing them on the device would
            // be reimplementing the traps.
            void bind_vision(const vision::Config &vc, const vision::Weights &vw,
                             int64_t max_patches) override
            {
                vcfg_ = vc;
                vmaxn_ = max_patches;
                const int64_t ns = nshard_, H = vc.hidden_size, I = vc.intermediate_size;
                const int64_t Hs = H / ns, Is = I / ns;
                const int64_t P = vc.projector_hidden_size, OH = vc.out_hidden_size;
                const int64_t TH = cfg_->hidden_size;
                if (H % ns || I % ns || vc.num_attention_heads % ns)
                    die("vision tower does not split " + std::to_string(ns) + " ways");
                auto bf = [](const st::Tensor &t) { return muse::bf16::as_bf16(t); };

                vpatch_.assign(size_t(ns), nullptr);
                vpos_.assign(size_t(ns), nullptr);
                vlnpre_w_.assign(size_t(ns), nullptr);
                vlnpre_b_.assign(size_t(ns), nullptr);
                vlnpost_w_.assign(size_t(ns), nullptr);
                vlnpost_b_.assign(size_t(ns), nullptr);
                vad1_.assign(size_t(ns), nullptr);
                vad2_.assign(size_t(ns), nullptr);
                vproj_.assign(size_t(ns), nullptr);
                for (int64_t sh = 0; sh < ns; ++sh)
                {
                    const int d = int(sh);
                    vpatch_[size_t(sh)] = up(d, bf(*vw.patch_embed), size_t(H * vc.patch_dim()));
                    vpos_[size_t(sh)] = up(d, bf(*vw.pos_table),
                                           size_t(vc.pos_emb_height * vc.pos_emb_width * H));
                    vlnpre_w_[size_t(sh)] = up(d, bf(*vw.ln_pre_w), size_t(H));
                    vlnpre_b_[size_t(sh)] = up(d, bf(*vw.ln_pre_b), size_t(H));
                    vlnpost_w_[size_t(sh)] = up(d, bf(*vw.ln_post_w), size_t(H));
                    vlnpost_b_[size_t(sh)] = up(d, bf(*vw.ln_post_b), size_t(H));
                    vad1_[size_t(sh)] = up(d, bf(*vw.adapter_fc1), size_t(P * OH));
                    vad2_[size_t(sh)] = up(d, bf(*vw.adapter_fc2), size_t(P * P));
                    vproj_[size_t(sh)] = up(d, bf(*vw.projection), size_t(TH * P));
                }

                vlayers_.resize(size_t(vc.num_hidden_layers));
                for (int64_t li = 0; li < vc.num_hidden_layers; ++li)
                {
                    const auto &t = vw.layers[size_t(li)];
                    VLayer &g = vlayers_[size_t(li)];
                    for (auto *arr : {&g.n1w, &g.n1b, &g.n2w, &g.n2b, &g.qw, &g.kw, &g.vw,
                                      &g.fc1w, &g.qb, &g.kb, &g.vb, &g.fc1b, &g.ow, &g.fc2w,
                                      &g.ob, &g.fc2b})
                        arr->assign(size_t(ns), nullptr);
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        const int d = int(sh);
                        const size_t k = size_t(sh);
                        g.n1w[k] = up(d, bf(*t.norm1_w), size_t(H));
                        g.n1b[k] = up(d, bf(*t.norm1_b), size_t(H));
                        g.n2w[k] = up(d, bf(*t.norm2_w), size_t(H));
                        g.n2b[k] = up(d, bf(*t.norm2_b), size_t(H));
                        g.qw[k] = up(d, bf(*t.q_w) + sh * Hs * H, size_t(Hs * H));
                        g.kw[k] = up(d, bf(*t.k_w) + sh * Hs * H, size_t(Hs * H));
                        g.vw[k] = up(d, bf(*t.v_w) + sh * Hs * H, size_t(Hs * H));
                        g.qb[k] = up(d, bf(*t.q_b) + sh * Hs, size_t(Hs));
                        g.kb[k] = up(d, bf(*t.k_b) + sh * Hs, size_t(Hs));
                        g.vb[k] = up(d, bf(*t.v_b) + sh * Hs, size_t(Hs));
                        g.fc1w[k] = up(d, bf(*t.fc1_w) + sh * Is * H, size_t(Is * H));
                        g.fc1b[k] = up(d, bf(*t.fc1_b) + sh * Is, size_t(Is));
                        g.ow[k] = up_cols(d, bf(*t.o_w), H, H, sh * Hs, Hs);
                        g.fc2w[k] = up_cols(d, bf(*t.fc2_w), H, I, sh * Is, Is);
                        g.ob[k] = up(d, bf(*t.o_b), size_t(H));
                        g.fc2b[k] = up(d, bf(*t.fc2_b), size_t(H));
                    }
                }
                stage_.clear();
                stage_.shrink_to_fit();

                const int64_t N = vmaxn_, D = vc.head_dim(), mu = vc.merge_unit();
                vbuf_.assign(size_t(ns), {});
                for (int64_t sh = 0; sh < ns; ++sh)
                {
                    const int d = int(sh);
                    VBuf &b = vbuf_[size_t(sh)];
                    b.x = dalloc<float>(d, size_t(N * H));
                    b.h = dalloc<float>(d, size_t(N * H));
                    b.xn = dalloc<float>(d, size_t(N * H));
                    b.mix = dalloc<float>(d, size_t(N * H));
                    b.Q = dalloc<float>(d, size_t(N * Hs));
                    b.K = dalloc<float>(d, size_t(N * Hs));
                    b.V = dalloc<float>(d, size_t(N * Hs));
                    b.O = dalloc<float>(d, size_t(N * Hs));
                    b.F1 = dalloc<float>(d, size_t(N * Is));
                    b.bstage = dalloc<uint16_t>(d, size_t(N * std::max({H, Is, vc.patch_dim(),
                                                                       OH, P})));
                    b.cosv = dalloc<float>(d, size_t(N * D));
                    b.sinv = dalloc<float>(d, size_t(N * D));
                    b.widx = dalloc<int32_t>(d, size_t(N));
                    b.seg = dalloc<int32_t>(d, size_t(N));
                    b.cuw = dalloc<int32_t>(d, size_t(N + 2));
                    b.cuf = dalloc<int32_t>(d, size_t(N + 2));
                    b.segf = dalloc<int32_t>(d, size_t(N));
                    b.posidx = dalloc<int32_t>(d, size_t(N * 4));
                    b.poswgt = dalloc<float>(d, size_t(N * 4));
                    b.shuf = dalloc<vision::ShuffleEntry>(d, size_t(N));
                    b.pix = dalloc<uint16_t>(d, size_t(N * vc.patch_dim()));
                    b.merged = dalloc<float>(d, size_t((N / mu + 1) * OH));
                    b.a1 = dalloc<float>(d, size_t((N / mu + 1) * P));
                    b.a2 = dalloc<float>(d, size_t((N / mu + 1) * P));
                    b.out = dalloc<float>(d, size_t((N / mu + 1) * TH));
                    b.sc = dalloc<float>(d, size_t(N * (vc.num_attention_heads / ns) *
                                                   vseg_cap_));
                    shards_[size_t(sh)].q.wait();
                }
                if (opt_.verbose)
                    std::fprintf(stderr, "[gpu] vision tower: %lld layers, up to %lld patches\n",
                                 (long long)vc.num_hidden_layers, (long long)N);
            }

            std::vector<float> vision_features(const double *pixels,
                                               const std::vector<vision::Grid> &grids) override
            {
                const vision::Config &vc = vcfg_;
                const int64_t ns = nshard_, H = vc.hidden_size, I = vc.intermediate_size;
                const int64_t Hs = H / ns, Is = I / ns, D = vc.head_dim();
                const int64_t nh = vc.num_attention_heads, nhs = nh / ns, mu = vc.merge_unit();
                const int64_t P = vc.projector_hidden_size, OH = vc.out_hidden_size;
                const int64_t TH = cfg_->hidden_size;
                if (vlayers_.empty())
                    die("vision_features() before bind_vision()");
                int64_t N = 0;
                for (const auto &g : grids)
                {
                    vc.merged_rows(g);
                    N += g.tokens();
                }
                if (N > vmaxn_)
                    die("image needs " + std::to_string(N) + " patches, tower was bound for " +
                        std::to_string(vmaxn_));

                // ---- host-side index work, from the gated CPU implementation
                std::vector<int64_t> widx, wcu;
                vision::window_index(vc, grids, widx, wcu);
                const std::vector<int64_t> fcu = vision::full_cu_seqlens(grids);
                std::vector<std::array<int64_t, 4>> pidx;
                std::vector<std::array<double, 4>> pwgt;
                vision::pos_taps(vc, grids, pidx, pwgt);
                std::vector<int64_t> wid, hid;
                vision::position_ids(grids, wid, hid);

                auto seg_of = [&](const std::vector<int64_t> &cu) {
                    std::vector<int32_t> v(static_cast<size_t>(N), 0);
                    for (size_t si = 0; si + 1 < cu.size(); ++si)
                        for (int64_t i = cu[si]; i < cu[si + 1]; ++i)
                            v[size_t(i)] = int32_t(si);
                    return v;
                };
                const std::vector<int32_t> segw = seg_of(wcu), segf = seg_of(fcu);
                int64_t maxseg = 0;
                for (const std::vector<int64_t> *cu : {(const std::vector<int64_t> *)&wcu,
                                                       (const std::vector<int64_t> *)&fcu})
                    for (size_t si = 0; si + 1 < cu->size(); ++si)
                        maxseg = std::max(maxseg, (*cu)[si + 1] - (*cu)[si]);
                if (maxseg > vseg_cap_)
                    die("attention segment of " + std::to_string(maxseg) +
                        " exceeds the tower's scratch (" + std::to_string(vseg_cap_) + ")");

                // 2-D rope, built exactly as the twin builds it
                const int64_t sd = vc.spatial_dim();
                std::vector<float> cosv(static_cast<size_t>(N * D)),
                    sinv(static_cast<size_t>(N * D));
                {
                    std::vector<float> inv32(static_cast<size_t>(sd / 2));
                    for (int64_t j = 0; j < sd / 2; ++j)
                        inv32[size_t(j)] = 1.0f / float(fmath::pow(double(float(vc.rope_theta)),
                                                                   double(float(2 * j) /
                                                                          float(sd))));
                    for (int64_t t = 0; t < N; ++t)
                    {
                        const int64_t src = widx[size_t(t)];
                        const float pw = float(wid[size_t(src)]), ph = float(hid[size_t(src)]);
                        for (int64_t j = 0; j < D; ++j)
                        {
                            const int64_t qd = j / (sd / 2), r = j % (sd / 2);
                            const float pp = (qd == 0 || qd == 2) ? pw : ph;
                            const double ang = double(pp * inv32[size_t(r)]);
                            cosv[size_t(t * D + j)] = bf16_rt(float(fmath::cos(ang)));
                            sinv[size_t(t * D + j)] = bf16_rt(float(fmath::sin(ang)));
                        }
                    }
                }

                // pixel-shuffle source map and the window permutation
                const auto shuf = vision::shuffle_map(vc, grids);
                const int64_t M = int64_t(shuf.size()) / mu;

                std::vector<int32_t> w32(widx.begin(), widx.end());
                std::vector<int32_t> cuw32(wcu.begin(), wcu.end()),
                    cuf32(fcu.begin(), fcu.end());
                std::vector<int32_t> pi(static_cast<size_t>(N * 4));
                std::vector<float> pwf(static_cast<size_t>(N * 4));
                for (int64_t t = 0; t < N; ++t)
                    for (int k = 0; k < 4; ++k)
                    {
                        pi[size_t(t * 4 + k)] = int32_t(pidx[size_t(t)][size_t(k)]);
                        pwf[size_t(t * 4 + k)] = float(pwgt[size_t(t)][size_t(k)]);
                    }
                std::vector<uint16_t> pxb(static_cast<size_t>(N * vc.patch_dim()));
                for (size_t i = 0; i < pxb.size(); ++i)
                    pxb[i] = muse::bf16::f32_to_bf16(float(pixels[i]));

                for (int64_t sh = 0; sh < ns; ++sh)
                {
                    Dev &d = shards_[size_t(sh)];
                    VBuf &b = vbuf_[size_t(sh)];
                    d.q.memcpy(b.pix, pxb.data(), pxb.size() * 2);
                    d.q.memcpy(b.widx, w32.data(), w32.size() * 4);
                    d.q.memcpy(b.cuw, cuw32.data(), cuw32.size() * 4);
                    d.q.memcpy(b.cuf, cuf32.data(), cuf32.size() * 4);
                    d.q.memcpy(b.seg, segw.data(), segw.size() * 4);
                    d.q.memcpy(b.segf, segf.data(), segf.size() * 4);
                    d.q.memcpy(b.posidx, pi.data(), pi.size() * 4);
                    d.q.memcpy(b.poswgt, pwf.data(), pwf.size() * 4);
                    d.q.memcpy(b.cosv, cosv.data(), cosv.size() * 4);
                    d.q.memcpy(b.sinv, sinv.data(), sinv.size() * 4);
                    d.q.memcpy(b.shuf, shuf.data(), shuf.size() * sizeof(vision::ShuffleEntry));
                    d.q.wait();

                    // patch embed (no bias) + bilinear position table, ln_pre,
                    // then the window permutation
                    gemm_rm(int(sh), vpatch_[size_t(sh)], b.pix, b.x, N, vc.patch_dim(), H);
                    k_pos_add(d.q, b.x, vpos_[size_t(sh)], b.posidx, b.poswgt, N, H);
                    k_layernorm(d.q, b.x, vlnpre_w_[size_t(sh)], vlnpre_b_[size_t(sh)], b.x, N,
                                H, vc.layer_norm_eps);
                    k_gather_rows(d.q, b.x, b.h, b.widx, N, H);
                }

                const float scaling = float(1.0 / std::sqrt(double(D)));
                for (int64_t li = 0; li < vc.num_hidden_layers; ++li)
                {
                    const VLayer &l = vlayers_[size_t(li)];
                    const bool win = vc.layer_is_window(li);
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        VBuf &b = vbuf_[size_t(sh)];
                        k_layernorm(d.q, b.h, l.n1w[size_t(sh)], l.n1b[size_t(sh)], b.xn, N, H,
                                    vc.layer_norm_eps);
                        k_round(d.q, b.xn, b.bstage, N * H);
                        gemm_rm(int(sh), l.qw[size_t(sh)], b.bstage, b.Q, N, H, Hs);
                        gemm_rm(int(sh), l.kw[size_t(sh)], b.bstage, b.K, N, H, Hs);
                        gemm_rm(int(sh), l.vw[size_t(sh)], b.bstage, b.V, N, H, Hs);
                        k_bias(d.q, b.Q, l.qb[size_t(sh)], N, Hs);
                        k_bias(d.q, b.K, l.kb[size_t(sh)], N, Hs);
                        k_bias(d.q, b.V, l.vb[size_t(sh)], N, Hs);
                        k_vrope(d.q, b.Q, b.K, b.cosv, b.sinv, N, nhs, D, Hs);
                        k_vattn(d.q, b.Q, b.K, b.V, b.O, b.sc, win ? b.seg : b.segf,
                                win ? b.cuw : b.cuf, N, nhs, D, Hs, vseg_cap_, scaling);
                        k_round(d.q, b.O, b.bstage, N * Hs);
                        gemm_rm(int(sh), l.ow[size_t(sh)], b.bstage, b.mix, N, Hs, H);
                    }
                    all_reduce_buf(N * H, [&](int sh) { return vbuf_[size_t(sh)].mix; });
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        VBuf &b = vbuf_[size_t(sh)];
                        // bias AFTER the all-reduce: per shard it would land
                        // `nshard` times
                        k_bias(d.q, b.mix, l.ob[size_t(sh)], N, H);
                        k_dresid(d.q, b.h, b.mix, N * H);
                        k_layernorm(d.q, b.h, l.n2w[size_t(sh)], l.n2b[size_t(sh)], b.xn, N, H,
                                    vc.layer_norm_eps);
                        k_round(d.q, b.xn, b.bstage, N * H);
                        gemm_rm(int(sh), l.fc1w[size_t(sh)], b.bstage, b.F1, N, H, Is);
                        k_bias(d.q, b.F1, l.fc1b[size_t(sh)], N, Is);
                        k_gelu(d.q, b.F1, N * Is);
                        k_round(d.q, b.F1, b.bstage, N * Is);
                        gemm_rm(int(sh), l.fc2w[size_t(sh)], b.bstage, b.mix, N, Is, H);
                    }
                    all_reduce_buf(N * H, [&](int sh) { return vbuf_[size_t(sh)].mix; });
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        VBuf &b = vbuf_[size_t(sh)];
                        k_bias(d.q, b.mix, l.fc2b[size_t(sh)], N, H);
                        k_dresid(d.q, b.h, b.mix, N * H);
                    }
                }

                // undo the window permutation, ln_post, pixel shuffle, adapter,
                // projection, then the SAME weight-less RMSNorm the text
                // embedding uses -- which is what puts both on one scale
                std::vector<float> feats(static_cast<size_t>(M * TH));
                for (int64_t sh = 0; sh < ns; ++sh)
                {
                    Dev &d = shards_[size_t(sh)];
                    VBuf &b = vbuf_[size_t(sh)];
                    k_scatter_rows(d.q, b.h, b.x, b.widx, N, H);
                    k_layernorm(d.q, b.x, vlnpost_w_[size_t(sh)], vlnpost_b_[size_t(sh)], b.x, N,
                                H, vc.layer_norm_eps);
                    k_pixel_shuffle(d.q, b.x, b.merged, b.shuf, M, H, mu);
                    k_round(d.q, b.merged, b.bstage, M * OH);
                    gemm_rm(int(sh), vad1_[size_t(sh)], b.bstage, b.a1, M, OH, P);
                    k_gelu(d.q, b.a1, M * P);
                    k_round(d.q, b.a1, b.bstage, M * P);
                    gemm_rm(int(sh), vad2_[size_t(sh)], b.bstage, b.a2, M, P, P);
                    k_gelu(d.q, b.a2, M * P);
                    k_round(d.q, b.a2, b.bstage, M * P);
                    gemm_rm(int(sh), vproj_[size_t(sh)], b.bstage, b.out, M, P, TH);
                    k_dnorm_wl(d.q, b.out, b.out, M, TH, cfg_->rms_norm_eps);
                }
                shards_[0].q.memcpy(feats.data(), vbuf_[0].out, feats.size() * 4).wait();
                return feats;
            }

            // features are scattered AFTER the embedding norm, which is where
            // the reference puts them
            void set_vision_embeds(const std::vector<float> &feats,
                                   const std::vector<int64_t> &positions) override
            {
                vfeat_ = feats;
                vpos_at_ = positions;
            }

            // ============================================================ DFlash
            //
            // The block-diffusion drafter. One forward per round over
            // `block_size` rows -- an anchor plus block_size-1 MASK tokens --
            // attending BIDIRECTIONALLY within a sliding window, against a
            // context projected from the target's hidden states at
            // `target_layer_ids`. A round proposes block_size-1 tokens (row 0
            // is the anchor's own position and is dropped) through the target's
            // BARE lm_head: no output multiplier, no softcap.
            //
            // Activations here are row-major [rows, dim], not the target's
            // dim-major: the block is 16 rows and the shapes are small, so the
            // layout that reads like the reference is worth more than the one
            // that suits a 2048-token GEMM.
            void bind_drafter(const dflash::Config &dc, const dflash::Weights &dw) override
            {
                dcfg_ = dc;
                // the drafter's tier is independent of the target's
                const bool save = q8_;
                q8_ = q8_asst_;
                struct Restore
                {
                    bool *p, v;
                    ~Restore() { *p = v; }
                } restore{&q8_, save};
                if (dc.block_size > spec_block_)
                    die("EngineOptions::spec_block (" + std::to_string(spec_block_) +
                        ") is smaller than the drafter's block_size (" +
                        std::to_string(dc.block_size) + ")");
                const int64_t ns = nshard_, H = dc.hidden_size, I = dc.intermediate_size;
                const int64_t QD = dc.q_dim(), KD = dc.kv_dim(), D = dc.head_dim;
                const int64_t taps = int64_t(dc.target_layer_ids.size());
                if (H != cfg_->hidden_size || (dc.selector_rank && dc.vocab_size != cfg_->vocab_size))
                    die("drafter/target hidden or vocabulary size mismatch");
                if (dc.mask_token_id < 0 || dc.mask_token_id >= cfg_->vocab_size)
                    die("drafter mask token outside target vocabulary");
                if (dc.selector_top_k > DRAFT_TILE || dc.block_size >= max_seq_)
                    die("drafter selector or block exceeds engine capacity");
                if (dc.num_attention_heads % ns || I % ns || H % ns)
                    die("drafter does not split " + std::to_string(ns) + " ways");
                const int64_t QDs = QD / ns, Is = I / ns, Hs = H / ns;
                auto bf = [](const st::Tensor &t) { return muse::bf16::as_bf16(t); };
                draft_cap_ = dc.sliding_window > 0 ? std::min(dc.sliding_window, tap_cap_) : tap_cap_;
                dselector_ = dw.selector;
                if (dc.selector_rank)
                    selector_proj_ = up(0, bf(*dw.selector.projection), size_t(dc.selector_rank * H));

                // encoder.fc is [H, taps*H]: instead of concatenating the taps
                // into an [n, taps*H] buffer (which is n*taps*H floats and
                // blows up with context), keep it as `taps` separate [H, H]
                // blocks and accumulate. Each block is col-sharded on its input
                // so the shards produce partial ctx and all-reduce once.
                enc_.assign(size_t(ns), {});
                for (int64_t sh = 0; sh < ns; ++sh)
                {
                    enc_[size_t(sh)].resize(size_t(taps));
                    for (int64_t k = 0; k < taps; ++k)
                        enc_[size_t(sh)][size_t(k)] =
                            up_cols(int(sh), bf(*dw.enc_fc), H, taps * H, k * H + sh * Hs, Hs);
                }
                enc_norm_.assign(size_t(ns), nullptr);
                dfinal_norm_.assign(size_t(ns), nullptr);
                for (int64_t sh = 0; sh < ns; ++sh)
                {
                    enc_norm_[size_t(sh)] = up(int(sh), bf(*dw.enc_norm), size_t(H));
                    dfinal_norm_[size_t(sh)] = up(int(sh), bf(*dw.final_norm), size_t(H));
                }

                dlayers_.resize(size_t(dc.num_hidden_layers));
                for (int64_t li = 0; li < dc.num_hidden_layers; ++li)
                {
                    const auto &t = dw.layers[size_t(li)];
                    DLayer &g = dlayers_[size_t(li)];
                    g.attention_conv.resize(size_t(ns));
                    g.mlp_conv.resize(size_t(ns));
                    for (auto *arr : {&g.input_ln, &g.post_attn_ln, &g.q_norm, &g.k_norm})
                        arr->assign(size_t(ns), nullptr);
                    for (auto *arr : {&g.k, &g.v, &g.q, &g.mlp_gate, &g.mlp_up, &g.o,
                                      &g.mlp_down})
                        arr->assign(size_t(ns), QW{});
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        const int d = int(sh);
                        const size_t k = size_t(sh);
                        if (dc.sliding_window > 0)
                        {
                            g.cached_k.push_back(dalloc<float>(d, size_t(draft_cap_ * KD)));
                            g.cached_v.push_back(dalloc<float>(d, size_t(draft_cap_ * KD)));
                        }
                        g.input_ln[k] = up(d, bf(*t.input_ln), size_t(H));
                        g.post_attn_ln[k] = up(d, bf(*t.post_attn_ln), size_t(H));
                        g.q_norm[k] = up(d, bf(*t.q_norm), size_t(D));
                        g.k_norm[k] = up(d, bf(*t.k_norm), size_t(D));
                        if (dc.conv_kernel_size)
                        {
                            auto upload_conv = [&](const dflash::Conv &cv) {
                                return DConv{up(d, bf(*cv.base), size_t(2 * dc.conv_kernel_size * H)),
                                             up(d, bf(*cv.projection), size_t(dc.conv_width() * H))};
                            };
                            g.attention_conv[k] = upload_conv(t.attention_conv);
                            g.mlp_conv[k] = upload_conv(t.mlp_conv);
                        }
                        // k/v stay BF16 even in the Q8 drafter tier: they are
                        // the only drafter GEMMs whose row count is the context
                        // length rather than the block, so they cannot use the
                        // int8 DPAS path, and quantizing them would mean
                        // carrying a second weight layout for 64 MB of saving.
                        const bool sv = q8_;
                        q8_ = false;
                        g.k[k] = up_w(d, bf(*t.k_proj), KD, H);
                        g.v[k] = up_w(d, bf(*t.v_proj), KD, H);
                        q8_ = sv;
                        if (q8_)
                        {
                            g.q[k] = up_w_vnni(d, bf(*t.q_proj) + sh * QDs * H, QDs, H);
                            g.mlp_gate[k] = up_w_vnni(d, bf(*t.mlp_gate) + sh * Is * H, Is, H);
                            g.mlp_up[k] = up_w_vnni(d, bf(*t.mlp_up) + sh * Is * H, Is, H);
                            g.o[k] = up_cols_w_vnni(d, bf(*t.o_proj), H, QD, sh * QDs, QDs);
                            g.mlp_down[k] = up_cols_w_vnni(d, bf(*t.mlp_down), H, I, sh * Is, Is);
                        }
                        else
                        {
                            g.q[k] = up_w(d, bf(*t.q_proj) + sh * QDs * H, QDs, H);
                            g.mlp_gate[k] = up_w(d, bf(*t.mlp_gate) + sh * Is * H, Is, H);
                            g.mlp_up[k] = up_w(d, bf(*t.mlp_up) + sh * Is * H, Is, H);
                            g.o[k] = up_cols_w(d, bf(*t.o_proj), H, QD, sh * QDs, QDs);
                            g.mlp_down[k] = up_cols_w(d, bf(*t.mlp_down), H, I, sh * Is, Is);
                        }
                    }
                }
                stage_.clear();
                stage_.shrink_to_fit();

                // rope over the whole [context ++ block] range, built by the
                // oracle's own table builder so drafter and target cannot drift
                if (D != cfg_->head_dim || dc.rope_theta != cfg_->rope_theta)
                {
                    muse::Config rc;
                    rc.head_dim = dc.head_dim;
                    rc.rope_theta = dc.rope_theta;
                    rc.max_position_embeddings = dc.max_position_embeddings;
                    build_rope(drope_, rc, draft_cap_ + dc.block_size);
                }
                const int64_t B = dc.block_size, S = draft_cap_ + B;
                const int64_t tiles = (cfg_->vocab_size / ns + DRAFT_TILE - 1) / DRAFT_TILE;
                const int64_t padded = q8_asst_ ? std::max<int64_t>(B, 2 * TM) : B;
                dbuf_.assign(size_t(ns), {});
                for (int64_t sh = 0; sh < ns; ++sh)
                {
                    const int d = int(sh);
                    DBuf &b = dbuf_[size_t(sh)];
                    b.ctx = dalloc<float>(d, size_t(draft_cap_ * H));
                    b.ctxb = dalloc<uint16_t>(d, size_t(padded * H));
                    b.tapbuf = dalloc<uint16_t>(d, size_t(draft_cap_ * (H / ns)));
                    b.h = dalloc<float>(d, size_t(B * H));
                    b.xn = dalloc<float>(d, size_t(B * H));
                    b.kvin = dalloc<uint16_t>(d, size_t(S * H));
                    shards_[size_t(sh)].q.memset(b.kvin, 0, size_t(S * H) * 2);
                    b.Q = dalloc<float>(d, size_t(B * QDs));
                    // The bucket-padded GEMMs write after the cached prefix.
                    const int64_t kvrows = S + (dc.sliding_window > 0 ? draft_cap_ : 0);
                    b.K = dalloc<float>(d, size_t(kvrows * KD));
                    b.V = dalloc<float>(d, size_t(kvrows * KD));
                    b.O = dalloc<float>(d, size_t(B * QDs));
                    b.Ob = dalloc<uint16_t>(d, size_t(padded * QDs));
                    b.mix = dalloc<float>(d, size_t(B * H));
                    b.G = dalloc<float>(d, size_t(B * Is));
                    b.U = dalloc<float>(d, size_t(B * Is));
                    b.Gb = dalloc<uint16_t>(d, size_t(padded * Is));
                    b.sc = dalloc<float>(d, size_t(B * (QD / ns / D) * S));
                    b.logits = dalloc<float>(d, size_t((B - 1) * (cfg_->vocab_size / ns)));
                    b.top = dalloc<DraftCandidate>(d, size_t((B - 1) * tiles * dc.selector_top_k));
                    if (dc.conv_width())
                        b.delta = dalloc<float>(d, size_t(B * dc.conv_width()));
                    if (dc.selector_rank && sh == 0)
                        b.projected = dalloc<float>(d, size_t((B - 1) * dc.selector_rank));
                    shards_[size_t(sh)].q.wait();
                }
                if (opt_.verbose)
                    std::fprintf(stderr,
                                 "[gpu] drafter: %lld layers, block %lld (=> %lld/round), "
                                 "%.2f GiB\n",
                                 (long long)dc.num_hidden_layers, (long long)B,
                                 (long long)(B - 1), double(wbytes_ - tbytes_) / 1073741824.0);
            }

            void draft_input(int sh, const DConv &conv)
            {
                const auto &c = dcfg_;
                auto &q = shards_[size_t(sh)].q;
                auto &b = dbuf_[size_t(sh)];
                k_round(q, b.xn, b.ctxb, c.block_size * c.hidden_size);
                if (!conv.projection)
                    return;
                gemm_rm(sh, conv.projection, b.ctxb, b.delta, c.block_size, c.hidden_size,
                        c.conv_width());
                k_dconv(q, b.xn, conv.base, b.delta, b.ctxb, nullptr, c.block_size, c.hidden_size,
                        c.conv_kernel_size, c.conv_group_size);
            }

            void draft_residual(int sh, const DConv &conv)
            {
                const auto &c = dcfg_;
                auto &q = shards_[size_t(sh)].q;
                auto &b = dbuf_[size_t(sh)];
                if (conv.base)
                    k_dconv(q, b.mix, conv.base, b.delta, nullptr, b.h, c.block_size, c.hidden_size,
                            c.conv_kernel_size, c.conv_group_size);
                else
                    k_dresid(q, b.h, b.mix, c.block_size * c.hidden_size);
            }

            DraftResult draft(int64_t n, int64_t anchor, int64_t pos0) override
            {
                const dflash::Config &dc = dcfg_;
                const Config &tc = *cfg_;
                const int64_t ns = nshard_, H = dc.hidden_size, I = dc.intermediate_size;
                const int64_t D = dc.head_dim, nq = dc.num_attention_heads;
                const int64_t nkv = dc.num_key_value_heads, KD = dc.kv_dim();
                const int64_t B = dc.block_size, V = tc.vocab_size;
                const int64_t QDs = dc.q_dim() / ns, Is = I / ns, Hs = H / ns, Vs = V / ns;
                const int64_t nqs = nq / ns, taps = int64_t(dc.target_layer_ids.size());
                const float scaling = float(1.0 / std::sqrt(double(D)));
                if (dlayers_.empty())
                    die("draft() before bind_drafter()");
                if (anchor < 0 || anchor >= V || n < 1 || pos0 != n || n > max_seq_ - B)
                    die("invalid draft anchor or block outside --max-seq");

                dtA_ = std::chrono::steady_clock::now();
                // Only the last `window` context positions can be attended:
                // the mask is |q_pos - kv_pos| <= sliding_window and the block
                // sits at pos0 == n, so anything older than n - window
                // contributes exactly zero. Truncating to that is
                // arithmetically identical to the reference, and it is what
                // lets the taps live in a fixed ring.
                const int64_t W =
                    dc.sliding_window > 0 ? std::min<int64_t>(n, dc.sliding_window) : n;
                const int64_t kbase = n - W;
                const int64_t S = W + B;
                // A rollback can expose older rows than the ring contains.
                // In that case rebuild the window from the larger tap ring.
                const int64_t kept = kbase < draft_begin_ ? 0 :
                    std::clamp<int64_t>(draft_end_ - kbase, 0, W);
                const int64_t fresh = W - kept;
                const int64_t Wb = row_bucket(fresh, draft_cap_);
                const int64_t Sb = row_bucket(fresh + B, draft_cap_ + B);
                draft_end_ = 0;
                // the keys this round adds, [n - fresh, n), then the block
                Rope &rope = drope_.half ? drope_ : rope_;
                load_rope(rope, n - fresh, fresh + B);

                for (int64_t sh = 0; fresh && sh < ns; ++sh)
                {
                    Dev &d = shards_[size_t(sh)];
                    DBuf &b = dbuf_[size_t(sh)];
                    for (int64_t k = 0; k < taps; ++k)
                    {
                        // gather this shard's column slice of the window out of
                        // the tap ring, then one clean GEMM over it
                        k_gather_ring(d.q, d.taps[size_t(k)], b.tapbuf, Wb, Hs, tap_cap_, kbase + kept);
                        bmm(int(sh), b.tapbuf, dnnl::memory::data_type::bf16, {1, Wb, Hs},
                            {Wb * Hs, Hs, 1}, enc_[size_t(sh)][size_t(k)],
                            dnnl::memory::data_type::bf16, {1, Hs, H}, {Hs * H, 1, Hs}, b.ctx,
                            {1, Wb, H}, {Wb * H, H, 1}, k > 0);
                    }
                }
                for (auto &sh_ : shards_) sh_.q.wait();
                dt_ctx_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - dtA_).count();
                dtA_ = std::chrono::steady_clock::now();
                all_reduce_buf(fresh * H, [&](int sh) { return dbuf_[size_t(sh)].ctx; });
                std::vector<int32_t> ids(size_t(B), int32_t(dc.mask_token_id));
                ids[0] = int32_t(anchor);
                for (int64_t sh = 0; sh < ns; ++sh)
                {
                    Dev &d = shards_[size_t(sh)];
                    DBuf &b = dbuf_[size_t(sh)];
                    if (fresh)
                    {
                        k_dnorm(d.q, b.ctx, enc_norm_[size_t(sh)], b.ctx, fresh, H, H, H,
                                dc.rms_norm_eps);
                        k_round(d.q, b.ctx, b.kvin, fresh * H);
                    }
                    // the block: [anchor, MASK x (B-1)], embedded with the
                    // target's RAW table (not the normed-embedding forward)
                    d.q.memcpy(d.ids, ids.data(), size_t(B) * 4);
                    k_embed_rm(d.q, embed_, d.ids, b.h, B, H);
                }

                for (int64_t li = 0; li < dc.num_hidden_layers; ++li)
                {
                    const DLayer &l = dlayers_[size_t(li)];
                    const int64_t window = dc.layer_is_sliding(li) ? dc.sliding_window : 0;
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        DBuf &b = dbuf_[size_t(sh)];
                        k_dnorm(d.q, b.h, l.input_ln[size_t(sh)], b.xn, B, H, H, H,
                                dc.rms_norm_eps);
                        // k/v see [projected context ++ normed block]; q sees
                        // the block only, and the context does NOT go through
                        // input_layernorm
                        draft_input(int(sh), l.attention_conv[size_t(sh)]);
                        d.q.memcpy(b.kvin + fresh * H, b.ctxb, size_t(B * H) * 2);
                        gemm_rm(int(sh), l.q[size_t(sh)], b.ctxb, b.Q, B, H, QDs);
                        float *keys = b.K + kept * KD;
                        gemm_rm(int(sh), l.k[size_t(sh)], b.kvin, keys, Sb, H, KD);
                        gemm_rm(int(sh), l.v[size_t(sh)], b.kvin, b.V + kept * KD, Sb, H, KD);
                        k_dnorm(d.q, b.Q, l.q_norm[size_t(sh)], b.Q, B * nqs, D, D, D,
                                dc.rms_norm_eps);
                        k_dnorm(d.q, keys, l.k_norm[size_t(sh)], keys, (fresh + B) * nkv, D, D, D,
                                dc.rms_norm_eps);
                        k_drope(d.q, b.Q, B, nqs, D, rope.c[size_t(sh)], rope.s[size_t(sh)],
                                fresh);
                        k_drope(d.q, keys, fresh + B, nkv, D, rope.c[size_t(sh)],
                                rope.s[size_t(sh)], 0);
                        if (dc.sliding_window > 0)
                            k_draft_cache(d.q, b.K, b.V, l.cached_k[size_t(sh)], l.cached_v[size_t(sh)],
                                          kbase, W, kept, draft_cap_, KD);
                        k_dattn(d.q, b.Q, b.K, b.V, b.O, b.sc, B, S, nqs, nkv, D, pos0, window,
                                scaling, sh * nqs, nq / nkv, kbase);
                        k_round(d.q, b.O, b.Ob, B * QDs);
                        gemm_rm(int(sh), l.o[size_t(sh)], b.Ob, b.mix, B, QDs, H);
                    }
                    all_reduce_buf(B * H, [&](int sh) { return dbuf_[size_t(sh)].mix; });
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        DBuf &b = dbuf_[size_t(sh)];
                        draft_residual(int(sh), l.attention_conv[size_t(sh)]);
                        k_dnorm(d.q, b.h, l.post_attn_ln[size_t(sh)], b.xn, B, H, H, H,
                                dc.rms_norm_eps);
                        draft_input(int(sh), l.mlp_conv[size_t(sh)]);
                        gemm_rm(int(sh), l.mlp_gate[size_t(sh)], b.ctxb, b.G, B, H, Is);
                        gemm_rm(int(sh), l.mlp_up[size_t(sh)], b.ctxb, b.U, B, H, Is);
                        k_swiglu_flat(d.q, b.G, b.U, b.Gb, B * Is);
                        gemm_rm(int(sh), l.mlp_down[size_t(sh)], b.Gb, b.mix, B, Is, H);
                    }
                    all_reduce_buf(B * H, [&](int sh) { return dbuf_[size_t(sh)].mix; });
                    for (int64_t sh = 0; sh < ns; ++sh)
                        draft_residual(int(sh), l.mlp_conv[size_t(sh)]);
                }

                for (auto &sh_ : shards_) sh_.q.wait();
                dt_layers_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - dtA_).count();
                dtA_ = std::chrono::steady_clock::now();
                // final norm, then the target's BARE lm_head over rows 1..B-1
                const int64_t K = dc.selector_top_k, R = dc.selector_rank;
                const int64_t per_row = ((Vs + DRAFT_TILE - 1) / DRAFT_TILE) * K;
                const int64_t per_shard = (B - 1) * per_row;
                std::vector<DraftCandidate> local(size_t(ns * per_shard));
                std::vector<float> projected(size_t((B - 1) * R));
                for (int64_t sh = 0; sh < ns; ++sh)
                {
                    Dev &d = shards_[size_t(sh)];
                    DBuf &b = dbuf_[size_t(sh)];
                    k_dnorm(d.q, b.h, dfinal_norm_[size_t(sh)], b.h, B, H, H, H,
                            dc.rms_norm_eps);
                    k_round(d.q, b.h + H, b.ctxb, (B - 1) * H);
                    if (R && sh == 0)
                        gemm_rm(0, selector_proj_, b.ctxb, b.projected, B - 1, H, R);
                    gemm_rm(int(sh), lm_head_[size_t(sh)], b.ctxb, b.logits, B - 1, H, Vs);
                    k_draft_topk(d.q, b.logits, b.top, B - 1, Vs, sh * Vs, K);
                    d.q.memcpy(local.data() + sh * per_shard, b.top,
                               size_t(per_shard) * sizeof(DraftCandidate));
                    if (R && sh == 0)
                        d.q.memcpy(projected.data(), b.projected, projected.size() * sizeof(float));
                }
                for (auto &sh : shards_)
                    sh.q.wait();
                DraftResult out;
                out.anchor = anchor;
                out.tokens.resize(size_t(B - 1));
                std::vector<DraftCandidate> row(size_t(ns * per_row));
                int64_t prev = anchor;
                for (int64_t r = 0; r < B - 1; ++r)
                {
                    for (int64_t sh = 0; sh < ns; ++sh)
                        std::copy_n(local.data() + sh * per_shard + r * per_row, per_row,
                                    row.data() + sh * per_row);
                    std::partial_sort(row.begin(), row.begin() + K, row.end());
                    prev = dflash::select_token(dc, dselector_, prev,
                                                R ? projected.data() + r * R : nullptr,
                                                row.data(), prec::Dtype::BF16);
                    out.tokens[size_t(r)] = prev;
                }
                dt_head_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - dtA_).count();
                if (dc.sliding_window > 0)
                {
                    draft_begin_ = kbase;
                    draft_end_ = n;
                }
                return out;
            }

            // ------------------------------- --flash-prefill, --flash-decode
            //
            // THIS IS A DIFFERENT NUMERICAL CONTRACT, which is why both are
            // opt-in. The exact kernel folds one key at a time into the running
            // softmax, and that is what reproduces the twin. The matrix engines
            // want the scores of 16 keys at once, and a decode step wants its
            // keys cut into slices that run side by side: the same function,
            // summed in another order, and gated on the logit envelope instead.
            //
            // It does not depend on where the rows are, though. What is in VRAM
            // goes in one launch and the rest a group of staged units at a time,
            // and the kernel picks up exactly where the last launch left off.
            void attention_flash(const GpuLayer &l, int64_t g, int64_t n, int64_t pos0,
                                 int64_t ld, int64_t window, float scaling)
            {
                const int64_t KD = kv_width(), end = pos0 + n, vram = std::min(end, l.res);
                std::vector<flash::Block> b;
                for (auto &d : shards_)
                    b.push_back({d.qb, d.of, n, ld, nq_, share_, pos0, window, scaling});
                bool fresh = true;
                const auto run = [&](int64_t from, int64_t to, const auto &rows_of) {
                    for (int sh = 0; sh < nshard_; ++sh)
                    {
                        flash::Keys keys = rows_of(size_t(sh));
                        // An unsharded cache holds every KV head, and this
                        // shard's queries start partway into them.
                        const int64_t kv0 =
                            kv_split_ == 1 ? sh * nq_ / cfg_->kv_groups() * flash::DIM : 0;
                        keys.k += kv0;
                        keys.v += kv0;
                        flash::attend(shards_[size_t(sh)].q, b[size_t(sh)],
                                      shards_[size_t(sh)].fs, keys, from, to, fresh);
                    }
                    fresh = false;
                };

                // Keep the bus busy while the resident rows are read.
                if (end > l.res)
                    stage_pump(ring_units_, g + 1);
                if (const int64_t from = b[0].first(); from < vram)
                    run(from, vram, [&](size_t sh) {
                        return flash::Keys{l.kc[sh], l.vc[sh], KD, std::min(l.cap, l.res),
                                           from % l.cap};
                    });
                for (int64_t u = 0, m; end > l.res && u < st_units_; u += m)
                {
                    m = std::min(STAGE_GROUP, st_units_ - u);
                    for (int64_t i = 0; i < m; ++i)
                        stage_wait(g, u + i, ld);
                    const int64_t from = l.res + u * kv_unit_;
                    run(from, std::min(from + m * kv_unit_, end), [&](size_t sh) {
                        return flash::Keys{shards_[sh].rk, shards_[sh].rv, KD,
                                           ring_units_ * kv_unit_,
                                           (g * st_units_ + u) % ring_units_ * kv_unit_};
                    });
                    stage_free(g, u, m);
                }
                for (int sh = 0; sh < nshard_; ++sh)
                    flash::finish(shards_[size_t(sh)].q, b[size_t(sh)], shards_[size_t(sh)].fs);
            }

            // -------------------------------------------------------- forward

            // `block_ids` points at this block's tokens, not at the whole
            // sequence: decode has only the one token it is appending, and
            // indexing a 1-element vector at `pos0` reads out of bounds and
            // feeds a garbage id into the embedding gather (which hangs the
            // card rather than failing).
            // `out_logits_all`, when set, gets logits for EVERY row rather than
            // just the last. Speculative verification needs them: one forward
            // over the 16 candidate rows has to say what the target would have
            // produced at each of those positions.
            void forward_block(const int64_t *block_ids, int64_t pos0, int64_t n,
                               float *out_logits_last, float *out_logits_all = nullptr)
            {
                if (n <= 0 || n > block_ || pos0 < 0 || pos0 > max_seq_ - n)
                    die("target block outside --max-seq or scratch capacity");
                const Config &c = *cfg_;
                const int64_t H = c.hidden_size, I = c.intermediate_size, D = c.head_dim;
                const int64_t nq = c.num_attention_heads, nkv = c.num_key_value_heads / kv_split_;
                const int64_t QD = c.q_dim(), KD = nkv * D, groups = c.kv_groups();
                const int64_t V = c.vocab_size, ns = nshard_;
                const int64_t QDs = QD / ns, Is = I / ns, Vs = V / ns, nqs = nq / ns;
                const float scaling = float(1.0 / std::sqrt(double(D)));
                const float qk_scale = float(c.qk_scale_factor);
                // Use the warmed GEMM width as the stride too. In particular
                // a verification block shouldn't stride by the prefill chunk.
                const int64_t B = prefill_bucket(n, block_), NG = B;
                draft_end_ = std::min(draft_end_, pos0);
                place_kv();
                stage_begin(pos0, pos0 + n);
                const auto pace = pace_for(B);
                load_rope(rope_, pos0, n);

                std::vector<int32_t> h_ids(static_cast<size_t>(n));
                for (int64_t t = 0; t < n; ++t)
                    h_ids[size_t(t)] = int32_t(block_ids[t]);

                // Every shard builds the whole residual stream itself, reading
                // the one embedding table: no broadcast, and every replicated op
                // downstream (the norms) is computed from identical inputs and so
                // stays identical by construction.
                for (int64_t sh = 0; sh < ns; ++sh)
                {
                    Dev &d = shards_[size_t(sh)];
                    d.q.memcpy(d.ids, h_ids.data(), size_t(n) * 4);
                    k_embed(d.q, embed_, d.ids, d.h, n, H, B);
                    k_rmsnorm_f32(d.q, d.h, d.h, n, H, B, c.rms_norm_eps);
                }
                // vision features replace the embedding at the image/video
                // placeholder positions, AFTER the norm
                if (!vfeat_.empty())
                {
                    const int64_t TH = H;
                    std::vector<float> col(static_cast<size_t>(TH));
                    for (size_t k = 0; k < vpos_at_.size(); ++k)
                    {
                        const int64_t p = vpos_at_[k] - pos0;
                        if (p < 0 || p >= n)
                            continue;
                        for (int64_t i = 0; i < TH; ++i)
                            col[size_t(i)] = vfeat_[k * size_t(TH) + size_t(i)];
                        for (int64_t sh = 0; sh < ns; ++sh)
                            shards_[size_t(sh)]
                                .q.ext_oneapi_memcpy2d(shards_[size_t(sh)].h + p, size_t(B) * 4,
                                                       col.data(), 4, 4, size_t(TH))
                                .wait();
                    }
                }
                trace(0, "embed", n, B);

                int64_t global = 0; // global layers seen so far
                for (int64_t li = 0; li < c.num_hidden_layers; ++li)
                {
                    const GpuLayer &l = layers_[size_t(li)];
                    const bool sliding = c.layer_is_sliding(li);
                    const bool use_rope = c.layer_has_rope(li);
                    const int64_t window = sliding ? c.sliding_window : 0;

                    // Shards run concurrently: the queues are independent and
                    // only the two all-reduces below synchronize them.
                    tic();
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        k_sandwich_norm(d.q, d.h, l.input_ln[size_t(sh)], d.xb, n, H, B,
                                        c.rms_norm_eps);
                    }
                    toc(S_NORM);

                    tic();
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        gemm(int(sh), l.q[size_t(sh)], d.xb, d.qf, NG, H, QDs, B, B);
                        gemm(int(sh), l.k_[size_t(sh)], d.xb, d.kf, NG, H, KD, B, B);
                        gemm(int(sh), l.v_[size_t(sh)], d.xb, d.vf, NG, H, KD, B, B);
                        gemm(int(sh), l.gate[size_t(sh)], d.xb, d.gf, NG, H, QDs, B, B);
                    }
                    toc(S_QKV);

                    tic();
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        // weight-less QK-norm over head_dim, then qk_scale on q
                        k_rmsnorm_auto(d.q, d.qf, nullptr, d.qb, n, nqs, D, B, c.rms_norm_eps,
                                       NK::Weightless);
                        k_rmsnorm_auto(d.q, d.kf, nullptr, d.kb, n, nkv, D, B, c.rms_norm_eps,
                                       NK::Weightless);
                        k_scale_bf16(d.q, d.qb, QDs, n, B, qk_scale);
                        if (use_rope)
                            k_rope(d.q, d.qb, d.kb, n, nqs, nkv, D, B, rope_.c[size_t(sh)],
                                   rope_.s[size_t(sh)], 0);
                        // rows past l.res join their staged unit in stage_wait()
                        if (pos0 < l.res)
                            k_kv_append(d.q, d.kb, d.vf, l.kc[size_t(sh)], l.vc[size_t(sh)],
                                        std::min(n, l.res - pos0), KD, B, pos0, l.cap);
                    }
                    toc(S_NORM);

                    tic();
                    if (n > 1 ? flash_prefill_ : flash_decode_)
                        attention_flash(l, global, n, pos0, B, window, scaling);
                    else
                        for (int64_t sh = 0; sh < ns; ++sh)
                        {
                            Dev &d = shards_[size_t(sh)];
                            // An unsharded cache needs the global Q-head offset;
                            // a sharded one starts with this shard's first group.
                            const int64_t head0 = kv_split_ == 1 ? sh * nqs : 0;
                            if (n > 1 && tiled_attn_)
                                k_attention_tiled(d.q, d.qb, l.kc[size_t(sh)], l.vc[size_t(sh)],
                                                  d.of, n, nqs, D, KD, B, pos0, groups, l.cap,
                                                  window, scaling, head0, attn_bq_, attn_bk_);
                            else
                                k_attention(d.q, d.qb, l.kc[size_t(sh)], l.vc[size_t(sh)], d.of,
                                            n, nqs, D, KD, B, pos0, groups, l.cap, window,
                                            scaling, head0);
                        }
                    global += !sliding;
                    toc(S_ATTN);

                    tic();
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        k_out_gate(d.q, d.of, d.gf, d.ob, QDs, n, B);
                        gemm(int(sh), l.o[size_t(sh)], d.ob, partial(sh, n, B), NG, QDs, H, B, B);
                    }
                    toc(S_OPROJ);
                    tic();
                    all_reduce(n, B);
                    toc(S_XFER);
                    stage_pump(pace.first, int64_t(globals_.size()));
                    tic();
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        k_sandwich_norm(d.q, d.xf, l.post_attn_ln[size_t(sh)], d.xb, n, H, B,
                                        c.post_norm_eps, d.h);
                    }
                    toc(S_OPROJ);

                    tic();
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        k_sandwich_norm(d.q, d.h, l.pre_ff_ln[size_t(sh)], d.xb, n, H, B,
                                        c.rms_norm_eps);
                        gemm(int(sh), l.mlp_gate[size_t(sh)], d.xb, d.g1, NG, H, Is, B, B);
                        gemm(int(sh), l.mlp_up[size_t(sh)], d.xb, d.u1, NG, H, Is, B, B);
                        k_swiglu(d.q, d.g1, d.u1, d.g1b, Is, n, B);
                        gemm(int(sh), l.mlp_down[size_t(sh)], d.g1b, partial(sh, n, B), NG, Is, H, B, B);
                    }
                    toc(S_MLP);
                    tic();
                    all_reduce(n, B);
                    toc(S_XFER);
                    stage_pump(pace.second, int64_t(globals_.size()));
                    tic();
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        k_sandwich_norm(d.q, d.xf, l.post_ff_ln[size_t(sh)], d.xb, n, H, B,
                                        c.post_norm_eps, d.h);
                    }
                    toc(S_MLP);
                    // capture AFTER the layer's final residual: the drafter
                    // reads layer outputs, not mid-layer state
                    for (size_t k = 0; k < tap_layers_.size(); ++k)
                        if (tap_layers_[k] == li)
                            for (int64_t sh = 0; sh < ns; ++sh)
                            {
                                Dev &d = shards_[size_t(sh)];
                                const int64_t Hs = H / ns;
                                k_pack2d_at(d.q, d.h + sh * Hs * B, d.taps[k], Hs, n, B, pos0,
                                            tap_cap_);
                            }
                    if (trace_dir_)
                    {
                        char tg[64];
                        std::snprintf(tg, sizeof tg, "layer_%02d", int(li));
                        trace(0, tg, n, B);
                    }
                }
                len_ = pos0 + n;

                if (!out_logits_last && !out_logits_all)
                {
                    for (int64_t sh = 0; sh < ns; ++sh)
                        shards_[size_t(sh)].q.wait();
                    return;
                }

                if (out_logits_all)
                {
                    // head over all n rows; d.logits is sized Vs * spec_block
                    if (n > spec_block_)
                        die("all-row head asked for " + std::to_string(n) +
                            " rows, scratch holds " + std::to_string(spec_block_));
                    for (int64_t sh = 0; sh < ns; ++sh)
                    {
                        Dev &d = shards_[size_t(sh)];
                        k_rmsnorm_auto(d.q, d.h, final_norm_[size_t(sh)], d.xb, n, 1, H, B,
                                       c.rms_norm_eps, NK::Plain);
                        gemm(int(sh), lm_head_[size_t(sh)], d.xb, d.logits, n, H, Vs, B, n);
                        k_softcap(d.q, d.logits, Vs * n, float(c.output_multiplier),
                                  float(c.final_logit_softcapping), d.xfer, n);
                        d.q.ext_oneapi_memcpy2d(out_logits_all + sh * Vs, size_t(V) * 4,
                                                d.xfer, size_t(Vs) * 4, size_t(Vs) * 4, size_t(n));
                    }
                    for (auto &sh : shards_)
                        sh.q.wait();
                    if (out_logits_last)
                        std::memcpy(out_logits_last, out_logits_all + size_t((n - 1) * V),
                                    size_t(V) * 4);
                    return;
                }

                // Vocab-parallel head, last row only (the serving shape). The
                // multiplier and the softcap are elementwise, so they commute
                // with the split and each shard finishes its own slice.
                tic();
                for (int64_t sh = 0; sh < ns; ++sh)
                {
                    Dev &d = shards_[size_t(sh)];
                    k_rmsnorm_auto(d.q, d.h + (n - 1), final_norm_[size_t(sh)], d.xb + (n - 1), 1,
                                   1, H, B, c.rms_norm_eps, NK::Plain);
                    gemm(int(sh), lm_head_[size_t(sh)], d.xb + (n - 1), d.logits, 1, H, Vs, B, 1);
                    k_softcap(d.q, d.logits, Vs, float(c.output_multiplier),
                              float(c.final_logit_softcapping));
                }
                for (int64_t sh = 0; sh < ns; ++sh)
                    shards_[size_t(sh)]
                        .q.memcpy(out_logits_last + sh * Vs, shards_[size_t(sh)].logits,
                                  size_t(Vs) * 4);
                for (auto &sh : shards_)
                    sh.q.wait();
                toc(S_HEAD);
            }

            // Time a cross-card copy at a known point in startup. Peer copies
            // measured 48 GB/s standalone and 0.3 GB/s inside this engine; this
            // says whether the collapse happens before or after the weights
            // land, which is the difference between an allocation-pattern
            // problem and a mapping problem.
            void peer_probe(const char *when)
            {
                if (nshard_ < 2 || !getenv("MUSE_GPU_PEER_PROBE"))
                    return;
                // size to the engine's own block so the peer buffers are valid
                const size_t n = size_t(block_) * size_t(cfg_->hidden_size), bytes = n * 4;
                // 2 slots each, so the two directions touch DISJOINT regions —
                // exactly what all_reduce does. An aliased pair is a data race
                // and measures nonsense (or kills the device).
                float *a = sycl::malloc_device<float>(2 * n, shards_[0].q);
                float *b = sycl::malloc_device<float>(2 * n, shards_[1].q);
                if (!a || !b)
                {
                    std::fprintf(stderr, "[peer] %s: alloc failed\n", when);
                    return;
                }
                shards_[0].q.memset(a, 1, 2 * bytes).wait();
                shards_[1].q.memset(b, 2, 2 * bytes).wait();
                const int64_t slot = block_ * cfg_->hidden_size;
                auto bench = [&](const char *what, auto &&fn, double payload) {
                    fn();
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < 10; ++i)
                        fn();
                    const double sec =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                            .count() /
                        10;
                    std::fprintf(stderr, "[peer] %-22s %-30s %7.3f ms  %6.1f GB/s\n", when, what,
                                 sec * 1e3, payload / sec / 1e9);
                };
                bench("1 pull, own buffers", [&] { shards_[0].q.memcpy(a, b, bytes).wait(); },
                      double(bytes));
                bench("2 pulls, disjoint regions",
                      [&] {
                          auto e0 = shards_[0].q.memcpy(a, b, bytes);           // dev1[0]  -> dev0[0]
                          auto e1 = shards_[1].q.memcpy(b + n, a + n, bytes);   // dev0[1] -> dev1[1]
                          e0.wait();
                          e1.wait();
                      },
                      2.0 * double(bytes));
                bench("2 pulls, serialized",
                      [&] {
                          shards_[0].q.memcpy(a, b, bytes).wait();
                          shards_[1].q.memcpy(b + n, a + n, bytes).wait();
                      },
                      2.0 * double(bytes));
                // the combination all_reduce actually performs: a kernel writes
                // the source region, then the peer PULLS it
                bench("kernel-write then 2 pulls",
                      [&] {
                          shards_[0].q.parallel_for(sycl::range<1>(n),
                                                    [=](sycl::id<1> i) { a[n + i] = float(i); });
                          shards_[1].q.parallel_for(sycl::range<1>(n),
                                                    [=](sycl::id<1> i) { b[i] = float(i); });
                          shards_[0].q.wait();
                          shards_[1].q.wait();
                          auto e0 = shards_[0].q.memcpy(a, b, bytes);
                          auto e1 = shards_[1].q.memcpy(b + n, a + n, bytes);
                          e0.wait();
                          e1.wait();
                      },
                      2.0 * double(bytes));
                if (shards_[0].peer && shards_[1].peer)
                {
                    bench("1 pull, peer buffers",
                          [&] {
                              shards_[0]
                                  .q.memcpy(shards_[0].peer + slot, shards_[1].peer + slot, bytes)
                                  .wait();
                          },
                          double(bytes));
                    bench("2 pulls, peer buffers (all_reduce)",
                          [&] {
                              auto e0 = shards_[0].q.memcpy(shards_[0].peer + slot,
                                                            shards_[1].peer + slot, bytes);
                              auto e1 = shards_[1].q.memcpy(shards_[1].peer, shards_[0].peer,
                                                            bytes);
                              e0.wait();
                              e1.wait();
                          },
                          2.0 * double(bytes));
                }
                sycl::free(a, shards_[0].q);
                sycl::free(b, shards_[1].q);
                std::fflush(stderr);
            }

            // Prove, on this machine and this oneDNN build, that the GEMM
            // route actually computes the product the engine thinks it does.
            //
            // This is not paranoia: oneDNN 3.11.2 silently returns wrong
            // results for a one-column B with an offset handle (see gemm()),
            // and the failure is invisible — no error, no NaN, just different
            // logits. A library that is wrong for one descriptor family can be
            // wrong for another after an upgrade, so both routes are checked
            // against each other at startup on the shapes this model uses.
            void self_check()
            {
                const Config &c = *cfg_;
                Dev &d = shards_[0];
                const int64_t in = 64, out = 96;
                const int64_t ld = std::max<int64_t>(block_, 8);

                std::vector<uint16_t> hw(size_t(out * in)), hx(size_t(in * ld));
                for (size_t i = 0; i < hw.size(); ++i)
                    hw[i] = f2bf(float(int(i * 37 % 101) - 50) / 50.f);
                for (size_t i = 0; i < hx.size(); ++i)
                    hx[i] = f2bf(float(int(i * 53 % 97) - 48) / 48.f);

                auto *W = sycl::malloc_device<uint16_t>(hw.size(), d.q);
                auto *X = sycl::malloc_device<uint16_t>(hx.size(), d.q);
                auto *Y = sycl::malloc_device<float>(size_t(out * ld), d.q);
                if (!W || !X || !Y)
                    die("self-check allocation failed");
                d.q.memcpy(W, hw.data(), hw.size() * 2).wait();
                d.q.memcpy(X, hx.data(), hx.size() * 2).wait();

                // (n, offset) pairs covering what the forward pass issues:
                // a full prefill block, a short trailing chunk, and the
                // last-token view used by the head and by every decode step.
                const std::pair<int64_t, int64_t> cases[] = {
                    {ld, 0}, {std::max<int64_t>(1, ld / 2), 0}, {1, ld - 1}, {1, 0}};
                for (auto [n, off] : cases)
                {
                    std::vector<float> viaA(size_t(out * ld)), viaB(size_t(out * ld));
                    d.q.memset(Y, 0, size_t(out * ld) * 4).wait();
                    gemm_bf16(0, W, X + off, Y, n, in, out, ld, ld);
                    d.q.wait();
                    d.q.memcpy(viaA.data(), Y, viaA.size() * 4).wait();

                    d.q.memset(Y, 0, size_t(out * ld) * 4).wait();
                    k_gemv(d.q, W, X + off, Y, n, in, out, ld, ld);
                    d.q.wait();
                    d.q.memcpy(viaB.data(), Y, viaB.size() * 4).wait();

                    double maxrel = 0;
                    for (int64_t o = 0; o < out; ++o)
                        for (int64_t t = 0; t < n; ++t)
                        {
                            const double a = viaA[size_t(o * ld + t)],
                                         b = viaB[size_t(o * ld + t)];
                            maxrel = std::max(maxrel, std::fabs(a - b) / (std::fabs(b) + 1e-6));
                        }
                    // both routes accumulate in f32 over `in` terms in
                    // different orders, so this is an envelope, not equality
                    if (!(maxrel < 1e-2))
                        die("GEMM self-check failed at n=" + std::to_string(n) + " offset=" +
                            std::to_string(off) + " (max rel " + std::to_string(maxrel) +
                            "): the oneDNN route disagrees with the SYCL reference. "
                            "Re-run with --no-dnnl to confirm, and do not trust any logits "
                            "from this build until it is resolved.");
                }
                sycl::free(W, d.q);
                sycl::free(X, d.q);
                sycl::free(Y, d.q);
                (void)c;
            }

            // Dump the residual stream after a named stage, row-major [n, H],
            // when MUSE_GPU_TRACE names a directory. This is the same idea as
            // the oracle's --trace-dir: without it, a wrong logit only tells
            // you that something upstream is wrong, not which stage.
            void trace(int dev, const char *tag, int64_t n, int64_t ld)
            {
                if (!trace_dir_ || !*trace_dir_)
                    return;
                const int64_t H = cfg_->hidden_size;
                // same trap as hand_off: the live region is strided, so pull
                // the H x n sub-block rather than the first n*H floats
                std::vector<float> col(static_cast<size_t>(n * H));
                k_pack2d(shards_[size_t(dev)].q, shards_[size_t(dev)].h, shards_[size_t(dev)].xfer, H,
                         n, ld);
                shards_[size_t(dev)].q.memcpy(col.data(), shards_[size_t(dev)].xfer,
                                            size_t(n * H) * 4)
                    .wait();
                std::vector<float> row(static_cast<size_t>(n * H));
                for (int64_t t = 0; t < n; ++t)
                    for (int64_t i = 0; i < H; ++i)
                        row[size_t(t * H + i)] = col[size_t(i * n + t)];
                char path[512];
                std::snprintf(path, sizeof path, "%s/%s.bin", trace_dir_, tag);
                if (FILE *f = std::fopen(path, "wb"))
                {
                    std::fwrite(row.data(), 4, row.size(), f);
                    std::fclose(f);
                }
            }

            // The residual stream crossing a layer-split boundary. Staged
            // through host memory: the Arc driver will silently hand back zeros
            // (or DEVICE_LOST) if a kernel dereferences peer-card USM, so
            // cross-card traffic is always an explicit copy.
            // `n` is the live column count, which is NOT the allocated block:
            // the residual stream is dim-major [H, block], so the live region
            // is H segments of n floats at stride `block`, not the first n*H
            // floats. Treating it as contiguous is right only when n == block
            // (a full prefill chunk) and silently wrong for every decode step —
            // which is exactly the shape a prefill-only gate does not cover.
            void hand_off(int from, int to, int64_t n, int64_t ld)
            {
                const int64_t H = cfg_->hidden_size;
                const size_t bytes = size_t(n * H) * 4;
                if (host_stage_.size() < size_t(n * H))
                    host_stage_.resize(size_t(n * H));
                Dev &src = shards_[size_t(from)];
                Dev &dst = shards_[size_t(to)];
                k_pack2d(src.q, src.h, src.xfer, H, n, ld);
                src.q.memcpy(host_stage_.data(), src.xfer, bytes).wait();
                dst.q.memcpy(dst.xfer, host_stage_.data(), bytes).wait();
                k_unpack2d(dst.q, dst.xfer, dst.h, H, n, ld);
            }

            const Config *cfg_;
            EngineOptions opt_;
            // used_ must be declared before ctx_: the context is built from it
            std::vector<sycl::device> used_;
            sycl::context ctx_;
            int ngpu_ = 1, nshard_ = 1;
            int64_t kv_split_ = 1;
            bool decode_gemv_ = false;
            // MUSE_GPU_KTIME: device-side timing of the Q8 decode GEMVs, so
            // "the kernel is fast in isolation but the step is slow" can be
            // settled with the kernel's own timestamps instead of subtraction.
            bool ktime_ = false;
            mutable int64_t kt_ns_ = 0, kt_calls_ = 0;
            mutable double kt_bytes_ = 0;
            mutable std::map<std::pair<int64_t, int64_t>, std::pair<int64_t, int64_t>> kt_shape_;
            struct KEv { sycl::event e; int64_t in, out; };
            mutable std::vector<KEv> kt_ev_;
            mutable int64_t kt_deq_ns_ = 0;
            mutable double kt_deq_bytes_ = 0, kt_gemm_s_ = 0, kt_gemm_flop_ = 0;
            bool p2p_ = true;
            int64_t attn_bq_ = 8, attn_bk_ = 64;
            int64_t spec_block_ = 1; // widest all-row head (the drafter's block_size)
            bool tiled_attn_ = true;
            bool flash_decode_ = false;
            int64_t nq_ = 1, share_ = 1; // query heads per shard, and per KV head read
            int64_t tap_cap_ = 0;
            bool flash_prefill_ = false;
            // ---- DFlash drafter state (empty until bind_drafter) ----
            dflash::Config dcfg_;
            int64_t draft_cap_ = 0, draft_begin_ = 0, draft_end_ = 0;
            dflash::Selector dselector_; // Only 16 codebook rows per slot; leave them mmap'd.
            uint16_t *selector_proj_ = nullptr;
            std::vector<DLayer> dlayers_;
            std::vector<std::vector<uint16_t *>> enc_; // [shard][tap] col-sharded fc block
            std::vector<uint16_t *> enc_norm_, dfinal_norm_;
            Rope rope_, drope_; // drope_ stays empty while it equals the target's
            std::vector<int64_t> tap_layers_;
            bool q8_ = false, q8_asst_ = false, q8_blockdot_ = false;
            int64_t deq_cap_ = 0;
            static constexpr int64_t q8_smallm_ = 16; // matches k_gemm_q8_smallm<16>
            std::vector<int8_t> qbuf_;
            std::vector<uint16_t> dbuf8_;
            mutable double dt_ctx_ = 0, dt_layers_ = 0, dt_head_ = 0;
            mutable std::chrono::steady_clock::time_point dtA_;
            int sealed_ = 0; // 0 off, 1 log, 2 refuse
            int64_t post_seal_bytes_ = 0;
            int64_t tbytes_ = 0; // target weight bytes, so the drafter's can be reported apart
            struct DBuf
            {
                float *ctx = nullptr, *h = nullptr, *xn = nullptr, *Q = nullptr, *K = nullptr;
                float *V = nullptr, *O = nullptr, *mix = nullptr, *G = nullptr, *U = nullptr;
                float *sc = nullptr, *logits = nullptr, *delta = nullptr, *projected = nullptr;
                DraftCandidate *top = nullptr;
                uint16_t *ctxb = nullptr, *kvin = nullptr, *Ob = nullptr,
                         *Gb = nullptr, *tapbuf = nullptr;
            };
            std::vector<DBuf> dbuf_;
            // ---- vision tower state (empty until bind_vision) ----
            vision::Config vcfg_;
            std::vector<VLayer> vlayers_;
            std::vector<uint16_t *> vpatch_, vpos_, vlnpre_w_, vlnpre_b_, vlnpost_w_,
                vlnpost_b_, vad1_, vad2_, vproj_;
            int64_t vmaxn_ = 0;
            static constexpr int64_t vseg_cap_ = 4096; // widest attention segment
            struct VBuf
            {
                float *x = nullptr, *h = nullptr, *xn = nullptr, *mix = nullptr, *Q = nullptr;
                float *K = nullptr, *V = nullptr, *O = nullptr, *F1 = nullptr, *sc = nullptr;
                float *cosv = nullptr, *sinv = nullptr, *poswgt = nullptr;
                float *merged = nullptr, *a1 = nullptr, *a2 = nullptr, *out = nullptr;
                uint16_t *bstage = nullptr, *pix = nullptr;
                int32_t *widx = nullptr, *seg = nullptr, *segf = nullptr, *cuw = nullptr;
                int32_t *cuf = nullptr, *posidx = nullptr;
                vision::ShuffleEntry *shuf = nullptr;
            };
            std::vector<VBuf> vbuf_;
            std::vector<float> vfeat_;
            std::vector<int64_t> vpos_at_;
            // ---- KV placement and staging (see "KV in system RAM") ----
            std::vector<int64_t> globals_; // the layers whose cache grows
            bool kv_placed_ = false;
            int64_t kv_res_ = 0;           // their leading rows held in VRAM
            int64_t kvhost_ = 0, kvring_ = 0, staged_bytes_ = 0;
            int64_t kv_unit_ = 8192;       // rows per ring unit: 4 MiB of K and V
            // 160 MiB per shard: what the bus delivers while a verification
            // block is busy with everything but staged rows.
            int64_t ring_units_ = 40;
            // Ring units the bus carries in one layer's time, by block width, as
            // measured by pace_stream(). It moves bytes earlier or later and
            // nothing else. Empty means nothing is sent ahead, which is slower
            // and just as correct.
            std::map<int64_t, double> pace_;
            // Left free by KV_AUTO: prewarm() is still to come, and an allocation
            // the driver has to make later must not fail. KV_VRAM settles for
            // half before it gives up.
            int64_t kv_reserve_ = int64_t(256) << 20;
            std::vector<int64_t> dev_bytes_; // allocated so far, per card
            int64_t st_pos0_ = 0, st_end_ = 0, st_units_ = 0;
            std::vector<Rings> saved_; // by slot, see save_rings()
            float *host_ring_ = nullptr; // pinned staging, ns * block * H floats
            bool xfer_serial_ = false;   // MUSE_GPU_XFER=serial: one leg at a time
            const char *trace_dir_ = nullptr;
            // Stage attribution. Only armed by MUSE_GPU_PROFILE, because it
            // inserts a queue wait per stage and so changes the very thing it
            // measures; it is for finding where decode's time goes, not for
            // reporting throughput.
            bool prof_on_ = false;
            enum Stage { S_NORM, S_QKV, S_ATTN, S_OPROJ, S_MLP, S_HEAD, S_XFER, S_NSTAGE };
            mutable double stage_s_[S_NSTAGE] = {};
            mutable std::chrono::steady_clock::time_point tic_;
            mutable double ar_pack_s_ = 0, ar_xchg_s_ = 0, ar_sum_s_ = 0, ar_bytes_ = 0;
            mutable long ar_calls_ = 0;
            void tic()
            {
                if (!prof_on_) return;
                for (auto &d : shards_) d.q.wait();
                tic_ = std::chrono::steady_clock::now();
            }
            void toc(Stage st)
            {
                if (!prof_on_) return;
                for (auto &d : shards_) d.q.wait();
                stage_s_[st] +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - tic_).count();
            }
            int64_t block_ = 0, max_seq_ = 0, len_ = 0;
            int64_t wbytes_ = 0, kvbytes_ = 0;
            std::vector<Dev> shards_;
            std::vector<GpuLayer> layers_;
            uint16_t *embed_ = nullptr; // [vocab, hidden] bf16, pinned system RAM
            std::vector<uint16_t *> final_norm_;
            std::vector<QW> lm_head_;
            std::vector<uint16_t> stage_; // host gather buffer for column shards
            std::vector<float> host_stage_;
            std::vector<std::pair<void *, int>> owned_;
            Timings tim_;
        };

    } // namespace

    std::vector<DeviceInfo> enumerate_devices()
    {
        want_sysman();
        std::vector<DeviceInfo> out;
        try
        {
            for (const auto &d : sycl::device::get_devices(sycl::info::device_type::gpu))
            {
                DeviceInfo i;
                i.name = d.get_info<sycl::info::device::name>();
                i.total_mem = int64_t(d.get_info<sycl::info::device::global_mem_size>());
                i.compute_units = int(d.get_info<sycl::info::device::max_compute_units>());
                i.free_mem = i.total_mem;
                out.push_back(i);
            }
        }
        catch (...)
        {
        }
        return out;
    }

    std::unique_ptr<Engine> Engine::create(const Config &c, const Weights &w,
                                           const EngineOptions &opt)
    {
        return std::make_unique<SyclEngine>(c, w, opt);
    }

} // namespace muse::gpu
