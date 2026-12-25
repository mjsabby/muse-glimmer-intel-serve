// The flash attention tier: one matrix-engine kernel for every block width the
// serving path uses, from a 2048-row prefill chunk down to a single decode step.
//
// It lives in its own translation unit because it is compiled differently from
// the rest of the engine: for 256 registers per thread instead of 128. See
// CMakeLists.txt.
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace muse::gpu::flash
{
    // Fixed by the register file, which has to hold a thread's queries, its
    // accumulators and a tile of scores all at once.
    constexpr int64_t DIM = 128;  // head_dim
    constexpr int64_t LANES = 16; // queries per thread
    constexpr int64_t STEP = 16;  // keys per step

    // One block of query rows against one layer's cache.
    struct Block
    {
        const uint16_t *q;    // bf16 [heads][DIM][ld]
        float *out;           // f32  [heads][DIM][ld]
        int64_t rows, ld;     // live rows, and the stride between dims
        int64_t heads, share; // query heads here, and how many read each KV head
        int64_t pos0;         // position of row 0
        int64_t window;       // keys a query sees, itself included; 0 = all of them
        float scaling;

        // Threads' worth of (head, row) pairs. All of a thread's queries read
        // the same KV head.
        int64_t groups() const;
        // How many ways the keys are cut, and how many consecutive keys a slice
        // takes at a time. Both follow from the block's shape and position and
        // from nothing else, so where the rows are stored cannot change a sum.
        int64_t slices() const;
        int64_t run() const;
        // The first key any row can see, rounded down to a STEP.
        int64_t first() const;
    };

    // What a block carries from one range of keys to the next, per (slice,
    // group): the accumulator [LANES][DIM], and each query's running maximum
    // and sum [LANES].
    struct State
    {
        float *acc, *max, *sum;
    };
    // Room for (slice, group) pairs that a block of up to `rows` rows needs.
    int64_t state_groups(int64_t heads, int64_t share, int64_t rows);

    // A ring of cache rows, and the slot in it of the first key asked for.
    struct Keys
    {
        const uint16_t *k, *v; // bf16 [cap][pitch], from the first KV head read
        int64_t pitch, cap, slot;
    };

    // Fold keys [from, to) into the block's state; `fresh` starts it over. Both
    // ends are multiples of STEP, except that the last range ends where the
    // block does. Rows up to the next multiple of STEP are read and must hold
    // finite values, but do not count.
    void attend(sycl::queue &q, const Block &b, const State &s, const Keys &keys, int64_t from,
                int64_t to, bool fresh);

    // Merge the slices, normalize, and write b.out.
    void finish(sycl::queue &q, const Block &b, const State &s);
}
