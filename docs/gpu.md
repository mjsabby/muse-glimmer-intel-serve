# The SYCL / oneDNN engine on Intel Arc

`src/gpu/gpu_engine.cpp` and, for the attention kernel, `src/gpu/flash_attention.cpp`,
built by `build-gpu/` with icpx, AOT for `bmg-g31`.
It runs Muse Glimmer 30B across two Arc Pro B70s and is refereed against the
CPU stack: the f64 oracle defines the model function, `src/bf16exec.hpp` (the
bf16 twin) defines the deviation band, and this engine is a *candidate* gated
against them by `run_gpu_gates.sh`.

```
source /opt/intel/oneapi/setvars.sh
cmake -B build-gpu -DMUSE_GPU=ON -DCMAKE_CXX_COMPILER=icpx -DMUSE_NATIVE=OFF
cmake --build build-gpu -j
./run_gpu_gates.sh                        # the Phase 7 gate, on the tiny model
./build-gpu/muse-gpu --model meta-models/Muse-Glimmer-30B \
    --ids "$(cat prompt.ids)" --shards 2 --gpus 2 --chunk 512 --decode 16
```

## The hardware, measured rather than assumed

| | |
|---|---|
| 2 × Intel Arc Pro B70 | 31.89 GiB each, 256 EUs, 2.8 GHz, Level Zero |
| oneDNN | 3.11.2, GPU engine works (the **CPU** engine on this box does not) |
| fp64 | supported and correct, emulated and slow |
| sub-group sizes | 16, 32 (this engine uses 32 throughout) |
| largest single allocation | 31.75 GiB; ~30 GiB cumulative in chunks |

### Bandwidth: the number everyone quotes is wrong

A `memset`-filled buffer is uniform bytes, and the Xe memory subsystem
compresses it losslessly. Measured on the same 8 GiB buffer and the same kernel:

| fill | read bandwidth |
|---|---:|
| `memset` (uniform) | **1592 GB/s** |
| random (incompressible) | **599 GB/s** |

Weights are incompressible, so **599 GB/s is the real figure** and every decode
projection must be judged against it. The inflated number briefly made decode
look 6× off target when it was 2.7×. Any future bandwidth claim in this repo
must come from a randomly-filled buffer.

Bandwidth holds as the card fills, so weights are genuinely resident and decode
is not secretly paying PCIe:

| footprint | 1 GiB | 4 | 12 | 20 | 26 |
|---|---:|---:|---:|---:|---:|
| GB/s | 599 | 599 | 595 | 588 | 577 |

## Two layout decisions

**Weights are never transposed.** They stay in checkpoint order `W[out, in]`
row-major and oneDNN is driven as `Y[out, T] = W[out, in] · X[in, T]`, which
makes the weight the natural row-major operand. Measured at the real MLP shape:

| form | TFLOP/s |
|---|---:|
| `Y[T,out] = X · Wᵀ` (weight read through a transposed stride) | 133–153 |
| weight pre-transposed at load | 174 |
| **`Y[out,T] = W · X` (this engine)** | **173** |

Full speed with no 55 GiB shuffle at load.

**Every activation is dim-major `[dim, T]`.** It follows from the GEMM form, and
it also suits the elementwise kernels: one work-item per token means adjacent
lanes touch adjacent addresses.

The leading dimension is **per block, not per allocation**: buffers are
allocated `[dim, block]`, but a block with `n == 1` uses a leading dimension of
1. That one line is worth ~30% of decode — with a stride, oneDNN writes each of
~20 000 outputs 512 bytes apart and every norm and elementwise kernel reads
scattered.

## Traps, all of them found the hard way

### oneDNN silently ignores a B-handle offset when the matrix has one column

`matmul` with `b_md` dims `{in, 1}` returns wrong results when the B memory
handle is offset from its allocation base. No error, no NaN — just different
numbers. Measured (in = 64, out = 256):

| n | offset | verdict |
|---:|---:|---|
| 1 | 0 | ok |
| 1 | ld−1 | **WRONG** (row stride 8 and 16 alike) |
| ≥ 2 | any | ok |

The destination stride is irrelevant. This is exactly the shape of the
last-token head GEMM (`x + (n-1)`) and of every decode step, so the symptom was
a model whose 52 layers were **bitwise correct** while the logits were wrong.
It cost a full bisect to localize.

Two defences, both permanent:
* `n == 1` never goes to oneDNN through an offset pointer — the column is packed
  into a dedicated buffer first, so the handle is always at offset 0;
* `self_check()` runs at startup and compares the oneDNN route against the
  hand-written SYCL GEMM on the shapes the forward pass actually issues,
  including `(n=1, offset=ld-1)`. It throws rather than returning bad logits.

### A dim-major live region is contiguous only when `n == block`

The residual stream is `[H, block]`, so the live part of a block is `H`
segments of `n` floats at stride `block`. Copying the first `n*H` floats is
correct for a full prefill chunk and wrong for every decode step. This bit the
cross-card handoff, and the tiny-model gate missed it because its 2-GPU check
was prefill-only. `run_gpu_gates.sh` now gates 1-GPU vs 2-GPU **decode**
specifically.

### `ext_oneapi_memcpy2d` degenerates at `n == 1`

The obvious fix to the above — a 2D copy of the strided region — becomes
`width = 4 bytes, height = 6656` at decode: 6656 separate four-byte transfers,
twice per token. It measured slower than every GEMM in the model put together.
The handoff now packs on-device and does one contiguous copy.

### Default arguments desynchronized the leading dimension

`gemm()` used to default `ldx`/`ldy` to the allocated block. The moment decode
started collapsing the leading dimension to 1, the GEMMs addressed a stride the
rest of the kernels no longer used, and decode emitted a stuck token with no
error. Both are now required parameters.

### The first read of a peer's buffer must not happen under load

`--no-prewarm` on two cards hung the 30B on its first forward, every time, and
the kernel log had `Timedout job` and a card reset. The core dump showed the
driver's own memory-move job stuck behind ours on the copy engine. The driver
maps a peer's buffer the first time it is read, and that takes the copy engine;
if that first read is a whole block's all-reduce with a layer already queued
behind it, each waits for the other. `map_peers()` copies one float across every
link while nothing else is running, and the hang is gone. Prewarm had been hiding
it by starting with a narrow block.

### A queue that waits on a low-priority copy never runs again

The obvious way to stream KV without disturbing the all-reduce is a second,
low-priority copy queue, and it measures well right up to the point where a
kernel on the main queue *depends* on one of its copies: then neither makes
progress. See [KV cache in system RAM](#kv-cache-in-system-ram---kv-resident).

### A full card hangs instead of failing

`malloc_device` goes on succeeding until some 30 MiB are left, and by then the
driver no longer has what it needs to run a kernel. The allocation after that does
throw, but unwinding waits for the queue, and the last few clears in it never
finish. `dalloc()` asks the driver what is free before every allocation (4 µs) and
stops 64 MiB short, so running out of VRAM is an error message again. The KV cache
is placed last, when it is known what is left for it.

### 256 registers are an option of the whole device image

A kernel can ask for the large register file with a property, but ahead-of-time
compilation ignores that for ESIMD: the flash attention kernel compiled for 128
registers, spilled 8 KiB per thread, and ran ten times slower with only a warning
in the build log. The option exists for the device compiler as a whole, and every
other kernel here is better off with 128 registers and twice the threads. So that
one file is compiled with `-fno-sycl-rdc`, which finishes its device code on the
spot with options of its own (see `CMakeLists.txt`).

## The bf16 conversion helpers are not free

`f2bf()` was a memcpy, a NaN branch and three integer ops; `bf2f()` a shift
through a memcpy. Both are now `sycl::ext::oneapi::bfloat16` — the same
round-to-nearest-even, one hardware instruction — and every bitwise gate still
passes, which is the check that the two roundings agree on the values this
engine sees.

It is worth a section because of the size of it. In a kernel that converts once
per output the hand-rolled form is invisible. In one that converts once per
weight BYTE it is the workload:

| Q8 decode GEMV, 6656 x 19968 | GB/s |
|---|---:|
| hand-rolled `rb()` + `bf2f()` | 235 |
| hardware round-trip on the weight only | 329 |
| hardware on both | **500** |

In the engine: 332 → 513 GB/s, and Q8 decode 18.7 → 26.9 tok/s. The hunt that
found it is written up in [comparison.md](comparison.md#what-the-sweep-found) —
the short version is that a microbenchmark of "the same kernel" is only
evidence if it is the same *text*.

## Kernel notes

* **RMSNorm** has two implementations chosen by shape alone (never by a runtime
  measurement, so a rerun cannot pick differently). The narrow one gives a row
  to one sub-group — right for prefill, where there are hundreds of rows. At
  decode there is exactly one row, and walking 6656 elements 32 at a time
  measured **68 µs**, ×4 per layer ×52 layers per token. The wide kernel spreads
  a row over 256 threads and is worth ~19% of decode. Sum of squares stays in
  f64 to match the twin; the B70 emulates it, and it is still not the
  bottleneck.
* **Decode GEMV** is oneDNN on a packed column: 776 GB/s against 700 for the
  best hand-written variant, on a card that streams 599–790 depending on the
  access pattern. The hand-written `k_gemv1` is kept as the `--no-dnnl`
  reference and as the self-check's second opinion.
* **Attention** is flash-style (S and P never materialize at bf16), one
  sub-group per (token, head). It is correct and naive; see below.
* Launch overhead on this stack is **1.3 µs**, so kernel count is not the
  problem and fusing for its own sake is not worth it.

## Tensor parallelism

`--shards N` splits every layer across N tensor-parallel shards; `--gpus M`
places them (shard `s` runs on card `s % M`). The two flags are deliberately
separate, and that separation *is* the dual-GPU gate: the shard count is what
changes the arithmetic — o_proj and mlp_down become partial sums — while the
card count only changes where it happens. So `--shards 2 --gpus 1` and
`--shards 2 --gpus 2` must agree **bitwise**, and `run_gpu_gates.sh` checks it
for prefill and decode.

| tensor | split | why |
|---|---|---|
| q_proj, gate, mlp_gate, mlp_up | rows (output dim) | contiguous slices, no communication |
| o_proj, mlp_down | columns (input dim) | each shard makes a partial `[H, n]` → all-reduce |
| lm_head | rows (vocab) | multiplier and softcap are elementwise and commute with the split |
| norms | replicated | 13 KB each; a broadcast costs more than the duplicate |
| embedding | one copy, in system RAM | 2.5 GiB, of which a forward wants 13 KiB per token |
| k_proj, v_proj, KV cache | by KV head when divisible | each shard needs only its GQA groups |

On two shards the 30B stores one KV head per shard and indexes it locally.
The single-KV-head tiny model still replicates the cache, so its GQA group
index uses the global query-head offset. Splitting the real model's cache
halved its size with identical prefill and decode logits at the eight tested
lengths from 1 to 4099.

The residual stream is replicated on every shard: each looks its tokens up
itself, in the one table, so there is no broadcast, and every replicated op
downstream is computed from identical inputs and so stays identical by
construction. The all-reduce sums in **shard order** on every shard for the same
reason — the norms that follow are replicated, so a one-ulp disagreement between
shards would compound rather than average out.

### The exchange must be serialized, and peer access enabled before the context

The all-reduce fires twice per layer, 104 times per token. Getting it wrong is
expensive: the first working version ran the exchange at **0.4 GB/s**, which
made TP prefill *worse* than no TP at all (70 tok/s against 549). Three
separate things were wrong, and only the third is obvious in hindsight.

1. **Peer access has to be enabled BEFORE the spanning context is created.**
   The Level-Zero V2 adapter establishes its cross-device mappings at context
   creation; enabling afterwards is not an error, it just silently leaves them
   absent. (gemma4 documents the same trap.)
2. **The copy is a PULL**, issued on the destination's queue, not a push from
   the source.
3. **The two legs must be serialized.** Letting both cards pull from each other
   concurrently is *bimodal* on this driver: the same 13.6 MB disjoint exchange
   measures 0.56 ms (48 GB/s) on one run and 639 ms on the next, with no change
   in size, alignment or aliasing. Serializing gives up the overlap and is
   stable at 27 GB/s — and PCIe is the limit either way, so nothing is lost.

| transport | exchange | prefill 512 |
|---|---:|---:|
| concurrent bidirectional pulls | 0.4 GB/s (bimodal) | 70 tok/s |
| **serialized peer pulls** (default) | **26.6 GB/s** | **1008 tok/s** |
| pinned host staging (`MUSE_GPU_XFER=host`) | 28.1 GB/s | 984 tok/s |

Host staging is kept as a fallback because it is immune to the concurrency
bug, but it is not needed: serialized peer copies are marginally faster
end-to-end and avoid the host hop entirely. `MUSE_GPU_PEER_PROBE=1` times the
peer path at two points in startup, which is how the bimodality was found.

### Memory

24.69 GiB of BF16 target weights per card, against 31.89 GiB physical. What is
left after the drafter and ~1.1 GiB of scratch holds KV, at 6.5 KiB per position
per card; [serving.md](serving.md#capacity-and-failing-at-startup) has the table.

For the current [1.5 measurements](../VERIFICATION.md#glimmer-15-on-two-arc-pro-b70s),
prefill loads eight adjacent token columns together for sandwich RMSNorm,
transposes the partial sums in local memory for the original f64 reduction,
and folds the post-norm into the residual add. Full-width projection outputs
land directly in the exchange slots. Both peer reads must finish before the
next projection may overwrite a slot.

## Measured, 30B BF16, two cards

Prompt of pseudo-random ids; CPU column is `muse-oracle --exec bf16` on the
same box (32-thread Zen 5, AVX-512, weights resident).

| | tensor parallel | layer split | CPU | vs CPU |
|---|---:|---:|---:|---:|
| prefill 128 | 638 tok/s | 549 | 60.7 | 10.5× |
| prefill 512 | 1008 tok/s | 941 | 67.2 | 15.0× |
| prefill 2048 | 860 tok/s | 623 | 64.1 | 13.4× |
| prefill 8192 | 551 tok/s | — | — | — |
| decode | **14.6 tok/s** | 8.89 | 1.13 | 12.9× |

With `--flash-prefill` (looser contract, see below):

| | flash tier | exact | vs CPU |
|---|---:|---:|---:|
| prefill 512 | **1173 tok/s** | 1008 | 17.5× |
| prefill 2048 | **1624 tok/s** | 860 | 25.3× |
| prefill 8192 | **1651 tok/s** | 551 | — |
| weight upload | 54.72 GiB in ~22 s | 51.88 in ~15 s | — | — |

Tensor parallelism is worth **1.67× on decode** and 1.39× on deep prefill over
the layer split, for ~1.4 GiB more per card.

Agreement with the bf16 twin after prefill 128 + 8 decode steps: **all 8
generated tokens identical**, argmax equal, top-64 overlap 98.4%, max abs logit
difference 0.125 — one bf16 ulp at that magnitude, which is what a different
reduction order costs.

### Where decode still loses

A GEMM-only benchmark of one decode token (52 layers × 8 projections, real
shapes, cached primitives) runs in **87.9 ms at 572 GB/s** on one card —
essentially its ceiling. Under TP each card streams half of that, so ~44 ms is
the floor, i.e. **~22 tok/s**. At 14.81 the engine is at 67% of it; the gap is
the per-layer small kernels and the 104 all-reduce round trips (1.5 ms of
transfer per token, plus their synchronization).

### Prefill attention: what was tried, and why it did not help

Attention is the dominant prefill cost at depth — 49% at T=2048 and **70% at
T=8192** — so it was the obvious target. Three restructurings were implemented
and measured, all of them bitwise-identical to the kernel they replaced (same
keys, same order, same per-key sub-group reduction, same online-softmax
updates; only the memory source and the scheduling changed):

| variant | attn @ 2048 | attn @ 8192 |
|---|---:|---:|
| untiled (baseline) | 1.176 s | 10.623 s |
| tiled through local memory | 1.202 s | **10.391 s** |
| tiled, flat loader with `e/D`, `e%D` | 1.447 s | — |
| tiled, reductions batched ahead of the softmax | 2.029 s | — |

Two findings worth keeping:

* **Integer division is not free.** The first tile loader indexed elements
  flat and computed `e / D`, `e % D` and `(jt+jj) % cap` per element. Xe has no
  hardware integer divide, and that alone made the tiled kernel *slower* than
  the untiled one. Hoisting to one division per thread recovered all of it.
* **Attention here is not bandwidth-bound.** Staging K/V in local memory is the
  textbook fix and it bought 2% at 8192 and nothing at 2048 — the L2 was already
  absorbing the reuse. Batching the reductions ahead of the softmax (they are
  independent; only the softmax updates are ordered) was worse still, because
  the local-memory round trip costs more than the pipelining saves.

The limiter is the **cross-lane reduction per (query, key) pair**, which the
exact-arithmetic contract requires: one sub-group reduction per key is what
reproduces the twin's dot product. No amount of staging or reordering removes
it.

What does remove it is computing `S = Q·Kᵀ` and `P·V` on the matrix engines —
which is the `--flash-prefill` tier below.

The tiled kernel stays the default for the exact tier: bitwise-equivalent,
marginally better at depth. `MUSE_GPU_ATTN=plain` selects the untiled one.

## Flash attention (`--flash-prefill`, `--flash-decode`)

Opt-in here, on by default in the server, and **a different numerical contract**,
which is exactly why it is opt-in.

The exact kernel folds keys into the running softmax one at a time; that per-key
schedule is what reproduces the twin, and it is also what forces a cross-lane
reduction per (query, key). The matrix engines want the scores of 16 keys at
once, and a decode step, which has one query, has to cut its keys into slices to
occupy more than 16 of the card's threads. Same function, different summation
schedule. It cannot be bitwise against the eager twin *or* the flash twin and is
gated on the logit envelope: asserting bitwise here would be asserting something
no such kernel can meet, which is the trap the eager/flash twin split already
exists to avoid.

`src/gpu/flash_attention.cpp` is one ESIMD kernel for every block width, from a
2048-row chunk to a single decode step. A hardware thread takes 16 queries that
read the same KV head and holds them in registers, together with their 16 x 128
accumulators and a 16 x 16 tile of scores, which takes nearly all of its 256
registers. Then, 16 keys at a time:

1. `S = Q · Kᵀ` on the matrix engines. K is read by 2D block loads that transpose
   on the way in, which is precisely the operand layout `dpas` wants, so the cache
   stays in plain row order;
2. mask, running maximum, `exp2`, running sum, all in registers;
3. `O += P · V` on the matrix engines.

Nothing but K and V is read in between, and nothing is written until the end.
That is the difference from what it replaced: two oneDNN matmuls with a softmax
kernel between them moved S and P through the cache four times per tile, and that
was most of the time. Decode had a third kernel of its own that split the keys but
never touched the matrix engines.

| ps per (head, row, key) | 2048 rows | 16 rows | 1 row |
|---|---:|---:|---:|
| before: matmul + softmax + matmul; split-K | 20 | 160 | 405 |
| **now** | **4.9** | **6.2** | **74** |

One row is bound by memory: 74 ps is the cache going by at 430 GB/s.

What to know before touching it:

* **Slices.** A block of fewer than 1024 threads' worth of queries has its keys
  cut into slices, merged at the end. How many, and which keys each one takes,
  follows from the block's shape and position and from nothing else, so a rerun
  cannot pick differently. They interleave with a period of 32K keys, so that any
  32K consecutive keys are work for the whole card; contiguous slices would leave
  most of it idle while a long context streams in from system RAM.
* **It resumes exactly.** The state (accumulators, maxima, sums, per slice) is
  f32, saved at the end of a launch and picked up by the next. Cutting the keys
  into launches differently cannot change a bit, and the tier below rests on it.
* **P is bf16**, because that is what the matrix engines take: about 1e-3 off the
  exact attention output, which is then rounded to bf16 anyway. Feeding them the
  rounding remainder as a second operand brings that to 2e-6. It costs prefill 28%
  and decode nothing, so decode does it.
* **Two loads in flight**, not one: with every register spoken for, that is all
  there is room for, and it was worth 20%. Having each thread prefetch a quarter
  of the rows that its neighbours need as well was another 8%.
* **head_dim 128 only.** Other shapes run the exact kernels, with a line on stderr
  saying so. That is why the gates have `tiny_wide`.

`flash-attention-test` holds the kernel against a float64 softmax on random data
over 32 shapes, windows, wrapped rings and split launches, with every row a query
must not see filled with huge values; `--bench` prints the table above by shape.

On the 30B, against the engine before it: 5% more prefill with an empty cache and
54% more behind 60 000 tokens, and decode that hardly depends on depth any more
([table](../VERIFICATION.md#the-whole-1048576-token-context)). Against the exact
kernels, after 40 001 tokens of real text: same argmax, mean logit difference 0.046
(the tier it replaced: 0.058), and 16.7 s of prefill instead of 155.

## DFlash drafter

`--assistant DIR` binds the block-diffusion drafter onto the same shards as the
target and runs one drafting round after prefill: `block_size - 1` = **15
proposals** from a block of an anchor plus 15 MASK tokens.

For 1.0, verified against the **f64 oracle**, not just the twin — on the tiny model and
on the real 30B, all 15 proposed tokens identical, on one card and on two.

The drafter is a different model with conventions that are each a way to be
quietly wrong, so they get their own code rather than flags on the target's:

* its RMSNorm rounds **before** the weight multiply (`w · bf16(x·rs)`, against
  the target's `bf16(x·rs·w)`), and every one of its norms is **plain** —
  including the ones whose names match the target's zero-centered sandwich
  norms;
* attention is **bidirectional** (no causal mask at all, only
  `|q_pos − kv_pos| ≤ sliding_window`) with an ordinary materialized
  max/exp/sum rather than an online update;
* the block's tokens are embedded with the target's **raw** table, and the head
  is the target's **bare** `lm_head` — no output multiplier, no softcap;
* q/k norms carry weights, unlike the target's weight-less pair.

The target's hidden states at `target_layer_ids` are captured on the way
through the forward pass (after each layer's final residual) rather than
recomputed. `h` is replicated across shards, so every shard captures its own
tap and the taps need no exchange.

`encoder.fc` (`fc` on 1.5) is `[H, taps·H]`. Concatenating the taps into an `[n, taps·H]`
buffer is the obvious reading of the reference and it grows with the prompt, so
instead the fc is kept as `taps` separate `[H, H]` blocks and accumulated —
each block column-sharded on its input, one all-reduce at the end.

On both versions a per-layer ring stores already projected, rotated context
keys and the corresponding values. Only fresh target rows pass through the
encoder and KV projections. A rewind invalidates the suffix; if it exposes
rows older than this ring, the larger tap ring rebuilds the window.
Neither the anchor nor the masks are cached as target context.

On 1.5 the dynamic convolutions run on the GPUs. Each shard returns the
top 16 candidates per 512-token vocabulary tile rather than the entire head.
The host merges those shortlists and scores only the live predecessor row
of the [DFlash-2 selector](../ARCHITECTURE.md#glimmer-15-dflash-2), using
the memory-mapped codebooks. The full verification logits still reach the
ordinary sampler, transposed on the device during softcapping.

### Speculative decoding (`--draft-rounds N`)

Per round: one drafter forward proposes 15 tokens, then **one** target forward
over `[bonus ++ candidates]` verifies them all at once. Acceptance is HF's
ordinary assisted-decoding rule. Unlike the oracle's loop, which re-runs the
whole target forward over the full candidate sequence each round, this keeps
the KV cache and forwards only the new rows — rolling back after a partial
accept is just `len_`, since the rejected positions get overwritten next round.
Gated on producing the **same sequence** as the oracle's loop, which is what
actually checks the rollback.

30B, BF16, two cards, 20 rounds:

| prompt | tokens/round | tok/s | vs plain decode (14.76) |
|---|---:|---:|---:|
| fact | 2.85 | 33.4 | 2.3× |
| **code** | **11.0** | **119.9** | **8.1×** |
| prose | 2.15 | 25.2 | 1.7× |

Acceptance is what decides it, and it is extremely prompt-dependent: code
drafts 11 of 15 tokens per round, prose barely 2.

Cost per round is **draft 16 ms, verify 75 ms** — the 5-layer drafter costing
~20% of the 52-layer target, which is the right proportion. Getting there took
one fix worth recording: the taps were first stored **f32**, making the context
projection an `f32 × bf16` matmul, which oneDNN can only serve from a reference
kernel. That single GEMM was **435 ms per round — 98% of the drafter's cost, and
1000× its bandwidth budget**. The target's hidden states only ever hold
bf16-representable values (every residual rounds), so storing the taps as bf16
row-major is exact and makes it an ordinary DPAS GEMM: 8.696 s → 0.026 s over 20
rounds, and speculative decoding went from *slower* than plain decode to 8×
faster.

A second, smaller one: oneDNN JITs per shape, and the drafter's context length
grows every round, so every round was a fresh JIT. Row counts are now rounded up
to power-of-two buckets (`row_bucket`), which collapses that to ~log₂(max_seq)
shapes. The extra rows are computed and discarded — free of consequence, since
GEMM rows are independent, KV rows past the live length are never read, and
context rows past `n` are never copied forward.

### Memory

| | per card |
|---|---:|
| target, BF16, TP | 27.36 GiB |
| + drafter, BF16, sharded | **29.80 GiB** |
| + drafter, Q8_0 (`--q8-assistant`) | **28.75 GiB** |

`--q8-assistant` quantizes the drafter independently of the target — the build
plan's recommended shape. Its dimensions all divide by 32, so it quantizes
cleanly: 4.89 → **2.79 GiB**, with *identical* drafted tokens and an identical
acceptance pattern on the test prompts. It costs throughput, though, because
the drafter's GEMMs are only 16 rows wide and go through the same
dequantize-to-scratch path prefill uses — reading the weight, writing bf16, and
reading it back, i.e. 3× the traffic of just reading bf16:

| drafter tier | VRAM | draft/round | spec tok/s (code) |
|---|---:|---:|---:|
| BF16 | 4.89 GiB | 16.0 ms | 122.5 |
| Q8_0, dequantize-to-scratch | 2.79 GiB | 48.0 ms | 89.3 |
| Q8_0, scalar small-M GEMM | 2.79 GiB | 36.0 ms | 100.3 |
| **Q8_0, int8 DPAS** | **2.91 GiB** | **15.4 ms** | **123.3** |

The quantized drafter is now **faster than BF16 as well as smaller** — the 25%
penalty is gone. Getting there took three attempts, and the first two are worth
recording because they were both reasonable and both wrong.

**Dequantize-to-scratch** (the prefill path) expands the weight to bf16 so the
matrix engines can run: 3× the traffic, 48 ms.

**A scalar small-M GEMM** reads the weight once and reuses each dequantized
value across all 16 rows. Better — 36 ms — but it gives up the matrix engines,
and at M = 16 the arithmetic intensity is 16 FMA per weight element. A scalar
kernel pays ~35 operations per weight byte, which costs more than halving the
bytes saves. Measured at the drafter's shape (M=16, 6656→9984):

| | time | effective |
|---|---:|---|
| bf16 via oneDNN | 0.231 ms | 576 GB/s — the streaming ceiling |
| q8 → bf16 dequant + same GEMM | 1.955 ms | traffic-bound |
| q8 scalar small-M | 0.792 ms | 90 GB/s — ALU-bound |
| **q8 int8 DPAS** | **0.154 ms** | **459 GB/s** |

**int8 DPAS** is what actually wins, and it works because of a coincidence of
constants: **Q8_0's block is 32 and the int8 DPAS K is 32**, so there is exactly
one DPAS per block and the accumulator can be flushed and scaled every block —
which is precisely what per-block scales require, and precisely what oneDNN's
int8 path (per-tensor or per-column scales only) cannot express.

Four things it needs:

* **VNNI-packed weights.** `use::b` wants `[k/4][N][4]`; the quants are packed
  into one contiguous 512-byte tile per (16-output, 32-input) pair at load, and
  the scales transposed to `[block][out]` so a tile's 16 scales are contiguous.
* **Quantized activations.** DPAS operand types must match, so s8 × s8. This is
  a looser contract than the bf16 path — the activations lose precision too —
  which is why it is gated on proposed *tokens* against the f64 oracle rather
  than on any bitwise property. It is llama.cpp's MMQ shape.
* **Hoisted accumulator coordinates.** `get_coord()` gives each work-item the
  (row, col) of its accumulator elements, which is how the per-column weight
  scale and per-row activation scale get applied. Fetching them per block rather
  than once cost **3×** (0.624 → 0.231 ms), and transposing the scale arrays so
  a block's 16 values are contiguous was most of the rest.
* **One output tile per sub-group.** Giving a sub-group 2 or 4 tiles to amortize
  the activation load *lost*, badly — the compiler reports spilling at 4 and 8
  tiles. Wider work-groups were the win instead: 16 → 256 threads took it 0.180
  → 0.154 ms.

`k_proj`/`v_proj` stay BF16 even in the Q8 drafter tier: they are the only
drafter GEMMs whose row count is the context length rather than the block, so
they cannot use this path, and quantizing them would mean carrying a second
weight layout to save 64 MB.

The gate earned its keep here: a stride mismatch between the activation-scale
array (padded to the DPAS tile height of 16) and the kernel's reader (using the
live row count) produced correct tokens on the 30B, whose block *is* 16, and
wrong ones on the tiny model, whose block is 4.

Against 31.89 GiB physical, so BF16 target **and** BF16 drafter do fit two
cards — which the build plan predicted would not happen (it budgeted 2.38
GiB/card for the drafter and expected the margin to run out). Sharding the
drafter the same way as the target is what buys it. It is still tight, and a
quantized drafter remains the comfortable configuration.

## Vision tower

`--pixels FILE --grid t,h,w` runs the 50-layer ViT on the cards and scatters its
output at the image/video placeholder tokens, after the embedding norm.

| 1024 patches, 30B tower | |
|---|---:|
| CPU (bf16, 32 threads, AVX-512) | 11.391 s |
| **GPU (2 cards)** | **0.547 s** |
| | **20.8×** |

Everything that is an **index** rather than an arithmetic result is computed on
the host by the already-gated code in `vision.hpp` — the window permutation, the
`cu_seqlens` segment bounds, the bilinear position taps, the 2-D rope table, the
pixel-shuffle source map. Those are the parts carrying the fiddly conventions
(the w/h flip and +1, the `[fw|fh|fw|fh]` frequency layout, the channel-major
merge), and reimplementing them on the device would be reimplementing the traps.
The device does arithmetic only.

Two things the tower does that the text stack does not, and both are separate
kernels rather than flags:

* **LayerNorm, not RMSNorm** — it subtracts a mean and carries a bias.
* **Every projection has a bias.** On the column-sharded ones (`o_proj`,
  `fc2`) the bias is added *after* the all-reduce; adding it per shard would add
  it `nshard` times.

### Accuracy: read this against the twin, not the oracle

The tower in bf16 is genuinely noisy — 50 LayerNorm layers accumulate — and the
right reference is the CPU bf16 twin's own deviation, not zero. On the 30B with
80 patches:

| | max abs | cos (min per row) |
|---|---:|---:|
| CPU bf16 twin vs f64 oracle | 3.386 | 0.9668 |
| **GPU vs f64 oracle** | **3.347** | **0.9808** |
| GPU vs CPU bf16 twin | 1.875 | 0.9965 |

The GPU is *closer to the oracle than the CPU twin is*, so it has introduced
nothing beyond bf16. GPU and twin also agree on the top-3 ordering where the f64
oracle differs — bf16 flips a near-tie, on both of them, the same way. At 1024
patches, GPU vs twin is cosine 0.9843 min / 0.9990 mean.

The gate encodes exactly this: the GPU's distance from the **oracle** must not
exceed 1.5× the **twin's** distance from the oracle. Comparing GPU to twin
directly and calling the difference an error would be comparing two reduction
orders and blaming one of them.

## VRAM

The footprint is **static and checked**. Everything is allocated during
construction and `bind_*`; `--seal N` then arms a tripwire (1 = log, 2 =
refuse) so any later device allocation is a startup-shaped failure rather than
a mid-request OOM.

### Prewarm, and why the seal alone was not enough

A seal only catches allocations that go through `dalloc()`. It cannot see the
ones the *libraries* make: oneDNN builds a primitive, a kernel, and a workspace
per distinct matmul shape, out of its own allocator, the first time that shape
is asked for. So an engine could pass `--seal 2` on the prompt it was tested
with and still allocate on the next one — which, for a served model sitting at
2 GiB of headroom, is the failure mode the seal exists to prevent.

Three changes close it:

1. **Prefill GEMM widths are bucketed** by `prefill_bucket`: a compact
   16-column path for verification, then 64, 128, 192, 256, 384, 512, 768,
   1024, 1536, 2048. The bucket is also the physical stride. The batched
   matmul cache keys include the input strides because equal tile dimensions
   can now refer to different layouts. A GEMM's output columns are
   independent, so computing a few extra and never reading them changes no
   result — and it collapses the reachable shape set from "one per prompt
   length" to `log2(chunk)`. Below the arithmetic-intensity knee it is nearly
   free: a 20-row chunk and a 64-row chunk stream the same weights, which is
   the whole cost at that width.
2. **Flash attention builds nothing at run time.** Its tiles used to be matmuls
   too, one primitive per tile shape. The kernel is compiled ahead of time and
   takes any number of rows and keys.
3. **`prewarm()`** then drives every one of those shapes: each width bucket, the
   first chunk of a context and the last one it can hold, a one-token decode at
   the very end, every drafter context bucket, a speculative verification block,
   and the tower at its bound patch count, before the seal is armed. No shape
   depends on depth, so only the widest block goes all the way. It *speeds prefill
   up* (1546 vs 1446 tok/s when it was introduced), because the primitive-build
   cost moves to startup where it belongs.

`--seal-probe` is the check, and it has to run inside one process (a fresh one
reloads 55 GiB and re-warms everything, which is exactly what it would have to
avoid doing to prove anything). It sweeps 15 prompt lengths straddling every
bucket boundary — 1, 2, 3, 7, 63, 64, 65, 127, 128, 129, … — with three decode
steps and a drafting round each, twice, under `--seal 2`, and compares free
VRAM:

```
[gpu] prewarm 1.40 s (widths 64 128 256 512 + decode, depth 8192)
[gpu] card 0: 3.93 GiB free after prewarm
[gpu] allocations sealed (mode 2) at 55.11 GiB
[seal-probe] card 0: 0 bytes drift (steady state), 0 first-touch
[seal-probe] card 1: 0 bytes drift (steady state), 0 first-touch
```

On the tiny model the first pass shows a **fixed 320 KiB** the Level-Zero
runtime takes on its own account the first time this mix of kernels runs — it
appears once, at the third prompt, and is byte-identical whether the prompts
after it are 63 tokens or 129, which is what says it is not per-shape growth.
The gate bounds it and gates the steady state at exactly zero. On the 30B it
does not appear at all.

A post-seal allocation now prints a backtrace, because a byte count alone does
not tell you which surface grew and by the time it is reported the stack is
gone.

What is already saving VRAM:

* **Sliding-window KV ring.** The 39 sliding layers hold `sliding_window +
  chunk` rows, not `max_seq` — their cache is independent of context length.
  Only the 13 global layers grow, by 512 bytes per layer per token per card
  with two shards.
* **No S-sized attention scratch on the text path.** The kernels carry the online
  softmax in registers, so there is no per-work-group score buffer and therefore
  no SLM-bound context ceiling. (gemma4 hit exactly that: their global attention
  keeps all `S` scores in 128 KiB of SLM and aborts past ~32 K.)
* **One embedding table, in system RAM.** 2.5 GiB per card was 410 000 positions
  of KV cache, spent on 1 ms per prefill block. Every card reads the one pinned
  copy directly. The RoPE tables stay on the host as well, and each forward
  uploads the rows it is about to use: 512 bytes a token, instead of 512 MiB per
  card at 1M.
* **`--vision cpu`.** The tower is ~1.86 GiB/card once sharded. Running it on
  the CPU keeps that out of VRAM entirely, and the CPU path is the
  bitwise-gated one:

  | | tower forward | VRAM |
  |---|---:|---:|
  | `--vision gpu` | **0.545 s** | 29.24 GiB/card |
  | `--vision cpu` | 13.071 s | **27.37 GiB/card** |

  For one image per request against a long generation, trading 12.5 s for 1.86
  GiB is often the right way round; for image-heavy serving it is not. Both are
  one flag.

Two techniques from gemma4 that do **not** transfer, checked rather than
assumed:

* **`k = v` dedup.** Muse Glimmer's `k_proj` and `v_proj` are different tensors
  (max abs difference 6.8e-2 on layer 0), so there is nothing to dedup. It would
  not be worth much anyway: 2 KV heads make the cache tiny to begin with.
* **oneDNN Q8 matmul.** See the Q8 section — grouped scales are unsupported in
  this build.

## KV cache in system RAM (`--kv-resident`)

Only the 13 global layers' cache grows with context: 6.5 KiB per position per
card, so 6.5 GiB at 1 048 576. A BF16 target with a Q8 drafter leaves 4. So each
global layer keeps its first positions in VRAM and the rest in pinned system RAM,
and attention reads the rest through a small ring in VRAM.

| `--kv-resident` | |
|---|---|
| `vram` | all of it on the cards, or refuse to start (`muse-gpu`'s default) |
| `auto` | what fits beside everything else, the rest in RAM (the server's default) |
| `host` | everything in RAM but for a few rows |
| `N` | the first N positions on the cards |

The idea and the flag are [basalt](https://github.com/jesdga95/basalt)'s, which
spills whole layers and stages each through a buffer the size of a layer. Here it
is by *position*: a conversation that ends before the boundary never touches the
bus, whatever `--max-seq` is, and past it only the rows past it do.

**Placement cannot change an answer.** Not "within tolerance": the attention kernel
visits the same keys in the same slices and resumes from one launch to the next
exactly, so any placement is bit-identical to any other. `run_gpu_gates.sh` checks
that over units, rings, chunk widths, shards and speculation on the tiny model, and
the 30B was checked with a 40 001-token prompt, 20 speculative rounds and 12
decode steps: same logits, bit for bit, with 100%, 75% and 0.6% of the cache on
the cards.

### One copy engine

PCIe 5.0 x8 moves 28 GB/s to each card, both at once, and a global layer comes
round every four, so the obvious plan is to copy the next one's rows in while the
three sliding layers between them compute. The trap is that a card has **one copy
engine** and the all-reduce needs it 104 times per forward:

| how the KV stream is submitted | cost to an all-reduce |
|---|---|
| a second queue | +340 µs each: the engine time-slices, and a 22 ms forward took 57 |
| a second, low-priority queue | none, until a kernel waits on it; then the card hangs |
| **the same queue, as much as fits before the next all-reduce** | none |
| the same queue, 20% more than fits | +20 to 110 µs |

So the all-reduce and the stream share one in-order queue, and behind each
all-reduce go only as many bytes as will be gone before the next. `pace_stream()`
times the bus and a few forwards at startup to know how many that is. When a
forward needs more than that way of working can carry, the bus sets its pace
anyway, and every gap is filled to the brim: what an all-reduce then loses, the
next global layer does not wait.

New rows are the other direction. A kernel computes them into the ring and another
writes them home, because the driver may perform a small `memcpy` on the host and
block the submitting thread for it.

The ring is 160 MiB, in units of 8192 rows (4 MiB of K and V). It has to hold what
the bus delivers while nothing is consuming, which for a verification block is
about 39 units. With 32 the bus stood still for part of every cycle, and
verification at 1M took 165 ms instead of 155.

### What it costs

[VERIFICATION.md](../VERIFICATION.md#the-whole-1048576-token-context) has speeds by
depth. Up to the boundary, 642 048 positions for a BF16 target with a Q8 drafter,
only the attention itself grows: decode goes from 18.2 to 17.3 tok/s. Past it,
prefill still computes for longer than it waits, and decode and verification do the
reverse: at 1 040 000 a step needs 2.5 GiB per card from system RAM, 95 ms at 28
GB/s, and takes 105. That is also why speculation matters more out there. A
verification block of 16 takes 112 ms, because it reads the same rows as one token.

### Rewinding

The sliding layers' rings and the drafter's taps last for `chunk` more tokens and
are then overwritten, while the global layers keep every row. Going back further
used to mean the whole prompt again, and at 1M that is a quarter of an hour
because an answer ran past 2048 tokens. `save_rings()` copies what would be lost,
0.2 GiB, to system RAM in a few milliseconds, and `load_rings()` puts it back.
`Engine.mark()` in `serve/engine.py` decides where:
[serving.md](serving.md#cross-turn-prefix-reuse).

## How much context fits (historical 1.0 runs, before KV sharding)

Measured end to end — prefilled and decoded, not just allocated. `--flash-decode`
is required past ~2K (see below); `--ids-file` reads long prompts, which exceed
the argv limit.

| configuration | max context | prefill | decode @ full |
|---|---:|---:|---:|
| BF16 | **131 072** (the model's max) | 1143 tok/s | 5.67 tok/s |
| Q8_0 | **131 072** | 946 tok/s | 5.70 tok/s |
| BF16 + BF16 drafter | ~16 384 | — | — |
| BF16 + Q8_0 drafter | **131 072** (0.36 GiB/card left) | — | — |
| Q8_0 + Q8_0 drafter | **131 072** | — | — |

**And the answer is still in there.** Speed at depth is not retrieval at depth,
so `tools/longctx.py` places one distinctive sentence at a known fraction of a
haystack and asks for it back, with the needle randomized per run so a pass
cannot come from memorization:

| prompt | needle at 5% | 50% | 95% |
|---:|---|---|---|
| 4 161 | found | found | found |
| 16 491 | found | found | found |
| 65 632 | found | found | found |
| **131 517** | **found** | **found** | **found** |

12 of 12, the last three at 111 s of prefill each. Until this existed the
131 072 claim was "it prefills and decodes", which is a different claim.

The historical BF16 target with a Q8 drafter prewarmed and served at the
**full 131 072**, leaving 0.36 GiB/card. See the [current capacity
planner](serving.md#capacity-and-failing-at-startup) for the sharded layout.

So **the 30B runs its full 131 072-token window on two cards, on either tier** —
114.7 s to prefill 131 072 tokens. The KV cache is only 3.56 GiB there, because
39 of 52 layers are sliding and hold `window + chunk` rows regardless of context;
only the 13 global layers grow, at 1 KiB per layer per token.

**The drafter used to cap context, and it was the taps rather than its weights.**
DFlash reads the target's hidden states at 5 layers, and holding them for the
whole context costs `5 × max_seq × H × 2` bytes per shard — 4.4 GB at 64 K.

But the drafter's own attention is sliding-window 2048 and its block sits at
`pos0 == n`, so any context position older than `n − window` is masked out and
contributes **exactly zero**. Truncating to that window is therefore
arithmetically identical to the reference, not an approximation — and it lets
the taps live in a `window + chunk` ring exactly like the KV cache. Saving
only each shard's encoder input columns now costs **136 MB per shard** at
chunk 2048 regardless of context.

Two consequences of the truncation, both load-bearing: a key ROW is no longer
its absolute position, so the drafter's rope and its attention mask both take a
`kbase = n − W` offset. And the window is gathered out of the ring into a
contiguous buffer before the context GEMM — reading the ring directly would
split every round's range at the wrap point into runs whose lengths change every
round, and oneDNN JITs per shape, so that just trades the memory back for JIT
churn.

That moved the ceiling from ~8 K to 16 K; sizing the Q8 dequant scratch by which
tier is *actually* quantized (a Q8 drafter never expands the vocab head — that
is the target's) took BF16+Q8 to 64 K, and Q8+Q8 now reaches the **full 131 072
window with a drafter attached**.

## Decode falls off with context unless you split the keys

At decode there is ONE query, so the exact attention kernel launches `nqs`
sub-groups — 16 of ~256 Xe-cores — and each walks the whole key range serially.
Cost is linear in context and the card is idle. Measured as **72-82% of decode
time** past 2 K.

`--flash-decode` splits the key range across threads, each producing a partial
`(max, sumexp, accumulator)`, then merges them. The history, on 1.0:

| context | exact | split-K | + 64-key slices |
|---|---:|---:|---:|
| 2 048 | 4.48 tok/s | 10.27 | **15.80** |
| 4 096 | — | 10.22 | **15.71** |
| 8 192 | 2.89 | 10.19 | — |
| 16 384 | 1.95 | 10.02 | **14.85** |
| 65 536 | — | 7.53 | **12.79** |

The third column is a later correction, and it is worth the retelling because
the first version looked finished. One sub-group runs one slice, so the slice
width *is* the occupancy: at 16 query heads a 512-key slice gives 8 slices and
128 work-groups, about 6% of the card. "Flat" was flat at the wrong level.

What was still wrong with it only showed further out, and none of it was
bandwidth:

* `(j + u) % cap` per key. Xe has no integer divide, and that was *half* of decode
  attention at any depth. The exact prefill kernel had made the same mistake once.
* A slice kept growing past 16K of context, and a launch can never be shorter than
  its longest slice.
* With more slices than threads, running head by head instead of slice by slice
  means no two heads ever share a cache line.

Decode now runs the same kernel as everything else ([above](#flash-attention---flash-prefill---flash-decode)),
which reads the keys once for all 16 heads, and the falling-off is gone: 18.2
tok/s at 2048 and 17.5 at 524 288. It runs from the first token on, too. The exact
kernel used to take everything below 1024 tokens of context, where it is already
down to 12.2 tok/s.

## Are the matrix engines actually used?

Yes. oneDNN reports `jit:gemm:any` for the prefill shapes, which names the
dispatcher rather than the kernel — but **173 TFLOP/s bf16** is not reachable
without XMX/DPAS (the vector ALUs would give roughly 20-40), so the systolic
path is what runs. Flash attention puts `Q·Kᵀ` and `P·V` on the same engines.

## Q8_0 weight tier (`--q8`)

Quantized at load from the same BF16 checkpoint with llama.cpp's
`quantize_row_q8_0_ref` semantics (per 32 elements: `d = amax/127` in f16,
`q = round(x/d)`). Quants and scales are kept in **separate** arrays rather than
llama.cpp's interleaved 34-byte block, so the GEMV reads a whole row of quants
contiguously and touches scales 32× less often.

| 30B, 2 cards | VRAM/card | decode | prefill |
|---|---:|---:|---:|
| BF16 | 27.36 GiB | 14.76 tok/s | 635 tok/s |
| **Q8_0** | **15.71 GiB** | 15.07 tok/s | 245 tok/s |
| Q8_0, `MUSE_GPU_Q8_BLOCKDOT=1` | 15.71 GiB | **21.10 tok/s** | 245 tok/s |

**1.74× less weight VRAM**, and it generates the same 16 tokens as BF16 on the
test prompt.

### Prefill is slower, and that is oneDNN's doing

oneDNN on this stack has **no grouped-scale path at all** — measured, not
assumed:

| configuration | accepted? |
|---|---|
| bf16 × s8, per-32 grouped scales (f16 or f32) | **no** |
| f16 × s8, per-32 grouped scales | **no** |
| bf16 × s8, per-column scales | yes, but `ocl:ref` (the reference kernel) |
| bf16 × s8, grouped, transposed strides | no (`unsupported format tag`) |

Q8_0 needs per-32 scales by construction, so the matrix engines cannot consume
it directly. Prefill therefore expands each weight into a BF16 scratch tile and
runs the ordinary DPAS GEMM on it — which costs a write and a re-read of the
tile, hence 245 vs 635 tok/s. **Q8 here is a memory-and-decode tier, not a
prefill one.**

### Two dot arithmetics, and the choice is real

llama.cpp's Q8_0 dot sums a block of products and scales once at the end. The
prefill path *cannot* do that — it materializes `bf16(q·d)` per element so the
matrix engines can run. Taking the fast form at decode makes decode disagree
with prefill **inside one tier**, so a token this engine generated would not be
reproduced by prefilling the same sequence. The default therefore matches
prefill and is chunk-invariant; `MUSE_GPU_Q8_BLOCKDOT=1` selects llama.cpp's
semantics and buys 40% of decode back.

(`BLOCKDOT` is a template parameter, not a flag. As a runtime branch inside the
unrolled inner loop it cost **12×** — 16.2 → 1.31 tok/s — because both arms stay
in the loop body and the accumulators spill.)

### The bug worth remembering

The first version hand-rolled `f32_to_f16` and **flushed subnormals to zero**.
That is not a corner case: up to **1.25% of Q8_0 blocks** in this checkpoint
have a scale below f16's smallest normal (6.1e-5), so ~1% of every weight matrix
was silently zeroed. The model still ran, still put the right token first, and
still looked plausible — it had just lost most of its accuracy (logits differed
from BF16 by **9.98 on a scale of 11**, top-64 overlap 41%). Using the
compiler's `_Float16` conversion instead fixed it: max 0.31, top-64 89%, and the
generated tokens became identical to BF16.

Gating is against the **f64 oracle**, never the bf16 twin bitwise: 8-bit weights
are a separate accuracy tier, roughly 3× wider than bf16, and asserting the twin's
band would be asserting a contract Q8 is not trying to meet.

### Constraint

Every quantized matrix needs its input dimension divisible by 32. The tiny gate
model must therefore run Q8 at `--shards 1`: at 2 shards its `o_proj` column
slice is 16 wide. The 30B's slices are 2048 and 9984, both fine.

## Gates (`run_gpu_gates.sh`)

| gate | what it protects |
|---|---|
| gpu == bf16 twin | the referee contract |
| chunk invariance 1…16 | the sliding ring holds `window + chunk` rows |
| oneDNN == hand-written GEMM | the one-column bug above, permanently |
| decode == prefill | the decode path is not a second implementation |
| rerun bit-identical | determinism |
| shards 2: 1 card == 2 cards, prefill **and decode** | tensor-parallel placement is not arithmetic |
| 2-card rerun bit-identical | the all-reduce is order-fixed |
| flash kernel vs a float64 softmax, 32 shapes | windows, wrapped rings, idle lanes, resuming: where a logit gate would not see it |
| flash tier no further from the f64 oracle than 1.5x the exact tier | the looser tier is still the same function, prefilled and decoded |
| flash tier differs from the exact tier | the tier is actually active |
| flash tier rerun + 1 card == 2 cards, bitwise | looser numerics, not sloppy ones |
| KV in system RAM == KV in VRAM, bitwise, six ways | placement is not arithmetic |
| the exact tiers refuse a split cache | they cannot read it, and must not read zeros |
| rewinding past the rings == never having gone on, bitwise | the copies the server's prefix reuse returns to |
| drafter proposals == the f64 oracle's | the drafter's four inverted conventions |
| q8 drafter (int8 DPAS) proposals == the f64 oracle's | quantized activations are still the same function |
| drafter: 1 card == 2 cards | the drafter shards like the target |
| spec sequence == the f64 oracle's | the accept rule and the cache rollback |
| spec loop rerun deterministic | oneDNN's atomic split-K, which a single-forward gate cannot see |
| vision features within the twin's own deviation of the oracle | the tower, judged against bf16 rather than against zero |
| q8 argmax + top-k vs the f64 oracle | a separate accuracy tier, gated on its own terms |
| q8 chunk-invariant + rerun bitwise | decode and prefill agree inside the tier |
| image+text logits argmax + top-20 | the features land at the right token positions |
| sealed engine: 15 prompt lengths, no post-seal alloc, no VRAM drift | the footprint really is static, including the libraries' |
| the seal fires without prewarm | a tripwire nobody has seen trip is untested code |

`MUSE_GPU_TRACE=<dir>` dumps the residual stream per layer (row-major `[n, H]`),
which is how the oneDNN bug was localized to the head. `MUSE_GPU_PROFILE=1`
prints per-stage attribution; it inserts a queue wait per stage, so it changes
what it measures and is a diagnostic, not a throughput report.
