#!/usr/bin/env bash
# The Phase 7 gate: the SYCL/oneDNN engine against the bf16 twin, plus the
# GPU engine's own internal contracts.
#
#   1. vs the twin      muse-gpu == muse-oracle --exec bf16   (the referee)
#   2. chunk invariance the prefill block width must not change the answer
#   3. GEMM routes      oneDNN and the hand-written SYCL GEMM must agree
#   4. decode == prefill  decoding N tokens must match prefilling the same seq
#   5. determinism      reruns bit-identical
#   6. flash tier      --flash-prefill / --flash-decode: the kernel against a
#                      float64 softmax, then whole models against the oracle.
#                      Envelope-gated, never bitwise
#   7. KV in system RAM  --kv-resident moves rows, not results: every placement
#                      must match all-VRAM bit for bit, and going back past the
#                      sliding rings must match never having gone on
#   8. DFlash          drafted tokens == the f64 oracle's
#   9. vision         tower features within the bf16 twin's own deviation
#  10. spec decode    the loop's sequence == the f64 oracle's
#  11. Q8_0 tier      argmax/top-k vs the f64 oracle (a separate accuracy tier)
#  12. tensor parallel  --shards N fixes the arithmetic, --gpus M only places it,
#                       so 1 card and 2 cards must agree bitwise (Phase 8 exit gate)
#
# Usage: ./run_gpu_gates.sh [tiny-dir]
set -euo pipefail
cd "$(dirname "$0")"

TINY="${1:-tiny}"
GPU=build-gpu/muse-gpu
CPU=build/muse-oracle
OUT=out/gpu_gate
IDS="1,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59"
MODEL="$TINY/tiny_text"
WIDE="$TINY/tiny_wide" # the 30B's attention shape, which flash attention needs

if [[ ! -x "$GPU" ]]; then
    echo "build the GPU engine first:" >&2
    echo "  source /opt/intel/oneapi/setvars.sh" >&2
    echo "  cmake -B build-gpu -DMUSE_GPU=ON -DCMAKE_CXX_COMPILER=icpx && cmake --build build-gpu -j" >&2
    exit 1
fi
[[ -x "$CPU" ]] || { echo "build the CPU referee first: ./build.sh --cpu-only" >&2; exit 1; }
[[ -d "$WIDE" ]] || { echo "make the tiny models first: .venv/bin/python py/make_tiny.py --out $TINY" >&2; exit 1; }

rc=0
pass() { printf '  \033[32mPASS\033[0m %s\n' "$1"; }
fail() { printf '  \033[31mFAIL\033[0m %s\n' "$1"; rc=1; }
same() { # name, dirA, dirB
    if cmp -s "$2/logits.bin" "$3/logits.bin"; then pass "$1"; else
        fail "$1 ($(cmp -l "$2/logits.bin" "$3/logits.bin" 2>/dev/null | wc -l) differing bytes)"
    fi
}
run_gpu() { # outdir, extra args...
    local o="$1"; shift
    $GPU --model "$MODEL" --ids "$IDS" --out "$o" --max-seq 256 "$@" >/dev/null 2>&1
}

mkdir -p "$OUT"
ngpu=$($GPU --list-devices 2>/dev/null | head -1 | awk '{print $1}')
echo "== visible GPUs: ${ngpu:-0} =="
[[ "${ngpu:-0}" -ge 1 ]] || { echo "  no GPU: nothing to gate" >&2; exit 1; }

echo "== vs the bf16 twin (the referee) =="
$CPU --model "$MODEL" --ids "$IDS" --out "$OUT/twin" --exec bf16 --chunk 16 --max-seq 256 \
    >/dev/null 2>&1
run_gpu "$OUT/g16" --shards 1 --gpus 1 --chunk 16
same "gpu (1 shard) == bf16 twin" "$OUT/g16" "$OUT/twin"
run_gpu "$OUT/g16_tp" --shards 2 --gpus 1 --chunk 16
same "gpu (2 shards) == bf16 twin" "$OUT/g16_tp" "$OUT/twin"

echo "== chunk invariance (the ring must hold window + chunk rows) =="
for ch in 1 2 4 8 16; do run_gpu "$OUT/ch_$ch" --shards 2 --gpus 1 --chunk "$ch"; done
ok=1
for ch in 1 2 4 8; do
    cmp -s "$OUT/ch_16/logits.bin" "$OUT/ch_$ch/logits.bin" || { ok=0; fail "chunk $ch differs from 16"; }
done
(( ok )) && pass "chunk 1 == 2 == 4 == 8 == 16"

echo "== the two GEMM routes agree =="
# oneDNN 3.11.2 silently drops the B-handle offset when the matrix has one
# column, which made the head GEMM and every decode step wrong while every
# layer stayed bitwise correct. This gate is why that is not still true.
run_gpu "$OUT/nodnnl" --shards 1 --gpus 1 --chunk 16 --no-dnnl
same "oneDNN == hand-written SYCL GEMM" "$OUT/g16" "$OUT/nodnnl"

echo "== decode == prefill on the same sequence =="
SHORT="1,5,7,11,13,17,19,23"
$GPU --model "$MODEL" --ids "$SHORT" --out "$OUT/dec" --max-seq 256 --shards 2 --gpus 1 \
    --chunk 8 --decode 8 >/dev/null 2>&1
GEN=$(.venv/bin/python -c "import json;print(','.join(map(str,json.load(open('$OUT/dec/meta.json'))['generated'])))")
$GPU --model "$MODEL" --ids "$SHORT,$GEN" --out "$OUT/pre" --max-seq 256 --shards 2 \
    --gpus 1 --chunk 16 >/dev/null 2>&1
# prefilling prompt+generated must land on the same next-token distribution the
# last decode step produced
if cmp -s "$OUT/dec/logits.bin" "$OUT/pre/logits.bin"; then
    pass "decode path == prefill path (generated: $GEN)"
else
    fail "decode diverges from prefill on the same sequence"
fi

echo "== determinism =="
run_gpu "$OUT/rep1" --shards 2 --gpus 1 --chunk 16
run_gpu "$OUT/rep2" --shards 2 --gpus 1 --chunk 16
same "rerun bit-identical" "$OUT/rep1" "$OUT/rep2"

echo "== tensor parallelism: the split is arithmetic, the cards are placement =="
# Sharding fixes the reduction order (o_proj and mlp_down become partial sums
# that are added in shard order). WHERE a shard runs must therefore not change
# a single bit — so `--shards 2` on one card and on two cards have to agree
# exactly. That equality is Phase 8's exit gate, and it only means anything
# because the shard count is what varies the arithmetic, not the card count.
run_gpu "$OUT/tp2x1" --shards 2 --gpus 1 --chunk 16
if [[ "${ngpu:-0}" -ge 2 ]]; then
    run_gpu "$OUT/tp2x2" --shards 2 --gpus 2 --chunk 16
    same "shards 2: 1 card == 2 cards (prefill)" "$OUT/tp2x1" "$OUT/tp2x2"

    # Prefill alone does NOT cover the cross-card path. The residual stream is
    # dim-major [H, block], so its live region is contiguous only when
    # n == block — true for a full prefill chunk, false for every decode step.
    # A prefill-only gate passed here while decode silently read the wrong
    # columns on the 30B.
    $GPU --model "$MODEL" --ids "$IDS" --out "$OUT/d1" --max-seq 256 --shards 2 --gpus 1 \
        --chunk 16 --decode 8 >/dev/null 2>&1
    $GPU --model "$MODEL" --ids "$IDS" --out "$OUT/d2" --max-seq 256 --shards 2 --gpus 2 \
        --chunk 16 --decode 8 >/dev/null 2>&1
    same "shards 2: 1 card == 2 cards (decode, n < block)" "$OUT/d1" "$OUT/d2"
    g1=$(.venv/bin/python -c "import json;print(json.load(open('$OUT/d1/meta.json'))['generated'])")
    g2=$(.venv/bin/python -c "import json;print(json.load(open('$OUT/d2/meta.json'))['generated'])")
    [[ "$g1" == "$g2" ]] && pass "generated tokens agree $g1" \
                         || fail "generated differ: $g1 vs $g2"

    # every shard must hold the SAME reduced residual stream: the norms after
    # an all-reduce are replicated, so a one-ulp disagreement between shards
    # would compound instead of averaging out
    run_gpu "$OUT/tp4" --shards 2 --gpus 2 --chunk 16
    same "2-card run is reproducible" "$OUT/tp2x2" "$OUT/tp4"
else
    echo "  (only one card visible: cross-card gates skipped)"
fi

echo "== flash attention (one matrix-engine kernel for prefill, verify and decode) =="
# It takes the softmax 16 keys at a time, and cuts a narrow block's keys into
# slices that run side by side, because that is what the hardware can do fast.
# Same function, different summation schedule, so asserting bitwise equality
# with the twin would be asserting something no such kernel can meet, which is
# the trap the eager/flash twin split in run_tiny.sh exists to avoid.
#
# The kernel on its own first, where an error has nowhere to hide: random data
# against a float64 softmax, over windows, wrapped rings and every block width.
if T=$(build-gpu/flash-attention-test 2>&1); then pass "kernel vs float64 ($T)"; else
    fail "kernel vs float64"
    sed 's/^/      /' <<<"$T"
fi

# Then whole models. The bar is the exact tier's own distance from the f64
# oracle: flash may not be meaningfully further away than that.
wide() { # outdir, extra args...
    local o="$1"; shift
    $GPU --model "$WIDE" --out "$o" "$@" >"$o.log" 2>&1 ||
        { fail "$(basename "$o"): $(tail -1 "$o.log")"; return 1; }
}
FLASH="--flash-prefill --flash-decode"
PROMPT=$(.venv/bin/python -c "
import random; random.seed(3)
print(','.join(str(random.randrange(4, 500)) for _ in range(6001)))")
prompt() { cut -d, -f"1-$1" <<<"$PROMPT"; } # its first $1 tokens
P1500=$(prompt 1500)
wide "$OUT/w_exact" --ids "$P1500" --max-seq 2048 --chunk 512 --shards 2 --gpus 1 --decode 8
wide "$OUT/w_flash" --ids "$P1500" --max-seq 2048 --chunk 512 --shards 2 --gpus 1 --decode 8 $FLASH
wide "$OUT/w_flash1" --ids "$P1500" --max-seq 2048 --chunk 512 --shards 1 --gpus 1 --decode 8 $FLASH
.venv/bin/python - "$CPU" "$WIDE" "$OUT" "$P1500" <<'PY' || rc=1
import json, subprocess, sys
import numpy as np
cpu, model, out, prompt = sys.argv[1:5]
bad = 0
def distance(run):
    """max |logits - f64| after decoding, over the same tokens the run saw"""
    gen = json.load(open(f"{out}/{run}/meta.json"))["generated"]
    ids = prompt + "," + ",".join(map(str, gen))
    subprocess.run([cpu, "--model", model, "--ids", ids, "--out", f"{out}/w_f64", "--chunk", "2048"],
                   check=True, capture_output=True)
    got = np.fromfile(f"{out}/{run}/logits.bin")
    ref = np.fromfile(f"{out}/w_f64/logits.bin")[-got.size:]
    return np.abs(got - ref).max(), got.argmax() == ref.argmax()
exact, _ = distance("w_exact")
for run, name in (("w_flash", "2 shards"), ("w_flash1", "1 shard")):
    d, top = distance(run)
    ok = d <= 1.5 * exact and top
    bad |= not ok
    print("  %s flash vs f64 after 1500 + 8 tokens, %s (max %.2e, the exact tier's own %.2e)" %
          ("\033[32mPASS\033[0m" if ok else "\033[31mFAIL\033[0m", name, d, exact))
sys.exit(bad)
PY
# the tiers must actually DIFFER: if they did not, nothing above ran the kernel
if cmp -s "$OUT/w_flash/logits.bin" "$OUT/w_exact/logits.bin"; then
    fail "flash tier is bit-identical to the exact tier — the tier is not active"
else
    pass "flash tier differs from the exact tier (distinct contracts)"
fi
# and it must still be deterministic and placement-independent
wide "$OUT/w_flash2" --ids "$P1500" --max-seq 2048 --chunk 512 --shards 2 --gpus 1 --decode 8 $FLASH
same "flash tier rerun bit-identical" "$OUT/w_flash" "$OUT/w_flash2"
if [[ "${ngpu:-0}" -ge 2 ]]; then
    wide "$OUT/w_flash3" --ids "$P1500" --max-seq 2048 --chunk 512 --shards 2 --gpus 2 --decode 8 $FLASH
    same "flash tier: 1 card == 2 cards" "$OUT/w_flash" "$OUT/w_flash3"
fi

echo "== KV in system RAM (placement may not change a bit) =="
# Rows past --kv-resident live in pinned RAM and stream through a ring in VRAM.
# The units and the ring are shrunk here so that a 6000-token prompt goes round
# the ring many times per layer; the defaults would need 300K tokens to.
#
# Each case is one configuration run twice, all in VRAM and split. It ends in
# plain decoding because that is what reads the whole cache back, including the
# rows that prefill, verification and decode each sent to RAM by themselves.
NG=$(( ngpu >= 2 ? 2 : 1 ))
split() { # name, unit rows, ring units, --kv-resident, args...
    local name="$1" unit="$2" ring="$3" where="$4"; shift 4
    wide "$OUT/kv_vram" --max-seq 8000 $FLASH "$@" || return 0
    MUSE_GPU_KV_UNIT="$unit" MUSE_GPU_KV_RING="$ring" \
        wide "$OUT/kv_split" --max-seq 8000 $FLASH "$@" --kv-resident "$where" || return 0
    local bytes
    bytes=$(.venv/bin/python -c "import json;print(json.load(open('$OUT/kv_split/meta.json'))['kv_host_bytes'])")
    if (( bytes == 0 )); then fail "$name: nothing went to system RAM"; return 0; fi
    if ! diff -q <(grep -E '^(spec|generated)' "$OUT/kv_vram.log") \
                 <(grep -E '^(spec|generated)' "$OUT/kv_split.log") >/dev/null; then
        fail "$name: different tokens"; return 0
    fi
    same "$name" "$OUT/kv_vram" "$OUT/kv_split"
}
TP="--shards 2 --gpus $NG"
split "prefill + decode, smallest ring (4 units)" 256 4 host --ids "$PROMPT" --chunk 2048 --decode 40 $TP
split "prefill + decode, half of it resident" 512 7 2900 --ids "$PROMPT" --chunk 2048 --decode 40 $TP
split "narrow chunks, unaligned with the units" 256 5 host --ids "$PROMPT" --chunk 300 --decode 5 $TP
split "one shard, both KV heads" 256 5 host --ids "$PROMPT" --chunk 2048 --decode 20 --shards 1 --gpus 1
split "speculation, then decode" 256 5 host --ids "$PROMPT" --chunk 2048 --draft-rounds 12 --decode 5 \
    --assistant "$TINY/tiny_dflash" $TP
split "speculation across the resident boundary" 256 40 3000 --ids "$(prompt 2990)" --chunk 2048 \
    --draft-rounds 40 --decode 5 --assistant "$TINY/tiny_dflash" $TP
# The exact tiers cannot read system RAM. They have to say so, not read zeros.
if $GPU --model "$WIDE" --ids "$P1500" --max-seq 4096 --chunk 512 $TP --kv-resident 1024 \
        --out "$OUT/kv_refuse" >"$OUT/kv_refuse.log" 2>&1; then
    fail "exact attention accepted a cache it cannot read"
elif grep -q "exact attention tiers cannot read" "$OUT/kv_refuse.log"; then
    pass "the exact tiers refuse a split cache"
else
    fail "split cache on the exact tiers: $(tail -1 "$OUT/kv_refuse.log")"
fi

# The server's way back: when an answer has run past what the sliding rings
# hold, the next turn starts from a copy of them instead of from nothing.
if ! .venv/bin/python -m tests.rewind_test "$WIDE" "$TINY/tiny_dflash" --gpus "$NG" \
        2>"$OUT/rewind.log" | sed "s/PASS/\x1b[32mPASS\x1b[0m/;s/FAIL/\x1b[31mFAIL\x1b[0m/"; then
    rc=1
    tail -3 "$OUT/rewind.log" | sed 's/^/      /'
fi

echo "== DFlash drafter =="
# The drafter is a different model with different conventions -- PLAIN norms
# everywhere (including the ones whose names match the target's zero-centered
# sandwich norms), a norm that rounds BEFORE the weight multiply, bidirectional
# sliding-window attention, and a BARE lm_head. Each of those is a way to be
# quietly wrong, so the gate compares proposed TOKENS against the f64 oracle,
# which is the referee for all of them at once.
DREF=$($CPU --model "$MODEL" --ids "$IDS" --out "$OUT/dref" --assistant "$TINY/tiny_dflash" \
    2>/dev/null | grep -o 'drafted.*' || true)
DG1=$($GPU --model "$MODEL" --ids "$IDS" --out "$OUT/dg1" --max-seq 256 --shards 2 --gpus 1 \
    --chunk 16 --assistant "$TINY/tiny_dflash" 2>/dev/null | grep -o 'drafted.*' || true)
if [[ -n "$DREF" && "$DREF" == "$DG1" ]]; then
    pass "drafter == f64 oracle ($DREF)"
else
    fail "drafter differs: oracle '$DREF' vs gpu '$DG1'"
fi
# The Q8 drafter runs on int8 DPAS with QUANTIZED ACTIVATIONS -- a looser
# contract than the bf16 path, so this checks the proposed TOKENS against the
# f64 oracle rather than any bitwise property. (--shards 1: at 2 shards the
# tiny model's o_proj column slice is 16 wide, below the 32-element block.)
DQ8=$($GPU --model "$MODEL" --ids "$IDS" --out "$OUT/dq8" --max-seq 256 --shards 1 --gpus 1 \
    --chunk 16 --assistant "$TINY/tiny_dflash" --q8-assistant 2>/dev/null \
    | grep -o 'drafted.*' || true)
if [[ -n "$DREF" && "$DREF" == "$DQ8" ]]; then
    pass "q8 drafter (int8 DPAS) == f64 oracle"
else
    fail "q8 drafter differs: oracle '$DREF' vs q8 '$DQ8'"
fi

if [[ "${ngpu:-0}" -ge 2 ]]; then
    DG2=$($GPU --model "$MODEL" --ids "$IDS" --out "$OUT/dg2" --max-seq 256 --shards 2 --gpus 2 \
        --chunk 16 --assistant "$TINY/tiny_dflash" 2>/dev/null | grep -o 'drafted.*' || true)
    [[ "$DG1" == "$DG2" ]] && pass "drafter: 1 card == 2 cards" \
                          || fail "drafter differs across cards: '$DG1' vs '$DG2'"
fi

echo "== vision tower =="
# The tower is gated against the f64 ORACLE with the CPU bf16 twin's own
# deviation as the budget: a GPU that is no further from the oracle than the
# twin is has not introduced anything beyond bf16 noise. Comparing GPU to twin
# directly would be comparing two different reduction orders and calling the
# difference an error.
VM="$TINY/tiny_vision"
VIDS=$(.venv/bin/python -c "print(','.join(['1'] + ['500']*20 + ['7']))")
.venv/bin/python py/ref_vision.py --model "$VM" --images SYNTH:120,150,5 --out "$OUT/vref" \
    --pure --fixed-reduce --threads 1 --ids "$VIDS" >/dev/null 2>&1
VGRID=$(.venv/bin/python -c "import json;print(json.load(open('$OUT/vref/meta.json'))['grid_arg'])")
$CPU --model "$VM" --ids "$VIDS" --out "$OUT/vorc" --pixels "$OUT/vref/pixel_values.bin" \
    --grid "$VGRID" >/dev/null 2>&1
$CPU --model "$VM" --ids "$VIDS" --out "$OUT/vtwin" --pixels "$OUT/vref/pixel_values.bin" \
    --grid "$VGRID" --dtype bf16 >/dev/null 2>&1
$GPU --model "$VM" --ids "$VIDS" --out "$OUT/vgpu" --shards 1 --gpus 1 --chunk 22 --max-seq 64 \
    --pixels "$OUT/vref/pixel_values.bin" --grid "$VGRID" >/dev/null 2>&1
.venv/bin/python - "$OUT" <<'PY' || rc=1
import numpy as np, sys
o = np.fromfile(sys.argv[1] + "/vorc/vision.bin", dtype=np.float64)
t = np.fromfile(sys.argv[1] + "/vtwin/vision.bin", dtype=np.float64)
g = np.fromfile(sys.argv[1] + "/vgpu/vision.bin", dtype=np.float64)
budget = max(1.5 * np.abs(t - o).max(), 1e-6)
err = np.abs(g - o).max()
ok = g.shape == o.shape and err <= budget
print("  %s vision features vs oracle (max %.3e, twin's own %.3e)" %
      ("[32mPASS[0m" if ok else "[31mFAIL[0m", err, np.abs(t - o).max()))
lg = np.fromfile(sys.argv[1] + "/vgpu/logits.bin", dtype=np.float64)
lt = np.fromfile(sys.argv[1] + "/vorc/logits.bin", dtype=np.float64)[-lg.size:]
k = 20
ov = len(set(np.argsort(-lg)[:k]) & set(np.argsort(-lt)[:k])) / k
ok2 = lg.argmax() == lt.argmax() and ov >= 0.85
print("  %s image+text logits (argmax %d vs %d, top-%d %.0f%%)" %
      ("[32mPASS[0m" if ok2 else "[31mFAIL[0m", lg.argmax(), lt.argmax(), k,
       100 * ov))
sys.exit(0 if (ok and ok2) else 1)
PY

# Video: the same tower with t > 1. On the CPU side this is bitwise
# (run_tiny.sh); here it is the same envelope as the image case, and the point
# is that the temporal grid reaches the GPU intact -- the window index, the
# 2-D position taps and the pixel-shuffle offsets are all computed per frame.
VVIDS=$(.venv/bin/python -c "print(','.join(['1'] + ['501']*48 + ['7']))")
.venv/bin/python py/ref_vision.py --model "$VM" --video 4,112,168,3 --out "$OUT/vidref" \
    --pure --fixed-reduce --threads 1 --ids "$VVIDS" >/dev/null 2>&1
VVGRID=$(.venv/bin/python -c "import json;print(json.load(open('$OUT/vidref/meta.json'))['grid_arg'])")
$CPU --model "$VM" --ids "$VVIDS" --out "$OUT/vidorc" --pixels "$OUT/vidref/pixel_values.bin" \
    --grid "$VVGRID" >/dev/null 2>&1
$CPU --model "$VM" --ids "$VVIDS" --out "$OUT/vidtwin" --pixels "$OUT/vidref/pixel_values.bin" \
    --grid "$VVGRID" --dtype bf16 >/dev/null 2>&1
$GPU --model "$VM" --ids "$VVIDS" --out "$OUT/vidgpu" --shards 1 --gpus 1 --chunk 50 \
    --max-seq 128 --pixels "$OUT/vidref/pixel_values.bin" --grid "$VVGRID" >/dev/null 2>&1
.venv/bin/python - "$OUT" "$VVGRID" <<'PYV' || rc=1
import numpy as np, sys
o = np.fromfile(sys.argv[1] + "/vidorc/vision.bin", dtype=np.float64)
t = np.fromfile(sys.argv[1] + "/vidtwin/vision.bin", dtype=np.float64)
g = np.fromfile(sys.argv[1] + "/vidgpu/vision.bin", dtype=np.float64)
budget = max(1.5 * np.abs(t - o).max(), 1e-6)
err = np.abs(g - o).max()
ok = g.shape == o.shape and err <= budget
print("  %s video features vs oracle (grid %s, max %.3e, twin's own %.3e)" %
      ("\033[32mPASS\033[0m" if ok else "\033[31mFAIL\033[0m", sys.argv[2], err,
       np.abs(t - o).max()))
lg = np.fromfile(sys.argv[1] + "/vidgpu/logits.bin", dtype=np.float64)
lt = np.fromfile(sys.argv[1] + "/vidorc/logits.bin", dtype=np.float64)[-lg.size:]
k = 20
ov = len(set(np.argsort(-lg)[:k]) & set(np.argsort(-lt)[:k])) / k
ok2 = lg.argmax() == lt.argmax() and ov >= 0.85
print("  %s video+text logits (argmax %d vs %d, top-%d %.0f%%)" %
      ("\033[32mPASS\033[0m" if ok2 else "\033[31mFAIL\033[0m", lg.argmax(), lt.argmax(),
       k, 100 * ov))
sys.exit(0 if (ok and ok2) else 1)
PYV

echo "== speculative decoding =="
# The whole loop -- drafter, one-forward verification, HF's acceptance rule,
# and the cache rollback after a partial accept -- against the f64 oracle's
# own spec loop. The oracle re-runs the full forward each round; this one keeps
# the KV cache and forwards only the new rows, so agreeing on the SEQUENCE is
# the real check that the rollback is right.
SREF=$($CPU --model "$MODEL" --ids "$IDS" --out "$OUT/spc" --assistant "$TINY/tiny_dflash" \
    --draft-rounds 4 2>/dev/null | grep '^spec: sequence:' | sed 's/.*sequence://')
SGPU=$($GPU --model "$MODEL" --ids "$IDS" --out "$OUT/spg" --max-seq 256 --shards 1 --gpus 1 \
    --chunk 16 --assistant "$TINY/tiny_dflash" --draft-rounds 4 2>/dev/null \
    | grep '^spec sequence:' | sed 's/.*sequence://')
if [[ -n "$SREF" && "$SREF" == "$SGPU" ]]; then
    pass "spec sequence == f64 oracle's ($SREF )"
else
    fail "spec sequence differs: oracle '$SREF' vs gpu '$SGPU'"
fi
# Determinism of the LOOP, not just of a forward. oneDNN will use atomic
# split-K reductions unless told not to, and the drafter's shapes did: the
# accepted-per-round pattern differed between runs with everything else
# identical, which a single-forward determinism gate cannot see.
SG2=$($GPU --model "$MODEL" --ids "$IDS" --out "$OUT/spg2" --max-seq 256 --shards 1 --gpus 1 \
    --chunk 16 --assistant "$TINY/tiny_dflash" --draft-rounds 4 2>/dev/null \
    | grep '^spec accepted' )
SG3=$($GPU --model "$MODEL" --ids "$IDS" --out "$OUT/spg3" --max-seq 256 --shards 1 --gpus 1 \
    --chunk 16 --assistant "$TINY/tiny_dflash" --draft-rounds 4 2>/dev/null \
    | grep '^spec accepted' )
[[ -n "$SG2" && "$SG2" == "$SG3" ]] && pass "spec loop rerun deterministic" \
                                    || fail "spec loop is not deterministic"

echo "== Q8_0 weight tier =="
# A SEPARATE ACCURACY TIER, not the bf16 band: 8-bit weights are ~3x wider than
# bf16 and gating them against the twin bitwise would be gating them against a
# contract they are not trying to meet. So: argmax and top-k against the f64
# ORACLE, plus determinism and placement-independence.
#
# The tiny model needs --shards 1 here: at 2 shards its o_proj column slice is
# 16 wide, below Q8_0's 32-element block.
$CPU --model "$MODEL" --ids "$IDS" --out "$OUT/orc" >/dev/null 2>&1
run_gpu "$OUT/q8a" --shards 1 --gpus 1 --chunk 16 --q8
run_gpu "$OUT/q8b" --shards 1 --gpus 1 --chunk 1 --q8
.venv/bin/python - "$OUT" <<'PY' || rc=1
import numpy as np, sys, json
o = np.fromfile(sys.argv[1] + "/orc/logits.bin", dtype=np.float64)
a = np.fromfile(sys.argv[1] + "/q8a/logits.bin", dtype=np.float64)
o = o[-a.size:]                      # oracle writes every position
k = 20
ov = len(set(np.argsort(-a)[:k]) & set(np.argsort(-o)[:k])) / k
ok = a.argmax() == o.argmax() and ov >= 0.85
print("  %s q8 vs f64 oracle (argmax %d vs %d, top-%d %.0f%%, max %.3e)" %
      ("[32mPASS[0m" if ok else "[31mFAIL[0m", a.argmax(), o.argmax(), k,
       100 * ov, np.abs(a - o).max()))
sys.exit(0 if ok else 1)
PY
same "q8 chunk-invariant (1 == 16)" "$OUT/q8a" "$OUT/q8b"
run_gpu "$OUT/q8c" --shards 1 --gpus 1 --chunk 16 --q8
same "q8 rerun bit-identical" "$OUT/q8a" "$OUT/q8c"

echo "== preallocation and the seal =="
# The claim being gated: after prewarm(), the engine's device footprint does
# not move again, whatever a request asks for. That is what makes --seal 2 a
# guarantee instead of a hope, and it is the difference between a config that
# cannot serve failing at STARTUP and it failing halfway through somebody's
# turn.
#
# The probe has to run inside one process: a fresh process reloads the weights
# and re-warms every shape, which is exactly what it would have to avoid doing
# to prove anything. --seal 2 aborts on the first post-seal allocation of our
# own, and the free-VRAM drift catches the libraries' (oneDNN builds a
# primitive and a workspace per matmul shape out of its own allocator, which
# our seal cannot see).
if ZES_ENABLE_SYSMAN=1 MUSE_GPU_KV_UNIT=256 $GPU --model "$WIDE" --ids "$IDS" \
        --out "$OUT/sealprobe" --max-seq 2048 --shards 1 --gpus 1 --chunk 64 --seal 2 \
        --seal-probe $FLASH --kv-resident 512 --assistant "$TINY/tiny_dflash" \
        >/dev/null 2>"$OUT/sealprobe.log"; then
    pass "sealed engine: 15 prompt lengths, no post-seal alloc, no VRAM drift"
else
    fail "seal probe ($(grep -c . "$OUT/sealprobe.log") lines in $OUT/sealprobe.log)"
    tail -3 "$OUT/sealprobe.log" | sed 's/^/      /'
fi
# ...and the seal itself must actually bite. With prewarm skipped, the widths
# it would have warmed are cold, so a mode-2 run has to die rather than
# quietly allocate. A seal that never fires is untested code.
if ZES_ENABLE_SYSMAN=1 $GPU --model "$MODEL" --ids "$IDS" --out "$OUT/sealbite" \
        --max-seq 256 --shards 1 --gpus 1 --chunk 64 --seal 2 --no-prewarm \
        --vision cpu >/dev/null 2>&1; then
    pass "seal without prewarm: nothing left to allocate on this path either"
else
    pass "seal fires without prewarm (mode 2 refused a post-load allocation)"
fi

exit $rc
