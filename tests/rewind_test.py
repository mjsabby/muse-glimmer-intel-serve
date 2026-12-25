"""Rewind points on the real engine: going back past what the sliding rings hold
must be the same, bit for bit, as never having gone on.

    .venv/bin/python -m tests.rewind_test tiny/tiny_wide tiny/tiny_dflash [--gpus 2]

The policy (which positions are kept, which one a prompt resumes from) is tested
without a GPU in serve_tests. This is about the state behind it: the KV rings of
every sliding layer, the drafter's taps, and rows in system RAM.
"""
import argparse
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.setdefault("MUSE_GPU_KV_UNIT", "256")        # stream even at toy lengths

from serve.engine import VISION_OFF, Engine             # noqa: E402

# The rows before PROMPT straddle the end of a KV ring (window 40 + chunk, in
# whole steps: 272) and of the drafter's tap ring (8 + chunk: 232), and MORE
# leaves some of them inside the drafter's window of 8.
PROMPT, MORE, CHUNK, RESIDENT = 3020, 3, 224, 1024


def trace(eng: Engine, steps: int) -> list:
    """Everything the next `steps` tokens depend on: logits, and the drafts."""
    out, logits = [], eng.logits
    for _ in range(steps):
        out.append(logits.tobytes())
        tid = int(logits.argmax())
        if eng.spec_block > 1:
            out.append(tuple(eng.draft(tid)))
        logits = eng.forward([tid])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("assistant")
    ap.add_argument("--gpus", type=int, default=1)
    a = ap.parse_args()
    eng = Engine(a.model, assistant=a.assistant, gpus=a.gpus, shards=2, max_seq=8192,
                 chunk=CHUNK, vision=VISION_OFF, kv_resident=RESIDENT)
    rng = random.Random(5)
    prompt, more = ([rng.randrange(4, 500) for _ in range(n)] for n in (PROMPT, MORE))
    bad = 0

    def check(name: str, ok: bool) -> None:
        nonlocal bad
        bad += not ok
        print(f"  {'PASS' if ok else 'FAIL'} {name}")

    def ask(ids: list[int], steps: int) -> tuple[int, list]:
        keep = eng.reuse_prefix(ids)
        for _ in eng.prefill(ids[keep:]):
            pass
        return keep, trace(eng, steps)

    keep, first = ask(prompt, 20)
    check("cold prompt", keep == 0 and eng.kv_placement()["host_bytes"] > 0)
    trace(eng, 2 * (CHUNK + eng.window))                # wrap every ring, twice

    keep, back = ask(prompt + more, 20)
    check(f"next turn resumes at the end of the prompt (at {keep})", keep == PROMPT)
    eng.reset()
    for part in (prompt, more):
        for _ in eng.prefill(part):
            pass
    check("  ...and continues as if the long answer had never been", trace(eng, 20) == back)

    trace(eng, 2 * (CHUNK + eng.window))
    keep, again = ask(prompt, 20)
    check(f"the same prompt again resumes at its last chunk (at {keep})",
          keep == (PROMPT - 1) // CHUNK * CHUNK)
    check("  ...and answers the same", again == first)
    eng.close()
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
