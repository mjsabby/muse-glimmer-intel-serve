# The serving stack

```bash
source /opt/intel/oneapi/setvars.sh
cmake --build build-gpu --target muse-intel-serve      # libmuse-intel-serve.so

.venv/bin/python -m serve.server \
    --model meta-models/Muse-Glimmer-1.5-30B \
    --assistant meta-models/Muse-Glimmer-1.5-30B-assistant --q8-assistant \
    --gpus 2 --vision cpu --port 8123
```

Add `--no-thinking` to that command for a server-wide hard disable. For one
OpenAI-compatible request instead, send `"reasoning_effort": "none"`; Anthropic
clients can send `"thinking": {"type": "disabled"}`.

Three protocols over one engine: OpenAI Chat Completions, OpenAI Responses,
Anthropic Messages, plus raw `/v1/completions`, `/v1/models`, `/health` and
`/metrics`.

The split is the siblings': **the engine owns weights, caches and the forward
pass; Python owns tokenization, chat rendering, sampling, grammars, protocols
and the speculative accept rule.** Logits come back as f32 over the C ABI —
808 KiB per step at this vocabulary, which at decode rates is nothing — and
everything above them is easier to change in Python.

## Capacity, and failing at startup

`--max-seq` defaults to a value **derived from the checkpoint**: card count,
weight bytes at the chosen tier, the drafter, whether the tower is resident,
the KV slope, and the free system RAM. The slope is only the 13 global layers',
6.5 KiB per position per card on two cards, since the 39 sliding ones hold a fixed
`window + chunk` ring whatever the context is. A planner that ignores that split
gets it wrong by 4×.

What does not fit on the cards goes to system RAM (`--kv-resident auto`, the
default), so on a machine with 24 GiB to spare the answer for 1.5 is the model's
own ceiling, 1 048 576, on every tier. The first positions stay in VRAM, and a
conversation that ends before the boundary runs exactly as if there were no other
kind:

| Glimmer 1.5, two B70s, chunk 2048, CPU vision | positions in VRAM | in system RAM at 1M | `--kv-resident vram` derives |
|---|---:|---:|---:|
| BF16 + Q8 drafter (`./run.sh`) | 642 048 | 5.0 GiB | 524 288 |
| BF16 + BF16 drafter | 473 856 | 7.1 GiB | 262 144 |
| BF16 alone | 950 784 | 1.2 GiB | 524 288 |
| Q8 + Q8 drafter | 1 048 576 | none | 1 048 576 |

The embedding table (2.5 GiB) is always in system RAM. So are the copies of the
sliding rings that [prefix reuse](#cross-turn-prefix-reuse) goes back to, up to
2.4 GiB once long prompts have been served. The engine leaves 4 GiB free and
refuses to start rather than pin more. 1.0 remains capped at 131 072.

`--kv-resident` also takes `vram` (everything on the cards, or refuse to start),
`host`, or a number of positions. It changes speed past the boundary and nothing
else: any placement gives the same bits. [gpu.md](gpu.md#kv-cache-in-system-ram---kv-resident)
has how it works and what it costs, and `/health` and `/metrics` report where the
cache is.

None of this is trusted. The engine prewarms every reachable shape at the
deepest position it was built for and then seals, so **a configuration that
cannot serve fails during startup**:

```
RuntimeError: muse_open failed: gpu: out of memory: 662284 of the KV cache's 1048576 positions fit in VRAM
  The KV cache is sized by --max-seq (currently 1048576). --kv-resident auto keeps
  what does not fit on the cards in system RAM. Otherwise: a smaller --max-seq, --q8
  to halve the weights, --vision cpu to keep the tower off the cards, or more of
  them with --gpus.
```

That is the whole point: memory failure is a startup event with a message that
names the flag, not a request that dies halfway through somebody's agent turn.
`--pin-gpu 0` or `--pin-gpu 0,1` selects Level-Zero cards explicitly (it sets
`ONEAPI_DEVICE_SELECTOR` before anything enumerates devices, which is the only
time it can work).

## One request at a time

`serve.server.Runner` holds a lock for the whole of every request. That is not
a placeholder for a batching scheduler; it is the honest shape of a deployment
whose entire memory design is a **static allocation**. Concurrency would mean
either a second KV cache or two requests interleaved through one, and both give
up the guarantee that makes the footprint checkable — see
[gpu.md's prewarm section](gpu.md#prewarm-and-why-the-seal-alone-was-not-enough).

A prompt of a million tokens is 18 minutes of prefill, so requests are built to be
waited for and to be given up on. The prompt goes in a chunk at a time, and after
each one the stream gets something every client is bound to ignore (an SSE comment
with the progress, `: 40960/900000 prompt tokens`, or Anthropic's `ping`), which is
what keeps proxies and read timeouts quiet. If the client is gone by then, the
request ends there; what was computed stays in the cache, so a retry resumes. A
request that is waiting for its turn gets the same treatment, and nothing blocks the
event loop: `/health` answers throughout.

## The channel protocol, and why the parser reads token ids

Muse Glimmer does not emit one string with markers in it. It emits a sequence
of **channels**, each addressed to a recipient:

```
<|start|>assistant to=self<|message|>      thinking out loud             <|eom|>
<|start|>assistant to=user<|message|>      the answer                    <|eot|>
<|start|>assistant to=web.search<|message|> <atem:function_calls>…       <|eot|>
```

`<|eom|>` closes a channel and the turn continues; `<|eot|>` ends the turn.
Two consequences, both load-bearing:

* **`reasoning_content` cannot leak into `content`.** They are different
  channels, not different regions of one string, so there is no heuristic to
  get wrong and no `<think>`-style splitter to write. `<|eom|>` is deliberately
  **not** a stop token — stopping on it would truncate the turn to its
  reasoning.
* **The parser runs on token ids, not text** (`serve/atem.py`). All four
  structural markers are single vocabulary tokens, which removes every
  partial-marker holdback problem a text-level parser has. Only the recipient
  and the body are ordinary text.

The ATEM tool-call regexes are read out of `tokenizer_config.json`'s
`response_template` rather than written into the source, and `validate()` fails
at startup if a future revision changes the shape this module assumes. Every
one of those assumptions failing produces *plausible output* rather than an
error — reasoning shown as the answer, a tool call rendered as prose — which is
exactly the kind of thing that must not be discovered in production.

## `tool_choice` is a grammar, not a nudge

The generation prompt is a bare `<|start|>assistant` and the model writes the
recipient itself. So `tool_choice` is a constraint on a handful of tokens at a
known position (`serve/recipient.py`):

| `tool_choice` | recipients the grammar admits |
|---|---|
| `auto` (default) | unconstrained — `mask()` returns `None` and the sampler pays nothing |
| `none` | `self`, `user` — the model may reason and must answer; no tool is addressable |
| `required` | `self` + every declared tool, with `self` available only for the FIRST channel, so the turn cannot reason forever instead of calling |
| `{"function": {"name": X}}` | `self` + `X`, same rule |

`--no-thinking` (or per-request `reasoning_effort: "none"`) composes with this
grammar by removing `self` from every row. Under `auto`, the otherwise latent
grammar admits `user` plus every declared tool; under `none` it admits only
`user`; and required/forced tool choices admit only their tools. The model
therefore cannot spend or return reasoning tokens, while tool policy remains a
hard guarantee.

On 1.5 the mask is half a switch. No checkpoint has a level for "off", and 1.5,
when it is only kept from its reasoning channel, reasons in the answer: it repeats
the question, or opens with "We need respond. Probably ...". So there the turn also
starts from a thought that is empty and already closed
(`<|start|>assistant to=self<|message|><|eom|>`), the way llama.cpp opens an answer
it continues. Replies that repeated the prompt, thought aloud or came in two parts,
of 36 to the same chat prompts:

| | mask alone | with the closed thought | `low` instead |
|---|---:|---:|---:|
| 1.5 | 10 | **0** | 0, after ~50 tokens of reasoning |
| 1.0 | **0** | 1 | |

1.0 keeps the mask alone. The closed thought goes after the prompt rather than in
it, so the next turn still resumes from the end of this one's prompt. In 8-turn
role-play chats on 1.5, 72 replies each way, neither off nor `low` had a faulty one,
though the history had none of the earlier reasoning in it.

Off costs something in writing, though. The same 20 turns of role-play got 191 words
a reply at `low` and 76 with reasoning off, two of them a single word. That is why
`./run.sh` asks for `low`.

This is a better deal than the sibling engines get. With a `<|tool_call>`-opener
FSM you can force the model to *start* a call and then watch it invent a name
that was never declared (gemma4 documents exactly that failure). Here the name
**is** the channel address, so `required` is a hard guarantee rather than a
best effort. Matching is byte-level against the vocabulary's piece strings, so
every BPE split of a legal recipient is admissible — assuming one canonical
tokenization is the trap this avoids — and a legal recipient is always
reachable through single-byte pieces, so the forced region cannot dead-end.

Live gate: force `get_time` on a prompt that asks about the weather, and check
the model calls `get_time`.

## Rendering

Through the checkpoint's own `chat_template.jinja` via `apply_chat_template`,
so the prompt is byte-exact by construction. Three things the wrapper has to
do around it:

* **Deserialize `tool_calls[].function.arguments`.** The wire format is a JSON
  *string*; the template calls `args.items()` and `raise_exception`s on
  anything that is not a mapping. Without this every agentic second turn 400s —
  a failure that looks like a model problem and is not.
* **Repair tool schemas.** A property with no `type` is inferred rather than
  passed through for the model to guess at.
* **Reasoning strength.** `low | medium | high | xhigh`. The 1.0 template
  accepts `reasoning_strength` (default `high`). The 1.5 template accepts
  `reasoning_effort` (default `xhigh`) and emits `8 | 32 | 256 | 512`.
  The template always emits this line, so an off request renders it as `low`,
  then the recipient grammar hard-disables the actual `to=self` channel.
  `--no-thinking` enforces that server-wide; `reasoning_effort: "none"` does it
  per request; Anthropic `thinking: {"type": "disabled"}` maps to the same
  policy. `minimal` remains low-strength reasoning rather than off. A system
  prompt that already carries its own "Reasoning effort:" line still wins in
  the rendered text, but cannot bypass a no-thinking recipient constraint.

1.5 also supports namespaced and deferred tool definitions, a visible
`to=commentary` channel before tool calls and a native JSON schema instruction.
ATEM parameter text retains its leading and trailing newlines when the
checkpoint specifies `strip: false`.

## Guided JSON

`json_object` and `json_schema` run the byte-level PDA already in
`src/json_grammar.h` / `src/json_schema.h`, reached through the same shared
library. The mask is swept over 202048 candidates per step in C++ (~0.3 ms);
Python only compiles the schema and builds the per-tokenizer piece table once.

The constraint applies **only inside the answer channel**: the model still has
to be able to spell ` to=user<|message|>` to get there, and its reasoning is
not the JSON the caller asked for.

One thing worth knowing, because the failure is silent and instructive: a mask
can only *remove* options. Asked "Tell me about Lisbon" under a `json_schema`
constraint, the model wants to write prose, every prose token is masked, and
the highest-scoring **legal** token is a space — so it emits spaces until
`max_tokens`. The schema therefore also goes into the prompt, and the grammar
stays as the guarantee rather than as the instruction.

## Speculative decoding, and what it actually guarantees

One drafter round proposes 15 tokens; one target forward over
`[anchor] + proposals` verifies them all. The accept rule is the standard one
for a **deterministic** draft (the draft distribution is a point mass on the
proposal): accept with probability `p_target(proposal)`, and on rejection draw
from the target with that token's mass removed. It is distribution-preserving,
and at temperature ≤ 0 it collapses to "accept iff the proposal is the target's
argmax".

For 1.5 the deterministic proposal is a [DFlash-2 selector path](../ARCHITECTURE.md#glimmer-15-dflash-2),
not 15 independent argmaxes. See [1.5 measurements](../VERIFICATION.md#glimmer-15-on-two-arc-pro-b70s).

Measured on 1.0, BF16 target + Q8 drafter, two B70s, 8192 context:

| prompt | plain | speculative | accept rate |
|---|---:|---:|---:|
| a list of primes | 15 tok/s | **98 tok/s** | 0.56 |
| a python function | 14 tok/s | **55 tok/s** | 0.29 |
| two sentences of prose | 15 tok/s | **31 tok/s** | 0.13 |

**It is not bit-identical to plain decoding, and it cannot be.** A verified
token's logits come from a 16-row forward and a plain decode's from a 1-row
forward, which multiplies by the weights differently and cuts attention's keys
into other slices. Those are different arithmetic, both inside the twin's
envelope, neither of them "the" answer. Making them identical would mean
verifying 16 tokens with 16 separate decode steps, which is the non-speculative
path.

So the gate checks the property that can hold: every divergence must be a
**tie**. Measured across the gate's prompts, each first divergence had one of
the two paths at an *exact* tie (0.0000 logprob gap between the top two
candidates) while the other saw 0.06–0.25. A real acceptance bug diverges at a
comfortable margin, and that is what the gate fails on.

## Cross-turn prefix reuse

The cache is part of the input. A follow-up turn rolls back to the longest
common prefix and appends only the tail (measured: 66 of 110 prompt tokens
reused on a second turn).

The rollback bound is not a performance choice. The 39 sliding layers hold a
ring of `window + chunk` rows, so appending at position P needs
`[P - window, P)` intact, which holds only while `P ≥ L - chunk`. Here `L`
includes verification rows discarded by a speculative rollback. Rewinding
further is not slower, it is **wrong**.

What is gone by then is only the rings. The global layers keep every row, so the
engine keeps **rewind points**: copies of the rings in system RAM, 0.2 GiB each,
taken in a few milliseconds at the end of every prompt, at the start of its last
chunk, and every 32K tokens along the way. A turn that diverges further back than
the rings go resumes from the last point before the divergence, and re-prefills
only from there. Without them, one answer longer than 2048 tokens made the next
turn compute the whole conversation again.

| where the next request diverges | resumes at |
|---|---|
| within the last 2048 tokens computed | exactly there |
| at the last answer, however long (rephrased by the client, its reasoning dropped) | the end of the previous prompt |
| in the last message, or nowhere (a retry) | the start of the previous prompt's last chunk; the end of the prompt before it, if that is nearer |
| further back | the nearest of up to 12 points, spaced in proportion to their distance |

Two consequences of reuse to state plainly:

* Reuse is gated as *correct*: the answer from a reused cache equals the answer
  from a cold one.
* But reuse changes the prefill chunking, and the fast attention tiers are
  envelope-level rather than bitwise, so at a near-tie the same request can
  land differently depending on how much of it was already resident.
  `--no-prefix-reuse` makes the answer a function of the prompt alone, at the
  cost of re-prefilling every turn. The gates ask for "same state, same
  answer", which is the property a server can actually hold.

## Media

`image_url` and `video_url` content parts, `data:` / `http(s):` / `file:`, a
64 MiB cap, and a content-addressed decode cache so an agent re-sending the
same screenshot every turn pays for it once. Preprocessing runs the
checkpoint's own `MuseGlimmerImageProcessor` — a `TorchvisionBackend` whose
`resample: 1` is torchvision's antialiased LANCZOS, and only on
torchvision ≥ 0.27 (below that it silently substitutes BICUBIC).

`--vision gpu` keeps the tower resident (~1.86 GiB/card, 0.5 s per image);
`--vision cpu` keeps it out of VRAM entirely and pays ~3–13 s per image on the
host, and is the bitwise-gated path. `--vision off` refuses media.

Video containers are decoded through the **ffmpeg binary** — no Python video
decoder is installed (`pyav`, `decord`, `opencv` and torchvision's reader are
all absent), and ffmpeg is what all four of them wrap. Sampling is the
checkpoint's own (2 fps, up to 96 frames on 1.0 or 600 on 1.5), applied
before the processor so it does not sample twice. A video can also be sent as an explicit frame list —
`{"type": "video_url", "video_url": {"frames": [...]}}` — which needs no
decoder and is what the live gate uses. Measured end to end: a 2-second
`testsrc2` clip comes back described as SMPTE colour bars "timed from
00:00:00.500 to 00:00:01.500", which is the frames and their order arriving
intact.

1.5 uses the existing IJ position grid. Videos additionally average each
2-by-2 patch area before pixel shuffle, so they need one quarter as many
placeholders as images of the same grid size. The prompt includes the media
boundaries, group timestamps and frame separators. A two-frame clip has one
temporal group, so the tower receives the media type explicitly.

`input_audio` returns a capability error. This model has no audio tower, no
audio config and no audio tensors; answering anyway would be worse than saying
so.

A media request always drops the cache first: two different images tokenize to
the same placeholders, so a text-level cache hit would serve the previous
picture.

## Endpoints

| endpoint | notes |
|---|---|
| `POST /v1/chat/completions` | SSE with `stream: true`; `reasoning_content` in the delta; `tool_calls` emitted whole at channel close |
| `POST /v1/completions` | the prompt is used **verbatim** — no chat template, no generation prompt |
| `POST /v1/responses` | typed output items (`reasoning`, `message`, `function_call`), which fit this model better than a marked-up string; `previous_response_id` is refused rather than silently answered without the context it names |
| `POST /v1/messages` | Anthropic blocks; `thinking` and `reasoning_content` are the same `to=self` channel |
| `POST /v1/messages/count_tokens` | renders the prompt and counts it |
| `GET /v1/models`, `/health`, `/metrics` | `/health` reports free VRAM, cache length, where the KV cache lives, and whether speculation and prefix reuse are on |

Sampling: temperature / top-k / top-p / min-p / repetition, frequency and
presence penalties / seed / logit bias / logprobs / stop strings, with defaults
taken from the checkpoint's `generation_config.json` (1.0 / 0.95 / 64) rather
than from some other server's habits. Stops on both eos ids — 200001
`<|end_of_text|>` and 200008 `<|eot|>`.

`--api-key`, `--cors-origins`, `--trace-dir`, and cancel-on-disconnect: a
cancelled agent turn stops costing GPU time as soon as the client goes away, in
the middle of its prompt too.

## Gates

```bash
.venv/bin/python -m tests.serve_tests                       # 59 checks, no GPU
.venv/bin/python -m tests.live_api_tests --url http://127.0.0.1:8123 \
    --image some.png                                        # 39 checks, on the box
```

`serve_tests.py` fakes the engine with a **deterministic target addressed by
cache position** — a point mass on `script[L - prompt_len]` — rather than a
cursor advanced per call. That distinction is the test: a call-counting fake
passes the speculative accept path and quietly diverges on the reject path,
which is the one that needs testing.

`tools/longctx.py` is the long-context quality check: distinctive sentences at
known depths in a haystack, randomized per run, asked for back one at a time. 6 of
6 at **1 039 954** tokens on 1.5 ([details](../VERIFICATION.md#the-whole-1048576-token-context)),
and before that 12 of 12 up to 131 517 on 1.0.
The live suite runs the short version of it.

`live_api_tests.py` covers what only the weights can show: the channel split,
determinism from a known cache state, the speculative tie property above,
`tool_choice` forcing a recipient the model did not want, guided JSON parsing,
streamed output equalling non-streamed, prefix reuse being both a speed-up and
the same answer, resuming after an answer longer than the sliding rings, dropping
the prompt of a client that hangs up, both other protocols, an image changing the
answer, and the errors that must stay errors.
