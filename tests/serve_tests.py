"""Serving tests that need no GPU: rendering, channel parsing, grammars, the
generation loop, and the three protocol translations.

    .venv/bin/python -m tests.serve_tests            (from the repo root)

The engine is faked. Everything above it — the ATEM channel machine, the
recipient grammar, speculative acceptance, the wire formats — is exercised
against a scripted token stream, so a break in any of it is a test failure
rather than a puzzling response on the box.
"""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from serve import chatlib                                       # noqa: E402
from serve.atem import ChannelParser, ResponseTemplate, parse_atem_body  # noqa: E402
from serve.engine import Engine, kv_resident_arg                # noqa: E402
from serve.generate import GenParams, Generation, generate      # noqa: E402
from serve.recipient import RecipientGrammar, recipients_for    # noqa: E402
from serve.sampler import SampleParams                          # noqa: E402

MODEL = os.environ.get("MUSE_MODEL", "meta-models/Muse-Glimmer-30B")


def _tokenizer():
    try:
        return chatlib.load_tokenizer(MODEL)
    except Exception as e:                                       # pragma: no cover
        raise unittest.SkipTest(f"tokenizer unavailable: {e}")


class FakeEngine:
    """A deterministic target that "wants" to emit `script`.

    Addressed by CACHE POSITION, not by call count: the distribution after a
    cache of length L is a point mass on script[L - prompt_len]. That is what
    makes it a legitimate stand-in under speculation — a real target re-derives
    the same distribution for the same prefix, so a rejected block that is
    rolled back and re-decoded must produce the same tokens. A fake that
    advanced a cursor per call would pass the accept path and quietly diverge
    on the reject path, which is the one the test is for.
    """

    def __init__(self, vocab: int, script: list[int], *, spec_block: int = 0,
                 proposals: list[list[int]] | None = None):
        self.vocab = vocab
        self.script = list(script)
        self.cache_len = 0
        self.prompt_len = None
        self.spec_block = spec_block
        self.proposals = list(proposals or [])
        self.window = 2048
        self.chunk = 512
        self.cached_ids: list[int] = []
        self.forwards = 0

    def _onehot(self, tid: int) -> np.ndarray:
        v = np.full(self.vocab, -30.0, dtype=np.float32)
        v[tid] = 30.0
        return v

    def _at(self, cache_len: int) -> np.ndarray:
        i = cache_len - self.prompt_len
        return self._onehot(self.script[min(max(i, 0), len(self.script) - 1)])

    def reuse_prefix(self, ids):
        self.cache_len = 0
        self.cached_ids = []
        return 0

    def reset(self):
        self.cache_len = 0

    def forward(self, ids, logits=None):
        self.forwards += 1
        if self.prompt_len is None:
            self.prompt_len = len(ids)
        self.cache_len += len(ids)
        self.logits = self._at(self.cache_len)
        return self.logits

    def prefill(self, ids):
        if self.prompt_len is None:
            self.prompt_len = len(ids)
        for at in range(0, len(ids), self.chunk):
            self.forward(ids[at:at + self.chunk])
            yield min(at + self.chunk, len(ids))

    def forward_all(self, ids):
        self.forwards += 1
        base = self.cache_len
        self.cache_len += len(ids)
        # Row i is the distribution at the position after block[i].
        return np.stack([self._at(base + i + 1) for i in range(len(ids))])

    def draft(self, anchor):
        return self.proposals.pop(0) if self.proposals else []

    def rollback(self, n):
        self.cache_len = n

    # -- the rest of the surface serve.server.Runner touches
    max_seq = 8192
    has_vision = False
    image_token = 200092
    video_token = 200091
    merge_unit = 4
    L = None

    def free_mem(self):
        return [0, 0]

    def kv_placement(self):
        return {"positions": 8192, "resident": 4096, "vram_bytes": 1, "host_bytes": 1,
                "ring_bytes": 1}

    def timings(self):
        return {"upload_s": 0.0, "prefill_s": 0.0, "decode_s": 0.0,
                "prefill_tokens": 0, "decode_tokens": 0}

    def set_vision_embeds(self, feats, positions):
        pass


class TestRendering(unittest.TestCase):
    def setUp(self):
        self.tok = _tokenizer()

    def test_generation_prompt_is_a_bare_assistant_start(self):
        text = chatlib.render(self.tok, [{"role": "user", "content": "Hi"}])
        self.assertTrue(text.endswith("<|start|>assistant"), text[-40:])
        # ...and the model, not the template, writes the recipient. If this
        # ever changes, serve/recipient.py's whole premise goes with it.
        self.assertNotIn("<|start|>assistant to=", text)

    def test_reasoning_strength_is_always_emitted(self):
        for level, strength in (("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)):
            text = chatlib.render(self.tok, [{"role": "user", "content": "Hi"}],
                                  reasoning=level)
            expected = strength if "reasoning_effort" in self.tok.chat_template else level
            self.assertIn(f"Reasoning strength: {expected}.", text)
        msgs = [{"role": "user", "content": "Hi"}]
        self.assertEqual(chatlib.render(self.tok, msgs, reasoning=chatlib.default_reasoning(self.tok)),
                         self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    def test_system_message_keeps_its_own_reasoning_line(self):
        text = chatlib.render(
            self.tok, [{"role": "system", "content": "Be terse.\n\nReasoning effort: low."},
                       {"role": "user", "content": "Hi"}], reasoning="high")
        # "effort" is normalized to "strength" and the kwarg line is suppressed
        self.assertIn("Reasoning strength: low.", text)
        self.assertNotIn("Reasoning strength: high.", text)

    def test_tool_arguments_must_be_deserialized(self):
        """The template raise_exception()s on a JSON *string*, which is what
        every OpenAI client sends back on the second turn."""
        msgs = [{"role": "user", "content": "weather?"},
                {"role": "assistant", "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "get_weather",
                                  "arguments": '{"city": "Paris"}'}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "18C"}]
        with self.assertRaises(Exception):
            self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        text = chatlib.render(self.tok, msgs)              # normalizes first
        self.assertIn('<atem:parameter name="city">Paris</atem:parameter>', text)

    def test_tools_render_into_the_recipient_list(self):
        tools = chatlib.sanitize_tools([
            {"type": "function", "function": {"name": "web.search",
                                              "description": "search",
                                              "parameters": {"type": "object",
                                                             "properties": {"q": {}}}}}])
        text = chatlib.render(self.tok, [{"role": "user", "content": "hi"}], tools=tools)
        if "reasoning_effort" in self.tok.chat_template:
            self.assertIn('"commentary", "[func_name] (e.g., web.search)", "user".', text)
        else:
            self.assertIn('# Valid recipients: "self", "web.*", "user".', text)
        # a property with no `type` is repaired rather than passed through
        self.assertIn('"q": {"type": "string"}', text)

    def test_namespace_tool_names_match_forced_recipients(self):
        if "defer_loading" not in self.tok.chat_template:
            self.skipTest("no namespace tool definitions on this checkpoint")
        tools = chatlib.sanitize_tools([{"type": "namespace", "name": "files", "tools": [
            {"name": "read", "defer_loading": True}, {"name": "write"}]}])
        text = chatlib.render(self.tok, [{"role": "user", "content": "hi"}], tools=tools)
        self.assertIn('"name": "files.read"', text)
        self.assertIn('"defer_loading": true', text)
        self.assertEqual(recipients_for("required", tools, allow_reasoning=False),
                         (["files.read", "files.write"], False))

    def test_eos_ids_exclude_eom(self):
        eos = chatlib.eos_ids(self.tok, MODEL)
        self.assertIn(self.tok.convert_tokens_to_ids("<|eot|>"), eos)
        self.assertIn(self.tok.convert_tokens_to_ids("<|end_of_text|>"), eos)
        self.assertNotIn(self.tok.convert_tokens_to_ids("<|eom|>"), eos,
                         "stopping on <|eom|> truncates the turn to its reasoning")


class TestChannels(unittest.TestCase):
    def setUp(self):
        self.tok = _tokenizer()
        self.rt = ResponseTemplate.load(MODEL)

    def _run(self, text: str):
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        p = ChannelParser(self.tok, self.rt)
        out = {"reasoning": "", "content": "", "calls": []}
        for i in ids:
            for ev in p.push(i):
                if ev.kind == "reasoning":
                    out["reasoning"] += ev.text
                elif ev.kind == "content":
                    out["content"] += ev.text
                elif ev.kind == "tool_calls":
                    out["calls"].extend(ev.calls)
        for ev in p.flush():
            if ev.kind == "reasoning":
                out["reasoning"] += ev.text
            elif ev.kind == "content":
                out["content"] += ev.text
            elif ev.kind == "tool_calls":
                out["calls"].extend(ev.calls)
        return out

    def test_reasoning_never_leaks_into_content(self):
        got = self._run(" to=self<|message|>hmm, Paris.<|eom|>"
                        "<|start|>assistant to=user<|message|>It is 18C.<|eot|>")
        self.assertEqual(got["reasoning"], "hmm, Paris.")
        self.assertEqual(got["content"], "It is 18C.")

    def test_answer_only(self):
        got = self._run(" to=user<|message|>Hello.<|eot|>")
        self.assertEqual(got["content"], "Hello.")
        self.assertEqual(got["reasoning"], "")

    def test_commentary_before_a_tool_is_visible_not_a_tool(self):
        if '"commentary"' not in self.tok.chat_template:
            self.skipTest("no commentary channel on this checkpoint")
        got = self._run(' to=commentary<|message|>Looking that up.<|eom|>'
                        '<|start|>assistant to=web.search<|message|>'
                        '<atem:invoke name="web.search"></atem:invoke><|eot|>')
        self.assertEqual(got["content"], "Looking that up.")
        self.assertEqual([c["function"]["name"] for c in got["calls"]], ["web.search"])

    def test_tool_call(self):
        got = self._run(' to=web.search<|message|><atem:function_calls>\n'
                        '<atem:invoke name="web.search">\n'
                        '<atem:parameter name="q">rain in Paris</atem:parameter>\n'
                        '<atem:parameter name="n">3</atem:parameter>\n'
                        '<atem:parameter name="filters">{"lang": "en"}</atem:parameter>\n'
                        '</atem:invoke>\n</atem:function_calls><|eot|>')
        self.assertEqual(len(got["calls"]), 1)
        fn = got["calls"][0]["function"]
        self.assertEqual(fn["name"], "web.search")
        args = json.loads(fn["arguments"])
        # allow_non_json: a bare scalar stays text, a JSON container parses
        self.assertEqual(args["q"], "rain in Paris")
        self.assertEqual(args["n"], 3)
        self.assertEqual(args["filters"], {"lang": "en"})
        self.assertEqual(got["content"], "")

    def test_two_tool_calls_in_one_channel(self):
        got = self._run(' to=t<|message|><atem:function_calls>\n'
                        '<atem:invoke name="a">\n<atem:parameter name="x">1</atem:parameter>\n'
                        '</atem:invoke>\n'
                        '<atem:invoke name="b">\n<atem:parameter name="y">2</atem:parameter>\n'
                        '</atem:invoke>\n</atem:function_calls><|eot|>')
        self.assertEqual([c["function"]["name"] for c in got["calls"]], ["a", "b"])

    def test_truncated_turn_still_emits(self):
        got = self._run(" to=user<|message|>half a sen")
        self.assertEqual(got["content"], "half a sen")

    def test_template_shape_is_validated(self):
        rt = ResponseTemplate.load(MODEL)
        with self.assertRaises(ValueError):
            rt.validate({"content": {"open_pattern": "to=somebody", "close": ["<|eot|>"]},
                         "reasoning_content": {"open_pattern": "to=self", "close": "<|eom|>"}})


class TestRecipientGrammar(unittest.TestCase):
    def setUp(self):
        self.tok = _tokenizer()
        self.vocab = 202048

    def _spell(self, g: RecipientGrammar, text: str) -> bool:
        """Feed a recipient header token by token; True if every step was
        legal under the mask."""
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        for i in ids:
            m = g.mask(self.vocab)
            if m is not None and not m[i]:
                return False
            g.accept(i)
        return True

    def test_forced_tool_name_is_the_only_legal_recipient(self):
        g = RecipientGrammar(self.tok, self.vocab, ["self", "web.search"])
        self.assertTrue(self._spell(g, " to=web.search<|message|>"))
        g2 = RecipientGrammar(self.tok, self.vocab, ["self", "web.search"])
        self.assertFalse(self._spell(g2, " to=user<|message|>"))

    def test_none_allows_the_answer_and_no_tool(self):
        g = RecipientGrammar(self.tok, self.vocab, ["self", "user"], allow_self_once=False)
        self.assertTrue(self._spell(g, " to=user<|message|>"))
        g2 = RecipientGrammar(self.tok, self.vocab, ["self", "user"], allow_self_once=False)
        self.assertFalse(self._spell(g2, " to=web.search<|message|>"))

    def test_no_thinking_makes_self_an_illegal_recipient(self):
        g = RecipientGrammar(self.tok, self.vocab, ["user"], allow_self_once=False)
        self.assertFalse(self._spell(g, " to=self<|message|>"))
        g2 = RecipientGrammar(self.tok, self.vocab, ["user"], allow_self_once=False)
        self.assertTrue(self._spell(g2, " to=user<|message|>"))

    def test_self_is_available_once_then_withdrawn(self):
        """`required` must not let the turn reason forever instead of calling."""
        g = RecipientGrammar(self.tok, self.vocab, ["self", "t"], allow_self_once=True)
        self.assertTrue(self._spell(g, " to=self<|message|>"))
        g.accept(self.tok.convert_tokens_to_ids("<|eom|>"))
        g.accept(self.tok.convert_tokens_to_ids("<|start|>"))
        self.assertFalse(self._spell(g, "assistant to=self<|message|>"))
        g.accept(self.tok.convert_tokens_to_ids("<|start|>"))
        self.assertTrue(self._spell(g, "assistant to=t<|message|>"))

    def test_mask_is_none_inside_the_body(self):
        g = RecipientGrammar(self.tok, self.vocab, ["self", "user"])
        self._spell(g, " to=user<|message|>")
        self.assertIsNone(g.mask(self.vocab), "the body must not pay for the header")

    def test_tool_choice_mapping(self):
        tools = chatlib.sanitize_tools([{"type": "function",
                                         "function": {"name": "a", "parameters": {}}}])
        self.assertIsNone(recipients_for("auto", tools))
        self.assertEqual(recipients_for("none", tools), (["self", "user"], False))
        self.assertEqual(recipients_for("required", tools), (["self", "a"], True))
        self.assertEqual(recipients_for({"function": {"name": "a"}}, tools), (["self", "a"], True))
        self.assertEqual(recipients_for("auto", tools, allow_reasoning=False),
                         (["user", "a"], False))
        self.assertEqual(recipients_for("none", tools, allow_reasoning=False),
                         (["user"], False))
        self.assertEqual(recipients_for("required", tools, allow_reasoning=False),
                         (["a"], False))
        self.assertEqual(recipients_for({"function": {"name": "a"}}, tools,
                                        allow_reasoning=False), (["a"], False))
        with self.assertRaises(ValueError):
            recipients_for({"function": {"name": "nope"}}, tools)
        with self.assertRaises(ValueError):
            recipients_for("required", [])


class TestGenerationLoop(unittest.TestCase):
    def setUp(self):
        self.tok = _tokenizer()
        self.rt = ResponseTemplate.load(MODEL)
        self.eos = chatlib.eos_ids(self.tok, MODEL)

    def _ids(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _greedy(self):
        return GenParams(max_tokens=64, sample=SampleParams(temperature=0.0),
                         speculative=False)

    def test_plain_turn(self):
        script = self._ids(" to=user<|message|>Hello there.<|eot|>")
        eng = FakeEngine(202048, script)
        out = generate(eng, self.tok, self.rt, [1, 2, 3], self._greedy(), eos=self.eos)
        self.assertEqual(out["content"], "Hello there.")
        self.assertEqual(out["finish_reason"], "stop")
        self.assertEqual(out["usage"]["completion_tokens"], len(script))

    def test_no_thinking_constraint_allows_a_direct_answer(self):
        script = self._ids(" to=user<|message|>Answer only.<|eot|>")
        p = self._greedy()
        p.recipients = (["user"], False)
        out = generate(FakeEngine(202048, script), self.tok, self.rt, [1], p,
                       eos=self.eos)
        self.assertEqual(out["content"], "Answer only.")
        self.assertEqual(out["reasoning"], "")

    def test_max_tokens_is_length(self):
        script = self._ids(" to=user<|message|>" + "word " * 50 + "<|eot|>")
        eng = FakeEngine(202048, script)
        p = self._greedy()
        p.max_tokens = 12
        out = generate(eng, self.tok, self.rt, [1], p, eos=self.eos)
        self.assertEqual(out["finish_reason"], "length")
        self.assertEqual(out["usage"]["completion_tokens"], 12)

    def test_stop_string_truncates_content(self):
        script = self._ids(" to=user<|message|>alpha STOP beta<|eot|>")
        eng = FakeEngine(202048, script)
        p = self._greedy()
        p.stop = ["STOP"]
        out = generate(eng, self.tok, self.rt, [1], p, eos=self.eos)
        self.assertTrue(out["content"].startswith("alpha"))
        self.assertNotIn("beta", out["content"])
        self.assertEqual(out["finish_reason"], "stop")

    def test_tool_call_sets_the_finish_reason(self):
        script = self._ids(' to=x<|message|><atem:function_calls>\n<atem:invoke name="x">\n'
                           '<atem:parameter name="k">v</atem:parameter>\n</atem:invoke>\n'
                           '</atem:function_calls><|eot|>')
        eng = FakeEngine(202048, script)
        p = self._greedy()
        p.recipients = (["x"], False)  # direct tool call with reasoning disabled
        out = generate(eng, self.tok, self.rt, [1], p, eos=self.eos)
        self.assertEqual(out["finish_reason"], "tool_calls")
        self.assertEqual(out["tool_calls"][0]["function"]["name"], "x")


class TestSpeculativeAcceptance(unittest.TestCase):
    """Greedy speculative output must be token-identical to greedy plain
    output. That is the whole contract of speculation, and the one thing a
    faster path is not allowed to trade away."""

    def setUp(self):
        self.tok = _tokenizer()
        self.rt = ResponseTemplate.load(MODEL)
        self.eos = chatlib.eos_ids(self.tok, MODEL)
        self.script = self.tok(" to=user<|message|>The capital of France is Paris.<|eot|>",
                               add_special_tokens=False)["input_ids"]

    def _run(self, *, proposals):
        eng = FakeEngine(202048, self.script, spec_block=16, proposals=proposals)
        p = GenParams(max_tokens=64, sample=SampleParams(temperature=0.0), speculative=True)
        return generate(eng, self.tok, self.rt, [1], p, eos=self.eos)

    def test_perfect_draft_is_identical(self):
        # The drafter proposes exactly what the target would have produced.
        rest = self.script[1:]
        prop = [rest[:4]] if len(rest) >= 4 else []
        got = self._run(proposals=prop)
        plain = generate(FakeEngine(202048, self.script), self.tok, self.rt, [1],
                         GenParams(max_tokens=64, sample=SampleParams(temperature=0.0),
                                   speculative=False), eos=self.eos)
        self.assertEqual(got["content"], plain["content"])
        self.assertEqual(got["spec"]["spec_accepted"], 4)

    def test_wrong_draft_is_still_identical(self):
        got = self._run(proposals=[[999, 998, 997]])
        plain = generate(FakeEngine(202048, self.script), self.tok, self.rt, [1],
                         GenParams(max_tokens=64, sample=SampleParams(temperature=0.0),
                                   speculative=False), eos=self.eos)
        self.assertEqual(got["content"], plain["content"])
        self.assertEqual(got["spec"]["spec_accepted"], 0)

    def test_short_cache_tail_does_not_verify_past_capacity(self):
        eng = FakeEngine(202048, self.script, spec_block=16, proposals=[self.script[1:]])
        eng.max_seq = 1 + len(self.script)
        params = GenParams(max_tokens=len(self.script), sample=SampleParams(temperature=0))
        out = generate(eng, self.tok, self.rt, [1], params,
                       eos=self.eos)
        self.assertEqual(out["content"], "The capital of France is Paris.")
        self.assertIsNone(out["spec"])
        self.assertLessEqual(eng.cache_len, eng.max_seq)

    def test_rejected_rows_still_count_against_the_rewind_limit(self):
        eng = RingEngine(window=8, chunk=4)
        list(eng.prefill(list(range(20))))
        eng._marks = {}
        eng.rollback(17)  # 3 rejected rows still overwrote the ring
        self.assertEqual(eng.reuse_prefix([*range(15), 42]), 0)


class RingEngine(Engine):
    """The real Engine over a library that keeps the books a sliding layer's
    ring would, and refuses to run on rows that are no longer there."""

    def __init__(self, window: int, chunk: int, room: int = 99):
        from types import SimpleNamespace
        self.window, self.chunk, self.vocab, self.h = window, chunk, 4, None
        self.logits = np.zeros(4, dtype=np.float32)
        self.ring = [None] * (window + chunk)   # slot -> (position, token)
        self.n, self.saved, self.forwards = 0, {}, []
        self.L = SimpleNamespace(
            muse_cache_len=lambda h: self.n, muse_close=lambda h: None,
            muse_reset=lambda h: setattr(self, "n", 0),
            muse_set_cache_len=lambda h, n: setattr(self, "n", n) or 0,
            muse_forward=self._forward, muse_save_rings=self._save,
            muse_load_rings=self._load, muse_last_error=lambda: b"")
        self.room = room
        self.reset()

    def _forward(self, h, ptr, n, out):
        ids, cap = [int(ptr[i]) for i in range(n)], len(self.ring)
        for p in range(max(0, self.n - self.window + 1), self.n):
            assert self.ring[p % cap] == (p, self.cached_ids[p]), f"row {p} is gone"
        for i, t in enumerate(ids):
            self.ring[(self.n + i) % cap] = (self.n + i, t)
        self.forwards.append((self.n, n))
        self.n += n
        return self.n

    def _save(self, h, slot):
        if slot >= self.room:
            return 0
        cap = len(self.ring)
        self.saved[slot] = (self.n, {p % cap: self.ring[p % cap]
                                     for p in range(max(0, self.n - self.window), self.n)})
        return 1

    def _load(self, h, slot):
        self.n, rows = self.saved[slot]
        for s, row in rows.items():
            self.ring[s] = row
        return 0


class TestRewind(unittest.TestCase):
    """Prefix reuse past what the sliding rings hold. RingEngine asserts that
    every forward finds the window it needs, so a wrong bound fails there."""

    def _turn(self, eng, ids, answer):
        keep = eng.reuse_prefix(ids)
        eng.forwards.clear()
        list(eng.prefill(ids[keep:]))
        for t in range(answer):
            eng.forward([7000 + t])
        return keep

    def test_a_long_answer_does_not_cost_the_next_turn_its_prefix(self):
        eng = RingEngine(window=64, chunk=32)
        prompt = list(range(1000))
        self.assertEqual(self._turn(eng, prompt, answer=200), 0)
        # the answer comes back rephrased, so everything after the prompt goes
        self.assertEqual(self._turn(eng, prompt + [1, 2, 3], answer=200), 1000)
        self.assertEqual(eng.forwards[0], (1000, 3))
        # the same request again: all but its last chunk
        self.assertEqual(self._turn(eng, prompt + [1, 2, 3], answer=0), 1000)
        # the copy at 1000 holds one window, so 995 is out of its reach
        self.assertEqual(self._turn(eng, prompt[:995] + [9], answer=0), 992)

    def test_an_edit_deep_in_the_prompt_starts_from_the_mark_before_it(self):
        eng = RingEngine(window=64, chunk=32)
        eng.MARK_EVERY = 512
        prompt = list(range(4000))
        self._turn(eng, prompt, answer=100)
        edited = prompt[:1500] + [9] + prompt[1501:]
        self.assertEqual(self._turn(eng, edited, answer=100), 1024)
        self.assertTrue(all(p <= len(edited) + 100 for p in eng._marks))
        self.assertEqual(eng.cached_ids[:4000], edited)

    def test_marks_are_thinned_and_survive_a_full_machine(self):
        for slots, room in ((6, 99), (12, 4), (12, 0)):
            eng = RingEngine(window=64, chunk=32, room=room)
            eng.mark_slots, eng.MARK_EVERY = slots, 64
            self._turn(eng, list(range(8000)), answer=0)
            self.assertEqual(len(eng._marks), min(slots, room))
            self.assertEqual(len(set(eng._marks.values())), len(eng._marks))
            if eng._marks:
                self.assertEqual(max(eng._marks), 8000)
                self.assertLess(min(eng._marks), 4000)

    def test_a_forward_drops_the_marks_it_writes_over(self):
        eng = RingEngine(window=64, chunk=32)
        self._turn(eng, list(range(200)), answer=0)
        self.assertIn(200, eng._marks)
        eng.rollback(190)
        eng.forward([5])
        self.assertNotIn(200, eng._marks)


class TestPlanner(unittest.TestCase):
    def test_kv_resident_spellings(self):
        self.assertEqual([kv_resident_arg(x) for x in ("vram", "auto", " Host ", "4096", 4096, 0)],
                         [0, -1, -2, 4096, 4096, -2])
        for bad in ("", "gpu", "-1", "1.5"):
            with self.assertRaises(ValueError):
                kv_resident_arg(bad)

    def test_max_seq_follows_the_cards_then_the_ram(self):
        model = "meta-models/Muse-Glimmer-1.5-30B"
        try:
            chatlib.load_json(model, "config.json")
        except Exception as e:                                   # pragma: no cover
            raise unittest.SkipTest(f"checkpoint unavailable: {e}")

        def plan(where, ram_gib, **kw):
            args = dict(gpus=2, q8=False, assistant=model + "-assistant", q8_assistant=True,
                        vision_on_card=False, chunk=2048)
            return chatlib.auto_max_seq(model, **{**args, **kw}, kv_resident=where,
                                        ram=int(ram_gib * 2**30))
        cards = plan("vram", 0)
        self.assertGreaterEqual(cards, 262144)
        self.assertLess(cards, 1048576)
        self.assertEqual(plan("auto", 64), 1048576)
        self.assertEqual(plan("auto", 6), cards)      # nothing to spare: what the cards hold
        self.assertEqual(plan("host", 64), 1048576)
        self.assertLess(plan("host", 14), cards)
        self.assertLessEqual(plan("4096", 14), plan("auto", 14))
        with self.assertRaises(ValueError):           # and RAM is no help with the weights
            plan("auto", 64, gpus=1)


class TestAtemParsing(unittest.TestCase):
    def setUp(self):
        self.rt = ResponseTemplate.load(MODEL)

    def test_multiline_values_and_quotes(self):
        calls = parse_atem_body(
            '<atem:invoke name="edit">\n'
            '<atem:parameter name="text">line one\nline "two"\n</atem:parameter>\n'
            '</atem:invoke>', self.rt)
        args = json.loads(calls[0]["function"]["arguments"])
        strip = chatlib.load_json(MODEL, "tokenizer_config.json")["response_template"][
            "fields"]["tool_calls"]["content_args"]["value_parser"]["args"].get("strip", True)
        self.assertEqual(args["text"], 'line one\nline "two"' + ("" if strip else "\n"))

    def test_no_call_is_no_call(self):
        self.assertEqual(parse_atem_body("just prose", self.rt), [])


class TestProtocols(unittest.TestCase):
    """The three wire formats, end to end over a faked engine.

    A protocol bug looks exactly like a model bug from the client side, and
    these are the requests real agent harnesses actually send: a tool result
    coming back on the second turn, `tool_choice` forcing a name, an image
    part, a stream that has to be parsed incrementally."""

    @classmethod
    def setUpClass(cls):
        try:
            from fastapi.testclient import TestClient
        except Exception as e:                                   # pragma: no cover
            raise unittest.SkipTest(f"fastapi unavailable: {e}")
        cls.TestClient = TestClient
        cls.tok = _tokenizer()

    def _client(self, script_text: str, **over):
        from types import SimpleNamespace

        from serve.atem import ResponseTemplate
        from serve.server import Runner, create_app

        script = self.tok(script_text, add_special_tokens=False)["input_ids"]
        eng = FakeEngine(202048, script)
        opts = dict(max_tokens=64, top_k=None, seed=None, greedy=True, no_spec=True,
                    reasoning="high", no_thinking=False, api_key=None, cors_origins=None,
                    trace_dir=None)
        opts.update(over)
        defaults = SimpleNamespace(**opts)
        runner = Runner(eng, self.tok, ResponseTemplate.load(MODEL), MODEL, defaults)
        runner.pre = None
        return self.TestClient(create_app(runner, defaults)), runner

    # ---------------------------------------------------------- chat completions
    def test_chat_completion_splits_the_channels(self):
        c, _ = self._client(" to=self<|message|>thinking<|eom|>"
                            "<|start|>assistant to=user<|message|>Answer.<|eot|>")
        r = c.post("/v1/chat/completions",
                   json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(r.status_code, 200, r.text)
        m = r.json()["choices"][0]["message"]
        self.assertEqual(m["content"], "Answer.")
        self.assertEqual(m["reasoning_content"], "thinking")
        self.assertEqual(r.json()["choices"][0]["finish_reason"], "stop")

    def test_reasoning_none_and_server_flag_are_hard_off(self):
        from serve.server import reasoning_policy

        _, runner = self._client(" to=user<|message|>Answer.<|eot|>")
        self.assertEqual(reasoning_policy({"reasoning_effort": "none"}, runner.defaults),
                         ("low", False))
        self.assertEqual(reasoning_policy({"reasoning_effort": "minimal"}, runner.defaults),
                         ("low", True))
        _, disabled = self._client(" to=user<|message|>Answer.<|eot|>", no_thinking=True)
        self.assertEqual(reasoning_policy({"reasoning_effort": "xhigh"}, disabled.defaults),
                         ("low", False))

    def test_no_reasoning_starts_from_an_empty_closed_thought(self):
        """On 1.5; 1.0 does better without. After the prompt and not in it, or no
        later turn could resume there."""
        answer = " to=user<|message|>Answer.<|eot|>"
        empty = " to=self<|message|><|eom|><|start|>assistant"
        if "reasoning_effort" not in self.tok.chat_template:
            empty = ""
        prompts = []
        for effort, opening in (("low", ""), ("none", empty)):
            c, runner = self._client(opening + answer)
            fed, forward = [], runner.eng.forward
            runner.eng.forward = lambda ids, *a: (fed.append(list(ids)), forward(ids, *a))[1]
            ask = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}],
                   "reasoning_effort": effort}
            r = c.post("/v1/chat/completions", json=ask)
            self.assertEqual(r.json()["choices"][0]["message"]["content"], "Answer.")
            prompt, then = fed[:2]
            prompts.append(prompt)
            self.assertEqual(self.tok.decode(then), opening or " to")
            # It takes room in the context, which a request can run out of.
            left = runner.eng.max_seq - len(prompt) - (len(then) if opening else 0)
            for n, status in ((left, 200), (left + 1, 400)):
                r = c.post("/v1/chat/completions", json={**ask, "max_tokens": n})
                self.assertEqual(r.status_code, status)
        self.assertEqual(*prompts)

    def test_anthropic_disabled_maps_to_no_reasoning(self):
        from serve.anthropic_api import to_openai_body

        body = to_openai_body({"thinking": {"type": "disabled"}})
        self.assertEqual(body["reasoning_effort"], "none")

    def test_chat_streaming(self):
        c, _ = self._client(" to=user<|message|>Hello world.<|eot|>")
        with c.stream("POST", "/v1/chat/completions",
                      json={"model": MODEL, "stream": True,
                            "messages": [{"role": "user", "content": "hi"}]}) as r:
            self.assertEqual(r.status_code, 200)
            body = "".join(r.iter_text())
        chunks = [json.loads(l[6:]) for l in body.splitlines()
                  if l.startswith("data: ") and not l.endswith("[DONE]")]
        text = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks)
        self.assertEqual(text, "Hello world.")
        self.assertTrue(body.rstrip().endswith("data: [DONE]"))
        self.assertIn("usage", chunks[-1])

    def test_chat_tool_call_round_trip(self):
        c, _ = self._client(' to=get_weather<|message|><atem:function_calls>\n'
                            '<atem:invoke name="get_weather">\n'
                            '<atem:parameter name="city">Paris</atem:parameter>\n'
                            '</atem:invoke>\n</atem:function_calls><|eot|>')
        tools = [{"type": "function",
                  "function": {"name": "get_weather", "description": "w",
                               "parameters": {"type": "object",
                                              "properties": {"city": {"type": "string"}}}}}]
        r = c.post("/v1/chat/completions",
                   json={"model": MODEL, "tools": tools,
                         "messages": [{"role": "user", "content": "weather in Paris?"}]})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual(body["choices"][0]["finish_reason"], "tool_calls")
        call = body["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "get_weather")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "Paris"})
        # ...and the client's next turn, with the result, must render
        r2 = c.post("/v1/chat/completions", json={
            "model": MODEL, "tools": tools, "messages": [
                {"role": "user", "content": "weather in Paris?"},
                {"role": "assistant", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call["id"], "content": "18C"}]})
        self.assertEqual(r2.status_code, 200, r2.text)

    def test_context_overflow_is_a_400_that_names_the_flag(self):
        c, _ = self._client(" to=user<|message|>x<|eot|>")
        turn = {"messages": [{"role": "user", "content": "hi"}]}
        for path, prompt in (("/v1/chat/completions", turn), ("/v1/messages", turn),
                             ("/v1/completions", {"prompt": "hi"}),
                             ("/v1/responses", {"input": "hi"})):
            # A stream too: agents compact when they see this status, and a
            # response that has already begun can no longer carry one.
            for stream in (False, True):
                r = c.post(path, json={"model": MODEL, "max_tokens": 99999, "stream": stream,
                                       **prompt})
                self.assertEqual(r.status_code, 400, path)
                self.assertIn("--max-seq", r.json()["error"]["message"])

    # ------------------------------------------------------------- long prompts
    LONG = [{"role": "user", "content": "word " * 3000}]

    def test_a_long_prompt_keeps_the_stream_alive(self):
        """Minutes of prefill without a byte is a dead connection to a proxy.
        What fills them must be something every client is bound to ignore."""
        c, _ = self._client(" to=user<|message|>Hello.<|eot|>")
        for path, body, sign in (
                ("/v1/chat/completions", {"messages": self.LONG}, ": "),
                ("/v1/responses", {"input": self.LONG[0]["content"]}, ": "),
                ("/v1/messages", {"messages": self.LONG, "max_tokens": 64}, "event: ping")):
            with c.stream("POST", path, json={"model": MODEL, "stream": True, **body}) as r:
                lines = [l for l in r.iter_lines() if l]
            first = next(i for i, l in enumerate(lines) if "Hello" in l)
            self.assertGreaterEqual(sum(l.startswith(sign) for l in lines[:first]), 5, path)
            self.assertTrue(all(l.startswith(("data: ", "event: ", ": ")) for l in lines), path)

    def test_dropping_a_request_stops_its_prefill_and_frees_the_engine(self):
        c, runner = self._client(" to=user<|message|>Hello.<|eot|>")
        events = runner.stream(self.LONG, {})
        self.assertEqual(next(events)["type"], "progress")
        self.assertTrue(runner.lock.locked())
        events.close()
        self.assertFalse(runner.lock.locked())
        self.assertEqual(runner.eng.forwards, 1)
        runner.eng.prompt_len = None
        r = c.post("/v1/chat/completions",
                   json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(r.json()["choices"][0]["message"]["content"], "Hello.")

    def test_health_answers_while_a_request_waits_for_the_engine(self):
        import threading
        c, runner = self._client(" to=user<|message|>Hello.<|eot|>")
        got = {}
        with c:                     # one event loop for both requests
            runner.lock.acquire()
            t = threading.Thread(target=lambda: got.update(r=c.post(
                "/v1/chat/completions",
                json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}]})))
            t.start()
            t.join(0.3)
            self.assertTrue(t.is_alive())
            self.assertEqual(c.get("/health").json()["kv"]["resident"], 4096)
            runner.lock.release()
            t.join(20)
        self.assertEqual(got["r"].json()["choices"][0]["message"]["content"], "Hello.")

    def test_api_key_is_enforced(self):
        c, _ = self._client(" to=user<|message|>x<|eot|>", api_key="secret")
        body = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}
        self.assertEqual(c.post("/v1/chat/completions", json=body).status_code, 401)
        self.assertEqual(c.post("/v1/chat/completions", json=body,
                                headers={"Authorization": "Bearer secret"}).status_code, 200)

    def test_audio_is_a_capability_error(self):
        c, _ = self._client(" to=user<|message|>x<|eot|>")
        r = c.post("/v1/chat/completions", json={"model": MODEL, "messages": [
            {"role": "user", "content": [{"type": "input_audio",
                                          "input_audio": {"data": "", "format": "wav"}}]}]})
        self.assertEqual(r.status_code, 400)
        self.assertIn("audio", r.json()["error"]["message"])

    def test_raw_completions_use_the_prompt_verbatim(self):
        """No chat template, no generation prompt — and therefore no channel
        header, which the parser has to be told about or it waits forever for
        a `<|message|>` that never comes."""
        c, _ = self._client("Paris is the capital of France.<|end_of_text|>")
        r = c.post("/v1/completions", json={"model": MODEL, "prompt": "Complete: ",
                                            "max_tokens": 32})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.json()["choices"][0]["text"].startswith("Paris"),
                        r.json()["choices"][0]["text"][:40])

    def test_video_part_expands_to_its_merged_tokens(self):
        """The one shipped feature that had no gate. A video is the same tower
        with t > 1, and the thing that can silently go wrong at the serving
        layer is the placeholder count: the template writes ONE `<|video|>` and
        the prompt needs one per merged token, or the features scatter into the
        wrong rows."""
        from PIL import Image
        import base64, io as _io

        from serve import media as M
        try:
            pre = M.Preprocessor(chatlib.resolve_dir(MODEL))
        except Exception as e:                                   # pragma: no cover
            raise unittest.SkipTest(f"processor unavailable: {e}")
        if pre.video is None:
            raise unittest.SkipTest("no MuseGlimmerVideoProcessor in this build")

        def frame(seed: int) -> str:
            a = (np.random.RandomState(seed).rand(112, 168, 3) * 255).astype("uint8")
            buf = _io.BytesIO()
            Image.fromarray(a).save(buf, format="PNG")
            return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

        msgs = [{"role": "user", "content": [
            {"type": "text", "text": "what happens here?"},
            {"type": "video_url", "video_url": {"frames": [frame(i) for i in range(4)]}}]}]
        plain, med = M.split_parts(msgs, pre)
        self.assertEqual(len(med), 1)
        self.assertEqual(med[0].kind, "video")
        self.assertEqual(med[0].grid[0], 2, "4 frames pair into t=2")
        text = chatlib.render(self.tok, plain, reasoning="low")
        self.assertEqual(text.count(M.VIDEO), 1, "the template writes one placeholder")
        text = M.expand_placeholders(text, med, 4)
        want = med[0].tokens(4)
        self.assertEqual(text.count(M.VIDEO), want)
        if chatlib.load_json(MODEL, "config.json")["vision_config"].get("video_compression_ratio") == 4:
            self.assertEqual(want, 12)
            self.assertIn("<|vid_start|>Time: 0.0s" + M.VIDEO * 6 +
                          "<|vid_frame_separator|>Time: 1.0s" + M.VIDEO * 6 + "<|vid_end|>", text)
        ids = chatlib.encode(self.tok, text)
        self.assertEqual(sum(1 for t in ids if t == 200091), want,
                         "one video token id per merged vision token")

    def test_health_and_models(self):
        c, _ = self._client(" to=user<|message|>x<|eot|>")
        self.assertEqual(c.get("/health").json()["status"], "ok")
        self.assertEqual(c.get("/v1/models").json()["data"][0]["id"], MODEL)
        self.assertIn("muse_requests", c.get("/metrics").text)
        self.assertIn("muse_kv_host_bytes 1", c.get("/metrics").text)

    # ----------------------------------------------------------------- anthropic
    def test_anthropic_messages(self):
        c, _ = self._client(" to=self<|message|>hmm<|eom|>"
                            "<|start|>assistant to=user<|message|>Bonjour.<|eot|>")
        r = c.post("/v1/messages", json={
            "model": MODEL, "max_tokens": 64,
            "system": "Be brief.",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        kinds = [b["type"] for b in body["content"]]
        self.assertEqual(kinds, ["thinking", "text"])
        self.assertEqual(body["content"][1]["text"], "Bonjour.")
        self.assertEqual(body["stop_reason"], "end_turn")

    def test_anthropic_streaming_blocks(self):
        c, _ = self._client(" to=self<|message|>hmm<|eom|>"
                            "<|start|>assistant to=user<|message|>Bonjour.<|eot|>")
        with c.stream("POST", "/v1/messages", json={
                "model": MODEL, "max_tokens": 64, "stream": True,
                "messages": [{"role": "user", "content": "hi"}]}) as r:
            body = "".join(r.iter_text())
        events = [l[7:] for l in body.splitlines() if l.startswith("event: ")]
        self.assertEqual(events[0], "message_start")
        self.assertEqual(events[-1], "message_stop")
        self.assertIn("thinking_delta", body)
        self.assertIn("text_delta", body)

    def test_anthropic_count_tokens(self):
        c, _ = self._client(" to=user<|message|>x<|eot|>")
        r = c.post("/v1/messages/count_tokens", json={
            "model": MODEL, "messages": [{"role": "user", "content": "hello"}]})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertGreater(r.json()["input_tokens"], 10)

    def test_anthropic_tool_result_round_trip(self):
        c, _ = self._client(" to=user<|message|>18C.<|eot|>")
        r = c.post("/v1/messages", json={
            "model": MODEL, "max_tokens": 64,
            "tools": [{"name": "get_weather", "description": "w",
                       "input_schema": {"type": "object",
                                        "properties": {"city": {"type": "string"}}}}],
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather",
                     "input": {"city": "Paris"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "18C"}]}]})
        self.assertEqual(r.status_code, 200, r.text)

    # ----------------------------------------------------------------- responses
    def test_responses_output_items(self):
        c, _ = self._client(" to=self<|message|>hmm<|eom|>"
                            "<|start|>assistant to=user<|message|>Done.<|eot|>")
        r = c.post("/v1/responses", json={"model": MODEL, "input": "hi",
                                          "reasoning": {"effort": "low"}})
        self.assertEqual(r.status_code, 200, r.text)
        body = r.json()
        self.assertEqual([i["type"] for i in body["output"]], ["reasoning", "message"])
        self.assertEqual(body["output_text"], "Done.")
        self.assertEqual(body["status"], "completed")

    def test_responses_streaming(self):
        c, _ = self._client(" to=user<|message|>Streamed.<|eot|>")
        with c.stream("POST", "/v1/responses",
                      json={"model": MODEL, "input": "hi", "stream": True}) as r:
            body = "".join(r.iter_text())
        events = [l[7:] for l in body.splitlines() if l.startswith("event: ")]
        self.assertEqual(events[0], "response.created")
        self.assertEqual(events[-1], "response.completed")
        deltas = [json.loads(l[6:])["delta"] for l in body.splitlines()
                  if l.startswith("data: ") and '"response.output_text.delta"' in l]
        self.assertEqual("".join(deltas), "Streamed.")

    def test_responses_refuses_state_it_does_not_have(self):
        c, _ = self._client(" to=user<|message|>x<|eot|>")
        r = c.post("/v1/responses", json={"model": MODEL, "input": "hi",
                                          "previous_response_id": "resp_123"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("previous_response_id", r.json()["error"]["message"])

    def test_responses_function_call_output_round_trip(self):
        c, _ = self._client(" to=user<|message|>ok<|eot|>")
        r = c.post("/v1/responses", json={
            "model": MODEL,
            "tools": [{"type": "function", "name": "f", "description": "",
                       "parameters": {"type": "object", "properties": {}}}],
            "input": [{"role": "user", "content": "go"},
                      {"type": "function_call", "call_id": "call_1", "name": "f",
                       "arguments": "{}"},
                      {"type": "function_call_output", "call_id": "call_1",
                       "output": "done"}]})
        self.assertEqual(r.status_code, 200, r.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
