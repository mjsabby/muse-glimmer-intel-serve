"""Tokenizer, chat rendering, and the checkpoint-derived serving constants.

Rendering goes through the checkpoint's own `chat_template.jinja` via HF
`apply_chat_template`, so the prompt is byte-exact by construction rather than
by a hand-written imitation that drifts on the next revision.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# ---------------------------------------------------------------- the protocol
#
# Muse Glimmer's assistant turn is a sequence of CHANNELS. The generation
# prompt is a bare `<|start|>assistant`, and the model itself emits the
# recipient:
#
#   <|start|>assistant to=self<|message|>   ... reasoning ...     <|eom|>
#   <|start|>assistant to=user<|message|>   ... the answer ...    <|eot|>
#   <|start|>assistant to=<tool><|message|> ... an ATEM call ...  <|eot|>
#
# <|eom|> ends a channel and the turn continues; <|eot|> ends the turn. That
# distinction is the whole reason `reasoning_content` never leaks into
# `content` here: they are different channels, not different regions of one
# string.
BOS = "<|begin_of_text|>"
START = "<|start|>"
MESSAGE = "<|message|>"
EOM = "<|eom|>"
EOT = "<|eot|>"
END_OF_TEXT = "<|end_of_text|>"

REASONING_LEVELS = ("low", "medium", "high", "xhigh")
DEFAULT_REASONING = "high"


def _uses_effort(tokenizer) -> bool:
    return "reasoning_effort" in (getattr(tokenizer, "chat_template", None) or "")


def default_reasoning(tokenizer) -> str:
    return "xhigh" if _uses_effort(tokenizer) else DEFAULT_REASONING


def no_thought(tokenizer) -> list[int]:
    """What a turn without reasoning starts with, after the generation prompt.

    No checkpoint has a level for "off". Kept from opening a `to=self` channel,
    1.0 just answers, but 1.5 does its thinking in the answer. Unless it finds
    a thought there already: an empty one, and closed."""
    if not _uses_effort(tokenizer):
        return []
    return encode(tokenizer, f" to=self{MESSAGE}{EOM}{START}assistant")


def resolve_dir(model: str) -> str:
    """Repo id or directory -> a snapshot directory holding config.json."""
    p = Path(model)
    if (p / "config.json").exists():
        return str(p)
    root = (os.environ.get("HF_HUB_CACHE")
            or (os.environ.get("HF_HOME", "") + "/hub" if os.environ.get("HF_HOME") else "")
            or str(Path.home() / ".cache/huggingface/hub"))
    repo = Path(root) / ("models--" + model.replace("/", "--"))
    ref = repo / "refs" / "main"
    if ref.exists():
        snap = repo / "snapshots" / ref.read_text().strip()
        if (snap / "config.json").exists():
            return str(snap)
    snaps = sorted((repo / "snapshots").glob("*")) if (repo / "snapshots").exists() else []
    for s in snaps:
        if (s / "config.json").exists():
            return str(s)
    raise FileNotFoundError(f"{model} is neither a directory with config.json nor cached at {repo}")


def load_tokenizer(model: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(resolve_dir(model))


def load_json(model: str, name: str) -> dict:
    p = Path(resolve_dir(model)) / name
    return json.loads(p.read_text()) if p.exists() else {}


def eos_ids(tokenizer, model: str) -> set[int]:
    """Every id that ends a TURN.

    <|eom|> is deliberately not here: it ends a channel, and stopping on it
    would truncate the answer to its reasoning."""
    gen = load_json(model, "generation_config.json")
    ids = gen.get("eos_token_id", [])
    if isinstance(ids, int):
        ids = [ids]
    out = {int(i) for i in ids}
    for tok in (END_OF_TEXT, EOT):
        i = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(i, int) and i >= 0:
            out.add(i)
    return out


def special_ids(tokenizer) -> dict[str, int]:
    return {t: int(tokenizer.convert_tokens_to_ids(t))
            for t in (BOS, START, MESSAGE, EOM, EOT, END_OF_TEXT)}


def default_sampling(model: str) -> dict:
    """generation_config.json's own defaults, so `temperature` unset means what
    the checkpoint says it means (1.0 / 0.95 / 64) rather than what some other
    server's default happened to be."""
    g = load_json(model, "generation_config.json")
    return {"temperature": float(g.get("temperature", 1.0)),
            "top_p": float(g.get("top_p", 0.95)),
            "top_k": int(g.get("top_k", 64))}


# ------------------------------------------------------------------ rendering

class ToolShapeError(ValueError):
    """A tools[] entry the template cannot render. Surfaced as a 400."""


def _infer_type(schema: dict) -> str:
    """A JSON-Schema fragment with no `type`. Agent clients send these; the
    template renders them verbatim and the model then guesses. Infer instead."""
    if "properties" in schema or "required" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if "enum" in schema and schema["enum"]:
        v = schema["enum"][0]
        return {str: "string", bool: "boolean", int: "integer", float: "number"}.get(type(v),
                                                                                    "string")
    return "string"


def _fix_properties(props: dict) -> dict:
    out = {}
    for k, v in (props or {}).items():
        if not isinstance(v, dict):
            out[k] = v
            continue
        v = dict(v)
        if "type" not in v and not ({"anyOf", "oneOf", "allOf", "$ref"} & set(v)):
            v["type"] = _infer_type(v)
        if v.get("type") == "object" and "properties" in v:
            v["properties"] = _fix_properties(v["properties"])
        if v.get("type") == "array" and isinstance(v.get("items"), dict):
            v["items"] = _fix_properties({"i": v["items"]})["i"]
        out[k] = v
    return out


def sanitize_tools(tools):
    """Normalize an OpenAI tools[] array into what the template expects."""
    if not tools:
        return None
    out = []
    for t in tools:
        if not isinstance(t, dict):
            raise ToolShapeError(f"tools[] entries must be objects, got {type(t).__name__}")
        if t.get("type") == "namespace":
            if not t.get("name") or not isinstance(t.get("tools"), list):
                raise ToolShapeError("a tool namespace needs a name and tools[]")
            out.append({**t, "tools": sanitize_tools(t["tools"]) or []})
            continue
        fn = t.get("function", t)
        name = fn.get("name")
        if not name:
            raise ToolShapeError("every tool needs a function.name")
        params = fn.get("parameters") or {"type": "object", "properties": {}}
        if isinstance(params, dict):
            params = dict(params)
            params.setdefault("type", "object")
            if "properties" in params:
                params["properties"] = _fix_properties(params["properties"])
        function = {"name": name, "description": fn.get("description", ""),
                    "parameters": params}
        if "defer_loading" in fn:
            function["defer_loading"] = fn["defer_loading"]
        out.append({"type": "function", "function": function})
    return out


def tool_names(tools, prefix=""):
    for t in tools or ():
        if t.get("type") == "namespace":
            yield from tool_names(t["tools"], prefix + t["name"] + ".")
        else:
            yield prefix + t["function"]["name"]


def normalize_tool_calls(messages: list) -> list:
    """Deserialize `tool_calls[].function.arguments`.

    The wire format is a JSON *string*; the template calls `args.items()` and
    `raise_exception`s on anything that is not a mapping. Every agentic second
    turn would 400 without this, which is exactly the kind of failure that
    looks like a model problem and is not."""
    out = []
    for m in messages:
        if not isinstance(m, dict) or not m.get("tool_calls"):
            out.append(m)
            continue
        m = dict(m)
        calls = []
        for tc in m["tool_calls"]:
            tc = dict(tc)
            fn = dict(tc.get("function") or {})
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    fn["arguments"] = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError:
                    # A model that emitted un-parseable arguments still has to
                    # be renderable on the next turn, or the conversation is
                    # stuck forever. Keep the text where the model can see it.
                    fn["arguments"] = {"_raw": args}
            elif args is None:
                fn["arguments"] = {}
            tc["function"] = fn
            calls.append(tc)
        m["tool_calls"] = calls
        out.append(m)
    return out


def render(tokenizer, messages: list[dict], *, tools=None, add_generation_prompt: bool = True,
           reasoning: str | None = None, **kwargs) -> str:
    """Rendered prompt text. Tokenize with add_special_tokens=False: the
    template emits the BOS itself."""
    if reasoning is not None:
        if reasoning not in REASONING_LEVELS:
            raise ValueError(f"reasoning strength must be one of {REASONING_LEVELS}")
        # 1.0 renders the level verbatim; 1.5 maps effort to its trained numeric strength.
        key = "reasoning_effort" if _uses_effort(tokenizer) else "reasoning_strength"
        kwargs[key] = reasoning
    return tokenizer.apply_chat_template(
        normalize_tool_calls(messages), tools=tools, add_generation_prompt=add_generation_prompt,
        tokenize=False, **kwargs)


def encode(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def render_ids(tokenizer, messages, **kw) -> list[int]:
    return encode(tokenizer, render(tokenizer, messages, **kw))


# ------------------------------------------------------------ capacity planning

def kv_bytes_per_token(model: str) -> float:
    """Cache slope from the checkpoint, so --max-seq guidance is derived rather
    than remembered. Only the GLOBAL layers grow: the sliding ones hold a fixed
    `window + chunk` ring."""
    cfg = load_json(model, "config.json")
    txt = cfg.get("text_config", cfg)
    types = txt.get("layer_types") or []
    heads = int(txt.get("num_key_value_heads", 1))
    dim = int(txt.get("head_dim") or (int(txt["hidden_size"]) // int(txt["num_attention_heads"])))
    n_global = sum(1 for t in types if "sliding" not in str(t)) or int(
        txt.get("num_hidden_layers", 0))
    return n_global * heads * dim * 2 * 2  # K and V, bf16


def cache_terms(model: str, chunk: int, shards: int = 1) -> tuple[float, float]:
    """(bytes per token, fixed bytes) for ONE shard's KV cache.

    Only the global layers grow with context. The sliding ones hold a ring of
    `window + chunk` rows whatever the context is, which is why long context is
    unusually cheap on this model and why a planner that ignores the split gets
    the slope wrong by 4x.
    """
    cfg = load_json(model, "config.json")
    txt = cfg.get("text_config", cfg)
    types = [str(t) for t in (txt.get("layer_types") or [])]
    heads = int(txt.get("num_key_value_heads", 1))
    if heads % shards == 0:
        heads //= shards
    dim = int(txt.get("head_dim") or (int(txt["hidden_size"]) // int(txt["num_attention_heads"])))
    row = heads * dim * 2 * 2                       # K and V, bf16
    n_global = sum(1 for t in types if "sliding" not in t) or int(
        txt.get("num_hidden_layers", 0))
    n_sliding = len(types) - n_global
    window = int(txt.get("sliding_window") or 0)
    return row * n_global, row * n_sliding * (window + chunk)


def _shard_weights(cfg: dict, shards: int, q8: bool, *, draft=False) -> float:
    """Resident bytes, not the checkpoint size (which includes CPU-only tensors)."""
    h, layers = cfg["hidden_size"], cfg["num_hidden_layers"]
    q = cfg["num_attention_heads"] * cfg["head_dim"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    ffn = 3 * cfg["intermediate_size"]
    size = 34 / 32 if q8 else 2
    if draft:
        spec = cfg.get("dflash_config", cfg)
        # The encoder is split, but KV and the two dynamic convolutions
        # per layer are replicated. The selector codebooks stay on the CPU.
        conv = 4 * spec.get("conv_kernel_size", 0) * (h // spec.get("conv_group_size", 1) + 1)
        bf16 = h * len(spec["target_layer_ids"]) / shards + layers * (2 * kv + conv + 2)
        bf16 += spec.get("selector_rank", 0) + 2
        return h * (2 * bf16 + size * layers * (2 * q + ffn) / shards)
    if cfg["num_key_value_heads"] % shards == 0:
        kv //= shards
    # Norms stay BF16, even on a Q8 target. The embedding is in system RAM.
    linears = (layers * (3 * q + ffn) + cfg["vocab_size"]) / shards + layers * 2 * kv
    return h * (2 * (4 * layers + 1) + size * linears)


def available_ram() -> int:
    """MemAvailable: what can be had without swapping, page cache included."""
    try:
        with open("/proc/meminfo") as f:
            return next(int(l.split()[1]) * 1024 for l in f if l.startswith("MemAvailable:"))
    except (OSError, StopIteration):
        return 0


def auto_max_seq(model: str, *, gpus: int, q8: bool, assistant: str | None,
                 q8_assistant: bool, vision_on_card: bool, chunk: int, shards: int = 0,
                 kv_resident: str = "vram", ram: int | None = None) -> int:
    """Plan for the most loaded card. Prewarm confirms the allocation at startup.

    Positions the cards cannot hold go to system RAM (unless kv_resident is
    "vram"), so there the answer is usually the checkpoint's own ceiling."""
    GiB = float(1 << 30)
    cards = max(1, gpus)
    shards = shards or cards
    per_card = (shards + cards - 1) // cards
    budget = 31.89 * GiB / per_card
    cfg = load_json(model, "config.json")
    txt = cfg.get("text_config", cfg)
    w = _shard_weights(txt, shards, q8)
    if assistant:
        w += _shard_weights(load_json(assistant, "config.json"), shards, q8_assistant, draft=True)
    if vision_on_card:
        w += 3.72 * GiB / shards
    # BF16 + DFlash-2 measured ~1.1 GiB/shard outside weights and KV at
    # chunk 2048. Leave room for runtime and oneDNN workspaces.
    reserve = (0.55 + 0.25 * (chunk / 512.0) + (0.9 if vision_on_card else 0)) * GiB
    if q8:
        widest = txt["vocab_size"] if assistant else txt["intermediate_size"]
        reserve += 2 * txt["hidden_size"] * widest / shards
    slope, fixed = cache_terms(model, chunk, shards)
    free = budget - w - reserve - fixed
    ceiling = int(txt.get("max_position_embeddings", 131072))
    if free <= 0 or slope <= 0:
        # Say WHY, with the numbers. A config that cannot hold its weights
        # will otherwise fail as an opaque byte count somewhere inside the
        # loader, and the fix is a flag the message can name.
        raise ValueError(
            f"this configuration does not fit {gpus} card(s): per shard, weights "
            f"{w / GiB:.1f} GiB + {reserve / GiB:.1f} GiB scratch reserve + "
            f"{fixed / GiB:.1f} GiB of sliding-window rings against "
            f"{budget / GiB:.1f} GiB.\n  Try --q8, --vision cpu, a smaller --chunk, "
            f"a quantized drafter (--q8-assistant), or more --gpus.")
    n = free / slope
    if kv_resident != "vram":
        # Pinned: the embedding table, 256 bytes of sines a position, the copies
        # of the sliding rings that Engine.mark() makes, and the rest of the KV.
        # The engine keeps 4 GiB free, and so does this.
        have = (available_ram() if ram is None else ram) - 7 * GiB
        have -= 2 * txt["vocab_size"] * txt["hidden_size"] + 2 * txt["head_dim"] * ceiling
        if kv_resident != "auto":
            n = 0 if kv_resident == "host" else min(n, int(kv_resident))
        n += max(0.0, have) / (slope * shards)
    n = min(int(n), ceiling)
    p2 = 1 << max(11, int(n).bit_length() - 1)      # round DOWN to a power of two
    return max(2048, min(p2, ceiling))


def weight_bytes(model: str) -> int:
    d = Path(resolve_dir(model))
    idx = d / "model.safetensors.index.json"
    if idx.exists():
        meta = json.loads(idx.read_text()).get("metadata", {})
        if "total_size" in meta:
            return int(meta["total_size"])
    return sum(f.stat().st_size for f in d.glob("*.safetensors"))
