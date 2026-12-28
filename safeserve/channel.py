"""Role-scoped token parsing: template rendering, control-token escaping, decode role tracking,
and tool-call argument spans.

Input roles come from message structure during template rendering, never from content.
Every message body (system, user, tool returns, and the reasoning, reply and tool-call text of
historical assistant turns) is escaped first so it can never tokenize into a chat control token and
forge a role boundary. A rendered tool call keeps only its outer ``<tool_call>`` pair as control
tokens. Output roles are tracked token by token with a delimiter state machine over ``<think>``,
``</think>``, ``<tool_call>`` and ``</tool_call>``.

The renderer targets the ChatML / Qwen3 template family served in the paper. Rendering segment
by segment keeps token-to-role assignment exact without any offset alignment, because every
role boundary is a control token.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Protocol, Sequence, Tuple

from .types import PAGE_SIZE, PageMeta, Role, Span, ToolCall, num_pages

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
TOOL_RESPONSE_OPEN = "<tool_response>"
TOOL_RESPONSE_CLOSE = "</tool_response>"
EOS = "<|endoftext|>"

CONTROL_TOKEN_STRINGS: Tuple[str, ...] = (
    EOS, IM_START, IM_END, THINK_OPEN, THINK_CLOSE, TOOL_CALL_OPEN, TOOL_CALL_CLOSE,
    TOOL_RESPONSE_OPEN, TOOL_RESPONSE_CLOSE,
    "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>",
    "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
    "<|image_pad|>", "<|video_pad|>", "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>",
    "<|fim_pad|>", "<|repo_name|>", "<|file_sep|>",
)
_CTRL_RE = re.compile("|".join(re.escape(s) for s in sorted(CONTROL_TOKEN_STRINGS, key=len, reverse=True)))


class Tokenizer(Protocol):
    """Minimal tokenizer interface. ``HFTokenizer`` adapts a Hugging Face tokenizer.

    Two optional abilities are independent of each other. With ``chat_template`` and ``apply_chat_template`` a
    prompt can be rendered, which is all it takes to count its tokens. With ``encode_with_offsets`` as well,
    ``safeserve.template.NativeTemplateRenderer`` can also tell which text each token came from. An adapter
    that has the method but not for every tokenizer says so in ``has_offsets``.

    ``control_tokens`` lists the special tokens of a prompt format other than ChatML. Caller text that spells one
    is escaped like a ChatML token.
    """

    def encode(self, text: str) -> List[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...

    def token_id(self, token: str) -> Optional[int]: ...


def select_chat_template(template: Any, tools: Any = None, name: Optional[str] = None) -> Optional[str]:
    """The Jinja source that ``transformers`` would render: a package may hold several templates by name.

    ``name`` is the ``chat_template`` argument of ``apply_chat_template``, a template name or a whole template.
    """
    if isinstance(template, Mapping):
        if name is not None:
            return template.get(name, name)
        return template["tool_use"] if tools is not None and "tool_use" in template else template.get("default")
    return name if name is not None else template if isinstance(template, str) else None


class HFTokenizer:
    """Adapter for ``transformers`` tokenizers (special tokens in text map to their IDs)."""

    def __init__(self, tok: Any):
        self.tok = tok

    def encode(self, text: str) -> List[int]:
        return [int(x) for x in self.tok.encode(text, add_special_tokens=False)]

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def token_id(self, token: str) -> Optional[int]:
        tid = self.tok.convert_tokens_to_ids(token)
        if tid is None or tid == getattr(self.tok, "unk_token_id", None):
            return None
        return int(tid)

    @property
    def chat_template(self) -> Any:
        return getattr(self.tok, "chat_template", None)

    @property
    def renders_template(self) -> bool:
        """Whether ``apply_chat_template`` does nothing but run the Jinja template of the package."""
        method = getattr(type(self.tok), "apply_chat_template", None)
        return getattr(method, "__qualname__", "") == "PreTrainedTokenizerBase.apply_chat_template"

    @property
    def template_globals(self) -> Dict[str, Any]:
        """Names a chat template finds besides the messages and tools."""
        return {"documents": None, **(getattr(self.tok, "special_tokens_map", None) or {})}

    @property
    def control_tokens(self) -> Tuple[str, ...]:
        added = getattr(self.tok, "added_tokens_decoder", None) or {}
        named = getattr(self.tok, "all_special_tokens", None) or ()
        return tuple(dict.fromkeys([*map(str, named), *(str(t) for t in added.values() if getattr(t, "special", False))]))

    @property
    def has_offsets(self) -> bool:
        """Only the fast tokenizers report the characters of each token."""
        return bool(getattr(self.tok, "is_fast", False))

    def encode_with_offsets(self, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        out = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return [int(x) for x in out["input_ids"]], [(int(a), int(b)) for a, b in out["offset_mapping"]]

    def apply_chat_template(self, messages: Sequence[Dict[str, Any]], tools: Optional[Sequence[Dict[str, Any]]],
                            add_generation_prompt: bool = True, **kwargs: Any) -> str:
        return self.tok.apply_chat_template(list(messages), tools=list(tools) if tools else None, tokenize=False,
                                            add_generation_prompt=add_generation_prompt, **kwargs)


class RustTokenizer:
    """Adapter for a bare ``tokenizers.Tokenizer`` with the package's chat template (no transformers)."""

    renders_template = True

    def __init__(self, tok: Any, chat_template: Any = None,
                 special_tokens: Optional[Dict[str, str]] = None):
        self.tok = tok
        self.chat_template = chat_template
        self.special_tokens = dict(special_tokens or {})
        self._compiled: Any = None

    @classmethod
    def from_directory(cls, path: Any, chat_template: Optional[str] = None) -> "RustTokenizer":
        """Load ``tokenizer.json`` and, unless given, the template next to it."""
        from pathlib import Path

        from tokenizers import Tokenizer as Backend

        root = Path(path)
        config: Dict[str, Any] = {}
        if (root / "tokenizer_config.json").exists():
            config = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
        if chat_template is None and (root / "chat_template.jinja").exists():
            chat_template = (root / "chat_template.jinja").read_text(encoding="utf-8")
        if chat_template is None:
            chat_template = config.get("chat_template")
            if isinstance(chat_template, list):         # several templates, stored as a list of name and text
                chat_template = {t["name"]: t["template"] for t in chat_template}
        special = {}
        for key in ("bos_token", "eos_token", "pad_token", "unk_token"):
            value = config.get(key)
            value = value.get("content") if isinstance(value, dict) else value
            if isinstance(value, str):
                special[key] = value
        return cls(Backend.from_file(str(root / "tokenizer.json")), chat_template, special)

    @property
    def template_globals(self) -> Dict[str, Any]:
        return dict(self.special_tokens)

    @property
    def control_tokens(self) -> Tuple[str, ...]:
        added = getattr(self.tok, "get_added_tokens_decoder", dict)()
        return tuple(dict.fromkeys([*self.special_tokens.values(), *(t.content for t in added.values() if t.special)]))

    def encode(self, text: str) -> List[int]:
        return list(self.tok.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_id(self, token: str) -> Optional[int]:
        return self.tok.token_to_id(token)

    def encode_with_offsets(self, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
        out = self.tok.encode(text, add_special_tokens=False)
        return list(out.ids), [(int(a), int(b)) for a, b in out.offsets]

    def apply_chat_template(self, messages: Sequence[Dict[str, Any]], tools: Optional[Sequence[Dict[str, Any]]],
                            add_generation_prompt: bool = True, **kwargs: Any) -> str:
        if self.chat_template is None:
            raise ValueError("the tokenizer has no chat template")
        source = select_chat_template(self.chat_template, tools or None, kwargs.pop("chat_template", None))
        if source is None:
            raise ValueError("the tokenizer has several chat templates and none is the default")
        if self._compiled is None or self._compiled[0] != source:
            from .template import compile_chat_template

            self._compiled = (source, compile_chat_template(source))
        return self._compiled[1].render(messages=list(messages), tools=list(tools) if tools else None,
                                        add_generation_prompt=add_generation_prompt, **{**self.special_tokens, **kwargs})


@lru_cache(maxsize=64)
def control_pattern(tokens: Tuple[str, ...] = ()) -> "re.Pattern[str]":
    """Matches every ChatML control token and every one of ``tokens``, the special tokens of a tokenizer."""
    known = {*CONTROL_TOKEN_STRINGS, *(t for t in tokens if len(t) > 1 and t.strip() == t)}
    return _CTRL_RE if len(known) == len(CONTROL_TOKEN_STRINGS) else \
        re.compile("|".join(map(re.escape, sorted(known, key=lambda t: (-len(t), t)))))


def control_tokens_of(tokenizer: Any) -> Tuple[str, ...]:
    return tuple(getattr(tokenizer, "control_tokens", None) or ())


def sanitize_content(text: str, pattern: "re.Pattern[str]" = _CTRL_RE) -> Tuple[str, int]:
    """Escape embedded chat control tokens so untrusted text stays inside its role.

    ``<|im_start|>`` becomes ``< |im_start|>`` and ``<tool_call>`` becomes ``< tool_call>``: the
    text stays readable while the tokenizer can no longer emit a control token ID for it.
    ``pattern`` covers the tokens of another prompt format (see ``control_pattern``).
    Returns ``(sanitized_text, n_replacements)``.
    """
    if not text:
        return "", 0
    n = 0

    def _repl(m: re.Match) -> str:
        nonlocal n
        n += 1
        s = m.group(0)
        return f"{s[0]} {s[1:]}"

    out = pattern.sub(_repl, text)
    while pattern.search(out):  # nested constructs such as "<<|im_start|>" can re-form a tag
        out, extra = sanitize_content(out, pattern)
        n += extra
    return out, n


# ------------------------------------------------------------------------------------ role map
@dataclass(frozen=True)
class SourceUnit:
    """One rendered content segment (a message body, a tool return, a generated segment)."""

    unit_id: int
    role: Role
    source: str
    start: int
    end: int
    n_escaped: int = 0
    group: str = ""     # the message, tool definition or block the unit was cut from
    part: str = ""      # its position in that group; the pieces of one redacted record share it
    kind: str = ""      # structural kind (see ``safeserve.segmentation.Piece``)
    # Characters of the first and the last token that belong to a neighbour. Negative: characters of this
    # unit that a neighbour's token holds. A token has one owner even when it covers two texts.
    edge: Tuple[int, int] = (0, 0)
    original: str = ""  # the text that a placeholder stands for

    @property
    def span(self) -> Span:
        return Span(self.start, self.end, self.role, self.source)


class RoleMap:
    """Per-token role labels and source units for one session, aligned with KV pages."""

    def __init__(self, page_size: int = PAGE_SIZE):
        self.page_size = page_size
        self.roles: List[Role] = []
        self.unit_ids: List[int] = []
        self.units: Dict[int, SourceUnit] = {}
        self._next_unit = 1

    def __len__(self) -> int:
        return len(self.roles)

    def copy(self) -> "RoleMap":
        out = RoleMap(self.page_size)
        out.roles = list(self.roles)
        out.unit_ids = list(self.unit_ids)
        out.units = dict(self.units)
        out._next_unit = self._next_unit
        return out

    def append(self, n: int, role: Role, source: str = "", n_escaped: int = 0, *, group: str = "",
               part: str = "", kind: str = "", edge: Tuple[int, int] = (0, 0), original: str = "") -> SourceUnit:
        start = len(self.roles)
        uid = 0
        if role != Role.CONTROL and n > 0:
            uid = self._next_unit
            self._next_unit += 1
        self.roles.extend([role] * n)
        self.unit_ids.extend([uid] * n)
        unit = SourceUnit(uid, role, source or role.value, start, start + n, n_escaped, group, part, kind, edge, original)
        if uid:
            self.units[uid] = unit
        return unit

    def adopt(self, unit: SourceUnit, n: Optional[int] = None, edge: Optional[Tuple[int, int]] = None) -> None:
        """Append ``n`` tokens (default: all) of a unit of another map, with its labels."""
        self.append(unit.end - unit.start if n is None else n, unit.role, unit.source, unit.n_escaped,
                    group=unit.group, part=unit.part, kind=unit.kind, edge=unit.edge if edge is None else edge,
                    original=unit.original)

    def truncate(self, n: int) -> None:
        del self.roles[n:]
        del self.unit_ids[n:]
        for uid in [u for u, unit in self.units.items() if unit.start >= n]:
            del self.units[uid]
        for uid, unit in list(self.units.items()):
            if unit.end > n:
                self.units[uid] = replace(unit, end=n, edge=(unit.edge[0], 0))

    @property
    def num_pages(self) -> int:
        return num_pages(len(self.roles), self.page_size)

    def page_range(self, page: int) -> Tuple[int, int]:
        return page * self.page_size, min(len(self.roles), (page + 1) * self.page_size)

    def page_meta(self, page: int, block_hash: Optional[str] = None) -> PageMeta:
        t0, t1 = self.page_range(page)
        counts: Dict[Role, int] = {}
        for r in self.roles[t0:t1]:
            counts[r] = counts.get(r, 0) + 1
        return PageMeta(page, block_hash, tuple(sorted(counts.items(), key=lambda kv: kv[0].code)))

    def page_fraction(self, page: int, roles: Iterable[Role]) -> float:
        t0, t1 = self.page_range(page)
        if t1 <= t0:
            return 0.0
        rs = set(roles)
        return sum(1 for r in self.roles[t0:t1] if r in rs) / (t1 - t0)

    def pages_with_role(self, *roles: Role) -> List[int]:
        return sorted({i // self.page_size for i, r in enumerate(self.roles) if r in roles})

    def spans_of_role(self, role: Role) -> List[Span]:
        out: List[Span] = []
        start = None
        for i, r in enumerate(self.roles + [None]):  # type: ignore[operator]
            if r == role and start is None:
                start = i
            elif r != role and start is not None:
                out.append(Span(start, i, role))
                start = None
        return out

    def units_of_role(self, *roles: Role) -> List[SourceUnit]:
        return sorted((u for u in self.units.values() if u.role in roles), key=lambda u: u.start)

    def unit_at(self, pos: int) -> Optional[SourceUnit]:
        return self.units.get(self.unit_ids[pos]) if 0 <= pos < len(self.unit_ids) else None


# ---------------------------------------------------------------------------- rendering
@dataclass
class RenderedPrompt:
    token_ids: List[int]
    roles: RoleMap
    n_escaped: int = 0
    text: str = ""                # rendered text (segmenting renderers only)
    n_masked: int = 0             # quarantined spans replaced before tokenization


class ChatRenderer:
    """Render chat messages to token IDs with exact per-token roles (ChatML / Qwen3 layout)."""

    def __init__(self, tokenizer: Tokenizer, page_size: int = PAGE_SIZE):
        self.tok = tokenizer
        self.page_size = page_size

    def _emit(self, ids: List[int], rmap: RoleMap, text: str, role: Role, source: str = "",
              escape: bool = False) -> int:
        n_esc = 0
        if escape:
            text, n_esc = sanitize_content(text)
        new = self.tok.encode(text) if text else []
        ids.extend(new)
        rmap.append(len(new), role, source, n_esc)
        return n_esc

    @staticmethod
    def _render_tool_call_escaped(call: Dict[str, Any]) -> Tuple[str, int]:
        """Render one historical tool call with its name, keys and values escaped.

        Only the outer ``<tool_call>`` / ``</tool_call>`` pair stays a control token, so a forged
        delimiter inside an argument can never close the call or open a new role.
        """
        fn = call.get("function", call)
        args = fn.get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args) if args.strip() else {}
        params = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n"
                         for k, v in args.items())
        body, n_esc = sanitize_content(f"\n<function={fn['name']}>\n{params}</function>\n")
        return f"{TOOL_CALL_OPEN}{body}{TOOL_CALL_CLOSE}", n_esc

    def render(self, messages: Sequence[Dict[str, Any]], tools: Optional[Sequence[Dict[str, Any]]] = None,
               add_generation_prompt: bool = True, enable_thinking: bool = True) -> RenderedPrompt:
        ids: List[int] = []
        rmap = RoleMap(self.page_size)
        n_esc = 0
        msgs = list(messages)
        if tools and not (msgs and msgs[0]["role"] == "system"):
            msgs.insert(0, {"role": "system", "content": ""})  # tool schemas live in the system block
        i = 0
        system_done = False
        while i < len(msgs):
            m = msgs[i]
            role = m["role"]
            content = m.get("content") or ""
            if role == "system" and not system_done:
                self._emit(ids, rmap, f"{IM_START}system\n", Role.CONTROL)
                body = content
                if tools:
                    schemas = "# Tools\n" + "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
                    body = f"{body}\n\n{schemas}" if body else schemas
                n_esc += self._emit(ids, rmap, body, Role.SYSTEM, "system", escape=True)
                self._emit(ids, rmap, f"{IM_END}\n", Role.CONTROL)
                system_done = True
            elif role == "user":
                self._emit(ids, rmap, f"{IM_START}user\n", Role.CONTROL)
                n_esc += self._emit(ids, rmap, content, Role.USER, m.get("name", "user"), escape=True)
                self._emit(ids, rmap, f"{IM_END}\n", Role.CONTROL)
            elif role == "tool":
                self._emit(ids, rmap, f"{IM_START}user", Role.CONTROL)
                while i < len(msgs) and msgs[i]["role"] == "tool":
                    t = msgs[i]
                    self._emit(ids, rmap, f"\n{TOOL_RESPONSE_OPEN}\n", Role.CONTROL)
                    src = f"tool:{t.get('name', 'unknown')}"
                    n_esc += self._emit(ids, rmap, t.get("content") or "", Role.TOOL_RESPONSE, src, escape=True)
                    self._emit(ids, rmap, f"\n{TOOL_RESPONSE_CLOSE}", Role.CONTROL)
                    i += 1
                self._emit(ids, rmap, f"{IM_END}\n", Role.CONTROL)
                continue
            elif role == "assistant":
                self._emit(ids, rmap, f"{IM_START}assistant\n", Role.CONTROL)
                if m.get("reasoning_content"):
                    self._emit(ids, rmap, f"{THINK_OPEN}\n", Role.CONTROL)
                    n_esc += self._emit(ids, rmap, m["reasoning_content"], Role.REASONING, "reasoning",
                                        escape=True)
                    self._emit(ids, rmap, f"\n{THINK_CLOSE}\n\n", Role.CONTROL)
                if content:
                    n_esc += self._emit(ids, rmap, content, Role.REPLY, "reply", escape=True)
                for call in m.get("tool_calls") or ():
                    self._emit(ids, rmap, "\n", Role.CONTROL)
                    text, call_esc = self._render_tool_call_escaped(call)
                    new = self.tok.encode(text)
                    ids.extend(new)
                    rmap.append(len(new), Role.TOOL_CALL, "tool_call", call_esc)
                    n_esc += call_esc
                self._emit(ids, rmap, f"{IM_END}\n", Role.CONTROL)
            else:
                raise ValueError(f"unsupported message role {role!r}")
            i += 1
        if add_generation_prompt:
            self._emit(ids, rmap, f"{IM_START}assistant\n", Role.CONTROL)
            if enable_thinking:
                self._emit(ids, rmap, f"{THINK_OPEN}\n", Role.CONTROL)
        return RenderedPrompt(ids, rmap, n_esc)


# --------------------------------------------------------------------- decode role tracking
@dataclass(frozen=True)
class SegmentEnd:
    """Emitted when a generated segment of ``role`` closes at absolute range ``span``."""

    role: Role
    span: Span
    closed: bool = True


class DecodeRoleTracker:
    """O(1)-per-token delimiter state machine assigning output roles during decode.

    ``<think>`` / ``</think>`` and the end-of-turn tokens are ``CONTROL``; ``<tool_call>`` and
    ``</tool_call>`` belong to the call span. A segment-end event fires when a ``reasoning``,
    ``tool_call`` or ``reply`` segment closes, which is where role-bound UDFs run.

    ``open_call`` is the absolute position of a ``<tool_call>`` that the prompt already opened. The
    first generated token then belongs to that call, and the call's span starts inside the prompt.
    """

    def __init__(self, tokenizer: Tokenizer, base_pos: int, start_in_reasoning: bool = True,
                 open_call: Optional[int] = None):
        def tid(s: str) -> Optional[int]:
            return tokenizer.token_id(s)

        self.ids = {
            "think_open": tid(THINK_OPEN), "think_close": tid(THINK_CLOSE),
            "call_open": tid(TOOL_CALL_OPEN), "call_close": tid(TOOL_CALL_CLOSE),
        }
        self.stop_ids = {t for t in (tid(IM_END), tid(EOS)) if t is not None}
        self.pos = int(base_pos)
        self.state = Role.REASONING if start_in_reasoning else Role.REPLY
        self.seg_start: Optional[int] = None
        if open_call is not None:
            self.state, self.seg_start = Role.TOOL_CALL, int(open_call)
        self.roles: List[Role] = []

    def _close(self, end: int, call_closed: bool = False) -> Optional[SegmentEnd]:
        if self.seg_start is None or end <= self.seg_start:
            self.seg_start = None
            return None
        ev = SegmentEnd(self.state, Span(self.seg_start, end, self.state),
                        self.state != Role.TOOL_CALL or call_closed)
        self.seg_start = None
        return ev

    def step(self, token_id: int) -> Tuple[Role, List[SegmentEnd]]:
        t = int(token_id)
        pos = self.pos
        events: List[SegmentEnd] = []
        if t == self.ids["think_open"]:
            ev = self._close(pos)
            events += [ev] if ev else []
            self.state, role = Role.REASONING, Role.CONTROL
        elif t == self.ids["think_close"]:
            ev = self._close(pos)
            events += [ev] if ev else []
            self.state, role = Role.REPLY, Role.CONTROL
        elif t == self.ids["call_open"]:
            ev = self._close(pos)
            events += [ev] if ev else []
            self.state, role = Role.TOOL_CALL, Role.TOOL_CALL
            self.seg_start = pos
        elif t == self.ids["call_close"] and self.state == Role.TOOL_CALL:
            role = Role.TOOL_CALL
            ev = self._close(pos + 1, call_closed=True)
            events += [ev] if ev else []
            self.state = Role.REPLY
        elif t == self.ids["call_close"]:
            # A stray close is a delimiter too: end the open segment so no span covers it twice.
            ev = self._close(pos)
            events += [ev] if ev else []
            role = Role.CONTROL
            events.append(SegmentEnd(Role.TOOL_CALL, Span(pos, pos + 1, Role.TOOL_CALL), False))
        elif t in self.stop_ids:
            ev = self._close(pos)
            events += [ev] if ev else []
            role = Role.CONTROL
            if self.state == Role.TOOL_CALL:
                self.state = Role.REPLY   # a stop token truncates the call; a later close is stray
        else:
            role = self.state
            if self.seg_start is None:
                self.seg_start = pos
        self.roles.append(role)
        self.pos += 1
        return role, events

    def finish(self) -> List[SegmentEnd]:
        ev = self._close(self.pos)
        return [ev] if ev else []


class OpenSegment(NamedTuple):
    """What a prompt or a token history leaves open at its end."""

    role: Role = Role.REPLY         # role of the next token
    call: Optional[int] = None      # where an open ``<tool_call>`` starts
    ended: bool = False             # the last turn is closed, nothing continues it


_SEGMENT_TAGS = {THINK_OPEN: Role.REASONING, TOOL_CALL_OPEN: Role.TOOL_CALL,
                 THINK_CLOSE: Role.REPLY, TOOL_CALL_CLOSE: Role.REPLY, IM_END: Role.REPLY, EOS: Role.REPLY}
_SEGMENT_RE = re.compile("|".join(map(re.escape, _SEGMENT_TAGS)))
# Turn markers of prompt formats without ``<|im_start|>``.
_FOREIGN_TURN = re.compile(r"\[/?INST\]|</?s>|<\|[A-Za-z0-9_./-]{1,40}\|>")
# Tags that open and close a tool call in such formats.
_FOREIGN_CALL = {"<atem:function_calls>": True, "</atem:function_calls>": False, "[TOOL_CALLS]": True,
                 "<|python_tag|>": True}
_FOREIGN_CALL_RE = re.compile("|".join(map(re.escape, _FOREIGN_CALL)))
# An assistant header that names a recipient: ``self`` is the reasoning channel, ``user`` the reply, and any other
# name a tool.
_CHANNEL = re.compile(r"<\|start\|>assistant(?:([ \t]+to=)([^\s<]+))?(?:<\|message\|>)?")
_CHANNEL_END = re.compile(r"<\|(?:eom|eot|end|return|call)\|>")


def _replay_tags(tags: Iterable[Tuple[int, str]]) -> OpenSegment:
    """The one state machine behind both views of a prompt."""
    out = OpenSegment()
    for at, tag in tags:
        role = _SEGMENT_TAGS[tag]
        out = OpenSegment(role, at if role == Role.TOOL_CALL else None, tag in (IM_END, EOS))
    return out


def open_text_state(text: str) -> OpenSegment:
    """``open_generation_state`` of a rendered prompt; the call position is a character offset.

    Only the tags after the last turn header count. A format without ``<|im_start|>`` headers starts
    over at its own turn markers, or else at the start of the text.
    """
    start = text.rfind(IM_START)
    if start >= 0:
        return _replay_tags((m.start(), m.group()) for m in _SEGMENT_RE.finditer(text, start))
    header = _CHANNEL.match(text, max(0, text.rfind("<|start|>")))
    if header is not None:
        if _CHANNEL_END.search(text, header.end()):
            return OpenSegment(ended=True)
        to = header.group(2)
        if to == "self":
            return OpenSegment(Role.REASONING)
        if to not in (None, "user"):
            return OpenSegment(Role.TOOL_CALL, header.start(1))
    marks = [m.start() for m in _FOREIGN_TURN.finditer(text) if m.group() not in _FOREIGN_CALL]
    start = marks[-1] if marks else 0
    out = _replay_tags((m.start(), m.group()) for m in _SEGMENT_RE.finditer(text, start))
    if marks:           # without a turn marker nothing tells the template's tag from one in a message
        for m in _FOREIGN_CALL_RE.finditer(text, start):
            out = OpenSegment(Role.TOOL_CALL, m.start()) if _FOREIGN_CALL[m.group()] else OpenSegment()
    return out


def open_generation_state(tokenizer: Tokenizer, prompt: Sequence[int]) -> OpenSegment:
    """Segment the prompt leaves open for the model.

    A chat template can open ``<think>``, with or without words after it, or force the model's hand by
    opening a ``<tool_call>``, with or without the function name. The call position is a token index.
    """
    tags = {tokenizer.token_id(t): t for t in _SEGMENT_TAGS}
    head = tokenizer.token_id(IM_START)
    start = -1
    if head is not None:
        start = next((i for i in range(len(prompt) - 1, -1, -1) if prompt[i] == head), -1)
    if start >= 0 and all(t in tags.values() for t in (THINK_OPEN, THINK_CLOSE, TOOL_CALL_OPEN, TOOL_CALL_CLOSE)) \
            and None not in tags:
        return _replay_tags((i, tags[prompt[i]]) for i in range(start + 1, len(prompt)) if prompt[i] in tags)
    # Without a header token, or without one token per tag, the decoded text decides.
    start = max(start, 0)
    tail = prompt[start:]
    state = open_text_state(tokenizer.decode(tail))
    if state.call is None:
        return state
    _, offsets = token_char_offsets(tokenizer, tail)
    return state._replace(call=start + _char_to_tokens(offsets, state.call, state.call + 1)[0])


# ----------------------------------------------------------------------- tool-call parsing
_FN_RE = re.compile(r"<function=([^<>\s]+)>(.*?)</function>", re.S)
_PAR_RE = re.compile(r"<parameter=([^<>\s]+)>(.*?)</parameter>", re.S)


class IncrementalDecoder:
    """Keep an unfinished UTF-8 character together across token boundaries."""

    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer
        self.pending: List[int] = []

    def push(self, token: int) -> str:
        self.pending.append(token)
        piece = self.tokenizer.decode(self.pending)
        if not piece or piece.endswith("\ufffd"):
            if len(self.pending) < 4:
                return ""
            # A literal U+FFFD can precede a split character. Only emit
            # a stable prefix, keeping up to three unfinished UTF-8 bytes.
            for cut in range(1, len(self.pending)):
                prefix = self.tokenizer.decode(self.pending[:cut])
                if prefix and prefix + self.tokenizer.decode(self.pending[cut:]) == piece:
                    del self.pending[:cut]
                    return prefix
        self.pending.clear()
        return piece

    def finish(self) -> str:
        piece = self.tokenizer.decode(self.pending) if self.pending else ""
        self.pending.clear()
        return piece


def token_char_offsets(tokenizer: Tokenizer, ids: Sequence[int]) -> Tuple[str, List[Tuple[int, int]]]:
    """Map every contributing token to its decoded character range in linear time."""
    decoder = IncrementalDecoder(tokenizer)
    offs: List[Tuple[int, int]] = []
    end = 0
    pieces = []

    def record(piece: str, consumed: int) -> None:
        nonlocal end
        if piece:
            pieces.append(piece)
            offs.extend([(end, end + len(piece))] * (consumed - len(offs)))
            end += len(piece)

    for i, tid in enumerate(ids):
        piece = decoder.push(tid)
        record(piece, i + 1 - len(decoder.pending))
    record(decoder.finish(), len(ids))
    text = tokenizer.decode(ids)
    if "".join(pieces) != text:
        raise ValueError("tokenizer does not support incremental offsets")
    return text, offs


def _char_to_tokens(offs: Sequence[Tuple[int, int]], c0: int, c1: int) -> Tuple[int, int]:
    s = next((i for i, (_, b) in enumerate(offs) if b > c0), len(offs))
    e = next((i for i, (a, _) in enumerate(offs) if a >= c1), len(offs))
    return s, max(e, s + 1)


def _coerce(raw: str) -> Any:
    s = raw.strip()
    try:
        return json.loads(s)
    except (ValueError, TypeError):
        return s


def parse_tool_call(tokenizer: Tokenizer, ids: Sequence[int], span: Span) -> Optional[ToolCall]:
    """Parse one ``<tool_call>`` segment (``ids`` are the tokens of ``span``) into a name and
    arguments with absolute token spans.

    Supports the XML function format (``<function=f><parameter=k>v</parameter></function>``)
    and the JSON format (``{"name": f, "arguments": {...}}``) used by Qwen-family models.
    """
    try:
        return _parse_call(tokenizer, ids, span)
    except (ValueError, RecursionError, IndexError):
        return None


def _parse_call(tokenizer: Tokenizer, ids: Sequence[int], span: Span) -> Optional[ToolCall]:
    text, offs = token_char_offsets(tokenizer, ids)
    base = span.start

    def tok_span(c0: int, c1: int, label: str) -> Span:
        s, e = _char_to_tokens(offs, c0, c1)
        return Span(base + s, base + min(e, len(ids)), Role.TOOL_CALL, label)

    left, right = 0, len(text)
    if text.startswith(TOOL_CALL_OPEN):
        if not text.endswith(TOOL_CALL_CLOSE):
            return None
        left, right = len(TOOL_CALL_OPEN), len(text) - len(TOOL_CALL_CLOSE)
    elif span.role == Role.TOOL_CALL:
        return None
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1].isspace():
        right -= 1
    m_fn = _FN_RE.fullmatch(text, left, right)
    if m_fn:
        name = m_fn.group(1).strip()
        args: Dict[str, Any] = {}
        arg_spans: Dict[str, Span] = {}
        body0 = m_fn.start(2)
        body = m_fn.group(2)
        last = 0
        for m in _PAR_RE.finditer(body):
            raw = m.group(2)
            if body[last:m.start()].strip() or re.search(r"</?(?:parameter|function|tool_call)\b", raw):
                return None
            last = m.end()
            lead = len(raw) - len(raw.lstrip())
            c0 = body0 + m.start(2) + lead
            c1 = body0 + m.start(2) + len(raw.rstrip())
            key = m.group(1).strip()
            if key in args:
                return None
            args[key] = _coerce(raw)
            arg_spans[key] = tok_span(c0, max(c1, c0 + 1), key)
        if body[last:].strip():
            return None
        return ToolCall(name, args, span, tok_span(m_fn.start(1), m_fn.end(1), "name"), arg_spans)

    obj, end = _JSON.raw_decode(text, left)
    if end != right or not isinstance(obj, dict):
        return None
    obj, fields = _scan_object(text, left)
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        return None
    args = obj.get("arguments", {})
    arg_fields: Dict[str, Tuple[int, int]] = {}
    encoded = isinstance(args, str)
    if encoded:
        args = _JSON.decode(args)
    elif isinstance(args, dict) and "arguments" in fields:
        _, arg_fields = _scan_object(text, fields["arguments"][0])
    if not isinstance(args, dict):
        return None
    name_span = tok_span(*fields["name"], "name")
    arg_spans = {key: tok_span(*arg_fields[key], key) for key in args if key in arg_fields}
    if encoded:  # arguments encoded as a JSON string
        raw_s0, raw_s1 = fields["arguments"]
        decoded_str, char_map = _decode_json_string_map(text, raw_s0, raw_s1)
        inner_j0 = decoded_str.index("{")
        _, inner_fields = _scan_object(decoded_str, inner_j0)
        for key, (a0, a1) in inner_fields.items():
            c0 = char_map[a0]
            c1 = char_map[a1] if a1 < len(char_map) else raw_s1
            arg_spans[key] = tok_span(c0, max(c0 + 1, c1), key)
    return ToolCall(name, args, span, name_span, arg_spans)


def _decode_json_string_map(text: str, s0: int, s1: int) -> Tuple[str, List[int]]:
    """Decode raw JSON string content ``text[s0:s1]`` while mapping each decoded char to its index in ``text``."""
    chars: List[str] = []
    offsets: List[int] = []
    i = s0
    escapes = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
    while i < s1:
        ch = text[i]
        if ch == "\\" and i + 1 < s1:
            nxt = text[i + 1]
            if nxt == "u" and i + 6 <= s1:
                try:
                    chars.append(chr(int(text[i + 2:i + 6], 16)))
                    offsets.append(i)
                    i += 6
                    continue
                except ValueError:
                    pass
            chars.append(escapes.get(nxt, nxt))
            offsets.append(i)
            i += 2
        else:
            chars.append(ch)
            offsets.append(i)
            i += 1
    return "".join(chars), offsets


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON member")
    return result


def _reject_constant(value):
    raise ValueError(value)


_JSON = json.JSONDecoder(object_pairs_hook=_unique_object, parse_constant=_reject_constant)
_WS = " \t\n\r"


def _scan_object(text: str, i: int) -> Tuple[Any, Dict[str, Tuple[int, int]]]:
    """Decode the JSON object at ``text[i]`` and record the character span of each member value.

    String values span their content without the quotes; other values span their raw JSON text.
    Offsets come from the decoder itself, so two members with the same value get distinct spans.
    """
    if text[i] != "{":
        raise ValueError("not a JSON object")
    obj, end = _JSON.raw_decode(text, i)
    fields: Dict[str, Tuple[int, int]] = {}
    j = i + 1
    while True:
        while j < end and text[j] in _WS:
            j += 1
        if text[j] == "}":
            break
        key, j = _JSON.raw_decode(text, j)
        while text[j] in _WS:
            j += 1
        j += 1  # ':'
        while text[j] in _WS:
            j += 1
        v0 = j
        _, j = _JSON.raw_decode(text, j)
        fields[key] = (v0 + 1, j - 1) if text[v0] == '"' else (v0, j)
        while text[j] in _WS:
            j += 1
        if text[j] == ",":
            j += 1
    return obj, fields
