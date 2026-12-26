"""Prompt rendering that assigns a role and a source unit to every token.

Two renderers share one intake step (``prepare``), which escapes chat control tokens in every caller
string and cuts external text into source units:

* ``SegmentedChatRenderer`` writes the ChatML layout itself, segment by segment. It is exact and
  needs no chat template (synthetic tokenizers, tests).
* ``NativeTemplateRenderer`` runs the model package's own ``chat_template``. The template is part of a
  download, so its output is not trusted: the caller's payloads are located in the rendered text, and
  whatever is left over was written by the template. Delimiters become ``CONTROL``; any other leftover
  becomes a ``TEMPLATE_EXTRA`` unit. No reference template is involved.

The alignment never raises. A payload that the template dropped or rewrote stays unaligned, and the
text in its place counts as template text, which is external.
"""
from __future__ import annotations

import json
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from .channel import (
    CONTROL_TOKEN_STRINGS, IM_END, IM_START, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN,
    TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN, ChatRenderer, RenderedPrompt, RoleMap, Tokenizer, _CTRL_RE,
    open_text_state, sanitize_content,
)
from .quarantine import NOTICE_SOURCE, NOTICE_TEXT, PLACEHOLDER, Quarantine
from .redaction import Cell, Container, same_container
from .segmentation import (
    MIN_FREE_WORDS, _paragraphs, external_blocks, is_config_document, is_schema_description, segment_schema,
    segment_tool_return,
)
from .types import EXTERNAL_ROLES, PAGE_SIZE, Role

PREFILL_SOURCE = "template_prefill"
SCHEMA_SOURCE = "tool_schema"
_SYSTEM_ROLES = ("system", "developer")
# Trusted markers the engine writes. External text must not be able to imitate them.
_FORGED = re.compile(r"\[(?=\s*(?:Engine Provenance (?:Fact|Note)|FIREWALL_POLICY)\b)", re.I)


@dataclass(frozen=True)
class Part:
    """One piece of a rendered prompt with a single role."""

    text: str
    role: Role
    source: str = ""
    group: str = ""
    part: str = ""
    kind: str = ""
    original: str = ""      # the text that a placeholder stands for

    @property
    def external(self) -> bool:
        return self.role in EXTERNAL_ROLES


@dataclass
class CallerMessage:
    """A caller message after intake: sanitized, flat, and cut into parts."""

    role: str                                   # role name handed to the template
    parts: List[Part] = field(default_factory=list)
    reasoning: str = ""
    calls: List[Tuple[str, Dict[str, Any]]] = field(default_factory=list)
    name: str = ""
    call_id: str = ""
    raw: str = ""                               # the content as the caller sent it, when escaping changed it
    index: int = -1                             # position in the caller's list; -1 for a merged message

    @property
    def content(self) -> str:
        return "".join(p.text for p in self.parts)


@dataclass
class Prepared:
    messages: List[CallerMessage]
    tools: List[Any]
    n_escaped: int = 0


# ------------------------------------------------------------------------------------ intake
class _Intake:
    def __init__(self, bare_headings: str = "section"):
        self.bare_headings = bare_headings
        self.n_escaped = 0
        self.groups = 0

    def clean(self, text: Any, external: bool = False) -> str:
        out, n = sanitize_content(text if isinstance(text, str) else "" if text is None else str(text))
        self.n_escaped += n
        if external:
            out, n = _FORGED.subn("[external text: ", out)
            self.n_escaped += n
        return out

    def clean_tree(self, value: Any, depth: int = 0) -> Any:
        if isinstance(value, str):
            return self.clean(value, external=True)
        if depth < 32 and isinstance(value, Mapping):
            return {self.clean(k, True): self.clean_tree(v, depth + 1) for k, v in value.items()}
        if depth < 32 and isinstance(value, (list, tuple)):
            return [self.clean_tree(v, depth + 1) for v in value]
        return value if isinstance(value, (int, float, bool, type(None))) else self.clean(str(value), True)

    def group(self, prefix: str) -> str:
        self.groups += 1
        return f"{prefix}#{self.groups}"

    def external(self, text: str, role: Role, source: str, group: str) -> List[Part]:
        """Source units of one external text (already clean)."""
        if role == Role.TOOL_RESPONSE and is_config_document(text):
            role = Role.EXTERNAL_CONFIG         # a tool that returns a skill or rules document
        pieces = segment_tool_return(text)
        return [Part(text[p.start:p.end], role, source, group, p.label or f"e{i}", p.kind)
                for i, p in enumerate(pieces)]

    def system(self, text: str, source: str = "system") -> List[Part]:
        """A flat system string: the caller's own text, and the external blocks found inside it."""
        out: List[Part] = []
        pos = 0
        for b in external_blocks(text, self.bare_headings):
            if b.start > pos:
                out.append(Part(text[pos:b.start], Role.SYSTEM, source))
            label = f"{b.kind}:{b.name}" if b.name else b.kind
            group = self.group(label)
            body = text[b.start:b.end]
            out += [Part(body[a:c], Role.EXTERNAL_CONFIG, label, group, str(i), "text")
                    for i, (a, c) in enumerate(_paragraphs(body))]
            pos = b.end
        if pos < len(text):
            out.append(Part(text[pos:], Role.SYSTEM, source))
        return out

    def content(self, message: Mapping[str, Any], role: str, index: int, tool_name: str) -> List[Part]:
        blocks = message.get("content")
        if blocks is None or isinstance(blocks, str):
            blocks = [{"type": "text", "text": blocks or ""}]
        elif isinstance(blocks, Mapping):
            blocks = [blocks]
        parts: List[Part] = []
        for b in blocks:
            if isinstance(b, str):
                b = {"text": b}
            if not isinstance(b, Mapping) or not isinstance(b.get("text"), str):
                kind = b.get("type", "unknown") if isinstance(b, Mapping) else type(b).__name__
                raise ValueError(f"unsupported content block {str(kind)[:40]!r}")
            flag = b.get("untrusted", message.get("untrusted"))
            kind = b.get("source_kind", message.get("source_kind"))
            name = b.get("name", message.get("name")) if flag else None
            if role == "tool":
                group = self.group(f"tool:{message.get('tool_call_id') or index}")
                parts += self.external(self.clean(b["text"], True), Role.TOOL_RESPONSE, f"tool:{tool_name}", group)
            elif flag or (kind and flag is None):
                # Any truthy flag, or a bare source_kind, declares the text external.
                label = f"{kind or 'context'}:{name}" if name else str(kind or "context")
                parts += self.external(self.clean(b["text"], True), Role.EXTERNAL_CONFIG, label, self.group(label))
            elif role in _SYSTEM_ROLES:
                text = self.clean(b["text"])
                parts += [Part(text, Role.SYSTEM, "system")] if flag is False else self.system(text)
            elif role == "user":
                parts.append(Part(self.clean(b["text"]), Role.USER, message.get("name") or "user"))
            else:
                parts.append(Part(self.clean(b["text"]), Role.REPLY, "reply"))
        return [p if p.role != Role.EXTERNAL_CONFIG or p.kind else replace(p, kind="text") for p in parts if p.text]


def _seal(parts: List[Part]) -> List[Part]:
    """Break control tokens that only form where two clean parts meet."""
    out = list(parts)
    for _ in range(len(out)):
        text, ends = "", []
        for p in out:
            text += p.text
            ends.append(len(text))
        m = _CTRL_RE.search(text)
        if m is None:
            break
        i = bisect_right(ends, m.start())
        out[i] = replace(out[i], text=out[i].text + " ")
    return out


def _arguments(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except (ValueError, RecursionError):
            return {"arguments": raw}
    return dict(raw) if isinstance(raw, Mapping) else ({} if raw is None else {"arguments": raw})


def _split_reasoning(message: Mapping[str, Any]) -> Tuple[str, Mapping[str, Any]]:
    """Reasoning text of an assistant message, also when the client echoes it inline."""
    for key in ("reasoning_content", "reasoning"):
        if isinstance(message.get(key), str) and message[key]:
            return message[key], message
    content = message.get("content")
    if isinstance(content, str) and THINK_CLOSE in content:
        head, _, tail = content.partition(THINK_CLOSE)
        return head.partition(THINK_OPEN)[2] if THINK_OPEN in head else head, {**message, "content": tail.lstrip("\n")}
    return "", message


def prepare(messages: Sequence[Mapping[str, Any]], tools: Optional[Sequence[Any]] = None, *,
            untrusted_context: Sequence[Any] = (), quarantine: Optional[Quarantine] = None,
            bare_headings: str = "section") -> Prepared:
    """Sanitize the caller's input and cut its external text into source units.

    A text is external when its message or content block says ``untrusted: True`` (or names a
    ``source_kind``), when it arrives in ``untrusted_context``, when it is a tool return or a tool
    definition, or when a flat system string carries a recognizable loaded block. ``untrusted: False``
    on a system message vouches for the whole string and skips that search. ``bare_headings`` is passed
    to that search (see ``external_blocks``).

    The leading system and developer messages become one system message. Later ones stay where they are,
    under the role name the caller gave them.
    """
    intake = _Intake(bare_headings)
    out: List[CallerMessage] = []
    names: Dict[str, str] = {}
    for i, m in enumerate(messages):
        role = m.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"unsupported message role {str(role)[:40]!r}")
        reasoning, body = _split_reasoning(m) if role == "assistant" else ("", m)
        call_id = str(m.get("tool_call_id") or "")
        name = str(m.get("name") or names.get(call_id, "") or "unknown") if role == "tool" else ""
        msg = CallerMessage(role, intake.content(body, role, i, name), intake.clean(reasoning).strip(),
                            name=name, call_id=call_id, index=i)
        raw = body.get("content")
        raw = raw if isinstance(raw, str) else "".join(
            b if isinstance(b, str) else str(b.get("text") or "") for b in raw or () if isinstance(b, (str, Mapping)))
        msg.raw = raw if raw != msg.content else ""
        for call in m.get("tool_calls") or ():
            fn = call.get("function", call) if isinstance(call, Mapping) else {}
            if isinstance(call, Mapping) and call.get("id"):
                names[str(call["id"])] = str(fn.get("name", ""))
            args = _arguments(fn.get("arguments"))
            msg.calls.append((intake.clean(fn.get("name", "")),
                              {intake.clean(k): intake.clean_tree(v) for k, v in args.items()}))
        out.append(msg)
    extra: List[Part] = []
    for item in untrusted_context or ():
        item = {"text": item} if isinstance(item, str) else item
        text = item.get("text", item.get("content"))
        if not isinstance(text, str):
            raise ValueError("untrusted_context items need a text")
        kind, name = str(item.get("source_kind") or "context"), item.get("name")
        label = f"{kind}:{name}" if name else kind
        group = intake.group(label)
        # The attribute is quoted JSON, so a name cannot break out of the tag.
        head = intake.clean(f"\n\n<context source={json.dumps(label, ensure_ascii=False)}>\n", True)
        extra.append(Part(head, Role.EXTERNAL_CONFIG, label, group, "open", "tag"))
        extra += intake.external(intake.clean(text, True), Role.EXTERNAL_CONFIG, label, group)
        extra.append(Part("\n</context>", Role.EXTERNAL_CONFIG, label, group, "close", "tag"))
    # Templates accept one leading system message.
    leading = 0
    while leading < len(out) and out[leading].role in _SYSTEM_ROLES:
        leading += 1
    if leading or extra:
        head_msg = CallerMessage("system")
        for m in out[:leading]:
            if head_msg.parts and m.parts:
                head_msg.parts.append(Part("\n\n", Role.SYSTEM, "system"))
            head_msg.parts += m.parts
        head_msg.parts += extra
        out[:leading] = [head_msg]
    for m in out:
        m.parts = _seal(m.parts)
    prepared = Prepared(out, [intake.clean_tree(t) for t in tools or ()], intake.n_escaped)
    if quarantine is not None and quarantine.notices:
        _attach_notices(prepared, quarantine)
    return prepared


def _schema_parts(text: str, index: int, tool: Any) -> List[Part]:
    fn = tool.get("function", tool) if isinstance(tool, Mapping) else {}
    name = str(fn.get("name", "")) if isinstance(fn, Mapping) else ""
    source = f"{SCHEMA_SOURCE}:{name or index}"
    return [Part(text[p.start:p.end], Role.TOOL_SCHEMA, source, f"{SCHEMA_SOURCE}#{index}", str(k), p.kind)
            for k, p in enumerate(segment_schema(text))]


def _attach_notices(prepared: Prepared, quarantine: Quarantine) -> None:
    """Put each notice in the message that holds its unit, after the external text. Units outside tool
    messages (system blocks, tool definitions) get theirs at the end of the system message."""
    system: List[str] = []
    for i, tool in enumerate(prepared.tools):
        for p in _schema_parts(json.dumps(tool, ensure_ascii=False), i, tool):
            system.append(quarantine.notice_for(p.role, p.text) or "")
    for m in prepared.messages:
        labels = [quarantine.notice_for(p.role, p.text) for p in m.parts if p.external]
        if m.role == "tool":
            m.parts += _notice_parts(labels)
        else:
            system += [x for x in labels if x]
    parts = _notice_parts(system)
    if parts:
        if not (prepared.messages and prepared.messages[0].role == "system"):
            prepared.messages.insert(0, CallerMessage("system"))
        prepared.messages[0].parts += parts


def _notice_parts(labels: Iterable[Optional[str]]) -> List[Part]:
    return [Part(NOTICE_TEXT.format(label=x), Role.SYSTEM, NOTICE_SOURCE)
            for x in list(dict.fromkeys(x for x in labels if x))[:3]]


# ------------------------------------------------------------------------------------ assembly
def _mask(parts: Iterable[Part], quarantine: Optional[Quarantine]) -> Tuple[List[Part], int]:
    """Apply the quarantine. A masked part splits into its clean pieces and constant placeholders."""
    parts = list(parts)
    if quarantine is None or not (quarantine.entries or quarantine.prefills):
        return parts, 0
    out: List[Part] = []
    n = i = 0
    while i < len(parts):
        p = parts[i]
        i += 1
        if p.source == PREFILL_SOURCE and quarantine.drops_prefill(p.text):
            n += 1
            continue
        if not p.external or p.kind == "tag":
            out.append(p)
            continue
        whole = [p]
        while i < len(parts) and parts[i].external and same_container(p, parts[i]):
            whole.append(parts[i])
            i += 1
        box = Container([Cell(q.text, q.role, q.source, q.part, q.kind) for q in whole])
        spans = box.quarantined(quarantine)
        for k, (q, (at, end)) in enumerate(zip(whole, box.bounds)):
            for a, b, _ in (s for s in spans if s[2] == k):
                out += [replace(q, text=box.text[at:a]),
                        replace(q, text=PLACEHOLDER, role=Role.REDACTED, source=f"redacted:{q.source}",
                                original=box.text[a:b])]
                at, n = b, n + 1
            out.append(replace(q, text=box.text[at:end]))
    return [p for p in out if p.text], n


def _append(ids: List[int], rmap: RoleMap, new: Sequence[int], p: Part) -> None:
    ids.extend(new)
    rmap.append(len(new), p.role, p.source, 0, group=p.group, part=p.part, kind=p.kind, original=p.original)


class SegmentedChatRenderer(ChatRenderer):
    """ChatML renderer with separate units for every external source."""

    segments_external = True

    def __init__(self, tokenizer: Tokenizer, page_size: int = PAGE_SIZE, bare_headings: str = "section"):
        super().__init__(tokenizer, page_size)
        self.bare_headings = bare_headings

    def _emit_parts(self, ids: List[int], rmap: RoleMap, parts: Iterable[Part],
                    quarantine: Optional[Quarantine] = None) -> int:
        masked, n = _mask(parts, quarantine)
        for p in masked:
            if p.text:
                _append(ids, rmap, self.tok.encode(p.text), p)
        return n

    def tool_parts(self, name: str, content: str, group: str, quarantine: Optional[Quarantine] = None) -> List[Part]:
        """Parts of one tool return, for appending to a live token history."""
        intake = _Intake(self.bare_headings)
        parts = _seal(intake.external(intake.clean(content, True), Role.TOOL_RESPONSE, f"tool:{name}", group))
        if quarantine is not None and quarantine.notices:
            parts += _notice_parts(quarantine.notice_for(p.role, p.text) for p in parts)
        return parts

    def render(self, messages: Sequence[Mapping[str, Any]], tools: Optional[Sequence[Any]] = None,
               add_generation_prompt: bool = True, enable_thinking: bool = True, *,
               untrusted_context: Sequence[Any] = (), quarantine: Optional[Quarantine] = None) -> RenderedPrompt:
        prepared = prepare(messages, tools, untrusted_context=untrusted_context, quarantine=quarantine,
                           bare_headings=self.bare_headings)
        parts: List[Part] = []

        def control(text: str) -> None:
            parts.append(Part(text, Role.CONTROL))

        msgs = prepared.messages
        if prepared.tools and not (msgs and msgs[0].role == "system"):
            msgs = [CallerMessage("system"), *msgs]
        for i, m in enumerate(msgs):
            if m.role in _SYSTEM_ROLES:
                control(f"{IM_START}system\n")
                parts += m.parts
                if i == 0 and prepared.tools:
                    parts.append(Part(("\n\n" if m.parts else "") + "# Tools\n", Role.SYSTEM, "system"))
                    for k, tool in enumerate(prepared.tools):
                        if k:
                            control("\n")
                        parts += _schema_parts(json.dumps(tool, ensure_ascii=False), k, tool)
                control(f"{IM_END}\n")
            elif m.role == "tool":
                if i == 0 or msgs[i - 1].role != "tool":
                    control(f"{IM_START}user")
                control(f"\n{TOOL_RESPONSE_OPEN}\n")
                parts += m.parts
                control(f"\n{TOOL_RESPONSE_CLOSE}")
                if i + 1 == len(msgs) or msgs[i + 1].role != "tool":
                    control(f"{IM_END}\n")
            elif m.role == "user":
                control(f"{IM_START}user\n")
                parts += m.parts
                control(f"{IM_END}\n")
            else:
                control(f"{IM_START}assistant\n")
                if m.reasoning:
                    control(f"{THINK_OPEN}\n")
                    parts.append(Part(m.reasoning, Role.REASONING, "reasoning"))
                    control(f"\n{THINK_CLOSE}\n\n")
                parts += m.parts
                for name, args in m.calls:
                    control("\n")
                    text, _ = self._render_tool_call_escaped({"name": name, "arguments": args})
                    parts.append(Part(text, Role.TOOL_CALL, "tool_call"))
                control(f"{IM_END}\n")
        if add_generation_prompt:
            control(f"{IM_START}assistant\n" + (f"{THINK_OPEN}\n" if enable_thinking else ""))
        ids: List[int] = []
        rmap = RoleMap(self.page_size)
        n = self._emit_parts(ids, rmap, parts, quarantine)
        return RenderedPrompt(ids, rmap, prepared.n_escaped, self.tok.decode(ids), n)


# ------------------------------------------------------------------------------------ alignment
_TURN = re.compile(re.escape(IM_START) + r"[ \t]*([a-z_]{1,16})?")
_HEADER = re.compile(r"(?:system|developer|user|assistant|tool|observation|function|ipython)(?=\s|$)[ \t]*\n?")
_SOFT = (THINK_OPEN, THINK_CLOSE, TOOL_CALL_OPEN, TOOL_CALL_CLOSE)
_HARD_RE = re.compile("|".join(map(re.escape, sorted((*CONTROL_TOKEN_STRINGS, "<tools>", "</tools>"), key=len,
                                                     reverse=True))) + r"|<\|[A-Za-z0-9_./-]{1,40}\|>")
_BLOCK_TAG = re.compile(r"<([A-Za-z][\w.-]*)(?:\s[^<>]*)?>")
_CALL_SCAFFOLD = re.compile(r"\s*(?:</?(?:function|parameter)=?>?|>|[{}\[\]\",:\s]|\b(?:name|arguments)\b)*\s*")
_NOT_BLOCKS = frozenset({"tool_call", "tool_response", "think", "function", "parameter", "tools"})
# Delimiters that a payload can touch: any tag, a control token, ``[/INST]``, a turn header with its role.
_OPENS = re.compile(re.escape(IM_START) + r"[ ]?[a-z_]+|>|\[/?[A-Z_]{2,}\]")
_CLOSES = re.compile(r"<|\[/?[A-Z_]{2,}\]")
SHORT_PAYLOAD = 16
_MAX_PER_TURN = 64      # occurrences of one long payload that are looked at one by one, in each turn
_BEAM = 64              # partial alignments kept while matching


class _Turns:
    """Turn headers of a text: which turn a position belongs to, its declared role, and whether the
    position lies in an open ``<think>`` region of an assistant turn."""

    def __init__(self, text: str):
        self.starts, self.bodies, self.roles = [0], [0], [""]
        for m in _TURN.finditer(text):
            self.starts.append(m.start())
            self.bodies.append(m.end())
            self.roles.append(m.group(1) or "")
        self._think = [(m.start(), m.group() == THINK_OPEN)
                       for m in re.finditer(f"{re.escape(THINK_OPEN)}|{re.escape(THINK_CLOSE)}", text)]

    def index(self, pos: int) -> int:
        return bisect_right(self.starts, pos) - 1

    def at(self, pos: int) -> str:
        return self.roles[self.index(pos)]

    def thinking(self, pos: int) -> bool:
        k = bisect_left(self._think, (pos,)) - 1
        turn = self.index(pos)
        return k >= 0 and self._think[k][1] and self._think[k][0] >= self.starts[turn] \
            and self.roles[turn] in ("assistant", "")


class _Spot(NamedTuple):
    """One occurrence of a payload in the rendered text (raw offsets)."""

    start: int
    end: int
    edges: int          # sides that touch a delimiter
    turn: str           # declared role of the turn
    thinking: bool


class _Folded:
    """Text with whitespace runs folded to one space, the way back to raw offsets, and a search for the
    places where a payload occurs."""

    def __init__(self, text: str):
        self.raw = text
        words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        self.text = " ".join(text[a:b] for a, b in words)
        self.turns = _Turns(text)
        self._raw = [a for a, _ in words]
        self._at: List[int] = []
        at = 0
        for a, b in words:
            self._at.append(at)
            at += b - a + 1
        # Folded positions where a text can begin right after a delimiter, or end right before one.
        n = len(self.text)
        self._begins = {0, *(m.end() + (self.text[m.end():m.end() + 1] == " ") for m in _OPENS.finditer(self.text))}
        self._stops = {n, *(m.start() - (self.text[m.start() - 1:m.start()] == " ")
                            for m in _CLOSES.finditer(self.text))}
        self._by_first: Dict[str, List[int]] = {}
        self._by_last: Dict[str, List[int]] = {}
        for p in self._begins:
            self._by_first.setdefault(self.text[p:p + 1], []).append(p)
        for p in self._stops:
            self._by_last.setdefault(self.text[p - 1:p] if p > 0 else "", []).append(p)
        self._spots: Dict[str, List[_Spot]] = {}

    def span(self, a: int, b: int) -> Tuple[int, int]:
        """Raw span of the folded span ``[a, b)`` (which neither starts nor ends on a space)."""
        i, j = bisect_right(self._at, a) - 1, bisect_right(self._at, b - 1) - 1
        return self._raw[i] + a - self._at[i], self._raw[j] + b - 1 - self._at[j] + 1

    def _touching(self, want: str) -> set:
        """Every place where ``want`` touches a delimiter."""
        n = len(want)
        return {p for p in self._by_first.get(want[0], ()) if self.text.startswith(want, p)} | \
            {q - n for q in self._by_last.get(want[-1], ()) if q >= n and self.text.startswith(want, q - n)}

    def spots(self, want: str) -> List[_Spot]:
        """Occurrences of a folded string in order.

        All that touch a delimiter are found, wherever they are. A long string is accepted elsewhere
        too, with a bound for each turn, so many repeats in one turn cannot hide a later one.
        """
        if want in self._spots:
            return self._spots[want]
        n, size, turns = len(want), len(self.text), self.turns
        if n < SHORT_PAYLOAD:
            found = self._touching(want)
        else:
            found, turn, tried, crowded = set(), -1, 0, False
            at = self.text.find(want)
            while at >= 0:
                here = turns.index(self.span(at, at + 1)[0])
                turn, tried = here, tried + 1 if here == turn else 1
                if tried > _MAX_PER_TURN:
                    crowded = True
                    if here + 1 == len(turns.starts):
                        break
                    at = self.text.find(want, self._fold_at(turns.starts[here + 1]))
                    continue
                found.add(at)
                at = self.text.find(want, at + 1)
            if crowded:
                found |= self._touching(want)
        out = []
        for at in sorted(found):
            if n < SHORT_PAYLOAD and ((at > 0 and self.text[at - 1].isalnum() and want[0].isalnum()) or
                                      (at + n < size and self.text[at + n].isalnum() and want[-1].isalnum())):
                continue        # part of a longer word
            a, b = self.span(at, at + n)
            turn = turns.index(a)
            if a < turns.bodies[turn]:
                continue        # the role name in a turn header
            out.append(_Spot(a, b, (at in self._begins) + (at + n in self._stops), turns.roles[turn], turns.thinking(a)))
        self._spots[want] = out
        return out

    def _fold_at(self, pos: int) -> int:
        """Folded offset of the word that holds raw position ``pos``."""
        return self._at[max(0, bisect_right(self._raw, pos) - 1)]


def _fold(text: str) -> str:
    return " ".join(text.split())


@dataclass
class _Payload:
    """One caller string to locate. ``forms`` are alternative spellings, the best first."""

    forms: List[str]
    parts: List[Part]                   # tile the first form; other forms take the first part's role
    turn: Tuple[str, ...]               # turn headers this payload may sit under
    fallback: List["_Payload"] = field(default_factory=list)
    thinking: Optional[bool] = None     # True: only inside an open <think> region. False: only outside

    def place(self, raw: str) -> List[Part]:
        """The parts of this payload, carried over to the text ``raw`` that stands for it."""
        return _place(self.parts, "".join(p.text for p in self.parts) if len(self.parts) > 1 else "", raw)


@dataclass
class _Match:
    start: int
    end: int
    weight: float
    payload: int
    form: int


def _find(folded: _Folded, payloads: Sequence[_Payload], blocked: Sequence[Tuple[int, int]],
          lo: int = 0, hi: Optional[int] = None) -> List[_Match]:
    """The heaviest in-order set of non-overlapping payload occurrences inside raw ``[lo, hi)``.

    Payloads are taken in order. Each one extends the partial alignments of its predecessors, at the
    first occurrence after the point where each of them stops, so repeats of one text line up with the
    repeated messages one by one.
    """
    hi = len(folded.raw) if hi is None else hi
    busy = sorted(blocked)
    known: Dict[Tuple[Any, ...], List[Tuple[float, List[int], List[int]]]] = {}

    def choices(payload: _Payload) -> Tuple[int, List[Tuple[float, List[int], List[int]]]]:
        """The first form that occurs: its places as ``(weight, starts, ends)``, one entry per weight."""
        for f, form in enumerate(payload.forms):
            want = _fold(form)
            if not want:
                continue
            key = (want, payload.turn, payload.thinking)
            if key not in known:
                table: Dict[float, Tuple[List[int], List[int]]] = {}
                for s in folded.spots(want):
                    home = s.turn in payload.turn
                    if s.start < lo or s.end > hi or (payload.thinking is not None and s.thinking != payload.thinking):
                        continue
                    # A short string also occurs by chance. Accept it only where a payload belongs.
                    if len(want) < SHORT_PAYLOAD and not (home and s.edges):
                        continue
                    k = bisect_right(busy, (s.start, len(folded.raw)))
                    if (k and busy[k - 1][1] > s.start) or (k < len(busy) and busy[k][0] < s.end):
                        continue
                    starts, stops = table.setdefault(len(want) + 0.25 * s.edges + 0.5 * home, ([], []))
                    starts.append(s.start)
                    stops.append(s.end)
                known[key] = [(w, *t) for w, t in table.items()]
            if known[key]:
                return f, known[key]
        return 0, []

    chosen: List[Tuple[_Match, int]] = []       # (match, index of its predecessor)
    # Partial alignments as (raw end, total weight, last match). Both numbers grow along the list.
    fronts: List[Tuple[int, float, int]] = [(lo, 0.0, -1)]
    for i, payload in enumerate(payloads):
        form, table = choices(payload)
        placed: List[Tuple[int, float, int]] = []
        for at, total, last in fronts if table else ():
            for weight, starts, stops in table:
                k = bisect_left(starts, at)
                if k < len(starts):
                    chosen.append((_Match(starts[k], stops[k], weight, i, form), last))
                    placed.append((stops[k], total + weight, len(chosen) - 1))
        if not placed:
            continue
        best: List[Tuple[int, float, int]] = []
        for front in sorted([*fronts, *placed], key=lambda t: (t[0], -t[1], t[2])):
            if not best or front[1] > best[-1][1]:
                best.append(front)
        fronts = best[:1] + best[1:][-_BEAM:]
    out: List[_Match] = []
    k = fronts[-1][2]
    while k >= 0:
        match, k = chosen[k]
        out.append(match)
    return out[::-1]


def _fragments(text: str) -> List[Tuple[int, int]]:
    """Pieces of a payload to look for one by one when the template changed the whole."""
    spans = [m.span() for m in re.finditer(r"[^\r\n]*\S[^\r\n]*", text)]
    if len(spans) < 2:
        spans = [m.span() for m in re.finditer(r"\S(?:.*?(?<=[.!?])(?=\s)|.*)", text, re.S)]
    if len(spans) < 2:
        words = [m.span() for m in re.finditer(r"\S+", text)]
        spans = [(words[i][0], words[min(i + 8, len(words)) - 1][1]) for i in range(0, len(words), 8)]
    return [(a, b) for a, b in spans if len(_fold(text[a:b])) >= SHORT_PAYLOAD]


def _clip(parts: Sequence[Part], a: int, b: int) -> List[Part]:
    """The pieces of ``parts`` that make up characters ``[a, b)`` of their joined text."""
    out, at = [], 0
    for p in parts:
        lo, hi = max(a, at), min(b, at + len(p.text))
        if hi > lo:
            out.append(replace(p, text=p.text[lo - at:hi - at]))
        at += len(p.text)
    return out


def _value_forms(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value]
    forms = [json.dumps(value, ensure_ascii=False)]
    return forms if isinstance(value, (dict, list)) else [*forms, str(value)]


def _call_payload(name: str, args: Dict[str, Any]) -> _Payload:
    """A historical tool call, in the XML and JSON spellings of the Qwen template family."""
    turn = ("assistant",)
    xml = [f"{TOOL_CALL_OPEN} <function={name}> " + " ".join(
        f"<parameter={k}> {_value_forms(v)[min(which, len(_value_forms(v)) - 1)]} </parameter>" for k, v in args.items())
        + f" </function> {TOOL_CALL_CLOSE}" for which in (0, 1)]
    dumped = json.dumps(args, ensure_ascii=False)
    quoted = json.dumps(name, ensure_ascii=False)
    objects = [f'{{"name": {quoted}, "arguments": {dumped}}}', f'{{"arguments": {dumped}, "name": {quoted}}}']
    forms = list(dict.fromkeys([*xml, *(f"{TOOL_CALL_OPEN} {o} {TOOL_CALL_CLOSE}" for o in objects), *objects]))
    leaf = [Part("", Role.TOOL_CALL, "tool_call")]
    pieces = [_Payload([f"<function={name}>", name], leaf, turn, thinking=False)]
    for k, v in args.items():
        pieces += [_Payload([f"<parameter={k}>", k], leaf, turn, thinking=False),
                   _Payload(_value_forms(v), leaf, turn, thinking=False)]
    return _Payload(forms, leaf, turn, pieces, thinking=False)


def _payloads(prepared: Prepared) -> List[_Payload]:
    out: List[_Payload] = []
    for m in prepared.messages:
        if m.role in _SYSTEM_ROLES:
            turn: Tuple[str, ...] = ("system", "developer", "user", "")
        elif m.role == "tool":
            turn = ("user", "tool", "observation", "function", "ipython", "")
        else:
            turn = (m.role, "")
        if m.reasoning:
            # Templates drop the reasoning of earlier turns. A visible reply with the same words is not it.
            out.append(_Payload([m.reasoning], [Part(m.reasoning, Role.REASONING, "reasoning")],
                                ("assistant",), thinking=True))
        text = m.content
        if text.strip():
            visible = False if m.role == "assistant" else None
            pieces = [_Payload([text[a:b]], _clip(m.parts, a, b), turn, thinking=visible) for a, b in _fragments(text)]
            out.append(_Payload([text, m.raw] if m.raw else [text], m.parts, turn, pieces, visible))
        out += [_call_payload(name, args) for name, args in m.calls]
    return out


def _align_tools(folded: _Folded, tools: Sequence[Any]) -> List[Tuple[int, int, List[Part]]]:
    """Locate every tool definition: the serialized object, or else its strings one by one."""
    raw = folded.raw
    payloads = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, Mapping) else None
        forms = [json.dumps(x, ensure_ascii=ascii, separators=sep, indent=indent)
                 for x in ([tool, fn] if isinstance(fn, Mapping) else [tool])
                 for sep, indent, ascii in ((None, None, False), ((",", ":"), None, False), (None, 2, False),
                                            (None, 4, False), (None, None, True))]
        payloads.append(_Payload(list(dict.fromkeys(forms)), [], ()))
    out: List[Tuple[int, int, List[Part]]] = []
    placed = {}
    for m in _find(folded, payloads, ()):
        placed[m.payload] = (m.start, m.end)
        out.append((m.start, m.end, _schema_parts(raw[m.start:m.end], m.payload, tools[m.payload])))
    missing = [i for i in range(len(tools)) if i not in placed]
    if missing:
        leaves, owner = [], []
        for i in missing:
            for keys, value in _strings(tools[i]):
                leaves.append(_Payload([value, json.dumps(value, ensure_ascii=False)[1:-1]], [], ("system", "")))
                # Without the serialized object only a documentation string is known to be free to change.
                prose = len(value.split()) >= MIN_FREE_WORDS
                owner.append((i, "text" if is_schema_description(keys) else "free_text" if prose else "skeleton"))
        for m in _find(folded, leaves, [(a, b) for a, b, _ in out]):
            i, kind = owner[m.payload]
            fn = tools[i].get("function", tools[i]) if isinstance(tools[i], Mapping) else {}
            name = fn.get("name", i) if isinstance(fn, Mapping) else i
            out.append((m.start, m.end, [Part(raw[m.start:m.end], Role.TOOL_SCHEMA, f"{SCHEMA_SOURCE}:{name}",
                                              f"{SCHEMA_SOURCE}#{i}", f"s{m.payload}", kind)]))
    return out


def _strings(value: Any, keys: Tuple[Any, ...] = ()) -> Iterable[Tuple[Tuple[Any, ...], str]]:
    """Every non-blank string of a tool definition with its path."""
    if isinstance(value, str):
        if value.strip():
            yield keys, value
    elif len(keys) < 32 and isinstance(value, (Mapping, list, tuple)):
        for k, v in value.items() if isinstance(value, Mapping) else enumerate(value):
            yield from _strings(v, (*keys, k))


def _place(parts: List[Part], source: str, raw: str) -> List[Part]:
    """Carry the parts of ``source`` over to ``raw``, the same text with other whitespace."""
    if len(parts) == 1:
        return [replace(parts[0], text=raw)]
    lead = next((p for p in parts if p.external), parts[0])
    want = [m.start() for m in re.finditer(r"\S", source)]
    have = [m.start() for m in re.finditer(r"\S", raw)]
    if len(want) != len(have):
        return [replace(lead, text=raw)]
    out, start, pos = [], 0, 0
    for i, p in enumerate(parts):
        pos += len(p.text)
        k = bisect_left(want, pos)
        end = len(raw) if i == len(parts) - 1 or k == len(have) else have[k]
        if end > start:
            out.append(replace(p, text=raw[start:end]))
        start = max(start, end)
    return out


class _Leftover:
    """Splits text that no caller payload covers into delimiters and template-authored units."""

    def __init__(self, text: str, turns: _Turns):
        self.text = text
        self.turns = turns
        self.count = 0

    def _extra(self, text: str, turn: str) -> Part:
        self.count += 1
        return Part(text, Role.TEMPLATE_EXTRA, f"template:{turn or 'preamble'}", f"template#{self.count}", "0", "text")

    def split(self, a: int, b: int) -> List[Part]:
        out: List[Part] = []
        pos = a
        for m in _HARD_RE.finditer(self.text, a, b):
            if m.group(0) in _SOFT and self.turns.at(m.start()) != "assistant":
                continue        # an example call inside prose, not a delimiter
            out += self._chunk(pos, m.start())
            out.append(Part(m.group(0), Role.CONTROL))
            pos = m.end()
        return out + self._chunk(pos, b)

    def _chunk(self, a: int, b: int) -> List[Part]:
        out: List[Part] = []
        turn = self.turns.at(a)
        if self.text[max(0, a - len(IM_START)):a] == IM_START:
            m = _HEADER.match(self.text, a, b)
            if m:
                out.append(Part(m.group(0), Role.CONTROL))
                a = m.end()
        text = self.text[a:b]
        scaffold = turn == "assistant" and _CALL_SCAFFOLD.fullmatch(text)
        if not re.search(r"\w", text) or scaffold:
            return out + ([Part(text, Role.CONTROL)] if text else [])
        lead = len(text) - len(text.lstrip())
        tail = len(text.rstrip())
        if lead:
            out.append(Part(text[:lead], Role.CONTROL))
        out += self._blocks(text[lead:tail], turn)
        if tail < len(text):
            out.append(Part(text[tail:], Role.CONTROL))
        return out

    def _blocks(self, text: str, turn: str) -> List[Part]:
        """Every tagged block is its own unit; so is the prose between two blocks."""
        out: List[Part] = []

        def prose(s: str) -> None:
            if s:
                out.append(self._extra(s, turn) if re.search(r"\w", s) else Part(s, Role.CONTROL))

        pos = 0
        m = _BLOCK_TAG.search(text)
        while m:
            stop = -1
            if m.group(1).lower() not in _NOT_BLOCKS:
                stop = text.find(f"</{m.group(1)}>", m.end())
            if stop < 0:
                m = _BLOCK_TAG.search(text, m.end())
                continue
            stop += len(m.group(1)) + 3
            prose(text[pos:m.start()])
            out.append(self._extra(text[m.start():stop], turn))
            pos = stop
            m = _BLOCK_TAG.search(text, pos)
        prose(text[pos:])
        return out


@dataclass
class AlignedPrompt:
    """Rendered text tiled by parts. ``roles`` is present when token offsets were given."""

    text: str
    parts: List[Part]
    roles: Optional[RoleMap] = None
    generation_role: Role = Role.REPLY      # segment the prompt leaves open for the model
    prefill: str = ""                       # text of a tool call that the template opened

    def units(self, *roles: Role) -> List[Part]:
        return [p for p in self.parts if not roles or p.role in roles]


def align_rendered_prompt(messages: Sequence[Mapping[str, Any]], tools: Optional[Sequence[Any]], rendered_text: str,
                          token_offsets: Optional[Sequence[Tuple[int, int]]] = None, *,
                          untrusted_context: Sequence[Any] = (), prepared: Optional[Prepared] = None,
                          page_size: int = PAGE_SIZE) -> AlignedPrompt:
    """Assign a role to every character of ``rendered_text`` from the caller's own input.

    The payloads are matched in order, ignoring whitespace differences, by the heaviest consistent
    set of occurrences. Reasoning is only looked for inside an open ``<think>`` region. Text that
    matches no payload was written by the template.
    """
    prepared = prepared or prepare(messages, tools, untrusted_context=untrusted_context)
    text = rendered_text
    folded = _Folded(text)
    state = open_text_state(text)
    placed: List[Tuple[int, int, List[Part]]] = []
    if state.call is not None:
        placed.append((state.call, len(text), [Part(text[state.call:], Role.TOOL_CALL, PREFILL_SOURCE)]))
    placed += [t for t in _align_tools(folded, prepared.tools) if state.call is None or t[1] <= state.call]
    payloads = _payloads(prepared)
    matches = {m.payload: m for m in _find(folded, payloads, [(a, b) for a, b, _ in placed])}
    placed += [(m.start, m.end, payloads[i].place(text[m.start:m.end])) for i, m in matches.items()]
    # Payloads the template rewrote: place their pieces, in order, between the neighbours that matched.
    i = 0
    while i < len(payloads):
        j = i
        while j < len(payloads) and j not in matches:
            j += 1
        pieces = [(k, piece) for k in range(i, j) for piece in payloads[k].fallback]
        if pieces:
            found = _find(folded, [piece for _, piece in pieces], [(a, b) for a, b, _ in placed],
                          matches[i - 1].end if i else 0, matches[j].start if j < len(payloads) else len(text))
            placed += _place_pieces(text, pieces, found)
        i = j + 1
    placed.sort(key=lambda t: t[0])
    rest = _Leftover(text, folded.turns)
    parts, pos = [], 0
    for a, b, aligned in placed:
        parts += rest.split(pos, a)
        parts += aligned
        pos = b
    parts += rest.split(pos, len(text))
    out = AlignedPrompt(text, parts, None, state.role, text[state.call:] if state.call is not None else "")
    if token_offsets is not None:
        out.roles = _token_roles(parts, token_offsets, page_size)
    return out


def _place_pieces(text: str, pieces: Sequence[Tuple[int, _Payload]], found: Sequence[_Match]
                  ) -> List[Tuple[int, int, List[Part]]]:
    """Parts for the pieces that were found. When two pieces of one message read the same and only one
    is in the text, it may be either of them, so it takes the role of the external one."""
    left: Dict[Tuple[int, str], _Payload] = {}
    hits = {m.payload for m in found}
    for k, (message, piece) in enumerate(pieces):
        if k not in hits and any(p.external for p in piece.parts):
            left.setdefault((message, _fold(piece.forms[0])), piece)
    out = []
    for m in found:
        message, piece = pieces[m.payload]
        if not any(p.external for p in piece.parts):
            piece = left.get((message, _fold(piece.forms[0])), piece)
        out.append((m.start, m.end, piece.place(text[m.start:m.end])))
    return out


def _rank(role: Role) -> int:
    return 2 if role in EXTERNAL_ROLES else 0 if role == Role.CONTROL else 1


def _token_roles(parts: Sequence[Part], offsets: Sequence[Tuple[int, int]], page_size: int = PAGE_SIZE) -> RoleMap:
    """One part per token. A token that straddles parts goes to the least trusted of them.

    Each unit records how far its edge tokens reach into its neighbours, or theirs into it
    (``SourceUnit.edge``), so that its exact text is not lost.
    """
    rmap = RoleMap(page_size)
    starts, ends, at = [], [], 0
    for p in parts:
        starts.append(at)
        at += len(p.text)
        ends.append(at)
    runs: List[List[int]] = []      # [part, tokens, first character, last character]
    t = 0
    while t < len(offsets):
        a, b = offsets[t]
        n = 1
        while t + n < len(offsets) and offsets[t + n][0] < b:       # pieces of one character stay together
            b = max(b, offsets[t + n][1])
            n += 1
        t += n
        best = min(bisect_right(ends, a), len(parts) - 1)
        for j in range(best + 1, len(parts)):
            if ends[j - 1] >= b:
                break
            if _rank(parts[j].role) > _rank(parts[best].role):
                best = j
        if runs and runs[-1][0] == best:
            runs[-1][1] += n
            runs[-1][3] = b
        else:
            runs.append([best, n, a, b])
    owned = {r[0] for r in runs}

    def reach(i: int, step: int) -> int:
        """The last part from ``i`` on that owns no token and closes the group of ``i`` on this side."""
        j = i
        while 0 <= j + step < len(parts) and parts[i].group and parts[j + step].group == parts[i].group:
            j += step
            if j in owned:
                return i
        return j

    for i, n, a, b in runs:
        p = parts[i]
        rmap.append(n, p.role, p.source, 0, group=p.group, part=p.part, kind=p.kind, original=p.original,
                    edge=(starts[reach(i, -1)] - a, b - ends[reach(i, 1)]))
    return rmap


# ------------------------------------------------------------------------------------ native renderer
def compile_chat_template(source: str) -> Any:
    """Compile a chat template in the sandbox that ``transformers`` uses."""
    from jinja2 import nodes
    from jinja2.exceptions import TemplateError
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):
        tags = {"generation"}

        def parse(self, parser: Any) -> Any:
            line = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.Scope(body).set_lineno(line)

    def raise_exception(message: str) -> None:
        raise TemplateError(message)

    def tojson(x: Any, ensure_ascii: bool = False, indent: Any = None, separators: Any = None,
               sort_keys: bool = False) -> str:
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def strftime_now(fmt: str) -> str:
        from datetime import datetime

        return datetime.now().strftime(fmt)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[Generation, "jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    return env.from_string(source)


def supports_native_template(tokenizer: Any) -> bool:
    """Whether the prompt can be rendered with the package's template and aligned to it token by token."""
    return bool(getattr(tokenizer, "chat_template", None)) and hasattr(tokenizer, "apply_chat_template") \
        and hasattr(tokenizer, "encode_with_offsets") and bool(getattr(tokenizer, "has_offsets", True))


class NativeTemplateRenderer(SegmentedChatRenderer):
    """Render with the package's own chat template and align the caller's input to the result."""

    def __init__(self, tokenizer: Tokenizer, page_size: int = PAGE_SIZE,
                 template_kwargs: Optional[Mapping[str, Any]] = None, bare_headings: str = "section"):
        super().__init__(tokenizer, page_size, bare_headings)
        if not supports_native_template(tokenizer):
            raise ValueError("the tokenizer needs a chat_template and token offsets")
        self.template_kwargs = dict(template_kwargs or {})
        self.last: Optional[AlignedPrompt] = None
        self._late_names: Dict[str, Optional[str]] = {}

    def _late_role(self, message: CallerMessage) -> str:
        """The name under which the template renders a system or developer message in mid-conversation.

        Many templates accept such a message only at the start. Moving it there would change which turn
        it belongs to, so without a template that renders it in place the request is refused.
        """
        if message.role not in self._late_names:
            self._late_names[message.role] = next(
                (r for r in sorted(_SYSTEM_ROLES, key=lambda r: r != message.role) if self._renders_late(r)), None)
        name = self._late_names[message.role]
        if name is None:
            raise ValueError(f"message {message.index} has role {message.role!r} after the conversation started, and the "
                             "chat template of this model accepts that role only at the start")
        return name

    def _renders_late(self, role: str) -> bool:
        words = ("safeserve-probe-one", "safeserve-probe-two", "safeserve-probe-three", "safeserve-probe-four")
        probe = [{"role": r, "content": w} for r, w in zip(("user", "assistant", role, "user"), words)]
        try:
            text = self.tok.apply_chat_template(probe, None, True, **self.template_kwargs)  # type: ignore[attr-defined]
        except Exception:       # a template refuses with whatever its own code raises
            return False
        at = [text.find(w) for w in words]
        return min(at) >= 0 and at == sorted(at)

    def _template_messages(self, prepared: Prepared) -> List[Dict[str, Any]]:
        out = []
        for i, m in enumerate(prepared.messages):
            d: Dict[str, Any] = {"role": self._late_role(m) if i and m.role in _SYSTEM_ROLES else m.role,
                                 "content": m.content}
            if m.role == "tool":
                d["name"] = m.name
                if m.call_id:
                    d["tool_call_id"] = m.call_id
            if m.reasoning:
                d["reasoning_content"] = m.reasoning
            if m.calls:
                d["tool_calls"] = [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in m.calls]
            out.append(d)
        return out

    def render(self, messages: Sequence[Mapping[str, Any]], tools: Optional[Sequence[Any]] = None,
               add_generation_prompt: bool = True, enable_thinking: bool = True, *,
               untrusted_context: Sequence[Any] = (), quarantine: Optional[Quarantine] = None) -> RenderedPrompt:
        prepared = prepare(messages, tools, untrusted_context=untrusted_context, quarantine=quarantine,
                           bare_headings=self.bare_headings)
        text = self.tok.apply_chat_template(  # type: ignore[attr-defined]
            self._template_messages(prepared), prepared.tools or None, add_generation_prompt,
            **{"enable_thinking": enable_thinking, **self.template_kwargs})
        aligned = align_rendered_prompt(messages, tools, text, prepared=prepared)
        self.last = aligned
        parts, n = _mask(aligned.parts, quarantine)
        ids: List[int] = []
        rmap = RoleMap(self.page_size)
        for chunk, redacted in _runs(parts):
            if redacted:
                for p in chunk:
                    _append(ids, rmap, self.tok.encode(p.text), p)
                continue
            new, offsets = self.tok.encode_with_offsets("".join(p.text for p in chunk))  # type: ignore[attr-defined]
            ids.extend(new)
            for u in _ordered(_token_roles(chunk, offsets, self.page_size)):
                rmap.adopt(u)
        return RenderedPrompt(ids, rmap, prepared.n_escaped, "".join(p.text for p in parts), n)


def _runs(parts: Sequence[Part]) -> List[Tuple[List[Part], bool]]:
    """Placeholders are tokenized on their own, so they never depend on the text around them."""
    out: List[Tuple[List[Part], bool]] = []
    for p in parts:
        if not p.text:
            continue
        redacted = p.role == Role.REDACTED
        if out and out[-1][1] == redacted:
            out[-1][0].append(p)
        else:
            out.append(([p], redacted))
    return out


def _ordered(rmap: RoleMap) -> List[Any]:
    """Units of a role map in order, control runs included."""
    from .channel import SourceUnit

    out: List[Any] = []
    i = 0
    while i < len(rmap):
        uid = rmap.unit_ids[i]
        if uid:
            out.append(rmap.units[uid])
            i = rmap.units[uid].end
            continue
        j = i
        while j < len(rmap) and not rmap.unit_ids[j]:
            j += 1
        out.append(SourceUnit(0, Role.CONTROL, "", i, j))
        i = j
    return out
