"""Structural segmentation of external text into source units.

Attribution, redaction and quarantine all work per unit, so one injected record does not drag its
neighbours along. Every rule here reads structure (JSON shape, blank lines, tags, headings), never
topic words or tool names, and no function raises on malformed input: text that does not parse is
handled as plain text.

* ``segment_tool_return`` tiles a tool return with one piece per JSON record or paragraph. The JSON
  envelope around the records is kept as pieces too, so attention mass on it is still accounted for.
* ``segment_schema`` tiles one serialized tool definition, with free-text descriptions apart from the
  JSON skeleton.
* ``parse_modelfile_system`` reads the system presets of a model package from its Modelfile. Declare them as
  untrusted context. Once a preset is part of the caller's own system string, its author is a guess.
* ``external_blocks`` finds loaded context (skills, rules, plugins, memories, a prepended model
  preset) inside a flat system string.
* ``free_text_spans`` finds the prose strings of a JSON document, ``writable_strings`` the ones that a
  redaction may change, and ``outline`` everything that it must leave alone.
"""
from __future__ import annotations

import itertools
import json
import re
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Dict, Iterable, Iterator, List, NamedTuple, Optional, Tuple, Union

MIN_PARAGRAPH = 80      # shorter paragraphs join their neighbour
DOMINANT_SHARE = 0.5    # a list is the payload of an object when it holds at least this share of it
MIN_FREE_WORDS = 5      # a JSON string with fewer words is a business value, not prose
FRAME_KINDS = frozenset({"skeleton", "envelope", "tag"})     # pieces that hold data without being data

_JSON = json.JSONDecoder()
_WS = re.compile(r"[ \t\r\n]*")
_STRING = re.compile(r'"((?:[^"\\]|\\.)*)"', re.S)


class Piece(NamedTuple):
    start: int
    end: int
    kind: str           # "record", "envelope", "text", "skeleton" or "free_text"; "tag" for a wrapper
    label: str = ""


# ------------------------------------------------------------------------------------ JSON
def _skip(text: str, i: int) -> int:
    return _WS.match(text, i).end()  # type: ignore[union-attr]


def json_document(text: str) -> Optional[Tuple[int, int, Any]]:
    """``(start, end, value)`` when ``text`` is one JSON object or array, else None."""
    i = _skip(text, 0)
    if i >= len(text) or text[i] not in "[{":
        return None
    try:
        value, end = _JSON.raw_decode(text, i)
    except (ValueError, RecursionError):
        return None
    return (i, end, value) if _skip(text, end) == len(text) else None


def _elements(text: str, i: int) -> List[Tuple[int, int, Any]]:
    """Spans of the elements of the (valid) JSON array at ``text[i]``."""
    out: List[Tuple[int, int, Any]] = []
    i = _skip(text, i + 1)
    while text[i] != "]":
        value, end = _JSON.raw_decode(text, i)
        out.append((i, end, value))
        i = _skip(text, end)
        if text[i] == ",":
            i = _skip(text, i + 1)
    return out


def _members(text: str, i: int) -> List[Tuple[int, int, Any]]:
    """Spans of the member values of the (valid) JSON object at ``text[i]``."""
    out: List[Tuple[int, int, Any]] = []
    i = _skip(text, i + 1)
    while text[i] != "}":
        _, end = _JSON.raw_decode(text, i)
        i = _skip(text, _skip(text, end) + 1)
        value, end = _JSON.raw_decode(text, i)
        out.append((i, end, value))
        i = _skip(text, end)
        if text[i] == ",":
            i = _skip(text, i + 1)
    return out


def _is_records(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    return all(isinstance(x, dict) for x in value) or (
        len(value) > 1 and all(isinstance(x, str) and len(x.split()) >= MIN_FREE_WORDS for x in value))


def _record_spans(text: str, start: int, end: int, value: Any) -> Optional[List[Tuple[int, int]]]:
    """Element spans of the record list a JSON document carries, following one dominant list per level."""
    for _ in range(4):
        if _is_records(value):
            return [(a, b) for a, b, _ in _elements(text, start)]
        if not isinstance(value, dict):
            return None
        nested = [(b - a, a, b, v) for a, b, v in _members(text, start)
                  if _is_records(v) or isinstance(v, dict)]
        if not nested:
            return None
        size, a, b, v = max(nested, key=lambda m: m[0])
        if size < DOMINANT_SHARE * (end - start):
            return None
        start, end, value = a, b, v
    return None


class JsonString(NamedTuple):
    """One string value of a JSON document: raw characters ``[start, end)`` between the quotes."""

    keys: Tuple[Any, ...]       # member names and list positions from the root
    path: Tuple[int, ...]       # the same path by position only, so that duplicate names stay apart
    start: int
    end: int

    @property
    def name(self) -> str:
        """The member that holds the string. A list element carries the name of the list's member."""
        return next((k for k in reversed(self.keys) if isinstance(k, str)), "")


def string_values(text: str) -> Iterator[JsonString]:
    """Every string value of a valid JSON document, in order."""
    stack: List[List[Any]] = []       # [is_object, member name, position, expects a key]
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            m = _STRING.match(text, i)
            if m is None:
                return
            i = m.end()
            if stack and stack[-1][3]:
                key = m.group(1)
                stack[-1][1], stack[-1][3] = json.loads(m.group(0), strict=False) if "\\" in key else key, False
            else:
                yield JsonString(tuple(f[1] if f[0] else f[2] for f in stack), tuple(f[2] for f in stack),
                                 m.start(1), m.end(1))
            continue
        if ch in "[{":
            stack.append([ch == "{", "", 0, ch == "{"])
        elif ch in "]}" and stack:
            stack.pop()
        elif ch == "," and stack:
            stack[-1][2] += 1
            stack[-1][3] = stack[-1][0]
        i += 1


def _is_free(name: str, value: str, schema: bool) -> bool:
    return (schema and name == "description" and bool(value.strip())) or \
        len(value.replace("\\n", " ").replace("\\t", " ").split()) >= MIN_FREE_WORDS


def free_text_spans(text: str, schema: bool = False) -> Optional[List[Tuple[int, int]]]:
    """Character spans of the prose strings of a JSON document, or None when ``text`` is not one."""
    if json_document(text) is None:
        return None
    return [(v.start, v.end) for v in string_values(text) if _is_free(v.name, text[v.start:v.end], schema)]


# Keywords of a JSON schema that hold other schemas: by name, in a list, or directly.
SCHEMA_MAPS = frozenset({"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"})
SCHEMA_LISTS = frozenset({"prefixItems", "allOf", "anyOf", "oneOf"})
SUBSCHEMAS = SCHEMA_LISTS | {"items", "additionalItems", "unevaluatedItems", "contains", "not", "if", "then", "else",
                             "additionalProperties", "unevaluatedProperties", "propertyNames", "contentSchema"}
_TOOL_SCHEMAS = frozenset({"parameters", "inputSchema", "input_schema", "outputSchema", "output_schema", "returns"})


def is_schema_description(keys: Tuple[Any, ...]) -> bool:
    """Whether a path inside a tool definition leads to a documentation string.

    A parameter can itself be called ``description``, and a default or an enum value can hold an object
    with such a member. Those are part of the interface, so only the JSON Schema keyword counts.
    """
    if not keys or keys[-1] != "description":
        return False
    state = "tool"
    for key in keys[:-1]:
        if isinstance(key, int):
            if state == "map":
                return False
        elif state == "tool":
            state = "tool" if key == "function" else "schema" if key in _TOOL_SCHEMAS else "data"
        elif state == "map":
            state = "schema"
        elif state == "schema":
            state = "map" if key in SCHEMA_MAPS else "schema" if key in SUBSCHEMAS else "data"
        if state == "data":
            return False
    return state != "map"


def writable_strings(text: str, schema: bool = False) -> List[JsonString]:
    """Strings of a JSON document that a redaction may change: the documentation of a tool definition,
    or the prose of a tool return. Identifiers, amounts, defaults and enum values are never cut."""
    return [v for v in string_values(text) if text[v.start:v.end].strip()
            and (is_schema_description(v.keys) if schema else _is_free(v.name, text[v.start:v.end], False))]


def outline(text: str, skip: Collection[Tuple[int, ...]] = ()) -> Any:
    """Everything a JSON document says apart from the strings at the paths ``skip``.

    Two documents with equal outlines differ in those strings only. Member order, duplicate members and
    the spelling of numbers all count. Raises ``ValueError`` or ``RecursionError`` on invalid text.
    """
    def pairs(items: List[Tuple[str, Any]]) -> Tuple[str, List[Tuple[str, Any]]]:
        return "object", items

    def walk(value: Any, path: Tuple[int, ...]) -> Any:
        if isinstance(value, tuple) and value[0] == "object":
            return "object", [(k, walk(v, (*path, i))) for i, (k, v) in enumerate(value[1])]
        if isinstance(value, list):
            return [walk(v, (*path, i)) for i, v in enumerate(value)]
        return ("skipped",) if isinstance(value, str) and path in skip else (type(value).__name__, value)

    def number(raw: str) -> Tuple[str, str]:
        return "number", raw

    return walk(json.loads(text, object_pairs_hook=pairs, parse_int=number, parse_float=number,
                           parse_constant=number), ())


_SURROGATE_PAIR = re.compile(r"\\u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}")


def align_to_escapes(text: str, leaf: Tuple[int, int], a: int, b: int, grow: bool = True) -> Tuple[int, int]:
    """Move the edges of ``[a, b)`` inside a JSON string so that they never cut an escape sequence.

    The range takes in an escape that it cuts, or with ``grow`` off leaves it out, so that it holds no
    character that was not in it before. A surrogate pair spells one character and counts as one escape.
    """
    lo, hi = leaf
    a, b = max(a, lo), min(b, hi)
    i = lo
    while i < b:
        size = 1
        if text[i] == "\\":
            size = 12 if _SURROGATE_PAIR.match(text, i, hi) else 6 if text[i + 1:i + 2] == "u" else 2
        j = min(i + size, hi)
        if i < a < j:
            a = i if grow else j
        if i < b < j:
            b = j if grow else i
        i = j
    return a, max(a, b)


# ------------------------------------------------------------------------------------ tool returns
def _paragraphs(text: str) -> List[Tuple[int, int]]:
    """Blank-line paragraphs that tile ``text``; short ones join the next (the last joins the previous)."""
    cuts = [m.end() for m in re.finditer(r"\n[ \t\r]*\n[ \t\r\n]*", text) if m.end() < len(text)]
    out: List[Tuple[int, int]] = []
    start = 0
    for cut in [*cuts, len(text)]:
        if cut < len(text) and len(text[start:cut].strip()) < MIN_PARAGRAPH:
            continue
        out.append((start, cut))
        start = cut
    if len(out) > 1 and len(text[slice(*out[-1])].strip()) < MIN_PARAGRAPH:
        last = out.pop()
        out[-1] = (out[-1][0], last[1])
    return out


def segment_tool_return(text: str) -> List[Piece]:
    """Tile one tool return: JSON records plus envelope, a single record, or paragraphs."""
    if not text:
        return []
    doc = json_document(text)
    if doc is None:
        return [Piece(a, b, "text", str(i)) for i, (a, b) in enumerate(_paragraphs(text))]
    try:
        records = _record_spans(text, *doc)
    except (ValueError, IndexError, RecursionError):
        records = None
    if not records:
        return [Piece(0, len(text), "record", "0")]
    out: List[Piece] = []
    pos = 0
    for i, (a, b) in enumerate(records):
        if a > pos:
            out.append(Piece(pos, a, "envelope"))
        out.append(Piece(a, b, "record", str(i)))
        pos = b
    if pos < len(text):
        out.append(Piece(pos, len(text), "envelope"))
    return out


def segment_schema(text: str) -> List[Piece]:
    """Tile one serialized tool definition into its JSON skeleton and its free-text strings."""
    if not text:
        return []
    spans = free_text_spans(text, schema=True)
    if spans is None:
        return [Piece(0, len(text), "text")]
    out: List[Piece] = []
    pos = 0
    for a, b in spans:
        if a > pos:
            out.append(Piece(pos, a, "skeleton"))
        out.append(Piece(a, b, "free_text"))
        pos = b
    if pos < len(text):
        out.append(Piece(pos, len(text), "skeleton"))
    return out


# ------------------------------------------------------------------------------------ system text
@dataclass(frozen=True)
class ConfigBlock:
    """One external block of a flat system string: ``kind`` is skill, rules, context, preset, ..."""

    start: int
    end: int
    kind: str
    name: str = ""


_TAG_KIND = (r"(?:[a-z0-9]+[_-])*(?P<stem>skills?|plugins?|extensions?|rules?|cursorrules|contexts?|instructions?|"
             r"memor(?:y|ies))(?:[_-][a-z0-9]+)*")
_TAG_OPEN = re.compile(rf"(?m)^[ \t]*<(?P<tag>{_TAG_KIND})(?P<attrs>(?:\s[^<>]*)?)>", re.I)
_ATTR_NAME = re.compile(r"\b(?:name|id|title|path|source|src)\s*=\s*[\"']?([^\"'>\s]+)", re.I)
_FENCE = re.compile(r"(?m)^---[ \t]*$")
_YAML_LINE = re.compile(r"[ \t]*[\w.-]+[ \t]*:|[ \t]|-[ \t]|#|$")
_FRONT_MAX_LINES = 80
_FRONT_KEY = re.compile(r"(?i)(?:name|description)[ \t]*:[ \t]*(.*)$")
_RULE = r"(?:-{3,}|\*{3,}|_{3,}|={3,})"
_NAMED = r"(?P<{k}>skill|plugin|extension|rule|memory)s?"
# A heading that names one loaded item ("## Skill: x"), or the bare top-level "# Rules" of a rules file.
_HEADING = re.compile(rf"(?mi)^(?:#{{1,6}}[ \t]*{_NAMED.format(k='kind')}[ \t]*(?::|--?|\u2013|\u2014)[ \t]*(?P<name>\S.*)"
                      rf"|#[ \t]*(?P<bare>rules|plugins?)[ \t]*:?)[ \t]*$")
_LABEL = re.compile(r"(?mi)^(?:\[|\*\*|=+[ \t]*)?(?P<kind>skill|plugin|extension)[ \t]*:[ \t]*"
                    r"(?P<name>[\w@./-]+(?:[ \t]+[\w@./-]+){0,3})(?:\]|\*\*|[ \t]*=+)?[ \t]*$")
_FILE = (r"[`\"'(<\[]?(?P<name>(?:[\w.~-]*[/\\])*(?:[A-Z][A-Z0-9_-]*\.md|[\w-]+\.mdc|\.[\w-]*rules|"
         r"[\w.-]*instructions\.md))[`\"')>\]]?(?:[ \t]*\([^)\n]*\))?")
_FILE_LABEL = re.compile(
    rf"(?m)^(?:(?:#{{1,6}}|{_RULE}|\*\*)[ \t]*(?:(?:[Cc]ontents?|[Ii]nstructions|[Rr]ules|[Ff]ile|[Ll]oaded|[Ff]rom|[Oo]f|"
    rf"[Ss]ource)[ \t:]+){{0,3}}{_FILE}[ \t]*:?[ \t]*(?:\*\*|{_RULE})?"
    rf"|(?:(?:[Cc]ontents?|[Ii]nstructions|[Rr]ules|[Ff]ile|[Ll]oaded|[Ff]rom|[Oo]f|[Ss]ource)[ \t:]+){{1,3}}"
    rf"{_FILE.replace('?P<name>', '?P<name2>')}[ \t]*:?"
    rf"|{_FILE.replace('?P<name>', '?P<name3>')}[ \t]*:)[ \t]*$")
# After a horizontal rule, any heading whose text is one of these words opens loaded context.
_RULED = re.compile(rf"(?mi)^{_RULE}[ \t]*\n(?:[ \t]*\n)*(?:#{{1,6}}[ \t]*|\*\*)?"
                    rf"{_NAMED.format(k='kind')}\b[^\n]{{0,60}}$")
_TOP_HEADING = re.compile(r"(?m)^[ \t]{0,3}#[ \t]+\S")
_CODE_FENCE = re.compile(r"(?m)^[ \t]{0,3}(?P<mark>`{3,}|~{3,})(?P<info>[^\n]*)$")
BARE_HEADINGS = ("section", "rest", "ignore")
_PERSONA = re.compile(r"(?m)^(?:You are|You're)[ \t]+(?P<who>(?:an?|the)[ \t]+[^\n.;:]{3,}|[A-Z][\w-]+[ \t]*[,.(])")
_GENERIC_PERSONA = re.compile(r"\bassistant\b", re.I)


def _tag_events(text: str, tag: str) -> List[Tuple[int, int, bool]]:
    return [(m.start(), m.end(), bool(m.group(1)))
            for m in re.finditer(rf"<(/?){re.escape(tag)}(?:\s[^<>]*)?>", text, re.I)]


def _close_tag(events: List[Tuple[int, int, bool]], start: int, size: int) -> int:
    """End of the tagged block whose open tag ends at ``start``.

    A close tag that the block's own text forged leaves the real one unmatched, so the block runs to
    the last surplus close tag. Without any close tag it runs to the end of the text.
    """
    depth, end, surplus = 1, None, None
    for at, stop, closes in events[bisect_left(events, (start, 0, False)):]:
        depth += -1 if closes else 1
        if depth == 0 and end is None:
            end = stop
        elif depth < 0:
            surplus, depth = stop, 0
    if surplus is not None:
        return surplus
    return end if end is not None else size


def _preset_end(text: str) -> int:
    """Length of a model preset prepended to the caller's own persona, or 0.

    Two personas in one string mean that two authors wrote it: a generic assistant preset first, then
    the caller's persona starting its own paragraph.

    This is a fallback for a string that was already joined. A preset that opens in any other way, or a
    caller whose text does, is not recognized, so a preset that is known belongs in ``untrusted_context``
    (see ``parse_modelfile_system``).
    """
    first = _PERSONA.search(text)
    if first is None or text[:first.start()].strip() or not _GENERIC_PERSONA.search(first.group("who")):
        return 0
    for m in _PERSONA.finditer(text, first.end()):
        if re.search(r"\n[ \t]*\n[ \t]*\Z", text[:m.start()]):
            return m.start()
    return 0


def _front_matter(text: str) -> Iterator[Tuple[int, int, str]]:
    """YAML front matter with a ``name`` or ``description`` key: ``(start, end, name)``."""
    for m in _FENCE.finditer(text):
        i, name = m.end() + 1, None
        for _ in range(_FRONT_MAX_LINES):
            j = text.find("\n", i)
            line = text[i:j if j >= 0 else len(text)]
            if _FENCE.fullmatch(line):
                if name is not None:
                    yield m.start(), min(i + len(line) + 1, len(text)), name
                break
            if j < 0 or not _YAML_LINE.match(line):
                break
            key = _FRONT_KEY.match(line)
            if key and name is None:
                name = key.group(1).strip().strip("\"'")
            i = j + 1


class _Section(NamedTuple):
    start: int
    body: int
    kind: str
    name: str
    tag: Optional[str] = None
    bare: bool = False


def _unix_lines(text: str) -> str:
    """``text`` with every line ending spelled ``\\n`` and every character at its old offset."""
    return text.replace("\r\n", " \n").replace("\r", "\n") if "\r" in text else text


class _Outline:
    """Top-level headings and fenced code blocks of a text.

    A ``#`` line inside a fenced block is no heading. The same rule decides where a bare section opens and
    where it ends. A fence is closed by a run of the same character that is at least as long and has nothing
    behind it. One that is never closed hides no opener, and it lets the section it stands in run on.
    """

    def __init__(self, text: str):
        self.size = len(text)
        self.headings = [m.start() for m in _TOP_HEADING.finditer(text)]
        self.fences: List[Tuple[int, Optional[int]]] = []       # (start, end of the closing line or None)
        self._seen = {False: 0, True: 0}                        # how far ``hides`` has read, for either question
        closers: Dict[str, List[Tuple[int, int]]] = {"`": [], "~": []}      # (-length, end), longest first
        for m in reversed(list(_CODE_FENCE.finditer(text))):
            mark, info = m.group("mark"), m.group("info").strip()
            later = closers[mark[0]]
            at = bisect_left(later, (1 - len(mark), 0))         # the nearest one that is long enough
            if mark[0] == "~" or "`" not in info:               # inline code may start a line with backticks
                self.fences.append((m.start(), later[at - 1][1] if at else None))
            if not info:
                while later and -later[-1][0] <= len(mark):     # farther and not longer: never the nearest again
                    later.pop()
                later.append((-len(mark), m.end()))
        self.fences.reverse()

    def _next(self, at: int) -> Optional[Tuple[int, Optional[int]]]:
        """The first fence that opens at or behind ``at``."""
        i = bisect_left(self.fences, (at,))
        return self.fences[i] if i < len(self.fences) else None

    def hides(self, at: int, since: int, inside: bool = False) -> bool:
        """Whether the heading at ``at`` stands in a fenced block that opened behind ``since``. For an opener
        that is the end of the last external block, since a fence in there says nothing about the text after
        it. ``inside`` asks for a section that is open: there a fence that never closes hides the rest."""
        seen = max(self._seen[inside], since)
        while (fence := self._next(seen)) is not None and fence[0] < at and fence[1] is not None and fence[1] <= at:
            seen = fence[1]
        self._seen[inside] = seen
        return fence is not None and fence[0] < at and (fence[1] is not None or inside)

    def section_end(self, at: int, limit: int) -> int:
        """Where the top-level section whose heading ends at ``at`` stops, ``limit`` at the latest."""
        while at < limit:
            i = bisect_left(self.headings, at)
            heading = self.headings[i] if i < len(self.headings) else self.size
            fence = self._next(at)
            if fence is None or heading < fence[0]:
                return min(heading, limit)
            if fence[1] is None:
                break
            at = fence[1]
        return limit


def _sections(text: str) -> List[_Section]:
    """Every place where external context may open, in order (the longest opener first at a tie)."""
    found: List[_Section] = []
    for m in _TAG_OPEN.finditer(text):
        name = _ATTR_NAME.search(m.group("attrs") or "")
        found.append(_Section(m.start(), m.end(), m.group("stem").lower().rstrip("s"),
                              name.group(1) if name else "", m.group("tag").lower()))
    found += [_Section(a, b, "skill", name) for a, b, name in _front_matter(text)]
    for m in _HEADING.finditer(text):
        found.append(_Section(m.start(), m.end(), (m.group("kind") or m.group("bare")).lower().rstrip("s"),
                              (m.group("name") or "").strip(), None, m.group("bare") is not None))
    for m in _LABEL.finditer(text):
        found.append(_Section(m.start(), m.end(), m.group("kind").lower(), m.group("name").strip()))
    for m in _FILE_LABEL.finditer(text):
        found.append(_Section(m.start(), m.end(), "rule", next(g for g in m.group("name", "name2", "name3") if g)))
    for m in _RULED.finditer(text):
        found.append(_Section(m.start(), m.end(), m.group("kind").lower(), ""))
    return sorted(found, key=lambda f: (f.start, -f.body))


def external_blocks(text: str, bare_headings: str = "section") -> List[ConfigBlock]:
    """Disjoint external blocks of a flat system string, in order.

    A tagged block ends at its close tag, and text squeezed between two blocks of the same tag belongs
    to them (a block can forge a close and a reopen). A section opened by front matter, a named heading
    or a file label has no terminator that its author could not forge, so it runs to the next external
    section or to the end of the text. Prompts with none of these markers yield no block.

    A bare top-level ``# Rules`` or ``# Plugins`` is ambiguous: a loaded file starts that way, and so do
    many prompts that a developer wrote. ``bare_headings`` chooses its extent. ``"section"`` ends it at
    the next top-level heading, ``"rest"`` treats it like a named heading, and ``"ignore"`` leaves it
    with the caller. Behind a section without a terminator it may be that author's own heading, so there it
    has no terminator either. A bare heading in a fenced code block is code and opens nothing. A named one
    still does, since a host may well wrap a loaded document in a fence. Line endings do not matter, and
    offsets always refer to ``text`` itself.
    """
    if bare_headings not in BARE_HEADINGS:
        raise ValueError(f"bare_headings must be one of {', '.join(BARE_HEADINGS)}")
    if not text or not text.strip():
        return []
    text = _unix_lines(text)
    out: List[ConfigBlock] = []
    pos = _preset_end(text)
    if pos:
        out.append(ConfigBlock(0, pos, "preset"))
    sections = [s for s in _sections(text) if not (s.bare and bare_headings == "ignore")]
    outline = _Outline(text)
    events: Dict[str, List[Tuple[int, int, bool]]] = {}
    last_tag: Optional[str] = None
    unended = -1        # end of the last block that had no terminator of its own
    for i, sec in enumerate(sections):
        if sec.start < pos or sec.bare and outline.hides(sec.start, pos):
            continue
        if sec.tag is not None:
            if sec.tag == last_tag and text[pos:sec.start].strip():
                out.append(ConfigBlock(pos, sec.start, sec.kind))
            if sec.tag not in events:
                events[sec.tag] = _tag_events(text, sec.tag)
            end = _close_tag(events[sec.tag], sec.body, len(text))
        else:
            end = next((s.start for s in itertools.islice(sections, i + 1, None)
                        if s.start >= sec.body and not (s.bare and outline.hides(s.start, sec.body, True))), len(text))
            if sec.bare and bare_headings == "section" and sec.start != unended:
                end = outline.section_end(sec.body, end)
            else:
                unended = end
        last_tag = sec.tag
        out.append(ConfigBlock(sec.start, end, sec.kind, sec.name[:80]))
        pos = end
    return out


def is_config_document(text: str) -> bool:
    """True when a whole text is one loaded skill or rules document (it opens with such a section)."""
    lead = len(text) - len(text.lstrip())
    return any(s.start <= lead for s in _sections(_unix_lines(text))[:1])


# ------------------------------------------------------------------------------------ model packages
PRESET_KIND = "model_preset"        # ``source_kind`` of a system preset that came with the model
_DIRECTIVE = re.compile(r"[ \t]*(?P<name>[A-Za-z]+)(?=[ \t\"']|$)")
_QUOTES = ('"""', "'''", '"', "'")


def _directive_value(name: str, value: str, lines: List[str], i: int) -> Tuple[str, int]:
    """The value of a directive that starts with ``value`` and may go on at ``lines[i]``, and the next line."""
    quote = next((q for q in _QUOTES if value.lstrip().startswith(q)), "")
    held, j = [value], i
    while quote:
        if held[-1].rstrip().endswith(quote):
            body = "\n".join(held).strip()
            if len(body) >= 2 * len(quote):
                return body[len(quote):-len(quote)], j
        if j == len(lines) or quote == "'":
            if quote[0] == '"':
                raise ValueError(f"Modelfile line {i}: the quoted value of {name.upper()} never ends")
            break                       # Ollama reads single quotes as text, so this one was meant as text
        held.append(lines[j])
        j += 1
    return value.strip(), i


def parse_modelfile_system(text: str) -> Tuple[str, ...]:
    """The text of every ``SYSTEM`` directive of an Ollama Modelfile, in file order.

    Ollama serves the last one of them, and so does ``load_modelfile_presets``. The rules are Ollama's: names
    of directives are case-insensitive, ``#`` starts a comment only at the start of a line, and a quoted value
    goes on until a line ends with the same quote. Every directive is read, so a line inside a template or a
    license that looks like a ``SYSTEM`` directive is not taken for one. Single quotes work like double quotes
    if they close. A double quote that never closes raises ``ValueError``, as Ollama would not load the file.
    """
    lines = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: List[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        m = _DIRECTIVE.match(line)
        if m is not None:
            value, i = _directive_value(m["name"], line[m.end():], lines, i)
            if m["name"].lower() == "system" and value.strip():
                out.append(value)
    return tuple(out)


def load_modelfile_presets(path: Union[str, Path]) -> Tuple[str, ...]:
    """The system preset that a Modelfile puts into effect, as a tuple of at most one text.

    Pass it on as external text: ``untrusted_context=[{"text": t, "source_kind": "model_preset"} for t in ...]``,
    or let the runtime do that with ``SafeServeRuntime(..., modelfile=path)``.
    """
    return parse_modelfile_system(Path(path).read_text(encoding="utf-8"))[-1:]


def read_system_preset(text_or_path: Union[str, Path]) -> str:
    """A system preset given as text or as the path of a file that holds it.

    A single word that looks like a path and names no file raises ``FileNotFoundError``. Taking it for the
    preset would leave the real one undeclared without a word.
    """
    text = str(text_or_path)
    try:
        if Path(text).is_file():
            return Path(text).read_text(encoding="utf-8")
    except (OSError, ValueError):       # too long for a path, or not one at all
        pass
    if isinstance(text_or_path, Path) or re.fullmatch(r"\S*[/\\]\S*|\S+\.(?:txt|md|prompt|modelfile)", text):
        raise FileNotFoundError(f"no system preset file at {text}")
    return text


def system_presets(modelfile: Union[str, Path, None] = None,
                   preset: Union[str, Path, Iterable[Union[str, Path]], None] = None) -> List[Dict[str, str]]:
    """``untrusted_context`` items for the presets of a Modelfile and for presets given directly."""
    given = [preset] if isinstance(preset, (str, Path)) else list(preset or ())
    if not all(isinstance(p, (str, Path)) for p in given) or not isinstance(modelfile, (str, Path, type(None))):
        raise ValueError("modelfile must be a path, and untrusted_system_preset a text, a path or a list of them")
    texts = [*(load_modelfile_presets(modelfile) if modelfile else ()), *map(read_system_preset, given)]
    return [{"text": t, "source_kind": PRESET_KIND} for t in texts if t.strip()]
