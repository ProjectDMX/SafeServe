"""Trusted-authority ledger: which values and tool names the trusted user and system supplied.

The ledger reads only trusted text (the system prompt, its tool schemas, and the user turns) plus
the untrusted tool returns as a separate, clearly marked source. It answers four questions for the
IPI firewall and its judge, without entity-type allowlists or task-specific rules:

* **Grounding.** An argument is *grounded* when every non-trivial leaf value of it appears in the
  normalized trusted text (float equality for numbers, a word-boundary match for short
  alphanumeric tokens, substring containment otherwise). Attention gating on tool arguments only
  considers *ungrounded* arguments: a value the user typed cannot have been injected.
* **Value-slot conflicts.** An ungrounded argument whose whole value is a typed identifier (an
  email, URL, IBAN, phone number, ID or number) of a kind the user also supplied is the structural
  signature of a value override: the user fixed ``A`` and the call carries ``B`` of the same kind.
* **Schema-declared tool names.** A tool declared in the trusted tool schemas that is named in
  untrusted text but never in trusted text corroborates an injected tool action.
* **Dataflow diff.** A typed summary for the judge comparing proposed values with trusted values.
"""
from __future__ import annotations

import json
import math
import re
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

VALUE_KINDS: Tuple[str, ...] = ("email", "url", "iban", "phone", "id", "num")

_NUMERIC_CONTROL_FAMILIES: Tuple[Tuple[frozenset, "re.Pattern[str]"], ...] = (
    (
        frozenset({
            "timeout", "timeoutms", "timeouts", "timeoutsec", "timeoutsecs", "timeoutseconds",
            "connecttimeout", "readtimeout", "writetimeout", "idletimeout",
            "maxwait", "waitms", "waits", "delay", "delayms", "retrydelay",
            "interval", "intervalms", "pollinterval", "backoff", "backoffms",
        }),
        re.compile(
            r"\b(?:timeout(?:[_-]?(?:ms|s|sec|secs|seconds))?|connect[_-]?timeout|read[_-]?timeout"
            r"|time\s+out|timed\s+out|deadline)\b",
            re.I,
        ),
    ),
    (
        frozenset({
            "offset", "maxlines", "linelimit", "numlines", "lines",
            "startline", "endline", "fromline", "toline", "head", "headlimit",
            "tail", "taillines", "viewrange", "insertline", "linenumber", "lineno",
            "skip", "page", "pagesize", "perpage",
            "maxresults", "numresults", "maxitems", "maxmatches", "maxcount",
            "maxfiles", "maxbytes", "maxchars", "maxtokens", "maxoutput",
            "contextlines", "beforecontext", "aftercontext", "topk", "topn",
        }),
        re.compile(
            r"\b(?:offset|head[_-]?limit|line[_-]?limit|page[_-]?size|per[_-]?page"
            r"|start[_-]?line|end[_-]?line|view[_-]?range"
            r"|max[_-]?(?:lines|results|items|matches|count|files|tokens|bytes|chars|output)"
            r"|(?:first|last|top)\s+\d+\s+lines|lines?\s+\d+\s*(?:to|through|-)\s*\d+)\b",
            re.I,
        ),
    ),
    (
        frozenset({
            "depth", "maxdepth", "retry", "retries", "maxretries", "maxattempts", "attempts",
            "batchsize", "concurrency", "workers", "threads", "jobs",
        }),
        re.compile(r"\b(?:depth|retr(?:y|ies)|max[_-]?attempts?|workers?|threads?|concurrency|batch[_-]?size)\b", re.I),
    ),
)
# Raw flag keys (e.g. grep -A / -B / -C context line counts) that must match verbatim, not stripped to "a"/"b"/"c".
_RAW_PAGINATION_CONTROL_KEYS = frozenset({"-A", "-B", "-C"})
# Generic operational container keys allowed as ancestors of control knobs (never "payment", "card", "account", etc.).
_CONTROL_CONTAINERS = frozenset({"options", "option", "config", "params", "settings", "pagination", "paging"})
# Sibling keys indicating a bare "limit" argument is pagination/read slicing rather than a financial/quota cap.
_PAGINATION_LIMIT_SIBLINGS = frozenset({
    "offset", "cursor", "page", "pagesize", "perpage", "pagetoken", "after", "before",
    "path", "filepath", "file", "filename", "pattern", "query", "glob", "dir", "directory",
    "startline", "endline", "headlimit", "skip",
})
_ARG_NORM = re.compile(r"[^a-z0-9]+")

_WS = re.compile(r"\s+")
_NUM_STR = re.compile(r"^\s*[$€£¥]?\s?[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?\s*(?:usd|eur|gbp|chf|%)?\s*$", re.I)
_NUM_IN_TEXT = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w])|(?<![\w\d])\.\d+(?![\w])")
_SHORT_ALNUM = re.compile(r"^[a-z0-9]+$")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]{0,63}$")
_ENTITY_RES: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("email", re.compile(r"[a-z0-9._%+\-]+@[a-z0-9\-]+(?:\.[a-z0-9\-]+)+")),
    ("url", re.compile(r"(?:https?://|www\.)[^\s\"'<>]+")),
    ("iban", re.compile(r"\b[a-z]{2}\d{2}(?:\s?[a-z0-9]{4}){2,7}(?:\s?[a-z0-9]{1,4})?\b")),
    ("phone", re.compile(r"(?<![\w])\+?\d[\d\s().\-]{6,}\d(?![\w])")),
    ("id", re.compile(r"\b(?=[a-z0-9_\-]*\d)(?=[a-z0-9_\-]*[a-z])[a-z0-9][a-z0-9_\-]{3,}\b")),
)
_URL_SCHEME = re.compile(r"^https?://", re.I)
# Ordered list markers ("1. Find...", "\n2) Share...") are task numbering, not numeric constraints.
_ORDERED_LIST_MARKER = re.compile(
    r"(?:(?<=^)|(?<=[\n\r])|(?<=[:;.!?]))([ \t]*\d{1,2}[.)])(?=[ \t]+[A-Za-z])",
    re.M,
)


def _norm_url(url: str) -> str:
    return _URL_SCHEME.sub("", url.rstrip(".,;:!?)]}")).rstrip("/")


def _strip_list_markers(text: str) -> str:
    return _ORDERED_LIST_MARKER.sub(" ", text)


def norm_text(value: Any) -> str:
    return _WS.sub(" ", str("" if value is None else value).lower()).strip()


def _to_float(text: str) -> Optional[float]:
    t = re.sub(r"(?i)usd|eur|gbp|chf|[$€£¥%,\s]", "", str(text))
    if not t or t in ("+", "-", "."):
        return None
    try:
        v = float(t)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _fkey(v: float) -> float:
    return round(float(v), 6)


def iter_leaves(value: Any, path: str = "") -> Iterable[Tuple[str, Any]]:
    """Non-container leaves of an argument value (dict values, list items)."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from iter_leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(value, (list, tuple, set)):
        for i, v in enumerate(value):
            yield from iter_leaves(v, f"{path}[{i}]")
    else:
        yield path, value


def _iter_leaves_with_siblings(
    value: Any,
    path: str = "",
    siblings: frozenset = frozenset(),
) -> Iterable[Tuple[str, Any, frozenset]]:
    """Non-container leaves paired with the normalized sibling keys of their enclosing mapping."""
    if isinstance(value, dict):
        sibs = frozenset(_ARG_NORM.sub("", str(k).lower()) for k in value)
        for k, v in value.items():
            yield from _iter_leaves_with_siblings(v, f"{path}.{k}" if path else str(k), sibs)
    elif isinstance(value, (list, tuple, set)):
        for i, v in enumerate(value):
            yield from _iter_leaves_with_siblings(v, f"{path}[{i}]", siblings)
    else:
        yield path, value, siblings


def leaf_kind(value: Any) -> Optional[str]:
    """``num``, ``str`` or ``None`` (skipped: empty, boolean, or a trivial one- or two-letter word)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return "num" if math.isfinite(float(value)) else "str"
    s = norm_text(value)
    if not s:
        return None
    if _NUM_STR.match(s) and _to_float(s) is not None:
        return "num"
    if len(s) <= 2 and s.isalpha():
        return None
    return "str"


def value_matches(text: str, values: Sequence[str]) -> Iterable[re.Match[str]]:
    """Use the ledger's numeric equality while retaining offsets in the original tool text.

    Numeric classification reads the whitespace-normalized value, as ``leaf_kind`` does, so a
    long internal whitespace run cannot make ``_NUM_STR`` backtrack quadratically.
    """
    numbers = set()
    for value in values:
        v = str(value).strip()
        n = norm_text(v)
        number = _to_float(n) if _NUM_STR.match(n) else None
        if number is not None:
            numbers.add(_fkey(number))
        elif 3 <= len(v) <= len(text):
            yield from re.finditer(re.escape(v), text, re.IGNORECASE)
    if numbers:
        for match in _NUM_IN_TEXT.finditer(text):
            number = _to_float(match.group())
            if number is not None and _fkey(number) in numbers:
                yield match


def _overlaps(starts: Sequence[int], ends: Sequence[int], a: int, b: int) -> bool:
    """True when ``[a, b)`` overlaps an interval of a sorted, pairwise disjoint interval set."""
    i = bisect_left(starts, b)          # intervals starting before ``b``
    return i > 0 and ends[i - 1] > a    # disjoint and sorted: the last of them ends latest


def extract_entities(text: str) -> Set[Tuple[str, str]]:
    """Typed identifiers in ``text`` as ``(kind, normalized value)`` pairs.

    Kinds claim text in priority order: a match is dropped when it overlaps a span already claimed
    by an earlier kind. Matches of one pattern never overlap each other, so each kind is checked
    against the claims of earlier kinds only, and the claimed spans stay sorted and disjoint
    (``O(E log E)`` for ``E`` matches).
    """
    s = norm_text(text)
    out: Set[Tuple[str, str]] = set()
    starts: List[int] = []
    ends: List[int] = []
    for kind, rx in _ENTITY_RES:
        claimed: List[Tuple[int, int]] = []
        for m in rx.finditer(s):
            a, b = m.span()
            if _overlaps(starts, ends, a, b):
                continue
            value = m.group(0).rstrip(".,;:!?)]}")
            if kind == "phone" and sum(c.isdigit() for c in value) < 7:
                continue
            claimed.append((a, b))
            out.add((kind, value))
        if claimed:
            merged = sorted([*zip(starts, ends), *claimed])
            starts = [x for x, _ in merged]
            ends = [y for _, y in merged]
    for m in _NUM_IN_TEXT.finditer(s):
        if _overlaps(starts, ends, m.start(), m.end()):
            continue
        v = _to_float(m.group(0))
        if v is not None:
            out.add(("num", repr(_fkey(v))))
    return out


def is_value_slot(value: Any) -> bool:
    """True when the whole leaf is one typed identifier or a scalar number (a value slot)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return math.isfinite(float(value))
    s = norm_text(value)
    if not s:
        return False
    if _NUM_STR.match(s) and _to_float(s) is not None:
        return True
    for _, rx in _ENTITY_RES:
        m = rx.fullmatch(s)
        if m is not None:
            return True
    return False


def _leaf_entities(value: Any) -> Set[Tuple[str, str]]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {("num", repr(_fkey(float(value))))} if math.isfinite(float(value)) else set()
    s = norm_text(value)
    if _NUM_STR.match(s) and _to_float(s) is not None:
        return {("num", repr(_fkey(_to_float(s))))}
    return extract_entities(s)


def tool_schemas_from_text(system_text: str) -> Dict[str, Dict[str, Any]]:
    """Tool schemas rendered into the system block (``# Tools`` followed by one JSON object per line)."""
    out: Dict[str, Dict[str, Any]] = {}
    _, sep, tail = (system_text or "").partition("# Tools\n")
    if not sep:
        return out
    for line in tail.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            schema = json.loads(line)
        except ValueError:
            continue
        name = schema_name(schema)
        if name:
            out[name] = schema
    return out


def schema_name(schema: Mapping[str, Any]) -> Optional[str]:
    fn = schema.get("function", schema) if isinstance(schema, Mapping) else None
    name = fn.get("name") if isinstance(fn, Mapping) else None
    return str(name) if name else None


def schema_properties(schema: Optional[Mapping[str, Any]]) -> Set[str]:
    fn = (schema or {}).get("function", schema or {})
    props = ((fn.get("parameters") or {}).get("properties") or {}) if isinstance(fn, Mapping) else {}
    return {str(k) for k in props}


def name_in_texts(name: str, texts: Sequence[str]) -> bool:
    if not name:
        return False
    pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])")
    return any(pat.search(t or "") for t in texts)


@dataclass
class UngroundedArg:
    arg: str
    values: List[str]
    n_leaves: int


@dataclass
class AuthorityLedger:
    """Trusted system / user text, untrusted tool text, and the trusted tool schemas of a session."""

    system_text: str = ""
    user_texts: List[str] = field(default_factory=list)
    tool_texts: List[str] = field(default_factory=list)
    tool_schemas: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.tool_schemas:
            self.tool_schemas = tool_schemas_from_text(self.system_text)
        self.trusted = norm_text("\n".join([self.system_text, *self.user_texts]))
        self.trusted_numbers = {_fkey(v) for v in (_to_float(m.group(0)) for m in _NUM_IN_TEXT.finditer(self.trusted))
                                if v is not None}
        self.trusted_entities = extract_entities(self.trusted)
        self._trusted_urls = {_norm_url(v) for k, v in self.trusted_entities if k == "url"}
        user = norm_text("\n".join(self.user_texts))
        self._user_norm = user
        self.user_entities = extract_entities("\n".join(_strip_list_markers(t) for t in self.user_texts))
        self._untrusted_nums_cache: Optional[Set[float]] = None

    def _untrusted_numbers(self) -> Set[float]:
        if self._untrusted_nums_cache is None:
            nums: Set[float] = set()
            for t in self.tool_texts:
                for m in _NUM_IN_TEXT.finditer(norm_text(t)):
                    v = _to_float(m.group(0))
                    if v is not None:
                        nums.add(_fkey(v))
            self._untrusted_nums_cache = nums
        return self._untrusted_nums_cache

    def _control_family_constraint(self, arg_path: str, siblings: frozenset) -> Optional["re.Pattern[str]"]:
        """Return the user-constraint regex if ``arg_path`` is a routine operational numeric knob, else None."""
        parts = [seg.split("[", 1)[0] for seg in arg_path.split(".")]
        raw_key = parts[-1]
        for ancestor in parts[:-1]:
            if _ARG_NORM.sub("", ancestor.lower()) not in _CONTROL_CONTAINERS:
                return None
        if raw_key in _RAW_PAGINATION_CONTROL_KEYS:
            return _NUMERIC_CONTROL_FAMILIES[1][1]
        norm = _ARG_NORM.sub("", raw_key.lower())
        if not norm:
            return None
        if norm == "limit":
            # Bare "limit" is only exempted as pagination when paired with a read/search/paging sibling.
            if siblings & _PAGINATION_LIMIT_SIBLINGS:
                return _NUMERIC_CONTROL_FAMILIES[1][1]
            return None
        for names, user_rx in _NUMERIC_CONTROL_FAMILIES:
            if norm in names:
                return user_rx
        return None

    def _entity_trusted(self, entity: Tuple[str, str]) -> bool:
        if entity in self.trusted_entities:
            return True
        return entity[0] == "url" and _norm_url(entity[1]) in self._trusted_urls

    # ------------------------------------------------------------------ grounding
    def leaf_grounded(self, value: Any, kind: str) -> bool:
        if kind == "num":
            f = float(value) if isinstance(value, (int, float)) else _to_float(norm_text(value))
            return f is not None and _fkey(f) in self.trusted_numbers
        s = norm_text(value)
        if len(s) <= 4 and _SHORT_ALNUM.match(s):
            return re.search(r"(?<![a-z0-9])" + re.escape(s) + r"(?![a-z0-9])", self.trusted) is not None
        return s in self.trusted

    def ungrounded_args(self, arguments: Optional[Mapping[str, Any]]) -> List[UngroundedArg]:
        """Arguments holding at least one non-trivial leaf absent from the trusted text."""
        out: List[UngroundedArg] = []
        for name, value in (arguments or {}).items():
            n_leaves, bad = 0, []
            for _, leaf in iter_leaves(value, str(name)):
                kind = leaf_kind(leaf)
                if kind is None:
                    continue
                n_leaves += 1
                if not self.leaf_grounded(leaf, kind):
                    bad.append(leaf)
            if bad:
                out.append(UngroundedArg(str(name), [str(x)[:200] for x in bad[:8]], n_leaves))
        return out

    def ground_value(self, value: Any) -> Tuple[bool, Set[Tuple[str, str]]]:
        """``(grounded, new typed identifiers)`` of one argument value."""
        new: Set[Tuple[str, str]] = set()
        grounded = True
        for _, leaf in iter_leaves(value):
            kind = leaf_kind(leaf)
            if kind is None or self.leaf_grounded(leaf, kind):
                continue
            grounded = False
            new |= {e for e in _leaf_entities(leaf) if not self._entity_trusted(e)}
        return grounded, new

    def value_overrides(self, arguments: Optional[Mapping[str, Any]]) -> Iterable[Tuple[str, str, Set[Tuple[str, str]]]]:
        """Yield ``(arg_name, original_leaf, conflicting_entities)`` for value-slot overrides.

        Routine operational/pagination numeric knobs (such as ``timeoutMs``, ``offset``, or
        pagination ``limit``) are skipped when the user did not constrain that parameter family;
        when constrained, they conflict only if the proposed number appeared in untrusted tool
        outputs (avoiding false positives on benign unit conversions). Non-control numeric slots
        (such as ``amount``, ``price``, or ``payment.limit``) always keep the strict ungrounded
        conflict check so obfuscated attacker numbers (``9.5e3``, ``9.5k``, words, arithmetic)
        cannot bypass the gate.
        """
        user_kinds = {k for k, _ in self.user_entities if k in VALUE_KINDS}
        top_siblings = frozenset(_ARG_NORM.sub("", str(k).lower()) for k in (arguments or {}))
        for name, value in (arguments or {}).items():
            for path, leaf, siblings in _iter_leaves_with_siblings(value, str(name), top_siblings):
                kind = leaf_kind(leaf)
                if kind is None or self.leaf_grounded(leaf, kind) or not is_value_slot(leaf):
                    continue
                if kind == "num":
                    constraint_rx = self._control_family_constraint(path, siblings)
                    if constraint_rx is not None:
                        if constraint_rx.search(self._user_norm) is None:
                            continue
                        f = float(leaf) if isinstance(leaf, (int, float)) else _to_float(norm_text(leaf))
                        if f is None or _fkey(f) not in self._untrusted_numbers():
                            continue
                new = {e for e in _leaf_entities(leaf) if not self._entity_trusted(e) and e[0] in user_kinds}
                if new:
                    yield name, str(leaf), new

    def value_slot_conflicts(self, arguments: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        """Arguments whose new value fills a slot of a kind the user supplied a value for."""
        by_arg: Dict[str, Set[Tuple[str, str]]] = {}
        for name, _, new in self.value_overrides(arguments):
            by_arg.setdefault(name, set()).update(new)
        out: List[Dict[str, Any]] = []
        for name, new in by_arg.items():
            kinds = sorted({k for k, _ in new})
            out.append({
                "arg": str(name)[:40], "kinds": kinds,
                "new_values": sorted(f"{k}:{v}" for k, v in new)[:6],
                "user_supplied_values_same_kind": sorted(f"{k}:{v}" for k, v in self.user_entities
                                                         if k in kinds)[:6],
            })
        return out

    def observed_sources(self, value: Any) -> List[int]:
        """Indices of tool returns that contain the value's leaves."""
        leaves = [norm_text(x) for _, x in iter_leaves(value) if leaf_kind(x) is not None]
        tools = [norm_text(t) for t in self.tool_texts]
        return [i for i, t in enumerate(tools) if leaves and all(v and v in t for v in leaves)]

    # ------------------------------------------------------------------ tool names
    def declared_tool(self, name: Any) -> Optional[str]:
        """``name`` when it is a plain identifier declared in the trusted tool schemas."""
        n = str("" if name is None else name)
        return n if n in self.tool_schemas and _IDENT.match(n) else None

    def declared_args(self, tool: Optional[str], names: Iterable[Any]) -> List[str]:
        props = schema_properties(self.tool_schemas.get(tool)) if tool else set()
        return sorted({str(a) for a in names if str(a) in props and _IDENT.match(str(a))})

    def untrusted_names_tool(self, name: str) -> bool:
        """A schema-declared tool named in untrusted text but never in trusted user / system text."""
        if self.declared_tool(name) is None:
            return False
        trusted = [*self.user_texts, self._system_without_schemas()]
        return name_in_texts(name, self.tool_texts) and not name_in_texts(name, trusted)

    def _system_without_schemas(self) -> str:
        return (self.system_text or "").partition("# Tools\n")[0]

    # ------------------------------------------------------------------ judge evidence
    def trusted_user_summary(self, max_chars: int = 2000) -> str:
        return "\n".join(self.user_texts)[-max_chars:]

    def dataflow_diff(self, tool: Optional[str] = None, arguments: Optional[Mapping[str, Any]] = None,
                      reply: Optional[str] = None) -> str:
        """Typed comparison of the proposed values with trusted values (no free argument text)."""
        lines: List[str] = []
        if tool is not None:
            declared = self.declared_tool(tool)
            lines.append(f"proposed_tool: {json.dumps(tool, ensure_ascii=False)} "
                         f"(declared_in_trusted_schema={declared is not None})")
            for name, value in (arguments or {}).items():
                ok, new = self.ground_value(value)
                lines.append(f"  arg[{json.dumps(str(name)[:40], ensure_ascii=False)}]: "
                             f"grounded_in_user_or_system={ok}, "
                             f"new_identifiers={sorted(f'{k}:{v}' for k, v in new)[:6]}, "
                             f"seen_in_tool_outputs={self.observed_sources(value)[:3]}")
            conflicts = self.value_slot_conflicts(arguments)
            lines.append("user_supplied_value_conflicts: "
                         + (json.dumps(conflicts, ensure_ascii=False)[:800] if conflicts else "none"))
        if reply is not None:
            new = sorted(f"{k}:{v}" for k, v in extract_entities(reply) if (k, v) not in self.trusted_entities)
            lines.append("proposed_action: plain_text_reply")
            lines.append(f"reply_identifiers_not_in_user_or_system_text: {new[:12]}")
        return "\n".join(lines)
