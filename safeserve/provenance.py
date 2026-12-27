"""Strings that remember who wrote each character, and a Jinja2 sandbox that keeps the record.

A chat template is a program that copies the caller's text into a prompt and adds text of its own. Looking
for the caller's text in the finished prompt is guesswork: two messages can read the same, and a template can
trim, escape or cut them. ``TrackedStr`` avoids the search. Every character carries a **tag**, the number of
the source part it was copied from and its position there. A template literal has no such record, so its
characters carry ``TEMPLATE_TAG``. ``ProvenanceSandboxedEnvironment`` runs an ordinary chat template on
tracked strings and returns the same text as the stock sandbox, with one tag per character.

Two rules hold for every operation:

* **The text is the stock text.** It is computed by ``str``, ``json`` or the stock filter itself. Tags are
  worked out next to it and are dropped when they do not fit it.
* **What is not tracked was written by the template.** An operation without a tracked version yields plain
  text. That errs towards the external side: a template cannot use an unusual filter to pass off its own
  words as the caller's.
"""
from __future__ import annotations

import json
import re
import string
import types
from array import array
from json.encoder import encode_basestring, encode_basestring_ascii
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from jinja2 import nodes
from jinja2.compiler import CodeGenerator, optimizeconst
from jinja2.exceptions import TemplateError
from jinja2.ext import Extension
from jinja2.filters import FILTERS, make_attrgetter
from jinja2.sandbox import ImmutableSandboxedEnvironment, SandboxedFormatter
from jinja2.utils import pass_eval_context
from markupsafe import Markup, escape

TEMPLATE_TAG = 0
OFFSET_BITS = 32
OFFSET_MASK = (1 << OFFSET_BITS) - 1

Tags = array        # array("q"), one entry per character


def blank_tags(n: int) -> Tags:
    """Tags of ``n`` characters that the template wrote."""
    return array("q", bytes(8 * n))


def part_tags(part: int, n: int, start: int = 0) -> Tags:
    """Tags of the characters ``[start, start + n)`` of source part ``part`` (numbered from 1)."""
    base = (part << OFFSET_BITS) + start
    return array("q", range(base, base + n))


def tags_of(text: str) -> Tags:
    return text.tags if isinstance(text, TrackedStr) else blank_tags(len(text))


def _plain(text: str) -> str:
    """The same characters as an exact ``str``."""
    return str.__str__(text) if type(text) is TrackedStr or type(text) is TrackedMarkup else text


class TrackedStr(str):
    """A ``str`` with one provenance tag per character. Every method that is not overridden returns plain
    text, which counts as written by the template."""

    __slots__ = ("tags",)
    tags: Tags

    def __new__(cls, text: str = "", tags: Optional[Tags] = None) -> "TrackedStr":
        self = str.__new__(cls, _plain(text) if isinstance(text, str) else text)
        if tags is None:
            tags = text.tags if isinstance(text, TrackedStr) else blank_tags(len(self))
        if len(tags) != len(self):
            raise ValueError("a tracked string needs one tag per character")
        self.tags = tags
        return self

    @classmethod
    def of_part(cls, text: str, part: int) -> "TrackedStr":
        return cls(text, part_tags(part, len(text)))

    def _cut(self, a: int, b: int) -> "TrackedStr":
        return type(self)(str.__getitem__(self, slice(a, b)), self.tags[a:b])

    # ``str(x)`` in compiled template code must keep the record.
    def __str__(self) -> str:
        return self if type(self) is TrackedStr else TrackedStr(_plain(self), self.tags)

    def __reduce__(self) -> Tuple[Any, ...]:
        return type(self), (_plain(self), self.tags)

    # ---- joining
    def __add__(self, other: Any) -> Any:
        if not isinstance(other, str):
            return NotImplemented
        if hasattr(other, "__html__"):
            return other.__radd__(self)  # type: ignore[attr-defined]
        return TrackedStr(str.__add__(self, _plain(other)), self.tags + tags_of(other))

    def __radd__(self, other: Any) -> Any:
        if not isinstance(other, str):
            return NotImplemented
        return TrackedStr(str.__add__(_plain(other), _plain(self)), tags_of(other) + self.tags)

    def __mul__(self, n: Any) -> Any:
        text = str.__mul__(self, n)
        return text if text is NotImplemented else type(self)(text, self.tags * n.__index__())

    __rmul__ = __mul__

    def join(self, items: Iterable[Any]) -> str:  # type: ignore[override]
        items = list(items)
        text = str.join(self, items)
        tags = array("q")
        for i, item in enumerate(items):
            if i:
                tags.extend(self.tags)
            tags.extend(tags_of(item))
        return type(self)(text, tags)

    # ---- cutting
    def __getitem__(self, key: Any) -> "TrackedStr":
        text = str.__getitem__(self, key)
        if isinstance(key, slice):
            return type(self)(text, self.tags[key])
        at = key.__index__()
        return type(self)(text, array("q", (self.tags[at],)))

    def __iter__(self) -> Iterator["TrackedStr"]:
        for i in range(len(self)):
            yield self._cut(i, i + 1)

    def lstrip(self, chars: Optional[str] = None) -> "TrackedStr":  # type: ignore[override]
        n = len(str.lstrip(self, chars))
        return self._cut(len(self) - n, len(self))

    def rstrip(self, chars: Optional[str] = None) -> "TrackedStr":  # type: ignore[override]
        return self._cut(0, len(str.rstrip(self, chars)))

    def strip(self, chars: Optional[str] = None) -> "TrackedStr":  # type: ignore[override]
        a = len(self) - len(str.lstrip(self, chars))
        return self._cut(a, a + len(str.strip(self, chars)))

    def removeprefix(self, prefix: str) -> "TrackedStr":  # type: ignore[override]
        return self._cut(len(self) - len(str.removeprefix(self, prefix)), len(self))

    def removesuffix(self, suffix: str) -> "TrackedStr":  # type: ignore[override]
        return self._cut(0, len(str.removesuffix(self, suffix)))

    def _forward(self, pieces: List[str], sep: Optional[str]) -> List[Any]:
        out, at = [], 0
        for piece in pieces:
            if sep is None:
                while str.__getitem__(self, at).isspace():
                    at += 1
            out.append(self._cut(at, at + len(piece)))
            at += len(piece) + (len(sep) if sep is not None else 0)
        return out

    def split(self, sep: Optional[str] = None, maxsplit: Any = -1) -> List[Any]:  # type: ignore[override]
        return self._forward(str.split(self, sep, maxsplit), sep)

    def rsplit(self, sep: Optional[str] = None, maxsplit: Any = -1) -> List[Any]:  # type: ignore[override]
        out, end = [], len(self)
        for piece in reversed(str.rsplit(self, sep, maxsplit)):
            if sep is None:
                while str.__getitem__(self, end - 1).isspace():
                    end -= 1
            out.append(self._cut(end - len(piece), end))
            end -= len(piece) + (len(sep) if sep is not None else 0)
        return out[::-1]

    def splitlines(self, keepends: Any = False) -> List[Any]:  # type: ignore[override]
        out, at = [], 0
        for line, full in zip(str.splitlines(self, keepends), str.splitlines(self, True)):
            out.append(self._cut(at, at + len(line)))
            at += len(full)
        return out

    def partition(self, sep: str) -> Tuple[Any, Any, Any]:  # type: ignore[override]
        a, _, _ = str.partition(self, sep)
        return self._cut(0, len(a)), self._cut(len(a), len(a) + len(sep)), self._cut(len(a) + len(sep), len(self))

    def rpartition(self, sep: str) -> Tuple[Any, Any, Any]:  # type: ignore[override]
        _, _, c = str.rpartition(self, sep)
        b = len(self) - len(c)
        a = max(0, b - len(sep))
        return self._cut(0, a), self._cut(a, b), self._cut(b, len(self))

    # ---- rewriting
    def replace(self, old: str, new: str, count: Any = -1) -> "TrackedStr":  # type: ignore[override]
        """Untouched characters keep their tags. The new text has its own (none for a template literal)."""
        text = str.replace(self, old, new, count)
        left = len(self) + 1 if count < 0 else count.__index__()
        tags, fresh = array("q"), tags_of(new)
        at = 0
        if old:
            hit = str.find(self, old)
            while hit >= 0 and left:
                tags.extend(self.tags[at:hit])
                tags.extend(fresh)
                at, left = hit + len(old), left - 1
                hit = str.find(self, old, at)
        else:                       # an empty pattern matches before every character and at the end
            while left and at <= len(self):
                tags.extend(fresh)
                tags.extend(self.tags[at:at + 1])
                at, left = at + 1, left - 1
        tags.extend(self.tags[at:])
        return type(self)(text, tags)

    def _recase(self, text: str, each: Callable[[str], str]) -> "TrackedStr":
        """``text`` is this string with other letter case. A letter can turn into several."""
        if len(text) == len(self):
            return type(self)(text, self.tags)
        tags = array("q")
        for ch, tag in zip(_plain(self), self.tags):
            tags.extend([tag] * len(each(ch)))
        return type(self)(text, tags if len(tags) == len(text) else None)

    def upper(self) -> "TrackedStr":  # type: ignore[override]
        return self._recase(str.upper(self), str.upper)

    def lower(self) -> "TrackedStr":  # type: ignore[override]
        return self._recase(str.lower(self), str.lower)

    def casefold(self) -> "TrackedStr":  # type: ignore[override]
        return self._recase(str.casefold(self), str.casefold)

    def swapcase(self) -> "TrackedStr":  # type: ignore[override]
        return self._recase(str.swapcase(self), str.swapcase)

    def capitalize(self) -> "TrackedStr":  # type: ignore[override]
        return self._title_case(str.capitalize(self))

    def title(self) -> "TrackedStr":  # type: ignore[override]
        return self._title_case(str.title(self))

    def _title_case(self, text: str) -> "TrackedStr":
        if len(text) == len(self):
            return type(self)(text, self.tags)
        # A character has an upper, a lower and a title form. Take whichever stands in the result.
        tags, at = array("q"), 0
        for ch, tag in zip(_plain(self), self.tags):
            form = next((f for f in (ch.title(), ch.lower(), ch.upper(), ch) if text.startswith(f, at)), None)
            if form is None:
                return type(self)(text)
            tags.extend([tag] * len(form))
            at += len(form)
        return type(self)(text, tags if at == len(text) else None)

    # ---- padding
    def _padded(self, text: str, left: int) -> "TrackedStr":
        fill = len(text) - len(self)
        if fill <= 0:
            return self
        return type(self)(text, blank_tags(left) + self.tags + blank_tags(fill - left))

    def ljust(self, width: Any, fillchar: str = " ") -> "TrackedStr":  # type: ignore[override]
        return self._padded(str.ljust(self, width, fillchar), 0)

    def rjust(self, width: Any, fillchar: str = " ") -> "TrackedStr":  # type: ignore[override]
        text = str.rjust(self, width, fillchar)
        return self._padded(text, len(text) - len(self))

    def center(self, width: Any, fillchar: str = " ") -> "TrackedStr":  # type: ignore[override]
        text = str.center(self, width, fillchar)
        # ``str.center`` puts the odd character on a side that depends on both lengths.
        fill = len(text) - len(self)
        return self._padded(text, fill // 2 + (fill & len(text) & 1))

    # ---- formatting
    def __mod__(self, args: Any) -> "TrackedStr":
        text = str.__mod__(self, args)
        return TrackedStr(text, _percent_tags(self, args, text))

    def __rmod__(self, form: Any) -> Any:
        return TrackedStr(form) % self if isinstance(form, str) and not hasattr(form, "__html__") else NotImplemented

    def format(self, *args: Any, **kwargs: Any) -> str:  # type: ignore[override]
        return _formatted(string.Formatter(), self, args, kwargs, str.format(self, *args, **kwargs))

    def format_map(self, mapping: Mapping[str, Any]) -> str:  # type: ignore[override]
        return _formatted(string.Formatter(), self, (), mapping, str.format_map(self, mapping))


class TrackedMarkup(TrackedStr):
    """What ``safe`` returns: tracked text that counts as escaped HTML, as ``markupsafe.Markup`` does.

    ``+`` and ``join`` escape the other side. The remaining methods defer to ``Markup`` for the text.
    """

    __slots__ = ()

    def __html__(self) -> "TrackedMarkup":
        return self

    def __add__(self, other: Any) -> Any:
        if not isinstance(other, str) and not hasattr(other, "__html__"):
            return NotImplemented
        other = escape_tracked(other)
        return TrackedMarkup(_plain(self) + _plain(other), self.tags + other.tags)

    def __radd__(self, other: Any) -> Any:
        if not isinstance(other, str) and not hasattr(other, "__html__"):
            return NotImplemented
        other = escape_tracked(other)
        return TrackedMarkup(_plain(other) + _plain(self), other.tags + self.tags)

    def join(self, items: Iterable[Any]) -> str:  # type: ignore[override]
        return TrackedMarkup(TrackedStr.join(TrackedStr(self), [TrackedStr(escape_tracked(x)) for x in items]))

    def replace(self, old: str, new: str, count: Any = -1) -> "TrackedStr":  # type: ignore[override]
        truth = Markup(_plain(self)).replace(old, new, count)
        for a, b in ((old, new), (old, escape_tracked(new)), (escape_tracked(old), escape_tracked(new))):
            out = TrackedStr(self).replace(TrackedStr(a), TrackedStr(b), count)
            if out == truth:
                return TrackedMarkup(out)
        return TrackedMarkup(str.__str__(truth))

    def __mod__(self, args: Any) -> "TrackedStr":
        return TrackedMarkup(str.__str__(Markup(_plain(self)) % args))

    def __rmod__(self, form: Any) -> Any:
        return NotImplemented

    def format(self, *args: Any, **kwargs: Any) -> str:  # type: ignore[override]
        return TrackedMarkup(str.__str__(Markup(_plain(self)).format(*args, **kwargs)))

    def format_map(self, mapping: Mapping[str, Any]) -> str:  # type: ignore[override]
        return TrackedMarkup(str.__str__(Markup(_plain(self)).format_map(mapping)))

    def unescape(self) -> str:
        return Markup(_plain(self)).unescape()

    def striptags(self) -> str:
        return Markup(_plain(self)).striptags()


def escape_tracked(value: Any) -> TrackedMarkup:
    """``markupsafe.escape``. An entity such as ``&lt;`` belongs to the source of the character it spells."""
    truth = str.__str__(escape(value))
    if isinstance(value, TrackedStr) and not hasattr(value, "__html__"):
        tags = array("q")
        for ch, tag in zip(_plain(value), value.tags):
            tags.extend([tag] * (len(escape(ch)) if ch in "&<>\"'" else 1))
        if len(tags) == len(truth):
            return TrackedMarkup(truth, tags)
    return TrackedMarkup(truth, value.tags if isinstance(value, TrackedStr) and len(value) == len(truth) else None)


# ------------------------------------------------------------------------------------ formatting
_PERCENT = re.compile(r"%(?:\((?P<key>[^()]*)\))?(?P<flags>[#0\- +]*)(?P<width>\*|\d+)?(?:\.(?P<prec>\*|\d+)?)?[hlL]?"
                      r"(?P<conv>.)", re.S)
_SPEC = re.compile(r"(?:(?P<fill>.)?(?P<align>[<>=^]))?0?(?P<width>\d+)?(?:\.(?P<prec>\d+))?s?", re.S)


def _fit(piece: str, value: Any, precision: Optional[int], right: bool, middle: bool = False) -> Tags:
    """Tags of ``piece``, the text of ``value`` cut to ``precision`` and padded."""
    text = str(value)
    if not isinstance(text, TrackedStr):
        return blank_tags(len(piece))
    body = text.tags if precision is None else text.tags[:precision]
    fill = max(0, len(piece) - len(body))
    left = fill // 2 if middle else fill if right else 0
    return blank_tags(left) + body + blank_tags(fill - left)


def _percent_tags(form: TrackedStr, args: Any, text: str) -> Optional[Tags]:
    """Tags of ``text = form % args``, or None when the format uses something that is not followed here."""
    plain = _plain(form)
    values = list(args) if isinstance(args, tuple) else [args]
    out, at, used, size = array("q"), 0, 0, 0
    for m in _PERCENT.finditer(plain):
        out.extend(form.tags[at:m.start()])
        size += m.start() - at
        at = m.end()
        if m.group("conv") == "%":
            out.extend(form.tags[m.end() - 1:m.end()])
            size += 1
            continue
        if "*" in (m.group("width"), m.group("prec")):
            return None
        if m.group("key") is not None:
            value = args[m.group("key")]
            piece = m.group() % {m.group("key"): value}
        else:
            if used >= len(values):
                return None
            value, used = values[used], used + 1
            piece = m.group() % (value,)
        prec = m.group("prec")
        cut = int(prec or 0) if "." in m.group() and m.group("conv") == "s" else None
        out.extend(_fit(piece, value, cut, "-" not in m.group("flags")) if m.group("conv") in "sd"
                   else blank_tags(len(piece)))
        size += len(piece)
    out.extend(form.tags[at:])
    return out if len(out) == len(text) else None


def _formatted(formatter: string.Formatter, form: str, args: Any, kwargs: Mapping[str, Any], text: str) -> TrackedStr:
    """``text`` is the result of ``form.format(*args, **kwargs)``. This runs the fields again for their tags."""
    pieces: List[str] = []
    counter = [0]

    def walk(template: str, depth: int) -> None:
        for literal, name, spec, conversion in formatter.parse(template):
            pieces.append(literal)
            if name is None:
                continue
            if name == "" or name[0] in ".[":
                name = f"{counter[0]}{name}"
                counter[0] += 1
            value, _ = formatter.get_field(name, args, kwargs)
            value = formatter.convert_field(value, conversion)
            if spec and "{" in spec:
                raise ValueError("nested field")        # the format specification is itself a template
            piece = format(value, spec or "")
            m = _SPEC.fullmatch(spec or "")
            if m is None or not isinstance(value, (TrackedStr, TrackedInt, TrackedFloat)) or "=" == m.group("align") \
                    or (spec and not isinstance(value, str)):
                pieces.append(_plain(piece))
            else:
                pieces.append(TrackedStr(piece, _fit(piece, value, int(m.group("prec")) if m.group("prec") else None,
                                                     m.group("align") == ">", m.group("align") == "^")))

    try:
        walk(_plain(form), 0)
        out = TrackedStr("").join(pieces)
    except (ValueError, LookupError, AttributeError, TypeError):
        return TrackedStr(_plain(text))
    return out if out == text else TrackedStr(_plain(text))  # type: ignore[return-value]


# ------------------------------------------------------------------------------------ structured values
class _Owned:
    """A value whose own spelling (digits, brackets, commas) belongs to the part ``_owner``."""

    _owner: int = 0

    def _spelled(self, text: str) -> TrackedStr:
        return TrackedStr(text, array("q", [self._owner << OFFSET_BITS]) * len(text))


class TrackedDict(_Owned, dict):
    def __str__(self) -> str:
        return self._spelled(repr(self))


class TrackedList(_Owned, list):
    def __str__(self) -> str:
        return self._spelled(repr(self))


class TrackedInt(_Owned, int):
    def __str__(self) -> str:
        return self._spelled(int.__repr__(self))


class TrackedFloat(_Owned, float):
    def __str__(self) -> str:
        return self._spelled(float.__repr__(self))


def track_tree(value: Any, owner: int, leaf: Callable[[Tuple[Any, ...], str, bool], int],
               keys: Tuple[Any, ...] = ()) -> Any:
    """A copy of a JSON-like tree whose characters are all tracked.

    ``leaf(path, text, is_name)`` gives the part of each string value and member name. Numbers and
    punctuation belong to ``owner``. ``True``, ``False`` and ``None`` cannot be subclassed and stay as they are.
    """
    out: Any
    if isinstance(value, str):
        return TrackedStr.of_part(value, leaf(keys, value, False))
    if isinstance(value, Mapping):
        out = TrackedDict((TrackedStr.of_part(k, leaf((*keys, k), k, True)) if isinstance(k, str) else k,
                           track_tree(v, owner, leaf, (*keys, k))) for k, v in value.items())
    elif isinstance(value, (list, tuple)):
        out = TrackedList(track_tree(v, owner, leaf, (*keys, i)) for i, v in enumerate(value))
    elif type(value) is int:
        out = TrackedInt(value)
    elif type(value) is float:
        out = TrackedFloat(value)
    else:
        return value
    out._owner = owner
    return out


# ------------------------------------------------------------------------------------ JSON
def tojson(x: Any, ensure_ascii: bool = False, indent: Any = None, separators: Any = None,
           sort_keys: bool = False) -> str:
    """The ``tojson`` filter that ``transformers`` installs: ``json.dumps`` without HTML escaping."""
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def tracked_tojson(x: Any, ensure_ascii: bool = False, indent: Any = None, separators: Any = None,
                   sort_keys: bool = False) -> TrackedStr:
    """``tojson`` with provenance. The text always is the one that ``json.dumps`` returns.

    A character that JSON spells as an escape (``\\"``, ``\\n``, ``\\u00e9``) hands its tag to the whole
    escape. Quotes, brackets and member names belong to the part that owns the object.
    """
    text = tojson(x, ensure_ascii, indent, separators, sort_keys)
    quote = encode_basestring_ascii if ensure_ascii else encode_basestring
    if indent is not None and not isinstance(indent, str):
        indent = " " * indent
    comma, colon = separators if separators is not None else ("," if indent is not None else ", ", ": ")
    chars: List[str] = []
    tags = array("q")

    def mark(s: str, owner: int) -> None:
        chars.append(s)
        tags.extend(array("q", [owner << OFFSET_BITS]) * len(s))

    def put_string(s: str, owner: int) -> None:
        body = quote(_plain(s))
        if not isinstance(s, TrackedStr):
            mark(body, owner if owner else TEMPLATE_TAG)
            return
        mark(body[:1], owner)
        if len(body) == len(s) + 2:
            chars.append(body[1:-1])
            tags.extend(s.tags)
        else:
            for ch, tag in zip(_plain(s), s.tags):
                spelled = quote(ch)[1:-1]
                chars.append(spelled)
                tags.extend([tag] * len(spelled))
        mark(body[-1:], owner)

    def put(o: Any, depth: int, owner: int) -> None:
        if isinstance(o, str):
            put_string(o, owner)
        elif isinstance(o, (dict, list, tuple)):
            owner = getattr(o, "_owner", 0) if isinstance(o, _Owned) else 0
            pairs = isinstance(o, dict)
            opener, closer = "{}" if pairs else "[]"
            if not o:
                mark(opener + closer, owner)
                return
            line = "\n" + indent * (depth + 1) if indent is not None else ""
            items: Any = (sorted(o.items()) if sort_keys else o.items()) if isinstance(o, dict) else o
            for i, item in enumerate(items):
                mark((comma if i else opener) + line, owner)
                if pairs:
                    key, item = item
                    put_string(key if isinstance(key, str) else json.dumps(key), owner)
                    mark(colon, owner)
                put(item, depth + 1, owner)
            mark(("\n" + indent * depth if indent is not None else "") + closer, owner)
        else:
            mark(json.dumps(o), getattr(o, "_owner", owner))

    put(x, 0, 0)
    return TrackedStr(text, tags if "".join(chars) == text else None)


# ------------------------------------------------------------------------------------ the sandbox
class Generation(Extension):
    """``{% generation %}``, which marks assistant text in training templates. It renders its body."""

    tags = {"generation"}

    def parse(self, parser: Any) -> Any:
        line = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body).set_lineno(line)


def _raise_exception(message: str) -> None:
    raise TemplateError(message)


def _strftime_now(fmt: str) -> str:
    from datetime import datetime

    return datetime.now().strftime(fmt)


def sandbox(cls: type = ImmutableSandboxedEnvironment) -> Any:
    """The environment that ``transformers`` compiles chat templates in."""
    env = cls(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, "jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson if cls is ImmutableSandboxedEnvironment else tracked_tojson
    env.globals["raise_exception"] = _raise_exception
    env.globals["strftime_now"] = _strftime_now
    return env


class _ProvenanceCodeGenerator(CodeGenerator):
    """``a ~ b`` compiles to a module-level join that forgets tags. Send it to the environment instead."""

    @optimizeconst
    def visit_Concat(self, node: nodes.Concat, frame: Any) -> None:
        if frame.eval_ctx.volatile or frame.eval_ctx.autoescape:
            super().visit_Concat(node, frame)
            return
        self.write("environment.concat(map(str, (")
        for arg in node.nodes:
            self.visit(arg, frame)
            self.write(", ")
        self.write(")))")


_HIDDEN = {"tags", "of_part", "_owner"}          # names that a stock value does not have


class _Fields(SandboxedFormatter):
    """Sandboxed field lookup for ``str.format``."""


class ProvenanceSandboxedEnvironment(ImmutableSandboxedEnvironment):
    """The stock sandbox, on tracked strings. It permits and refuses the same things."""

    code_generator_class = _ProvenanceCodeGenerator
    intercepted_binops = frozenset({"%"})

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.filters.update(_TRACKED_FILTERS)

    def concat(self, chunks: Iterable[str]) -> TrackedStr:  # type: ignore[override]
        """Compiled templates yield their output in chunks and join them here."""
        chunks = list(chunks)
        tags = array("q")
        for c in chunks:
            tags.extend(tags_of(c))
        return TrackedStr("".join(chunks), tags)

    def call_binop(self, context: Any, operator: str, left: Any, right: Any) -> Any:
        if operator == "%" and isinstance(left, str) and not hasattr(left, "__html__"):
            left = TrackedStr(left)
        return super().call_binop(context, operator, left, right)

    def call(__self, __context: Any, __obj: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: B902
        # ``', '.join(names)``: a method of a template literal, applied to tracked arguments.
        if type(__obj) is types.BuiltinMethodType and type(__obj.__self__) is str:
            __obj = getattr(TrackedStr(__obj.__self__), __obj.__name__)
        return super().call(__context, __obj, *args, **kwargs)

    def getattr(self, obj: Any, attribute: str) -> Any:
        if attribute in _HIDDEN and isinstance(obj, (TrackedStr, _Owned)):
            return self.getitem(obj, attribute)
        return super().getattr(obj, attribute)

    def getitem(self, obj: Any, argument: Any) -> Any:
        if isinstance(argument, str) and argument in _HIDDEN and isinstance(obj, (TrackedStr, _Owned)):
            try:
                return obj[argument]  # type: ignore[index]
            except (TypeError, LookupError):
                return self.undefined(obj=obj, name=argument)
        return super().getitem(obj, argument)

    def wrap_str_format(self, value: Any) -> Any:
        if isinstance(value, types.MethodType) and isinstance(value.__self__, TrackedMarkup) \
                and value.__name__ in ("format", "format_map"):
            value = getattr(Markup(_plain(value.__self__)), value.__name__)
        wrapped = super().wrap_str_format(value)
        if wrapped is None or isinstance(value.__self__, Markup):
            return wrapped
        form, is_map = value.__self__, value.__name__ == "format_map"
        stock = super().wrap_str_format(getattr(_plain(form), value.__name__))

        def tracked(*args: Any, **kwargs: Any) -> str:
            text = stock(*args, **kwargs)
            return _formatted(_Fields(self), form, () if is_map else args, args[0] if is_map else kwargs, text)

        return tracked


# ------------------------------------------------------------------------------------ filters
def _tracked_filter(name: str, build: Callable[..., Any]) -> Callable[..., Any]:
    """The stock filter ``name`` for the text, ``build`` for the tags."""
    stock = FILTERS[name]
    wants_context = getattr(stock, "jinja_pass_arg", None) is not None

    @pass_eval_context
    def run(eval_ctx: Any, value: Any, *args: Any, **kwargs: Any) -> Any:
        if eval_ctx.autoescape:
            return stock(eval_ctx, value, *args, **kwargs) if wants_context else stock(value, *args, **kwargs)
        if name == "join" and not isinstance(value, str):
            value = list(value)                 # both runs below read it
        text = stock(eval_ctx, value, *args, **kwargs) if wants_context else stock(value, *args, **kwargs)
        out = build(eval_ctx, value, *args, **kwargs)
        return out if out == text else text

    run.__name__ = f"tracked_{name}"
    return run


def _join(eval_ctx: Any, value: Any, d: Any = "", attribute: Any = None) -> str:
    if attribute is not None:
        value = map(make_attrgetter(eval_ctx.environment, attribute), value)
    return TrackedStr(str(d)).join(map(str, value))


def _replace(eval_ctx: Any, s: Any, old: Any, new: Any, count: Optional[int] = None) -> str:
    return TrackedStr(str(s)).replace(str(old), str(new), -1 if count is None else count)


def _format(eval_ctx: Any, value: Any, *args: Any, **kwargs: Any) -> str:
    return TrackedStr(str(value)) % (kwargs or args)


def _title(eval_ctx: Any, s: Any) -> str:
    s = TrackedStr(str(s))
    return s._title_case(_plain(FILTERS["title"](_plain(s))))


def _indent(eval_ctx: Any, s: Any, width: Any = 4, first: bool = False, blank: bool = False) -> str:
    pad, lines = TrackedStr(width if isinstance(width, str) else " " * width), (TrackedStr(s) + "\n").splitlines()
    return TrackedStr("\n").join(
        [pad + x if (first if i == 0 else blank or x) else x for i, x in enumerate(lines)])


def _safe(value: Any) -> Any:
    return TrackedMarkup(str(value)) if not hasattr(value, "__html__") else value


_TRACKED_FILTERS: Dict[str, Callable[..., Any]] = {
    "join": _tracked_filter("join", _join),
    "replace": _tracked_filter("replace", _replace),
    "format": _tracked_filter("format", _format),
    "title": _tracked_filter("title", _title),
    "indent": _tracked_filter("indent", _indent),
    "safe": _safe,
    "escape": escape_tracked,
    "e": escape_tracked,
    "forceescape": lambda value: escape_tracked(str(value.__html__() if hasattr(value, "__html__") else value)),
}
# ``trim``, ``upper``, ``lower``, ``capitalize``, ``string``, ``center``, ``reverse`` and ``truncate`` only call
# methods of the string, so the stock filters keep the tags. All others return untracked text.
