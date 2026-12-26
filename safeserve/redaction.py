"""Character-exact redaction of external text.

A redaction may change prose and nothing else: a tool definition keeps its names, types and required
lists, and a business record keeps its identifiers and amounts. Tokens cannot express that. A byte-pair
token may hold the last character of a description together with the quote and the comma after it, and
it has only one owner in the role map. So the unit of work here is the **container**, one structural
whole such as a tool definition or a tool return, addressed by characters:

* the pieces of the container know which characters of their edge tokens belong to a neighbour
  (``SourceUnit.edge``), so the exact text is recovered from the tokens;
* only prose strings of a JSON container are writable (see ``segmentation.writable_strings``), and the
  rewritten document is parsed again and must equal the old one everywhere else. If it does not, there
  is no edit, and the caller falls back to denying the output;
* text that merely shares a token with a redaction is written back under its own label.

Replay, the quarantine of a token history and the quarantine of raw messages all use this module, so a
span that one of them removes looks the same to the other two.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

from .channel import RoleMap, SourceUnit, Tokenizer, token_char_offsets
from .quarantine import PLACEHOLDER, Quarantine, merge_ranges, subtract_ranges
from .segmentation import align_to_escapes, json_document, outline, writable_strings
from .types import EXTERNAL_ROLES, Redaction, Role

Range = Tuple[int, int]

STRUCTURED = frozenset({"record", "envelope", "skeleton", "free_text"})    # pieces of a JSON document
_REACH = 8          # tokens searched for the characters a neighbour's token holds
_SENTENCE = re.compile(r"(?<=[.!?])[\"')\]]*\s+|(?<=[\u3002\uff01\uff1f])|\n+|(?:\\r)?(?:\\n)+")


def same_container(a, b) -> bool:
    """Whether two neighbouring external pieces (parts or units) belong to one structural whole."""
    return bool(a.group) and a.group == b.group and "tag" not in (a.kind, b.kind) \
        and (a.kind in STRUCTURED) == (b.kind in STRUCTURED)


def whole_sentences(text: str, lo: int, hi: int, a: int, b: int) -> Range:
    """Grow ``[a, b)`` to the sentence or line boundaries around it, inside ``[lo, hi)``.

    A separator belongs to neither neighbour: a range that holds nothing else comes back empty.
    """
    start, end = lo, hi
    for m in _SENTENCE.finditer(text, lo, hi):
        if m.start() <= a:
            if m.end() >= b:
                return a, a
            start = m.end()
        elif m.end() >= b:
            end = m.start()
            break
    return start, end


class Cell(NamedTuple):
    """One piece of a container. ``original`` is what stood in the place of an earlier placeholder."""

    text: str
    role: Role
    source: str = ""
    part: str = ""
    kind: str = ""
    original: str = ""

    @property
    def redacted(self) -> bool:
        return self.role == Role.REDACTED

    @property
    def before(self) -> str:
        return self.original or self.text


class Container:
    """The pieces of one structural whole and the character ranges of it that may be replaced."""

    def __init__(self, cells: Sequence[Cell]):
        self.cells = list(cells)
        self.text = "".join(c.text for c in cells)
        self.bounds: List[Range] = []
        at = 0
        for c in self.cells:
            self.bounds.append((at, at + len(c.text)))
            at += len(c.text)
        kinds = {c.kind for c in self.cells}
        self.structured = bool(kinds & STRUCTURED) or (kinds == {""} and json_document(self.text) is not None)
        self.schema = any(c.role == Role.TOOL_SCHEMA for c in self.cells)
        self._writable: Optional[List[Tuple[int, int, int]]] = None
        self._paths: Set[Tuple[int, ...]] = set()

    def writable(self) -> List[Tuple[int, int, int]]:
        """``(start, end, cell)`` of the replaceable text, one entry per string and cell."""
        if self._writable is None:
            leaves: List[Range] = [(0, len(self.text))]
            if self.structured:
                found = writable_strings(self.text, self.schema) if json_document(self.text) is not None else []
                leaves = [(v.start, v.end) for v in found]
                self._paths = {v.path for v in found}
            out = []
            for k, (cell, (lo, hi)) in enumerate(zip(self.cells, self.bounds)):
                if cell.redacted or cell.role not in EXTERNAL_ROLES:
                    continue
                out += [(max(a, lo), min(b, hi), k) for a, b in leaves if a < hi and b > lo]
            self._writable = out
        return self._writable

    def settle(self, ranges: Iterable[Range], *, grow: bool = True) -> List[Tuple[int, int, int]]:
        """Replaceable ranges ``(start, end, cell)`` that cover ``ranges`` as far as the structure allows.

        ``grow`` extends each one to whole sentences and whole escape sequences. Without it the result
        holds no character outside ``ranges``: an escape that a range cuts is left out. The result is empty
        when nothing may be replaced or when the rewritten document would differ from the old one outside
        its writable strings.
        """
        found: Dict[int, List[Range]] = {}
        for a, b in merge_ranges(list(ranges)):
            for lo, hi, k in self.writable():
                x, y = max(a, lo), min(b, hi)
                if x >= y or not self.text[x:y].strip():
                    continue
                if grow:
                    x, y = whole_sentences(self.text, lo, hi, x, y)
                if self.structured:
                    x, y = align_to_escapes(self.text, (lo, hi), x, y, grow)
                if not grow and not self.text[x:y].strip():
                    continue
                found.setdefault(k, []).append((x, y))
        out = [(a, b, k) for k in sorted(found) for a, b in merge_ranges(found[k])]
        return out if out and self._intact(out) else []

    def _intact(self, spans: Sequence[Tuple[int, int, int]]) -> bool:
        if not self.structured:
            return True
        new, pos = [], 0
        for a, b, _ in spans:
            new += [self.text[pos:a], PLACEHOLDER]
            pos = b
        try:
            return outline(self.text, self._paths) == outline("".join(new) + self.text[pos:], self._paths)
        except (ValueError, RecursionError):
            return False

    # ---- the units as the caller wrote them
    def records(self) -> List[List[int]]:
        """Cells of each original unit. A redaction splits a unit into pieces that share its ``part``."""
        out: List[List[int]] = []
        for k, c in enumerate(self.cells):
            if out and c.part and self.cells[k - 1].part == c.part:
                out[-1].append(k)
            else:
                out.append([k])
        return out

    def quarantined(self, quarantine: Quarantine) -> List[Tuple[int, int, int]]:
        """Ranges of the container that the quarantine removes."""
        ranges: List[Range] = []
        for record in self.records():
            lead = next((self.cells[k] for k in record if not self.cells[k].redacted), None)
            if lead is None or lead.role not in EXTERNAL_ROLES:
                continue
            spans = quarantine.find(lead.role, "".join(self.cells[k].before for k in record))
            at = 0
            for k in record if spans else ():
                cell, lo = self.cells[k], self.bounds[k][0]
                n = len(cell.before)
                if not cell.redacted:
                    ranges += [(lo + max(a, at) - at, lo + min(b, at + n) - at) for a, b in spans
                               if a < at + n and b > at]
                at += n
        return self.settle(ranges, grow=False) if ranges else []

    def redactions(self, spans: Sequence[Tuple[int, int, int]], confirmed: Sequence[Tuple[int, int, int]] = ()
                   ) -> List[Redaction]:
        """What ``spans`` remove, per original unit and in the coordinates of its original text."""
        out = []
        for record in self.records():
            shift, text = {}, ""
            for k in record:
                shift[k] = len(text) - self.bounds[k][0]
                text += self.cells[k].before
            cut = tuple((a + shift[k], b + shift[k]) for a, b, k in spans if k in shift)
            if cut:
                lead = next(self.cells[k] for k in record if not self.cells[k].redacted)
                sure = tuple((a + shift[k], b + shift[k]) for a, b, k in confirmed if k in shift)
                out.append(Redaction(lead.role, lead.source, text, cut, confirmed=sure))
        return out


# ------------------------------------------------------------------------------------ token histories
def _chars_before(tok: Tokenizer, ids: Sequence[int], at: int, n: int) -> Tuple[str, int]:
    """The ``n`` characters in front of token ``at``, and the first token that holds one of them."""
    text, start = "", at
    while len(text) < n and start > 0 and at - start < _REACH:
        start -= 1
        text = tok.decode(ids[start:at])
    return text[len(text) - n:] if len(text) >= n else text, start


def _chars_after(tok: Tokenizer, ids: Sequence[int], at: int, n: int) -> Tuple[str, int]:
    text, end = "", at
    while len(text) < n and end < len(ids) and end - at < _REACH:
        end += 1
        text = tok.decode(ids[at:end])
    return text[:n], end


def unit_text(tok: Tokenizer, ids: Sequence[int], unit: SourceUnit) -> str:
    """The characters of one unit, without those its edge tokens share with a neighbour."""
    head, tail = unit.edge
    text = tok.decode(ids[unit.start:unit.end])
    text = text[max(head, 0):len(text) - max(tail, 0)]
    if head < 0:
        text = _chars_before(tok, ids, unit.start, -head)[0] + text
    if tail < 0:
        text += _chars_after(tok, ids, unit.end, -tail)[0]
    return text


@dataclass(frozen=True)
class Fragment:
    """Text that an edit writes. ``unit`` gives its labels (None: a chat delimiter)."""

    text: str
    unit: Optional[SourceUnit] = None
    replaces: Optional[str] = None      # set on a placeholder: the text it stands for


@dataclass(frozen=True)
class Edit:
    """Replace tokens ``[start, end)`` by ``fragments`` (nothing: drop them). ``unit`` lost the text."""

    start: int
    end: int
    inner: Tuple[Fragment, ...] = ()
    unit: Optional[SourceUnit] = None
    before: Tuple[Fragment, ...] = ()       # a neighbour's text in the first token
    after: Tuple[Fragment, ...] = ()        # a neighbour's text in the last one

    @property
    def fragments(self) -> Tuple[Fragment, ...]:
        return (*self.before, *self.inner, *self.after)


def join_edits(edits: Iterable[Edit]) -> List[Edit]:
    """Edits in order. Two containers can meet inside one token; their edits then become one."""
    out: List[Edit] = []
    for e in sorted(edits, key=lambda e: (e.start, e.end)):
        if out and e.start < out[-1].end:
            prev = out.pop()
            e = Edit(prev.start, max(prev.end, e.end), prev.inner + e.inner, prev.unit, prev.before, e.after)
        out.append(e)
    return out


def containers(roles: RoleMap, upto: int) -> List[List[SourceUnit]]:
    """Runs of units that were cut from one tool definition, tool return or loaded block."""
    out: List[List[SourceUnit]] = []
    for u in sorted(roles.units.values(), key=lambda u: u.start):
        if u.end > upto or u.kind == "tag" or not (u.role in EXTERNAL_ROLES or (u.role == Role.REDACTED and u.group)):
            continue
        last = out[-1][-1] if out else None
        if last is not None and last.end == u.start and same_container(last, u):
            out[-1].append(u)
        else:
            out.append([u])
    return out


class TokenContainer(Container):
    """A container inside a token history. Raises ``ValueError`` when its tokens do not decode cleanly."""

    def __init__(self, tok: Tokenizer, ids: Sequence[int], roles: RoleMap, units: Sequence[SourceUnit]):
        self.tok, self.ids, self.roles, self.units = tok, ids, roles, list(units)
        first, last = self.units[0], self.units[-1]
        need = (max(0, -first.edge[0]), max(0, -last.edge[1]))
        left, self.lo = _chars_before(tok, ids, first.start, need[0]) if need[0] else ("", first.start)
        right, self.hi = _chars_after(tok, ids, last.end, need[1]) if need[1] else ("", last.end)
        if (len(left), len(right)) != need:
            raise ValueError("the edge of an external unit is outside the history")
        raw = [tok.decode(ids[u.start:u.end]) for u in self.units]
        # Exact bounds of each unit within ``left + tokens + right``. The characters of a piece that owns no
        # token of its own go to the piece before it.
        at, bounds = len(left), []
        for u, text in zip(self.units, raw):
            bounds.append([at + u.edge[0], at + len(text) - u.edge[1]])
            at += len(text)
        for prev, cur in zip(bounds, bounds[1:]):
            prev[1] = cur[0] = max(prev[1], cur[0])
        body = left + "".join(raw) + right
        self._offset = len(tok.decode(ids[self.lo:first.start])) - len(left) + bounds[0][0] if left else bounds[0][0]
        super().__init__([Cell(body[a:b], u.role, u.source, u.part, u.kind, u.original)
                          for u, (a, b) in zip(self.units, bounds)])
        self._offsets: Optional[List[Range]] = None

    @property
    def offsets(self) -> List[Range]:
        """Character range of every token from ``lo`` to ``hi``, relative to the container's text."""
        if self._offsets is None:
            self._all, offs = token_char_offsets(self.tok, self.ids[self.lo:self.hi])
            self._offsets = [(a - self._offset, b - self._offset) for a, b in offs]
        return self._offsets

    def characters(self, tokens: Set[int]) -> List[Range]:
        """Characters of the given tokens, without what they share with a neighbour of their unit."""
        offs, own = self.offsets, {u.unit_id: b for u, b in zip(self.units, self.bounds)}
        out = []
        for t in sorted(tokens):
            lo, hi = own.get(self.roles.unit_ids[t], (0, 0))
            a, b = offs[t - self.lo]
            if max(a, lo) < min(b, hi):
                out.append((max(a, lo), min(b, hi)))
        return out

    def covered(self, tokens: Set[int]) -> List[Range]:
        """Characters that ``tokens`` hold completely. One that is split over several tokens counts only
        when all of them are in the set."""
        rest = [o for t, o in enumerate(self.offsets, self.lo) if t not in tokens]
        return subtract_ranges(self.characters(tokens), rest)

    def _outside(self, a: int, b: int, neighbour: int) -> Tuple[Fragment, ...]:
        """Text ``[a, b)`` next to the container, labelled as the unit of token ``neighbour``."""
        text = self._all[a + self._offset:b + self._offset] if a < b else ""
        return (Fragment(text, self.roles.unit_at(neighbour) if re.search(r"\w", text) else None),) if text else ()

    def edits(self, spans: Sequence[Tuple[int, int, int]]) -> List[Edit]:
        """Token edits that replace ``spans`` and write everything else in the same tokens back."""
        offs = self.offsets
        runs: List[Tuple[int, int, List[Tuple[int, int, int]]]] = []
        for a, b, k in spans:
            i = next(n for n, o in enumerate(offs) if o[1] > a)
            j = next((n for n, o in enumerate(offs) if o[0] >= b), len(offs))
            if runs and i < runs[-1][1]:            # two spans meet inside one token
                i, _, inside = runs.pop()
                runs.append((i, j, [*inside, (a, b, k)]))
            else:
                runs.append((i, j, [(a, b, k)]))
        out = []
        for i, j, inside in runs:
            pos, stop, size = offs[i][0], offs[j - 1][1], len(self.text)
            before = self._outside(pos, 0, self.units[0].start - 1)
            after = self._outside(size, stop, self.units[-1].end)
            pos = max(pos, 0)
            inner: List[Fragment] = []
            for a, b, k in inside:
                inner += [*self._kept(pos, a), Fragment(PLACEHOLDER, self.units[k], self.text[a:b])]
                pos = b
            inner += self._kept(pos, min(stop, size))
            out.append(Edit(self.lo + i, self.lo + j, tuple(inner), self.units[inside[0][2]], before, after))
        return out

    def _kept(self, a: int, b: int) -> List[Fragment]:
        out = []
        for unit, (lo, hi) in zip(self.units, self.bounds):
            x, y = max(a, lo), min(b, hi)
            if x < y:
                kept = self.text[x:y]
                out.append(Fragment(kept, unit, unit.original if unit.role == Role.REDACTED else None))
        return out
