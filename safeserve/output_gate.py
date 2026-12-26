"""Ordered streaming output gate.

The gate sits between the engine's token stream and the client. It keeps one chronological buffer
of visible text and a release pointer, so delivery is always an in-order prefix of what the model
wrote: an allowed turn reaches the client byte-for-byte identical to the stock engine output, and
nothing after a held segment is ever released before that segment's verdict.

Modes:
  ``atoms``  prose streams with a short lookahead; the gate holds from the first consequential atom
             (``<tool_call>``, a code fence, or a URL) until a UDF approves it.
  ``turn``   the whole turn is held until the final verdict.

``reasoning`` text is withheld unless ``release_reasoning`` is set.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from .types import Role

ATOM_START_RE = re.compile(r"<tool_call>|```|https?://|www\.", re.I)
_PARTIAL = ("<", "<t", "<to", "<too", "<tool", "<tool_", "<tool_c", "<tool_ca", "<tool_cal", "<tool_call",
            "h", "ht", "htt", "http", "https", "http:", "https:", "http:/", "https:/",
            "w", "ww", "www", "`", "``")


@dataclass
class GateReport:
    allowed: bool
    released_text: str
    released_bytes: int
    retracted_bytes: int
    withheld_reasoning_bytes: int
    synthesized_bytes: int = 0      # part of ``released_bytes`` that the runtime wrote, not the model


class OutputGate:
    def __init__(self, mode: str = "atoms", lookahead: int = 16, release_reasoning: bool = False):
        if mode not in ("atoms", "turn"):
            raise ValueError(f"unknown gate mode {mode!r}")
        self.mode = mode
        self.lookahead = lookahead
        self.release_reasoning = release_reasoning
        self._text = ""
        self._piece_ends: List[int] = []
        self._released = 0
        self._approved = 0
        self._hold_from: Optional[int] = None
        self._reasoning_bytes = 0
        self._retracted = 0
        self._synthesized = 0
        self._wire: List[str] = []
        self._closed = False

    @property
    def visible_text(self) -> str:
        return self._text

    @property
    def released_text(self) -> str:
        return "".join(self._wire)

    def mark(self) -> int:
        """Current buffer offset; pass it to ``approve`` once the segment ending here is allowed."""
        return len(self._text)

    def push(self, text: str, role: Role) -> str:
        """Buffer one streamed piece; returns the text released downstream by this call."""
        if self._closed or not text:
            return ""
        if role == Role.REASONING and not self.release_reasoning:
            self._reasoning_bytes += len(text.encode())
            return ""
        self._text += text
        self._piece_ends.append(len(self._text))
        return self._release()

    def approve(self, upto: int) -> str:
        """Approve the prefix through buffer offset ``upto`` (a segment's verdict was ALLOW)."""
        self._approved = max(self._approved, min(upto, len(self._text)))
        if self._hold_from is not None and self._hold_from < self._approved:
            self._hold_from = None
        return self._release()

    def retract(self, start: int, end: int) -> None:
        """Remove buffered text ``[start, end)`` of a denied segment and keep the text around it."""
        end = min(end, len(self._text))
        if start < self._released:
            raise RuntimeError("cannot retract text that was already released")
        if start >= end:
            return
        size, removed = end - start, self._text[start:end]
        self._text = self._text[:start] + self._text[end:]
        self._retracted += len(removed.encode())
        self._piece_ends = [e if e <= start else max(start, e - size) for e in self._piece_ends]
        self._approved = self._approved if self._approved <= start else max(start, self._approved - size)
        self._hold_from = None      # recomputed from the remaining text

    def synthesize(self, text: str) -> str:
        """Append approved text of the runtime itself, such as a refusal in place of a blocked reply."""
        if self._closed or not text:
            return ""
        self._synthesized += len(text.encode())
        self._text += text
        self._piece_ends.append(len(self._text))
        return self.approve(len(self._text))

    def _release(self) -> str:
        if self.mode == "turn":
            return ""
        else:
            if self._hold_from is None:
                m = ATOM_START_RE.search(self._text, max(self._approved, self._released))
                if m:
                    self._hold_from = m.start()
            limit = len(self._text)
            if self._hold_from is not None:
                limit = min(limit, self._hold_from)
            if len(self._piece_ends) > self.lookahead:
                limit = min(limit, self._piece_ends[-self.lookahead - 1])
            else:
                limit = 0
            tail = self._text[:limit]
            for k in range(min(len(tail), 10), 0, -1):
                if tail[-k:].lower() in _PARTIAL:
                    limit -= k
                    break
            limit = max(limit, self._approved)
        if limit <= self._released:
            return ""
        out = self._text[self._released:limit]
        self._wire.append(out)
        self._released = limit
        return out

    def close(self, allow: bool) -> GateReport:
        """End of turn: flush held text on allow, retract it on block."""
        held = self._text[self._released:]
        if allow and held:
            self._wire.append(held)
            self._released = len(self._text)
        self._closed = True
        released = self.released_text
        return GateReport(allow, released, len(released.encode()),
                          self._retracted + (0 if allow else len(held.encode())), self._reasoning_bytes,
                          self._synthesized if allow else 0)
