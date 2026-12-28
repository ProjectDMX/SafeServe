"""Captured values on their way to the host, each bound to one absolute token position.

Engines deliver out of step with generation, so the position is the only link between a value and its
token. The first value delivered for a position is the one the runtime reads. A repeat that agrees
with it changes nothing. One that does not means two computations claimed the same token, and no later
step can correct a token that was already released, so the request fails.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, Iterable

import numpy as np


class PositionLog(dict):
    """``position -> value`` of one request and stream. Reading with ``pop`` keeps the position claimed."""

    def __init__(self, stream: str):
        super().__init__()
        self.stream = stream
        self._claimed: Dict[int, Any] = {}

    def add(self, positions: Iterable[int], values: Iterable[Any]) -> None:
        for pos, value in zip(positions, values):
            pos, mark = int(pos), self._mark(value)
            if pos not in self._claimed:
                self._claimed[pos] = mark
                self[pos] = value
            elif not self._agree(self._claimed[pos], mark):
                raise RuntimeError(f"conflicting captures: two different {self.stream} values for position {pos}")

    def _mark(self, value: Any) -> Any:
        return value

    def _agree(self, first: Any, repeat: Any) -> bool:
        raise NotImplementedError


class RowLog(PositionLog):
    """Page-mass rows. A digest stands for a row, so a long generation does not keep them all. The zero
    padding on the right depends on the other requests of the batch and is ignored."""

    def __init__(self):
        super().__init__("page-mass")

    def _mark(self, value: Any) -> bytes:
        row = np.trim_zeros(np.asarray(value, dtype=np.float32), "b")
        return hashlib.blake2b(row.tobytes(), digest_size=16).digest()

    def _agree(self, first: bytes, repeat: bytes) -> bool:
        return first == repeat


class ScoreLog(PositionLog):
    """Probe scores. An engine that preempts a request computes its prompt again and delivers those scores
    twice, equal only up to the rounding of a 16-bit forward in another batch. ``RTOL`` and ``ATOL``
    allow for that; they are an allowance, not a measured bound."""

    RTOL = 0.02
    ATOL = 0.05

    def __init__(self, probe: str):
        super().__init__(f"{probe} score")

    def _agree(self, first: float, repeat: float) -> bool:
        return bool(np.isclose(repeat, first, rtol=self.RTOL, atol=self.ATOL, equal_nan=True))
