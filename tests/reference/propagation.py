"""Scalar reference of the Eq. 2 propagation recurrence and its parity assertions.

``_ScalarProcessor`` / ``_ScalarState`` recompute every hop with a Python loop and padded
reductions, independent of the vectorized fast path in ``SignalProcessor``.
"""
from typing import Optional

import numpy as np
import pytest

from safeserve import SessionState, SignalProcessor, Span
from safeserve.signal_processor import FlaggedPages, _pad
from safeserve.types import OUTPUT_ROLES, num_pages

__all__ = ["_ScalarProcessor", "_ScalarState", "_assert_mass", "_assert_parity"]


# Keep the scalar recurrence and padded reductions independent of the fast path.
class _ScalarState(SessionState):
    def _accumulate(self, page: int, row: np.ndarray) -> None:
        cur = self._gen_sum.get(page)
        if cur is None:
            self._gen_sum[page] = row.copy()
        else:
            n = max(cur.shape[0], row.shape[0])
            self._gen_sum[page] = _pad(cur, n) + _pad(row, n)
        self._gen_cnt[page] = self._gen_cnt.get(page, 0) + 1

    def provenance(self, page: int, upto: Optional[int] = None) -> Optional[np.ndarray]:
        c = self._gen_cnt.get(page, 0)
        if c > 0:
            a, b = self.roles.page_range(page)
            if upto is not None:
                b = min(b, upto)
            if c != self._decode_count(a, b):
                return None
            return self._gen_sum[page] / c
        return self._restored_v.get(page)


class _ScalarProcessor(SignalProcessor):
    def _attach_row(self, state: SessionState, pos: int, values: np.ndarray) -> None:
        width = num_pages(pos, self.page_size)
        row = np.asarray(values, dtype=np.float64)
        if not self._valid_row(row, width):
            state.incomplete.add(pos)
            return
        row = row[:width].copy()
        row /= row.sum()
        state.rows[pos] = row
        eff = row.copy()
        for q in np.flatnonzero(row):
            f = state.generated_fraction(int(q), upto=pos)
            if f == 0:
                continue
            v = state.provenance(int(q), upto=pos)
            # A page's first generated token can only attend to preceding pages.
            if v is None or len(v) not in (q, q + 1) or not self._valid_row(v, len(v)):
                state.incomplete.add(pos)
                continue
            moved = row[q] * f
            eff[q] -= moved
            eff += moved * _pad(v, width)
        state.eff[pos] = eff
        if state.roles.roles[pos] in OUTPUT_ROLES and pos not in state.incomplete:
            state._accumulate(pos // self.page_size, eff)

    def span_mass(self, state: SessionState, span: Span, propagated: bool = True) -> Optional[np.ndarray]:
        src = state.eff if propagated else state.rows
        rows = [src[p] for p in range(span.start, span.end) if p in src]
        if not rows:
            return None
        n = max(r.shape[0] for r in rows)
        return np.mean([_pad(r, n) for r in rows], axis=0)


def _assert_mass(actual, expected):
    if expected is None:
        assert actual is None
        return
    assert actual.complete == expected.complete
    assert actual.top_pages == expected.top_pages
    assert actual.page_mass == pytest.approx(expected.page_mass, abs=1e-12, rel=0)
    assert actual.value == pytest.approx(expected.value, abs=1e-12, rel=0)


def _assert_parity(pair, start):
    (proc, s), (ref, baseline) = pair
    assert s.incomplete == baseline.incomplete
    assert s.prefill_samples == baseline.prefill_samples
    assert s._gen_cnt == baseline._gen_cnt
    assert s.rows.keys() == baseline.rows.keys()
    assert s.eff.keys() == baseline.eff.keys()
    for pos, row in baseline.rows.items():
        np.testing.assert_array_equal(s.rows[pos], row)
    for pos, row in baseline.eff.items():
        np.testing.assert_allclose(s.eff[pos], row, rtol=0, atol=1e-12)
    for page in range(s.num_pages):
        assert s.generated_fraction(page) == baseline.generated_fraction(page)
        expected = baseline.provenance(page)
        if expected is None:
            assert s.provenance(page) is None
        else:
            np.testing.assert_allclose(s.provenance(page), expected, rtol=0, atol=1e-12)

    span = Span(start, len(s))
    flags = FlaggedPages({0: .5, 1: 1.})
    for propagated in (False, True):
        actual = proc.span_mass(s, span, propagated)
        expected = ref.span_mass(baseline, span, propagated)
        if expected is None:
            assert actual is None
        else:
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    _assert_mass(proc.action_mass(s, span, flags, 2), ref.action_mass(baseline, span, flags, 2))
    _assert_mass(proc.windowed_action_mass(s, span, flags), ref.windowed_action_mass(baseline, span, flags))
    windows = proc.window_masses(s, span, flags)
    expected = ref.window_masses(baseline, span, flags)
    assert len(windows) == len(expected)
    for (offset, mass), (offset_ref, mass_ref) in zip(windows, expected):
        assert offset == offset_ref
        _assert_mass(mass, mass_ref)
    assert proc.derived_pages(s, [0, 1]) == ref.derived_pages(baseline, [0, 1])
    assert proc.derived_pages(s, []) == []
