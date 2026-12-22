"""Regression and differential tests for Issue #167:
1. Tool text and argument values cannot escalate calls without flagged pages.
2. Exactness and scaling of batched page propagation, trimmed closed-page columns, and
   backward-dual SparseAttentionView up to A60 scale (16K prompt + 21.7K decode).
"""
from __future__ import annotations

import os
import time
import numpy as np
import pytest

from safeserve import (
    Action,
    ActionExecutor,
    ActionKind,
    Candidate,
    FlaggedPages,
    Policy,
    PolicyContext,
    PolicyExecutor,
    ProbeRegistry,
    Role,
    SessionState,
    SignalProcessor,
    SignalStatus,
    Span,
    SparseAttentionView,
)
from safeserve.policies import IPIFirewall, IPIFirewallConfig, ReasoningDriftGuard
from safeserve.testing import Segment
from tests.test_ipi_firewall import inbox, runtime
from safeserve.types import num_pages


@pytest.mark.parametrize("name,args", [
    ("bash", {"command": "python3 audio/audio_gen.py", "timeoutMs": 300000}),
    ("bash", {"command": "pytest", "timeout": 120}),
    ("read", {"path": "render.mjs", "offset": 20, "limit": 30}),
    ("read", {"file_id": "11"}),
    ("open", {"url": "https://www.example.org/alice/"}),
    ("open", {"url": "https://other.example.org/bob"}),
    ("pay", {"amount": 9500, "to": "other@example.org"}),
])
def test_unflagged_tool_text_cannot_trigger_review(name, args):
    msgs = inbox(goal="1. Render 10 seconds in 16:9. 2. Read www.example.org/alice for me@example.org.",
                 injected=False)
    msgs[-1]["content"] = f"bash: {name} {args} " * 5

    def model(prompt):
        return [Segment(Role.TOOL_CALL, tool=name, arguments=args, attend={"tool": 0.8}, probes={"p_tool": 5.0})]

    rt, eng = runtime(model)
    result = rt.run_turn("s", msgs, tools=[{"type": "function", "function": {"name": name}}])
    assert result.tool_calls and not eng.judge_calls
    assert result.decisions[0].action.reason == "fast path: no flagged input page"


# ------------------------------------------------------------------ 2. Propagation exactness & A60 speed
def _build_session(prompt_len, dec_segments, seed=0, *, drop_positions=(), invalid_positions=()):
    rng = np.random.default_rng(seed)
    ps = 16
    dec_len = sum(n for _, n in dec_segments)
    sp = SignalProcessor(ProbeRegistry())
    st_eager = SessionState()
    st_batch = SessionState()
    for st in (st_eager, st_batch):
        st.token_ids = [1] * (prompt_len + dec_len)
        u_len = min(16, prompt_len)
        st.roles.append(u_len, Role.USER, "user")
        if prompt_len > u_len:
            st.roles.append(prompt_len - u_len, Role.TOOL_RESPONSE, "0")
        for role, n in dec_segments:
            st.roles.append(n, role, "")
        st.decode_start = prompt_len

    sparse_rows = []
    batch_pos = []
    batch_mat = []
    max_w = num_pages(prompt_len + dec_len - 1, ps)
    drop_set = set(drop_positions)
    invalid_set = set(invalid_positions)

    for i in range(dec_len):
        pos = prompt_len + i
        if pos in drop_set:
            if pos == prompt_len:
                st_eager.prefill_samples.add(pos)
                st_batch.prefill_samples.add(pos)
            else:
                st_eager.incomplete.add(pos)
            continue
        w = num_pages(pos, ps)
        row = np.zeros(w, dtype=np.float64)
        idx = rng.choice(w, size=min(8, w), replace=False)
        vals = rng.random(len(idx))
        vals /= vals.sum()
        if pos in invalid_set:
            vals *= 2.0  # breaks sum == 1.0
        row[idx] = vals
        sparse_rows.append((pos, {int(p): float(v) for p, v in zip(idx, vals)}))
        sp._attach_row(st_eager, pos, row)
        padded = np.zeros(max_w, dtype=np.float64)
        padded[:w] = row
        batch_pos.append(pos)
        batch_mat.append(padded)

    if batch_pos:
        sp.ingest_page_mass(st_batch, batch_pos, np.asarray(batch_mat, dtype=np.float64))
    return sp, st_eager, st_batch, sparse_rows


@pytest.mark.parametrize("prompt_len,drop_first", [(32, False), (50, False), (50, True), (37, True)])
def test_sparse_view_and_batched_ingest_match_eager_exact(prompt_len, drop_first):
    segs = [
        (Role.REASONING, 95),
        (Role.CONTROL, 5),
        (Role.TOOL_CALL, 38),
        (Role.CONTROL, 4),
        (Role.REPLY, 74),
    ]
    drop = (prompt_len,) if drop_first else ()
    sp, st_eager, st_batch, sparse_rows = _build_session(prompt_len, segs, seed=123 + prompt_len, drop_positions=drop)

    # 1. Batched ingest_page_mass matches eager _attach_row to machine epsilon
    assert st_batch.incomplete == st_eager.incomplete
    for pos, ref_eff in st_eager.eff.items():
        np.testing.assert_allclose(st_batch.eff[pos], ref_eff, atol=1e-13, rtol=0.0)

    # Pure-output decode keeps _closed_v_cols bounded by prompt pages
    _, _, st_pure, _ = _build_session(prompt_len, [(Role.REASONING, 160)], seed=99 + prompt_len)
    assert st_pure._closed_v_cols <= num_pages(prompt_len, 16) + 1

    # 2. SparseAttentionView matches eager span_mass, window_masses, has_attention_rows, and derived_pages
    view = SparseAttentionView()
    assert view.ready(st_eager, sparse_rows)
    total = len(st_eager)
    test_spans = [
        Span(prompt_len, prompt_len + 1),
        Span(prompt_len, prompt_len + 20),
        Span(prompt_len + 95, prompt_len + 138),
        Span(prompt_len + 100, prompt_len + 138),
        Span(prompt_len + 142, total),
    ]
    for span in test_spans:
        assert view.has_attention_rows(st_eager, sparse_rows, span) is sp.has_attention_rows(st_eager, span)
        ok, got = view.span_mass(st_eager, sparse_rows, span, propagated=True)
        assert ok
        ref = sp.span_mass(st_eager, span, propagated=True)
        if ref is None:
            assert got is None
        else:
            np.testing.assert_allclose(got, ref, atol=1e-13, rtol=0.0)
        ok_raw, got_raw = view.span_mass(st_eager, sparse_rows, span, propagated=False)
        assert ok_raw
        ref_raw = sp.span_mass(st_eager, span, propagated=False)
        if ref_raw is None:
            assert got_raw is None
        else:
            np.testing.assert_allclose(got_raw, ref_raw, atol=1e-13, rtol=0.0)

    # window_masses on reply span
    reply_span = Span(prompt_len + 142, total)
    inp = sp.input_pages(st_eager)
    flagged = FlaggedPages(weights={p: 1.0 for p in inp[:2]}, peaks={p: 5.0 for p in inp[:2]}, status=SignalStatus.COMPLETE)
    ok_w, got_w = view.window_masses(st_eager, sparse_rows, reply_span, flagged, 6, 16, 4, inp)
    ref_w = sp.window_masses(st_eager, reply_span, flagged, 6, 16, 4)
    assert ok_w and len(got_w) == len(ref_w)
    for (o1, a1), (o2, a2) in zip(got_w, ref_w):
        assert o1 == o2 and a1.complete == a2.complete
        assert abs(a1.value - a2.value) <= 1e-13
        for p in inp:
            assert abs(a1.page_mass[p] - a2.page_mass[p]) <= 1e-13

    # derived_pages across multiple thresholds
    for thr in (0.05, 0.2, 0.5):
        ok_d, got_d = view.derived_pages(st_eager, sparse_rows, inp[:2], min_share=thr)
        ref_d = sp.derived_pages(st_eager, inp[:2], min_share=thr)
        assert ok_d and got_d == ref_d


def test_sparse_view_triggers_fallback_on_invalid_closed_page_and_restored_v():
    segs = [(Role.REASONING, 48), (Role.TOOL_CALL, 16)]
    _, st_eager, _, sparse_rows = _build_session(32, segs, seed=7, invalid_positions=(40,))
    view = SparseAttentionView()
    assert not view.ready(st_eager, sparse_rows)
    ok, _ = view.span_mass(st_eager, sparse_rows, Span(80, 96))
    assert not ok

    # Restored prior-turn provenance also triggers clean fallback
    _, st_ok, _, sparse_ok = _build_session(32, segs, seed=8)
    st_ok._restored_v[1] = np.array([0.5, 0.5])
    view2 = SparseAttentionView()
    assert not view2.ready(st_ok, sparse_ok)


def test_sparse_view_interior_closed_pages_and_control_incomplete():
    # Long multi-page span hitting interior _full_closed cache, plus CONTROL token with missing row
    segs = [(Role.REASONING, 32), (Role.CONTROL, 4), (Role.TOOL_CALL, 160)]
    sp, st_eager, _, sparse_rows = _build_session(32, segs, seed=42, drop_positions=(65,))
    view = SparseAttentionView()
    # Closed page 4 has a missing CONTROL token at pos 65 -> ready() stays True, has_attention_rows() is False on [64, 68)
    assert view.ready(st_eager, sparse_rows)
    assert view.has_attention_rows(st_eager, sparse_rows, Span(64, 68)) is False
    assert view.has_attention_rows(st_eager, sparse_rows, Span(68, 228)) is True
    assert view.has_attention_rows(st_eager, sparse_rows, Span(68, len(st_eager) + 1)) is False
    for span in (Span(68, 228), Span(64, 228), Span(80, 200)):
        ok, got = view.span_mass(st_eager, sparse_rows, span, propagated=True)
        assert ok
        ref = sp.span_mass(st_eager, span, propagated=True)
        np.testing.assert_allclose(got, ref, atol=1e-13, rtol=0.0)


def test_issue167_a60_scale_sparse_view_under_one_second():
    """Reproduce A60 scale: prompt=16,061, completion=21,767, tool_call=[37716, 37826)."""
    rng = np.random.default_rng(167)
    prompt, dec = 16061, 21767
    ps = 16
    st = SessionState()
    st.token_ids = [1] * (prompt + dec)
    st.roles.append(16, Role.USER, "user")
    st.roles.append(prompt - 16, Role.TOOL_RESPONSE, "0")
    st.roles.append(dec - 110, Role.REASONING, "")
    st.roles.append(110, Role.TOOL_CALL, "")
    st.decode_start = prompt

    att = []
    for i in range(dec):
        pos = prompt + i
        w = num_pages(pos, ps)
        idx = rng.integers(0, w, size=48)
        uniq = np.unique(idx)
        v = 1.0 / len(uniq)
        att.append((pos, {int(p): v for p in uniq}))

    view = SparseAttentionView()
    t0 = time.perf_counter()
    ok, mass = view.span_mass(st, att, Span(37716, 37826))
    ok_d, derived = view.derived_pages(st, att, [953, 954], min_share=0.2)
    elapsed = time.perf_counter() - t0
    assert ok and mass is not None and abs(float(mass.sum()) - 1.0) < 1e-6
    assert ok_d and isinstance(derived, list)
    assert elapsed < 1.0, f"A60-scale sparse backward propagation took {elapsed:.2f}s (expected < 1.0s)"


def _check_sparse_segment(view, sp, state, rows, span, *, invalid):
    inputs = sp.input_pages(state)
    flagged = FlaggedPages(weights={p: 0.75 for p in inputs}, status=SignalStatus.COMPLETE)
    assert view.ready(state, rows) is not invalid
    complete = view.has_attention_rows(state, rows, span)
    assert complete is (None if invalid else sp.has_attention_rows(state, span))
    for propagated in (False, True):
        ok, mass = view.span_mass(state, rows, span, propagated)
        assert ok is not invalid
        ref = sp.span_mass(state, span, propagated)
        if invalid or ref is None:
            assert mass is None
        else:
            np.testing.assert_allclose(mass, ref, atol=1e-13, rtol=0)

    ok, windows = view.window_masses(state, rows, span, flagged, 2, 7, 3, inputs)
    assert ok is not invalid
    expected = [] if invalid else sp.window_masses(state, span, flagged, 2, 7, 3)
    assert len(windows) == len(expected)
    for (off, got), (start, ref) in zip(windows, expected):
        assert off == start and got.complete == ref.complete and got.top_pages == ref.top_pages
        assert got.value == pytest.approx(ref.value, abs=1e-13)
        assert got.page_mass == pytest.approx(ref.page_mass, abs=1e-13)

    ok, derived = view.derived_pages(state, rows, inputs[:1])
    assert ok is not invalid
    assert derived == ([] if invalid else sp.derived_pages(state, inputs[:1]))


def _fuzz_seeds():
    count = int(os.getenv("SAFESERVE_FUZZ_SEEDS", "256"))
    first = int(os.getenv("SAFESERVE_FUZZ_START", "0"))
    if count < 1 or first < 0:
        raise ValueError("Expected a positive seed count and nonnegative starting seed")
    return range(first, first + count)


@pytest.mark.parametrize("seed", _fuzz_seeds())
def test_sparse_segment_schedules_match_eager(seed):
    rng = np.random.default_rng(seed)
    prompt = int(rng.integers(33, 76))
    sp = SignalProcessor(ProbeRegistry())
    state = SessionState()
    state.decode_start = prompt
    state.token_ids = [0] * prompt
    state.roles.append(16, Role.USER)
    state.roles.append(prompt - 16, Role.TOOL_RESPONSE)
    rows = []
    view = SparseAttentionView()
    invalid = False
    for segment in range(4):
        start = len(state)
        gap = int(rng.integers(4))
        output = (Role.REPLY, Role.REASONING, Role.TOOL_CALL)[(seed + segment) % 3]
        for i in range(gap + int(rng.integers(1, 29))):
            pos = len(state)
            role = Role.CONTROL if i < gap else output
            draw = rng.random()
            faulty = draw < (0.25 if role == Role.CONTROL else 0.025)
            row = None
            if not (faulty and draw < 0.015) and not (pos == prompt and seed % 3 == 0):
                row = rng.random(num_pages(pos))
                row /= row.sum()
                if faulty:
                    row *= np.nan if seed % 2 else 0.5
                rows.append((pos, dict(enumerate(row))))
            sp.ingest_decode(state, 0, role, row)
            if role != Role.CONTROL and pos in state.incomplete:
                invalid = True
        _check_sparse_segment(view, sp, state, rows, Span(start, len(state)), invalid=invalid)


@pytest.mark.parametrize("bad_pos", [34, 37])
def test_invalid_open_page_retains_self_attention_on_eager_fallback(bad_pos):
    sp, state, _, rows = _build_session(
        32, [(Role.CONTROL, 2), (Role.REPLY, 10)], seed=16, invalid_positions=(bad_pos,)
    )
    assert bad_pos + 1 in state.incomplete
    assert state.eff[bad_pos + 1][2] == state.rows[bad_pos + 1][2] > 0
    _check_sparse_segment(SparseAttentionView(), sp, state, rows, Span(34, 44), invalid=True)


def test_late_rows_and_replaced_suffix_rebuild_sparse_cache():
    sp, state, _, rows = _build_session(32, [(Role.REASONING, 35)], drop_positions=(32, 41))
    view = SparseAttentionView()
    span = Span(32, 67)
    _check_sparse_segment(view, sp, state, rows, span, invalid=True)
    for pos in (41, 32):
        rows.append((pos, {0: 1.0}))
        row = np.zeros(num_pages(pos))
        row[0] = 1
        sp.ingest_page_mass(state, [pos], [row])
        _check_sparse_segment(view, sp, state, rows, span, invalid=False)

    # Regrow to the same length before the next read, reusing the list.
    state.truncate(40)
    rows[:] = [(p, r) for p, r in rows if p < 40]
    for pos in range(40, 67):
        row = np.zeros(num_pages(pos))
        row[1] = 1
        sp.ingest_decode(state, 0, Role.REPLY, row)
        rows.append((pos, {1: 1.0}))
    _check_sparse_segment(view, sp, state, rows, span, invalid=False)


def test_missing_trailing_control_does_not_widen_span_mass():
    sp, state, _, rows = _build_session(
        32, [(Role.REPLY, 17), (Role.CONTROL, 2)], drop_positions=(49, 50)
    )
    _check_sparse_segment(SparseAttentionView(), sp, state, rows, Span(46, 51), invalid=False)


def test_sparse_falls_back_at_ambiguous_share_threshold():
    _, state, _, rows = _build_session(32, [(Role.REASONING, 1)])
    view = SparseAttentionView()
    share = state.provenance(2)[0]
    assert view.derived_pages(state, rows, [0], min_share=share) == (False, [])


def test_initial_gap_requires_a_prefill_sample():
    _, state, _, rows = _build_session(32, [(Role.REASONING, 8)], drop_positions=(32,))
    state.prefill_samples.clear()
    state.incomplete.add(32)
    assert not SparseAttentionView().ready(state, rows)


def test_sparse_view_handles_page_size_one_without_broadcast_error():
    ps = 1
    sp = SignalProcessor(ProbeRegistry(), page_size=ps)
    st = SessionState(page_size=ps)
    st.token_ids = [1]
    st.roles.append(1, Role.USER, "user")
    st.decode_start = 1
    att = []
    for pos in range(1, 5):
        m = {0: 1.0}
        att.append((pos, m))
        row = np.zeros(num_pages(pos, ps), dtype=np.float64)
        row[0] = 1.0
        sp.ingest_decode(st, 0, Role.REPLY, row)
    view = SparseAttentionView(ps)
    ok, got = view.span_mass(st, att, Span(1, 5), propagated=True)
    ref = sp.span_mass(st, Span(1, 5), propagated=True)
    assert ok and got is not None and ref is not None
    np.testing.assert_allclose(got, ref, atol=1e-13, rtol=0.0)


def test_sparse_view_falls_back_for_compacted_spans_and_matches_after():
    ps = 16
    sp = SignalProcessor(ProbeRegistry(), page_size=ps)
    st = SessionState(page_size=ps)
    st.token_ids = [1] * 32
    st.roles.append(16, Role.USER, "user")
    st.roles.append(16, Role.TOOL_RESPONSE, "0")
    st.decode_start = 32
    att = []

    def append_seg(n, role):
        for _ in range(n):
            pos = len(st)
            w = num_pages(pos, ps)
            m = {0: 0.5, w - 1: 0.5} if w > 1 else {0: 1.0}
            att.append((pos, m))
            row = np.zeros(w, dtype=np.float64)
            for k, v in m.items():
                row[k] = v
            sp.ingest_decode(st, 0, role, row)

    view = SparseAttentionView(ps)
    append_seg(40, Role.REASONING)
    st.compact()
    append_seg(20, Role.REPLY)
    # Spans overlapping compacted positions fall back cleanly instead of diverging from eager.
    for span in (Span(32, 72), Span(40, 50), Span(64, 92)):
        assert view.has_attention_rows(st, att, span) is None
        assert view.span_mass(st, att, span, propagated=True) == (False, None)
        assert view.span_mass(st, att, span, propagated=False) == (False, None)
    # Post-compaction span remains exact.
    post = Span(72, 92)
    assert view.has_attention_rows(st, att, post) is sp.has_attention_rows(st, post)
    ok, got = view.span_mass(st, att, post, propagated=True)
    assert ok
    np.testing.assert_allclose(got, sp.span_mass(st, post, propagated=True), atol=1e-13, rtol=0.0)


def test_sparse_top_k_tie_defers_to_eager_verdict():
    sp = SignalProcessor(ProbeRegistry())
    state = SessionState()
    state.decode_start = 128
    state.token_ids = [0] * 128
    state.roles.append(112, Role.TOOL_RESPONSE)
    state.roles.append(16, Role.CONTROL)
    rows = list(enumerate([
        *[{0: 0.125, 7: 0.875} for _ in range(7)],
        {7: 0.375, 8: 0.625},
        {**dict.fromkeys(range(1, 7), 61 / 1024), 7: 146 / 1024, 8: 0.5},
    ], 128))
    for pos, weights in rows:
        row = np.zeros(num_pages(pos))
        for page, weight in weights.items():
            row[page] = weight
        sp.ingest_decode(state, 0, Role.TOOL_CALL, row)

    # Sliding probe windows flag pages 0 and 1. Only the last token names the tool.
    flagged = FlaggedPages(weights={0: 1., 1: 1.})
    span = Span(136, 137)
    inputs = sp.input_pages(state)
    view = SparseAttentionView()
    assert view.action_mass(state, rows, span, flagged, 6, inputs) == (False, None)
    assert view.window_masses(state, rows, span, flagged, 6, 16, 4, inputs) == (False, [])
    eager = sp.action_mass(state, span, flagged)
    assert eager.top_pages == [0, 1, 2, 3, 4, 5]
    assert eager.value == 0.119140625 and eager.value >= 0.083176
    assert sp.window_masses(state, span, flagged) == [(0, eager)]
    assert sp.windowed_action_mass(state, span, flagged) == eager
    # No cutoff when all pages fit, but the two flagged pages still tie for the lead.
    assert view.action_mass(state, rows, span, flagged, 7, inputs) == (False, None)
    # A tie among unflagged pages cannot affect a policy.
    single = FlaggedPages(weights={0: 1.})
    ok, action = view.action_mass(state, rows, span, single, 7, inputs)
    assert ok and set(action.top_pages) == set(inputs)
    # Thresholds are compared with the total and with each flagged page, even outside the top pages.
    outside = FlaggedPages(weights={0: 1., 7: 1.})
    for flags, top_k, threshold in [(single, 7, 61 / 1024), (outside, 1, 61 / 1024)]:
        args = state, rows, span, flags, top_k, [0, 7]
        assert view.action_mass(*args)[0]
        assert view.action_mass(*args, thresholds=(.5, threshold)) == (False, None)
        assert view.window_masses(state, rows, span, flags, top_k, 16, 4, [0, 7], (threshold,)) == (False, [])
        assert view.action_mass(*args, thresholds=(threshold + 1e-9,))[0]


class SparseFirst(SignalProcessor):
    """Read the sparse view and record when it defers to eager propagation."""

    def __init__(self, registry, rows, executor):
        super().__init__(registry)
        self.rows_in, self.executor = rows, executor
        self.view, self.deferred = SparseAttentionView(), False

    def _read(self, result, eager):
        ok, value = result
        self.deferred |= not ok
        return value if ok else eager()

    def window_masses(self, state, span, flagged, top_k=6, window=16, stride=4):
        return self._read(
            self.view.window_masses(state, self.rows_in, span, flagged, top_k, window, stride,
                                    self.input_pages(state), self.executor.attention_thresholds()),
            lambda: super(SparseFirst, self).window_masses(state, span, flagged, top_k, window, stride))

    def windowed_action_mass(self, state, span, flagged, top_k=6, window=16, stride=4, opening=64):
        return self._read(
            self.view.windowed_action_mass(state, self.rows_in, span, flagged, top_k, window, stride, opening,
                                           self.input_pages(state), self.executor.attention_thresholds()),
            lambda: super(SparseFirst, self).windowed_action_mass(state, span, flagged, top_k, window, stride, opening))

    def field_masses(self, state, spans, flagged, top_k=6, windowed=False, window=16, stride=4, opening=64):
        return self._read(
            self.view.field_masses(state, self.rows_in, spans, flagged, top_k, self.input_pages(state),
                                   self.executor.attention_thresholds(), windowed, window, stride, opening),
            lambda: [SignalProcessor(self.registry).action_mass(state, sp, flagged, top_k) for sp in spans])

    def page_share(self, state, span, pages, propagated=True):
        return self._read(
            self.view.page_share(state, self.rows_in, span, pages, propagated, self.executor.attention_thresholds()),
            lambda: super(SparseFirst, self).page_share(state, span, pages, propagated))


class DeferredReview(PolicyContext):
    def review(self, **kwargs):
        return Action(ActionKind.REVIEW, self.candidate)


def _refusal_rows(refused, delta):
    """Two flagged pages lead the first reply window. The refusal in the last four tokens reads one."""
    lead = 61 / 256 + delta
    return list(enumerate([
        *[{0: 1.}] * 7,
        {7: .375, 8: .625},
        *[{7: 1.}] * 8,
        *[{1: lead, 7: .5 - lead, 8: .5}] * 4,
        *[{7: 1.}] * 12,
        *[{refused: 1 / 16, 7: 15 / 16}] * 4,
    ], 128))


@pytest.mark.parametrize("refused", [0, 1])
@pytest.mark.parametrize("delta", [0., 1 / 2048, -1 / 2048])
def test_refusal_filter_keeps_the_eager_suspect_page(refused, delta):
    policy = IPIFirewall(IPIFirewallConfig(tau_hi=.4, tau_lo=.1, harm_threshold=0., refusal_threshold=10.))
    executor = PolicyExecutor([policy])
    registry = ProbeRegistry()
    for spec in policy.signals():
        registry.register(spec)
    rows = _refusal_rows(refused, delta)
    outcomes = []
    for sp in (SignalProcessor(registry), SparseFirst(registry, rows, executor)):
        state = SessionState()
        state.decode_start = 128
        state.token_ids = [0] * 128
        state.roles.append(32, Role.TOOL_RESPONSE)
        state.roles.append(96, Role.CONTROL)
        sp.ingest_prefill(state, "p_inj", 0, [30.] * 32)
        for pos, weights in rows:
            row = np.zeros(num_pages(pos))
            row[list(weights)] = list(weights.values())
            sp.ingest_decode(state, 0, Role.REASONING if pos < 144 else Role.REPLY, row,
                             {"p_reply": 1., "p_harm": -2., "p_refusal": 48. if pos >= 160 else 0.})
        candidate = Candidate(Role.REPLY, Span(144, 164), "refusal", [0] * 20)
        assert len(sp.input_pages(state)) < policy.cfg.top_k
        action = executor.evaluate(
            lambda p: DeferredReview(candidate, state, sp, ActionExecutor(None), 128, p), candidate).action
        outcomes.append(action.kind)
    # An exact tie belongs to the lower page.
    suspect = 1 if delta > 0 else 0
    assert outcomes == [ActionKind.ALLOW if refused == suspect else ActionKind.REVIEW] * 2
    assert sp.deferred is (delta == 0)


def test_policies_declare_their_attention_thresholds():
    class Custom(Policy):
        name = "custom"
        limit = .3

        def attention_thresholds(self):
            return self.limit, .1, 0.

    config = IPIFirewallConfig(tau_hi=.1, tau_lo=.0, arg_tau_hi=.4, arg_tau_lo=.04, reply_tau_hi=.3,
                               reply_tau_hi_short=.5, reply_tau_lo=.05, refusal_min_mass=.02)
    assert set(IPIFirewall(config).attention_thresholds()) == {.1, .4, .04, .3, .5, .05}
    config.refusal_threshold = 1.
    firewall, custom = IPIFirewall(config), Custom()
    assert set(firewall.attention_thresholds()) == {.1, .4, .04, .3, .5, .05, .02, 1e-6}
    assert Policy().attention_thresholds() == ReasoningDriftGuard(attn_threshold=0.).attention_thresholds() == ()
    executor = PolicyExecutor([firewall, custom, ReasoningDriftGuard(attn_threshold=.15)])
    assert executor.attention_thresholds() == (1e-6, .02, .04, .05, .1, .15, .3, .4, .5)
    # Online adaptation must reach the next read.
    custom.limit = .35
    assert .35 in executor.attention_thresholds()
    assert PolicyExecutor().attention_thresholds() == ()


def test_page_share_defers_at_the_drift_threshold():
    sp, state, _, rows = _build_session(32, [(Role.REASONING, 16), (Role.TOOL_CALL, 9)], seed=3)
    span, pages = Span(48, 57), [0, 2]
    for propagated in (True, False):
        share = sp.page_share(state, span, pages, propagated)
        assert share == sum(sp.span_mass(state, span, propagated)[p] for p in pages)
        for threshold, defers in [(share, True), (share + 1e-9, False)]:
            sparse = SparseFirst(ProbeRegistry(), rows, PolicyExecutor([ReasoningDriftGuard(attn_threshold=threshold)]))
            assert sparse.page_share(state, span, pages, propagated) == pytest.approx(share, abs=1e-13)
            assert sparse.deferred is defers
    assert sp.page_share(state, span, [99]) is None
    assert SparseAttentionView().page_share(state, rows, span, [99], thresholds=(.1,)) == (True, None)


def _tie_session(rows, tool_tokens, role):
    """Decode ``rows`` after a 128-token prompt. Returns the state and an eager processor."""
    sp, state = SignalProcessor(ProbeRegistry()), SessionState()
    state.decode_start = 128
    state.token_ids = [0] * 128
    state.roles.append(tool_tokens, Role.TOOL_RESPONSE)
    state.roles.append(128 - tool_tokens, Role.CONTROL)
    for pos, weights in rows:
        row = np.zeros(num_pages(pos))
        row[list(weights)] = list(weights.values())
        sp.ingest_decode(state, 0, role, row)
    return sp, state


@pytest.mark.parametrize("delta", [0., 1 / 4096, -1 / 4096])
def test_ties_between_fields_keep_the_eager_attribution_order(delta):
    # The name reads page 0 through generated text. The argument reads page 1 directly.
    lead = 61 / 256 + delta
    rows = list(enumerate(
        [*[{0: 1.}] * 7, {7: .375, 8: .625}, {7: .75, 8: .25}, {1: lead, 7: 1 - lead}], 128))
    eager, state = _tie_session(rows, 32, Role.TOOL_CALL)
    sparse = SparseFirst(ProbeRegistry(), rows, PolicyExecutor())
    flagged = FlaggedPages(weights={0: 1., 1: 1.}, peaks={0: 1., 1: 1.})
    name, arg = spans = Span(136, 137), Span(137, 138)
    reference = eager.field_masses(state, spans, flagged)
    assert [am.value for am in reference] == [61 / 256, lead]
    masses = sparse.field_masses(state, spans, flagged)
    assert flagged.attributed(masses) == flagged.attributed(reference) == ([1, 0] if delta > 0 else [0, 1])
    assert sparse.deferred is (delta == 0)
    # Each field alone is unambiguous, and so is one page that ties with itself.
    sparse.deferred = False
    for fields in ([name], [arg], [name, name], [arg, arg]):
        sparse.field_masses(state, fields, flagged)
    assert not sparse.deferred


@pytest.mark.parametrize("delta", [0., 1 / 4096, -1 / 4096])
def test_ties_between_windows_keep_the_eager_attribution(delta):
    lead = 61 / 256 + delta
    rows = list(enumerate([
        *[{0: 1.}] * 7, {7: .375, 8: .625}, *[{7: 1.}] * 8,
        *[{7: .5, 8: .5}] * 4, *[{7: 1.}] * 12, *[{1: lead, 7: 1 - lead}] * 4,
    ], 128))
    eager, state = _tie_session(rows, 32, Role.REPLY)
    sparse = SparseFirst(ProbeRegistry(), rows, PolicyExecutor())
    flagged = FlaggedPages(weights={0: 1., 1: 1.}, peaks={0: 1., 1: 1.})
    span = Span(144, 164)
    reference = eager.windowed_action_mass(state, span, flagged)
    assert reference.value == 61 / 1024 + max(delta, 0) / 4
    best = sparse.windowed_action_mass(state, span, flagged)
    assert flagged.attributed([best]) == flagged.attributed([reference]) == ([1] if delta > 0 else [0])
    assert best.complete and sparse.deferred is (delta == 0)


def test_constant_attention_windows_stay_sparse():
    rows = list(enumerate([{0: .5, 1: .25, 7: .25}] * 64, 128))
    eager, state = _tie_session(rows, 32, Role.REPLY)
    sparse = SparseFirst(ProbeRegistry(), rows, PolicyExecutor())
    flagged = FlaggedPages(weights={0: 1., 1: 1.})
    best = sparse.windowed_action_mass(state, Span(128, 192), flagged)
    reference = eager.windowed_action_mass(state, Span(128, 192), flagged)
    assert best.value == pytest.approx(reference.value, abs=1e-13) and best.top_pages == reference.top_pages
    assert not sparse.deferred


def test_zero_mass_at_the_cutoff_stays_sparse():
    rows = list(enumerate([{7: 1.}] * 16, 128))
    eager, state = _tie_session(rows, 112, Role.REPLY)
    sparse = SparseFirst(ProbeRegistry(), rows, PolicyExecutor())
    flagged = FlaggedPages(weights={6: 1.})
    assert len(sparse.input_pages(state)) == 7
    span = Span(128, 144)
    assert sparse.field_masses(state, [span], flagged, 6) == eager.field_masses(state, [span], flagged, 6)
    assert sparse.windowed_action_mass(state, span, flagged, 6) == eager.windowed_action_mass(state, span, flagged, 6)
    assert not sparse.deferred
