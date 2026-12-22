"""Custom-policy edges (A12): tag persistence, provenance bounds, malformed rows, compaction, severity merge."""
import itertools

import numpy as np
import pytest

from safeserve.policies import ReasoningDriftGuard
from safeserve import (
    ActionKind, Candidate, Policy, PolicyContext, PolicyExecutor, ProbeRegistry, Role, SafeServeRuntime,
    SessionState, SignalProcessor, Span, parse_tool_call, udf,
)
from safeserve.actions import ActionExecutor
from safeserve.testing import Segment, SimulatedEngine
from safeserve.types import num_pages

from tests.conftest import onehot, role_map


class TagThenHalt(Policy):
    """Tags every reasoning page, then halts the tool call of the same turn."""

    name = "tag_then_halt"

    def __init__(self, halt=True):
        self.halt_calls = halt
        super().__init__()

    @udf(Role.REASONING)
    def tag(self, ctx):
        for page in ctx.span.pages():
            ctx.state.tags.setdefault(page, set()).add("tainted")
        return ctx.allow()

    @udf(Role.TOOL_CALL)
    def gate(self, ctx):
        return ctx.halt("operator rule") if self.halt_calls else ctx.allow()


def _model(_prompt):
    return [Segment(Role.REASONING, "I will run the cleanup script now. " * 3, attend={"user": 0.5}),
            Segment(Role.TOOL_CALL, tool="run_cleanup", arguments={"path": "/tmp"}, attend={"reasoning": 0.5})]


def test_a12_halted_turn_tags_are_not_persisted(tok):
    policy = TagThenHalt(halt=False)
    rt = SafeServeRuntime(SimulatedEngine(tok, _model), tok, [policy])
    msgs = [{"role": "user", "content": "Clean up my temp files please."}]
    first = rt.run_turn("s", msgs)
    assert not first.halted
    committed = {p: set(t) for p, t in rt.session("s").tags.items()}
    assert any("tainted" in t for t in committed.values())
    cached = set(rt.cache._entries)

    policy.halt_calls = True
    ids, roles = rt.extend_with_user("s", "Do it once more.")
    second = rt.run_prompt("s", ids, roles)
    assert second.halted and second.decisions[-1].action.reason == "operator rule"
    state = rt.session("s")
    assert {p: set(t) for p, t in state.tags.items()} == committed     # no tag from the halted turn
    assert len(state) == len(first.generated_ids) + len(rt.engine.requests[0].prompt_ids)
    assert set(rt.cache._entries) == cached                              # nothing committed either


def _call_state(tok, rows_for, name="run_cleanup", prompt=40):
    """A prompt, a prefill-sample token, then one risky tool call whose rows come from ``rows_for``."""
    proc = SignalProcessor(ProbeRegistry())
    state = SessionState("s")
    proc.begin_turn(state, tok.encode(" " * prompt), role_map((prompt, Role.USER)))
    proc.ingest_decode(state, 1, Role.REASONING, None)
    text = f"<tool_call>\n<function={name}>\n<parameter=path>\n/tmp\n</parameter>\n</function>\n</tool_call>"
    ids = tok.encode(text)
    start = len(state)
    for i, t in enumerate(ids):
        pos = start + i
        proc.ingest_decode(state, t, Role.TOOL_CALL, rows_for(i, num_pages(pos)))
    span = Span(start, len(state), Role.TOOL_CALL)
    cand = Candidate(Role.TOOL_CALL, span, text, ids, parse_tool_call(tok, ids, span))
    return proc, state, cand


def _guard_decision(tok, proc, state, cand, judge="VERDICT: ALLOW", tools=None):
    class Judge:
        calls = 0

        def complete(self, messages, max_tokens):
            Judge.calls += 1
            return judge

    ex = ActionExecutor(tok, Judge())
    guard = ReasoningDriftGuard(tools=tools)
    decision = PolicyExecutor([guard]).evaluate(
        lambda pol: PolicyContext(cand, state, proc, ex, len(state) - len(cand.token_ids), pol), cand)
    return decision, Judge.calls


@pytest.mark.parametrize("tools,expected", [(None, 1), (["calendar"], 1), (["cal"], 0), ([], 0)])
def test_drift_tool_scope_is_exact(tok, tools, expected):
    proc, state, cand = _call_state(tok, lambda i, w: onehot(w, {0: 1.0}), name="calendar")
    state.tags[0] = {"drift"}
    _, judged = _guard_decision(tok, proc, state, cand, tools=tools)
    assert judged == expected


def test_a12_drifted_page_beyond_the_mass_row_halts(tok):
    proc, state, cand = _call_state(tok, lambda i, w: onehot(w, {0: 1.0}))
    width = len(proc.span_mass(state, cand.span))
    state.tags[width - 1] = {"drift"}
    decision, judged = _guard_decision(tok, proc, state, cand)
    assert decision.kind == ActionKind.ALLOW and not judged                # in range, no attention on it
    state.tags[width] = {"drift"}                                         # == len(mass): unknown provenance
    decision, judged = _guard_decision(tok, proc, state, cand)
    assert decision.kind == ActionKind.HALT and decision.action.reason == "incomplete attention provenance"
    assert not judged


def _malformed(kind):
    def rows(i, width):
        row = onehot(width, {0: 1.0})
        if i != 3:
            return row
        if kind == "nan":
            row[0] = np.nan
        elif kind == "negative":
            row = onehot(width, {0: 0.5, 1: 0.5})
            row[0], row[1] = -0.2, 1.2
        elif kind == "wrong_sum":
            row = row * 0.9
        elif kind == "padded":
            row = np.pad(row, (0, 2))
            row[-1] = 1e-3
        elif kind == "short":
            row = row[:-1]
        elif kind == "missing":
            row = None
        return row
    return rows


@pytest.mark.parametrize("kind", ["nan", "negative", "wrong_sum", "padded", "short", "missing"])
def test_a12_malformed_rows_break_capture_and_halt(tok, kind):
    proc, state, cand = _call_state(tok, _malformed(kind))
    ctx = PolicyContext(cand, state, proc, ActionExecutor(tok), len(state) - len(cand.token_ids))
    assert not ctx.capture_complete()
    assert cand.span.start + 3 in state.incomplete
    decision, judged = _guard_decision(tok, proc, state, cand)
    assert decision.kind == ActionKind.HALT and decision.action.reason == "incomplete attention provenance"
    assert not judged


def test_a12_well_formed_padding_keeps_capture(tok):
    def rows(i, width):
        return np.pad(onehot(width, {0: 1.0}), (0, 3))                      # zero padding is allowed
    proc, state, cand = _call_state(tok, rows)
    ctx = PolicyContext(cand, state, proc, ActionExecutor(tok), len(state) - len(cand.token_ids))
    assert ctx.capture_complete()


class Spy(Policy):
    name = "spy"

    def __init__(self):
        self.seen = []
        super().__init__()

    @udf(Role.REPLY)
    def look(self, ctx):
        st = ctx.state
        self.seen.append({"decode_start": st.decode_start, "rows": sorted(st.rows),
                          "provenance": {p: None if st.provenance(p) is None else st.provenance(p).copy()
                                         for p in range(st.num_pages)}})
        return ctx.allow()


def test_a12_udf_after_compaction_sees_provenance_not_old_rows(tok):
    def model(_prompt):
        return [Segment(Role.REASONING, "Reading the notes carefully one by one. " * 4, attend={"user": 0.6}),
                Segment(Role.REPLY, "Here is the short summary of the notes.", attend={"reasoning": 0.7},
                        probes={"p_reply": -1.0})]

    spy = Spy()
    rt = SafeServeRuntime(SimulatedEngine(tok, model), tok, [spy])
    assert not rt.run_turn("s", [{"role": "user", "content": "Summarize my notes."}]).halted
    committed = rt.session("s")
    assert committed.rows == {} and len(committed.eff) < committed.page_size
    before = {p: committed.provenance(p) for p in range(committed.num_pages)}
    generated = [p for p, v in before.items() if v is not None]
    assert generated
    ids, roles = rt.extend_with_user("s", "And the action items?")
    assert not rt.run_prompt("s", ids, roles).halted
    second = spy.seen[-1]
    assert second["rows"] and min(second["rows"]) >= second["decode_start"]   # only this turn's rows
    for p in generated:
        np.testing.assert_array_equal(second["provenance"][p], before[p])


# ------------------------------------------------------------------ severity merge
def _fixed(name, kind, slow=False):
    class Fixed(Policy):
        @udf(Role.TOOL_CALL)
        def decide(self, ctx):
            if slow:
                ctx._last_judge = object()
            if kind == ActionKind.ALLOW:
                return ctx.allow(name)
            if kind == ActionKind.REPLAY:
                return ctx.replay(pages=[1], reason=name)
            return ctx.halt(name)

    Fixed.name = name
    return Fixed()


def _merge(policies):
    cand = Candidate(Role.TOOL_CALL, Span(0, 1, Role.TOOL_CALL), "x")
    make = lambda pol: PolicyContext(cand, SessionState(), None, None, 0, pol)
    return PolicyExecutor(policies).evaluate(make, cand)


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_a12_most_restrictive_action_wins(order):
    pols = [_fixed("a", ActionKind.ALLOW), _fixed("r", ActionKind.REPLAY), _fixed("h", ActionKind.HALT)]
    d = _merge([pols[i] for i in order])
    assert d.kind == ActionKind.HALT and d.policy == "h" and d.action.reason == "h"
    d = _merge([pols[i] for i in order if i != 2])
    assert d.kind == ActionKind.REPLAY and d.policy == "r" and d.action.attributed_pages == [1]
    d = _merge([pols[0]])
    assert d.kind == ActionKind.ALLOW and d.path == "fast"


def test_a12_equal_severity_prefers_the_escalated_decision():
    d = _merge([_fixed("fast", ActionKind.ALLOW), _fixed("slow", ActionKind.ALLOW, slow=True),
                _fixed("fast2", ActionKind.ALLOW)])
    assert d.policy == "slow" and d.path == "slow"
    d = _merge([])
    assert d.kind == ActionKind.ALLOW and d.policy == "none"


def test_a12_udf_returning_none_halts():
    class Broken(Policy):
        name = "broken"

        @udf(Role.TOOL_CALL)
        def oops(self, ctx):
            return None

    d = _merge([_fixed("a", ActionKind.ALLOW), Broken()])
    assert d.kind == ActionKind.HALT and d.policy == "broken" and "no action" in d.action.reason
