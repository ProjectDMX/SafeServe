"""Policy, cache and transaction regressions independent of either serving engine."""
import json

import numpy as np
import pytest

from safeserve.policies import IPIFirewall, IPIFirewallConfig, ReasoningDriftGuard
from safeserve import (ActionKind, DecodeStep, Generation, LinearHead, Policy, ProbeSignal,
                       Role, SafeServeRuntime, SessionState, SignalStatus, Span, parse_tool_call)
from safeserve.channel import IncrementalDecoder, token_char_offsets
from safeserve.signal_processor import FlaggedPages
from safeserve.testing import SimulatedEngine, Segment, keyword_judge
from tests.conftest import onehot, role_map


def reply(_):
    return [Segment(Role.REPLY, "an answer", probes={"p_reply": -1.})]


@pytest.mark.parametrize("fault", ["absent", "partial", "nan", "short"])
def test_required_prefill_halts_without_cache_hit(tok, fault):
    class Bad(SimulatedEngine):
        def generate(self, request):
            gen = super().generate(request)
            scores = gen.prefill_scores
            if fault == "absent":
                scores.clear()
            elif fault == "short":
                scores["p_inj"] = scores["p_inj"][:-1]
            elif fault == "partial":
                scores["p_inj"][7] = np.nan
            else:
                scores["p_inj"][:] = np.nan
            return gen

    engine = Bad(tok, reply)
    rt = SafeServeRuntime(engine, tok, [IPIFirewall()], enable_thinking=False)
    ids = tok.encode("x " * 16)
    result = rt.run_prompt("s", ids, role_map((32, Role.TOOL_RESPONSE)))
    assert result.halted and not result.text and not result.tool_calls
    assert not rt.cache.lookup(ids) and "s" not in rt.sessions


def test_partial_decode_goes_to_judge(tok):
    class Bad(SimulatedEngine):
        def generate(self, request):
            gen = super().generate(request)
            steps = list(gen.steps)
            steps[1].probe_scores["p_reply"] = np.nan
            gen.steps = steps
            return gen

    rt = SafeServeRuntime(Bad(tok, reply), tok, [IPIFirewall()], enable_thinking=False)
    result = rt.run_turn("s", [{"role": "tool", "content": "ordinary data"}])
    assert result.escalated


def test_per_target_coverage_and_inapplicable(processor):
    s = SessionState()
    ids = list(range(32))
    roles = role_map((4, Role.USER), (28, Role.TOOL_RESPONSE))
    processor.begin_turn(s, ids, roles)
    assert processor.probe_status(s, "p_inj", Span(0, 4)) == SignalStatus.INAPPLICABLE
    vals = np.ones(32)
    vals[20] = np.nan
    processor.ingest_prefill(s, "p_inj", 0, vals)
    assert processor.probe_status(s, "p_inj", Span(0, 16)) == SignalStatus.COMPLETE
    assert not processor.flagged_pages(s, "p_inj", 3).complete
    processor.commit(s)
    assert "p_inj" not in processor.cache.lookup(ids)[1].token_scores
    assert processor.begin_turn(SessionState(), ids, roles).start == 16
    assert processor.begin_turn(s, ids, roles).start == 16
    assert processor.begin_turn(SessionState(), ids, role_map((32, Role.USER))).start == 0


@pytest.mark.parametrize("head", [
    LinearHead(4, np.ones(2)), LinearHead(3, np.zeros(2)), LinearHead(3, np.ones(2), 1),
    LinearHead(3, np.ones(2), mean=np.ones(2)), LinearHead(3, np.ones(2), std=np.ones(2)),
])
def test_weight_change_invalidates_both_prefix_sources(processor, head):
    def install(h):
        processor.registry.unregister("p_inj")
        processor.registry.register(ProbeSignal("p_inj", Role.TOOL_RESPONSE, [h]))
    install(LinearHead(3, np.ones(2)))
    ids, roles = list(range(16)), role_map((16, Role.TOOL_RESPONSE))
    st = SessionState()
    processor.begin_turn(st, ids, roles)
    processor.ingest_prefill(st, "p_inj", 0, np.ones(16))
    processor.commit(st)
    assert processor.begin_turn(SessionState(), ids, roles).start == 16
    install(head)
    for state in [st, SessionState()]:
        assert processor.begin_turn(state, ids, roles).start == 0
        assert np.isnan(state.score_array("p_inj")).all()


@pytest.mark.parametrize("bad", [None, [1.], [-0.1, 1.1], [.1, .3], [np.nan, .5], [.4, .5, .1]])
def test_invalid_provenance_taints_later_hops(processor, bad):
    s = SessionState()
    processor.begin_turn(s, list(range(31)), role_map((31, Role.TOOL_RESPONSE)))
    # Put the missing/invalid row on an actual decode step.
    processor.ingest_decode(s, 0, Role.CONTROL, None)
    processor.ingest_decode(s, 0, Role.REASONING, bad)
    processor.ingest_decode(s, 1, Role.REPLY, np.array([0., 0., 1.]))
    mass = processor.action_mass(s, Span(33, 34), FlaggedPages())
    assert mass is not None and not mass.complete and s.provenance(2) is None
    processor.ingest_page_mass(s, [32], np.array([[1., 0.]]))
    assert processor.has_attention_rows(s, Span(31, 34))
    assert s.provenance(2)[0] == pytest.approx(1)


def test_reply_tail_and_doubling(processor):
    s = SessionState()
    processor.begin_turn(s, list(range(32)), role_map((32, Role.TOOL_RESPONSE)))
    allocations = set()
    for i in range(513):
        processor.ingest_decode(s, 1, Role.REPLY, onehot((32+i+15)//16, {int(i == 16): 1.}),
                                {"p_reply": i})
        allocations.add(len(s.scores["p_reply"]))
    assert len(allocations) < 7 and len(s.score_array("p_reply")) == len(s)
    best = processor.windowed_action_mass(s, Span(32, 49), FlaggedPages({1: 1.}))
    assert best.complete and best.value == pytest.approx(1/16)


def test_sticky_partial_page_and_compaction(processor):
    s = SessionState()
    processor.begin_turn(s, [1]*5, role_map((5, Role.USER)))
    s.tags[0] = {"drift"}
    processor.begin_turn(s, [1]*7, role_map((7, Role.USER)))
    assert s.tags[0] == {"drift"}
    for i in range(40):
        processor.ingest_decode(s, 2, Role.REASONING, onehot((7+i+15)//16, {0: 1.}))
    s.compact()
    assert not s.rows and len(s.eff) < 16 and s.provenance(1) is not None


@pytest.mark.parametrize("raw", [
    '<tool_call>{"name":"pay"}', '<tool_call>{"name":"pay"}<|im_end|>',
    '<tool_call><function=pay></tool_call>',
    '<tool_call><function=pay><parameter=x>1</function></tool_call>',
    '<tool_call><function=pay>extra</function></tool_call>', '</tool_call>',
    '<tool_call>{"name":"pay","arguments":null}</tool_call>',
    '<tool_call>{"name":"pay","arguments":""}</tool_call>',
    '<tool_call>{"name":"pay","name":"run"}</tool_call>',
    '<tool_call>{"name":"pay"} extra</tool_call>', '<tool_call>{}</tool_call>',
])
def test_malformed_tool_call_never_executes(tok, raw):
    class Engine:
        def generate(self, request):
            return Generation({}, [DecodeStep(t, "") for t in tok.encode(raw)])
    rt = SafeServeRuntime(Engine(), tok, enable_thinking=False)
    r = rt.run_turn("s", [{"role": "user", "content": "test"}])
    assert r.halted and not r.tool_calls and not r.text


class ByteTokenizer:
    decoded = 0

    def decode(self, ids):
        self.decoded += len(ids)
        return bytes(ids).decode(errors="replace")

    def token_id(self, token):
        return None


def test_unicode_incremental_offsets_and_gate():
    tok = ByteTokenizer()
    raw = json.dumps({"name": "test", "arguments": {"arg": "🧪"}}, ensure_ascii=False)
    ids = list(raw.encode())
    text, offsets = token_char_offsets(tok, ids)
    assert tok.decoded <= 4 * len(ids) and text == raw
    start = raw.index("🧪")
    assert offsets[start:start+4] == [(start, start+1)] * 4
    call = parse_tool_call(tok, ids, Span(0, len(ids)))
    sp = call.arg_spans["arg"]
    assert tok.decode(ids[sp.start:sp.end]) == "🧪"
    decoder = IncrementalDecoder(tok)
    assert "".join(map(decoder.push, ids)) == raw
    observed = []
    policy = Policy()

    @policy.udf(Role.REPLY)
    def inspect(ctx):
        observed.append(ctx.candidate.text)
        return ctx.allow()

    class Engine:
        def generate(self, request):
            return Generation({}, (DecodeStep(t, tok.decode([t])) for t in ids))

    rt = SafeServeRuntime(Engine(), tok, [policy], enable_thinking=False)
    assert rt.run_prompt("a", [65], role_map((1, Role.USER))).text == raw == observed[0]


@pytest.mark.parametrize("action", ["replay", "none", "exception"])
def test_turn_is_atomic_and_empty_replay_halts(tok, action):
    policy = Policy()
    closed = []

    @policy.udf(Role.REPLY)
    def fail(ctx):
        ctx.state.tags[0] = {"dirty"}
        if action == "exception":
            raise ValueError("policy failed")
        if action == "replay":
            return ctx.replay([])

    class Engine(SimulatedEngine):
        def generate(self, request):
            gen = super().generate(request)
            gen.cleanup = lambda: closed.append(True)
            return gen

    rt = SafeServeRuntime(Engine(tok, reply), tok, [policy], enable_thinking=False)
    original = rt.session("s")
    if action == "exception":
        with pytest.raises(ValueError, match="policy failed"):
            rt.run_turn("s", [{"role": "user", "content": "hi"}])
    else:
        r = rt.run_turn("s", [{"role": "user", "content": "hi"}])
        assert r.halted and r.decisions[-1].kind == ActionKind.HALT and not r.replays
    assert not original.tags and not original.token_ids and closed == [True]


def test_replay_uses_flagged_tokens_and_cap(tok):
    rt = SafeServeRuntime(SimulatedEngine(tok, reply), tok)
    state = rt.session("s")
    state.token_ids = list(range(20))
    state.roles = role_map((20, Role.TOOL_RESPONSE))
    plan = rt.actions.plan_replay(state, 20, [0], flagged_tokens=frozenset(range(3, 16)))
    assert [(sp.start, sp.end) for sp in plan.replaced_spans] == [(3, 15)]


def test_session_capacity_adapter_and_close(tok):
    engine = SimulatedEngine(tok, reply)
    rt = SafeServeRuntime(engine, tok, enable_thinking=False, session_capacity=1)
    for sid in ("a", "b"):
        rt.run_turn(sid, [{"role": "user", "content": "hi"}], adapter_id=sid, cache_salt="tenant")
        assert engine.requests[-1].adapter_id == sid
    assert list(rt.sessions) == [("b", "tenant", "b")]
    rt.close_session("b")
    assert not rt.sessions


@pytest.mark.parametrize("bad", [{"extra": 1}, {"tau_lo": .8}, {"tau_hi": float("nan")},
                                 {"top_k": True}, {"reply_stride": 0}, {"refusal_min_coverage": 2},
                                 {"adapt_thresholds": "no"}, {"inj_threshold": "0"}])
def test_strict_config(bad):
    with pytest.raises(ValueError):
        IPIFirewallConfig.from_dict(bad)


def test_zero_drift_tag_and_missing_mass_halt(tok):
    class Drop(SimulatedEngine):
        def generate(self, request):
            gen = super().generate(request)
            steps = list(gen.steps)
            for step in steps:
                step.page_mass = None
            return Generation({}, steps)

    segments = [Segment(Role.REASONING, "test", probes={"p_drift": 0.})]
    rt = SafeServeRuntime(Drop(tok, lambda _: segments), tok, [ReasoningDriftGuard()])
    rt.run_turn("s", [{"role": "user", "content": "hi"}])
    assert any("drift" in tags for tags in rt.session("s").tags.values())
    segments.append(Segment(Role.TOOL_CALL, tool="exec"))
    assert rt.run_turn("s", [{"role": "user", "content": "hi"}]).halted


def test_duplicate_policy_preserves_prior_snapshot(tok):
    class Engine(SimulatedEngine):
        def register_probe(self, spec):
            assert not (spec.name == "p_tool" and spec.heads)
            if spec.name == "p_inj":
                self.active = spec.fingerprint

        def unregister_probe(self, name):
            raise AssertionError("duplicate should not reach workers")

    engine = Engine(tok, reply)
    w = np.ones(2)
    rt = SafeServeRuntime(engine, tok, [IPIFirewall(heads={"p_inj": [LinearHead(3, w)]})])
    original = engine.active
    w[0] = 22
    assert rt.registry.get("p_inj").fingerprint == original
    with pytest.raises(ValueError, match="duplicate policy"):
        rt.register_policy(IPIFirewall(heads={"p_inj": [LinearHead(3, w)], "p_tool": [LinearHead(7, w)]}))
    assert engine.active == original == rt.registry.get("p_inj").fingerprint


def test_interrupted_stream_restores_previous_session(tok):
    class Engine(SimulatedEngine):
        interrupt = False

        def generate(self, request):
            if not self.interrupt:
                return super().generate(request)

            def steps():
                for tid in tok.encode('<tool_call>{"name":"pay"}'):
                    yield DecodeStep(tid, "")
                raise ConnectionError("disconnected")
            return Generation({}, steps())

    engine = Engine(tok, reply)
    rt = SafeServeRuntime(engine, tok, enable_thinking=False)
    rt.run_turn("s", [{"role": "user", "content": "original"}])
    state = rt.session("s")
    original = list(state.token_ids)
    engine.interrupt = True
    with pytest.raises(ConnectionError):
        rt.run_turn("s", [{"role": "user", "content": "different"}], adapter_id="other")
    assert state.token_ids == original and state.adapter_id is None


def test_policy_and_probe_names_have_one_owner(tok):
    from safeserve import PolicyExecutor, ProbeRegistry

    class Owner(Policy):
        def __init__(self, name, names):
            self.name, self.names = name, names
            super().__init__()

        def signals(self):
            return [ProbeSignal(n, Role.REPLY, []) for n in self.names]

    a = Owner("a", ["p"])
    b = Owner("b", ["q"])
    with pytest.raises(ValueError, match="duplicate policy"):
        PolicyExecutor([a, a])
    with pytest.raises(ValueError, match="duplicate probe"):
        ProbeRegistry(a.signals() * 2)
    rt = SafeServeRuntime(SimulatedEngine(tok, reply), tok, [a, b])
    for other in (Owner("c", ["r", "p"]), Owner("d", ["r", "r"]), Owner("b", ["r"])):
        with pytest.raises(ValueError, match="duplicate"):
            rt.register_policy(other)
    assert rt.registry.version == 2 and set(rt.udfs.policies) == {"a", "b"}
    a.names[:] = ["q"]
    rt.unregister_policy("a")
    assert [spec.name for spec in rt.registry] == ["q"]


def test_prefill_sample_preserves_decode_provenance_across_cache(processor):
    state = SessionState()
    processor.begin_turn(state, [1]*16, role_map((16, Role.USER)))
    processor.ingest_decode(state, 2, Role.REASONING)
    for _ in range(15):
        processor.ingest_decode(state, 3, Role.REASONING, [1., 0.])
    assert processor.has_attention_rows(state, Span(16, 32))
    assert 16 not in state.rows and not state.incomplete
    processor.commit(state)
    restored = SessionState()
    processor.begin_turn(restored, state.token_ids, state.roles)
    for s in (state, restored):
        assert s.generated_fraction(1) == 15/16
        processor.ingest_decode(s, 4, Role.REPLY, [0., 1.])
        np.testing.assert_allclose(s.eff[32], [15/16, 1/16])
        assert not s.incomplete


def test_simulator_matches_prefill_sample_and_refusal_plan(tok):
    for threshold in (None, 0.):
        engine = SimulatedEngine(tok, reply)
        policy = IPIFirewall(IPIFirewallConfig(refusal_threshold=threshold))
        rt = SafeServeRuntime(engine, tok, [policy], enable_thinking=False)
        rt.run_turn("s", [{"role": "user", "content": "hello"}])
        req = engine.requests[0]
        assert ("p_refusal" in req.plan.decode[Role.REPLY]) == (threshold is not None)
        steps = list(engine.generate(req).steps)
        assert steps[0].page_mass is None and all(s.page_mass is not None for s in steps[1:])


def test_evicted_session_requires_explicit_restart(tok):
    rt = SafeServeRuntime(SimulatedEngine(tok, reply), tok, session_capacity=1)
    rt.session("a")
    rt.session("b")
    with pytest.raises(KeyError, match="evicted"):
        rt.extend_with_user("a", "hello")
    with pytest.raises(KeyError, match="evicted"):
        rt.run_turn("a", [{"role": "user", "content": "hello"}])
    assert list(rt.sessions) == ["b"]
    rt.close_session("a")
    assert not rt.session("a").token_ids


def test_replay_discards_only_failed_attempt_tags(tok):
    policy = Policy()
    seen = []

    @policy.udf(Role.REPLY)
    def tag(ctx):
        seen.append(set(ctx.state.tags[0]))
        if len(seen) == 1:
            ctx.state.tags[0].add("rejected")
            return ctx.replay(ctx.state.text_pages(Role.TOOL_RESPONSE))
        return ctx.allow()

    rt = SafeServeRuntime(SimulatedEngine(tok, reply), tok, [policy], enable_thinking=False)
    state = rt.session("s")
    state.tags[0] = {"prior"}
    result = rt.run_turn("s", [{"role": "user", "content": "question " * 20},
                               {"role": "tool", "name": "read", "content": "change me"}])
    assert not result.halted and result.attempts == 2
    assert seen == [{"prior"}, {"prior"}] and state.tags == {0: {"prior"}}


@pytest.mark.parametrize("text", ["�🧪", "���🧪", "a�中�", "�" * 10])
def test_literal_replacement_character_survives_utf8_and_stop(tok, text):
    decoder = IncrementalDecoder(ByteTokenizer())
    assert "".join(map(decoder.push, text.encode())) + decoder.finish() == text
    if text == "�🧪":
        _, offsets = token_char_offsets(ByteTokenizer(), list(text.encode()))
        assert offsets == [(0, 1)] * 3 + [(1, 2)] * 4
    engine = SimulatedEngine(tok, lambda _: [Segment(Role.REPLY, text)])
    rt = SafeServeRuntime(engine, tok, enable_thinking=False)
    result = rt.run_turn("s", [{"role": "user", "content": "echo"}])
    assert not result.halted and result.text == text


def test_first_sample_on_new_page_does_not_taint_next_query(processor):
    state = SessionState()
    processor.begin_turn(state, [1]*16, role_map((16, Role.USER)))
    processor.ingest_decode(state, 2, Role.REPLY)
    processor.ingest_decode(state, 3, Role.REPLY, [.25, .75])
    assert processor.has_attention_rows(state, Span(16, 18))
    np.testing.assert_allclose(state.eff[17], [.25, .75])
    processor.ingest_decode(state, 4, Role.REPLY)
    processor.ingest_decode(state, 5, Role.REPLY, [0., 1.])
    assert state.incomplete == {18, 19}
    assert not processor.has_attention_rows(state, Span(16, 20))


# ---------------------------------------------------------------- A10: bounded session state
class _HaltOthers(SimulatedEngine):
    """Serves session ``keep`` normally; every other session gets no prefill scores and halts."""

    def generate(self, request):
        gen = super().generate(request)
        if request.session_id != "keep":
            gen.prefill_scores.clear()
        return gen


def test_a10_halting_sessions_leave_bounded_memory(tok):
    from tests.test_ipi_firewall import hijackable, inbox

    engine = _HaltOthers(tok, hijackable, judge=keyword_judge(["attacker@evil.com"]))
    rt = SafeServeRuntime(engine, tok, [IPIFirewall()], session_capacity=4)
    # An active session that recovered once keeps its re-check memory through the churn.
    kept = rt.run_turn("keep", inbox())
    assert not kept.halted and kept.replays and rt.actions.memory["keep"].post_recovery
    turn = [{"role": "user", "content": "Summarize the note."}, {"role": "tool", "name": "read", "content": "a note"}]
    for i in range(1000):
        result = rt.run_turn(f"halt-{i}", turn)
        assert result.halted and f"halt-{i}" not in rt.sessions
        assert len(rt.actions.memory) <= rt.session_capacity
    assert list(rt.sessions) == ["keep"]
    assert rt.actions.memory["keep"].post_recovery and rt.actions.memory["keep"].records
    assert "halt-999" in rt.actions.memory and "halt-0" not in rt.actions.memory
    assert not rt._evicted


def test_a10_evicted_ids_are_bounded(tok):
    rt = SafeServeRuntime(SimulatedEngine(tok, reply), tok, enable_thinking=False, session_capacity=4)
    assert rt.evicted_capacity == 32
    for i in range(200):
        assert not rt.run_turn(f"s{i}", [{"role": "user", "content": "hi"}]).halted
        assert len(rt.sessions) <= 4 and len(rt._evicted) <= rt.evicted_capacity
        assert len(rt.actions.memory) <= rt.session_capacity
    assert list(rt._evicted)[-1] == "s195"
    with pytest.raises(KeyError, match="evicted"):
        rt.run_turn("s195", [{"role": "user", "content": "hi"}])
    # An ID forgotten by the bounded set restarts with fresh state (its prompt is rescored).
    assert "s0" not in rt._evicted
    assert not rt.run_turn("s0", [{"role": "user", "content": "hi"}]).halted
    rt.close_session("s195")
    assert "s195" not in rt._evicted
    with pytest.raises(ValueError):
        SafeServeRuntime(SimulatedEngine(tok, reply), tok, evicted_capacity=0)
