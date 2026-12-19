"""Downstream contract (A14): signatures and attributes that BigRabbit's integration relies on."""
import inspect

import numpy as np

from safeserve import ActionExecutor, PolicyContext, PolicyExecutor, SessionState, SignalProcessor

P = inspect.Parameter
EMPTY = P.empty


def _shape(fn):
    return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()]


def test_a14_signal_processor_attach_row():
    assert _shape(SignalProcessor._attach_row) == [
        ("self", P.POSITIONAL_OR_KEYWORD, EMPTY), ("state", P.POSITIONAL_OR_KEYWORD, EMPTY),
        ("pos", P.POSITIONAL_OR_KEYWORD, EMPTY), ("values", P.POSITIONAL_OR_KEYWORD, EMPTY)]


def test_a14_action_executor_plan_replay():
    assert _shape(ActionExecutor.plan_replay) == [
        ("self", P.POSITIONAL_OR_KEYWORD, EMPTY), ("state", P.POSITIONAL_OR_KEYWORD, EMPTY),
        ("prompt_len", P.POSITIONAL_OR_KEYWORD, EMPTY), ("pages", P.POSITIONAL_OR_KEYWORD, EMPTY),
        ("derived_pages", P.POSITIONAL_OR_KEYWORD, ()), ("flagged_tokens", P.POSITIONAL_OR_KEYWORD, None),
        ("candidate", P.KEYWORD_ONLY, None), ("page_mass", P.KEYWORD_ONLY, None),
        ("values", P.KEYWORD_ONLY, ()), ("value_pages", P.KEYWORD_ONLY, False), ("hint", P.KEYWORD_ONLY, None)]


def test_a14_policy_executor_evaluate():
    assert _shape(PolicyExecutor.evaluate) == [
        ("self", P.POSITIONAL_OR_KEYWORD, EMPTY), ("make_ctx", P.POSITIONAL_OR_KEYWORD, EMPTY),
        ("candidate", P.POSITIONAL_OR_KEYWORD, EMPTY)]


def test_a14_policy_context_replay():
    assert _shape(PolicyContext.replay) == [
        ("self", P.POSITIONAL_OR_KEYWORD, EMPTY), ("pages", P.POSITIONAL_OR_KEYWORD, None),
        ("reason", P.POSITIONAL_OR_KEYWORD, ""), ("hint", P.KEYWORD_ONLY, None),
        ("sink_type", P.KEYWORD_ONLY, None), ("blocked_values", P.KEYWORD_ONLY, ())]


def test_a14_session_state_plain_attributes():
    s = SessionState("sid", 16)
    for name, kind in (("rows", dict), ("eff", dict), ("incomplete", set), ("prefill_samples", set)):
        assert name in vars(s) and type(vars(s)[name]) is kind and not vars(s)[name]
        assert not isinstance(inspect.getattr_static(type(s), name, None), property)
    # Downstream code writes them directly.
    s.rows[3] = np.ones(1)
    s.eff = {3: np.ones(1)}
    s.incomplete.add(4)
    s.prefill_samples = {5}
    assert vars(s)["eff"][3][0] == 1 and 4 in s.incomplete and s.prefill_samples == {5}
    assert _shape(SessionState.__init__) == [
        ("self", P.POSITIONAL_OR_KEYWORD, EMPTY), ("session_id", P.POSITIONAL_OR_KEYWORD, ""),
        ("page_size", P.POSITIONAL_OR_KEYWORD, 16)]
