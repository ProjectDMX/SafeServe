"""Length correction of window-peak thresholds."""
import json
import math

import numpy as np
import pytest

from safeserve import (
    LengthCalibration, ProbeRegistry, ProbeSignal, Role, SignalCache, SignalProcessor, SessionState,
    fit_length_calibration, fit_length_curve, fit_threshold, window_count,
)
from safeserve.channel import RoleMap
from safeserve.policies import IPIFirewallConfig
from safeserve.probes import pool_scores, window_starts


@pytest.mark.parametrize("window,stride", [(16, 4), (16, 16), (8, 3), (1, 1)])
def test_window_count_matches_the_probe_windows(window, stride):
    for n in range(0, 200):
        assert window_count(n, window, stride) == len(list(window_starts(n, window, stride)))


def test_formula_and_identity():
    c = LengthCalibration(0.5, 4.0)
    for m in (1, 2, 10, 1000):
        assert c.threshold(1.2, m) == pytest.approx(1.2 + 0.5 * math.sqrt(2 * math.log(1 + max(0, m - 1) / 4)))
    tau = 0.1 + 0.2     # a value that arithmetic could disturb
    assert c.threshold(tau, 1) == tau and c.threshold(tau, 0) == tau
    assert all(LengthCalibration().threshold(tau, m) == tau for m in (1, 7, 10 ** 6))
    assert np.all(np.diff([c.threshold(0, m) for m in range(1, 500)]) > 0)


@pytest.mark.parametrize("kw", [{"sigma_null": -0.1}, {"m_eff": 0}, {"m_eff": -1}, {"sigma_null": float("nan")},
                                {"sigma_null": True}, {"m_eff": "4"}])
def test_bad_parameters_are_rejected(kw):
    with pytest.raises(ValueError):
        LengthCalibration(**kw)


def test_config_round_trip_and_validation():
    cfg = IPIFirewallConfig.v2(calibrations={"p_inj": {"sigma_null": 0.4, "m_eff": 2.0}})
    again = IPIFirewallConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert again.calibration("p_inj") == LengthCalibration(0.4, 2.0) and again.calibration("p_tool") == LengthCalibration()
    with pytest.raises(ValueError):
        IPIFirewallConfig.v2(calibrations={"p_inj": {"sigma": 1}})


def _null(rng, n):
    """Window peak of ``n`` correlated clean token scores."""
    x = rng.normal(size=n + 3)
    return pool_scores(np.convolve(x, np.ones(4) / 2, "valid"), "window_peak", 16, 4)


def test_fit_removes_length_inflation_and_keeps_short_sensitivity():
    rng = np.random.default_rng(0)
    lengths = np.exp(rng.uniform(np.log(16), np.log(6000), 2400)).astype(int)
    rows = [(window_count(int(n)), _null(rng, int(n))) for n in lengths]
    fit, held = rows[::2], rows[1::2]
    short = [v for m, v in fit if m <= 4]
    tau = float(np.quantile(short, 0.95))       # calibrated on one-line inputs
    cal = fit_length_calibration(fit, tau, 0.05)
    assert 0 < cal.sigma_null <= np.std(short) and cal.m_eff == 4

    def rate(lo, hi, thr):
        return float(np.mean([v >= thr(m) for m, v in held if lo <= m < hi]))

    # One fixed threshold fires on most long clean inputs. The corrected one holds the target there,
    # and the threshold of a one-line input does not move.
    assert rate(400, 10 ** 9, lambda m: tau) > 0.5
    assert rate(5, 10 ** 9, lambda m: cal.threshold(tau, m)) < 0.08
    assert cal.threshold(tau, 1) == tau


def test_fit_adds_nothing_when_the_target_is_already_met():
    rng = np.random.default_rng(2)
    rows = [(int(m), float(v)) for m, v in zip(rng.integers(1, 200, 400), rng.normal(-5, 1, 400))]
    assert fit_length_calibration(rows, 3.0, 0.05) == LengthCalibration()
    falling = [(int(m), float(-0.01 * m)) for m in rng.integers(1, 500, 400)]
    assert fit_length_calibration(falling, 1.0) == LengthCalibration()     # never lowers a threshold


def test_fit_does_not_absorb_growth_that_comes_from_the_text():
    """Long clean inputs that score 20 higher are a content shift. A length rule that hid it would
    also hide every long attack."""
    rng = np.random.default_rng(3)
    rows = [(1, float(v)) for v in rng.normal(0, 1, 200)] + [(100, float(v)) for v in rng.normal(20, 1, 200)]
    cal = fit_length_calibration(rows, 2.0)
    assert cal.sigma_null == pytest.approx(np.std([v for m, v in rows if m == 1]))
    assert cal.threshold(2.0, 100) < 6


def test_fit_refuses_to_guess():
    rng = np.random.default_rng(1)
    assert fit_length_calibration([(20, float(v)) for v in rng.normal(size=200)], -9.0) == LengthCalibration()
    assert fit_length_calibration([(1, 0.0), (500, 3.0)], 0.0) == LengthCalibration()
    for kw in ({"tau0": float("nan")}, {"tau0": 0.0, "fpr": 0.0}, {"tau0": 0.0, "stride": 0}):
        with pytest.raises(ValueError):
            fit_length_calibration([(1, 0.0)] * 40 + [(50, 1.0)] * 40, **kw)
    with pytest.raises(ValueError):
        fit_length_calibration([], 0.0)
    rows = [(1, float(v)) for v in rng.normal(size=50)] + [(50, float(v)) for v in rng.normal(2, 1, 50)]
    assert fit_threshold(rows, 0.05) > 2


def _flags(n_tokens, value, cal, group=None, units=1):
    reg = ProbeRegistry([ProbeSignal("p", Role.TOOL_RESPONSE, [], "window_peak", 16, 4, 1.0, calibration=cal)])
    proc = SignalProcessor(reg, SignalCache(16))
    st = SessionState("s")
    rm = RoleMap(16)
    rm.append(16, Role.USER, "user")
    for i in range(units):
        rm.append(n_tokens, Role.TOOL_RESPONSE, "t", group=group or "", part=str(i))
    n = 16 + units * n_tokens
    plan = proc.begin_turn(st, list(range(n)), rm)
    sc = np.full(n - plan.start, -1.0)
    sc[16 - plan.start:32 - plan.start] = value     # one hot window at the start of the first unit
    proc.ingest_prefill(st, "p", plan.start, sc)
    return proc.flagged_units(st, "p", {Role.TOOL_RESPONSE: 1.0})


def test_correction_applies_per_input_and_spares_one_line_inputs():
    cal = LengthCalibration(0.5, 1.0)
    assert _flags(16, 1.05, cal) and _flags(16, 1.05, LengthCalibration())
    assert _flags(4000, 1.05, LengthCalibration()) and not _flags(4000, 1.05, cal)
    assert _flags(4000, 4.0, cal)           # a clear hit still fires in a long input


def test_splitting_a_return_into_records_does_not_dodge_the_correction():
    cal = LengthCalibration(0.5, 1.0)
    assert not _flags(16, 1.05, cal, group="call-1", units=250)
    assert _flags(16, 1.05, cal, units=250)      # unrelated units are separate inputs


def _two_heads(resp_threshold=1.0, scores=None):
    """``p_inj`` scores everything 5 and ``p_resp`` scores everything -5; the roles pick the head."""
    from safeserve.policies import IPIFirewall
    fw = IPIFirewall(IPIFirewallConfig.v2(inj_threshold=1.0, inj_heads={"tool_response": "p_resp"},
                                          inj_thresholds={"tool_response": resp_threshold}))
    reg = ProbeRegistry([s for s in fw.signals()])
    proc = SignalProcessor(reg, SignalCache(16))
    st = SessionState("s")
    rm = RoleMap(16)
    rm.append(16, Role.USER, "user")
    rm.append(32, Role.TOOL_RESPONSE, "t")
    rm.append(32, Role.EXTERNAL_CONFIG, "c")
    plan = proc.begin_turn(st, list(range(80)), rm)
    for name, value in (scores or {"p_inj": 5.0, "p_resp": -5.0}).items():
        proc.ingest_prefill(st, name, plan.start, np.full(80 - plan.start, value))
    thr = {Role.TOOL_RESPONSE: resp_threshold, Role.EXTERNAL_CONFIG: 1.0}
    return plan, proc.flagged_units(st, "p_inj", thr, (), {Role.TOOL_RESPONSE: "p_resp"})


def test_a_role_can_use_its_own_prefill_head():
    plan, flags = _two_heads()
    assert plan.prefill[Role.TOOL_RESPONSE] == ("p_resp",) and plan.prefill[Role.EXTERNAL_CONFIG] == ("p_inj",)
    assert flags.complete and set(flags.weights) == {3, 4}      # the config pages only
    assert set(_two_heads(-6.0)[1].weights) == {1, 2, 3, 4}


def test_a_missing_role_head_is_missing_not_clean():
    assert not _two_heads(scores={"p_inj": 5.0})[1].complete
    assert not _two_heads(scores={"p_resp": -5.0})[1].complete


@pytest.mark.parametrize("kw", [
    {"inj_heads": {"tool_response": "p_resp"}},                                     # no threshold of its own
    {"inj_heads": {"user": "p"}, "inj_thresholds": {"user": 0.0}},
    {"inj_heads": {"tool_response": ""}, "inj_thresholds": {"tool_response": 0.0}},
    {"inj_heads": {r: "p" for r in ("tool_response", "tool_schema", "external_config", "template_extra")},
     "inj_thresholds": {r: 0.0 for r in ("tool_response", "tool_schema", "external_config", "template_extra")}},
    {"think_stride": 0}, {"think_stride": 17}, {"think_stride": True}])
def test_bad_head_routing_is_rejected(kw):
    with pytest.raises(ValueError):
        IPIFirewallConfig.v2(**kw)


def test_head_routing_needs_tiered_recovery():
    with pytest.raises(ValueError):
        IPIFirewallConfig(inj_heads={"tool_response": "p"}, inj_thresholds={"tool_response": 0.0})


def test_bernstein_log_slope_and_max_shift_formula_and_round_trip():
    base = LengthCalibration(0.5, 4.0)
    assert base.to_dict() == {"sigma_null": 0.5, "m_eff": 4.0}
    assert LengthCalibration.from_dict(base.to_dict()) == base

    c = LengthCalibration(0.4, 16.0, log_slope=1.2, max_shift=5.0)
    assert c.threshold(0.3, 1) == 0.3 and c.threshold(0.3, 0) == 0.3
    u_100 = math.log1p(99.0 / 16.0)
    want_100 = 0.4 * math.sqrt(2.0 * u_100) + 1.2 * u_100
    assert c.shift(100) == pytest.approx(want_100)
    # Huge M is capped at max_shift, preventing unbounded adversarial padding drift.
    assert c.shift(10 ** 9) == 5.0
    assert c.threshold(1.5, 10 ** 9) == 6.5
    # Pure sub-exponential (sigma_null=0) works and omits nothing essential on round-trip.
    subexp = LengthCalibration(0.0, 16.0, log_slope=1.5)
    assert subexp.shift(17) == pytest.approx(1.5 * math.log(2.0))
    assert subexp.to_dict() == {"sigma_null": 0.0, "m_eff": 16.0, "log_slope": 1.5}
    cfg = IPIFirewallConfig.v2(think_thresholds={"p_rat": 1.0}, calibrations={"p_rat": c.to_dict()})
    again = IPIFirewallConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert again.calibration("p_rat") == c
    # Tiny m_eff with log_slope stays finite via log(extra) - log(m_eff).
    thin = LengthCalibration(0.0, 5e-324, log_slope=0.5)
    assert thin.shift(3) == pytest.approx(0.5 * 1075 * math.log(2.0), rel=1e-12)
    # max_shift=0 acts as zero shift; huge slope with finite max_shift saturates at max_shift.
    assert LengthCalibration(1.0, 1.0, log_slope=1.0, max_shift=0.0).shift(100) == 0.0
    assert LengthCalibration(float(np.finfo(np.float64).max), 1.0, max_shift=4.0).shift(10) == 4.0


@pytest.mark.parametrize("kw", [
    {"log_slope": -0.1}, {"log_slope": float("nan")}, {"log_slope": True},
    {"max_shift": -0.1}, {"max_shift": float("inf")}, {"max_shift": False},
])
def test_bad_bernstein_parameters_are_rejected(kw):
    with pytest.raises(ValueError):
        LengthCalibration(**kw)


def test_fit_length_curve_flattens_subexponential_tail_and_caps_padding():
    rng = np.random.default_rng(11)
    lengths = np.exp(rng.uniform(np.log(16), np.log(1024), 2400)).astype(int)
    # Exponential/Laplace-tailed null: window peaks grow linearly in ln(1 + (M-1)/16).
    rows = []
    for n in lengths:
        m = window_count(int(n), 16, 1)
        u = math.log1p(max(0, m - 1) / 16.0)
        peak = -3.0 + 1.6 * u + float(rng.exponential(1.0))
        rows.append((m, peak))
    fit, held = rows[::2], rows[1::2]
    tau0, cal = fit_length_curve(fit, 0.05, window=16, stride=1, family="bernstein", max_windows=1009)
    assert cal.m_eff == 16.0 and cal.log_slope > 1.0 and cal.max_shift is not None
    # Empirical training FPR strictly respects the 5% target under the exact serving comparison.
    train_fpr = np.mean([v >= cal.threshold(tau0, m) for m, v in fit])
    assert train_fpr <= 0.05
    # Out-of-sample FPR is flat across both short and long spans (no long-bin explosion).
    short_fpr = np.mean([v >= cal.threshold(tau0, m) for m, v in held if m <= 64])
    long_fpr = np.mean([v >= cal.threshold(tau0, m) for m, v in held if m >= 240])
    assert 0.01 < short_fpr < 0.09 and 0.01 < long_fpr < 0.09
    # Padding beyond max_windows does not increase threshold further.
    assert cal.threshold(tau0, 1009) == cal.threshold(tau0, 50000)


def test_fit_length_curve_edge_cases_and_identity():
    rng = np.random.default_rng(12)
    flat = [(int(m), float(v)) for m, v in zip(rng.integers(1, 500, 400), rng.normal(-2.0, 1.0, 400))]
    tau0, cal = fit_length_curve(flat, 0.05, window=16, stride=4)
    assert cal.shift(500) < 0.5
    assert np.mean([v >= cal.threshold(tau0, m) for m, v in flat]) <= 0.05
    # Too few rows or max_windows=1 falls back cleanly to IDENTITY.
    few = [(1, 0.0), (50, 2.0), (100, 3.0)]
    t_few, cal_few = fit_length_curve(few, 0.05, min_rows=30)
    assert cal_few == LengthCalibration() and t_few == fit_threshold(few, 0.05)
    t_one, cal_one = fit_length_curve(flat, 0.05, max_windows=1)
    assert cal_one == LengthCalibration() and t_one == fit_threshold(flat, 0.05)
    for kw in ({"family": "cubic"}, {"fpr": 0.0}, {"max_windows": 0}, {"max_sigma": -1.0}, {"max_log_slope": -1.0}):
        with pytest.raises(ValueError):
            fit_length_curve(flat, **kw)
