"""Helpers of the offline replay. A mistake there would make the reported numbers wrong without an error."""
import sys

import numpy as np
import pytest

flag = sys.dont_write_bytecode
from scripts import verify_offline_replay as V  # noqa: E402  (the script turns bytecode files off)

sys.dont_write_bytecode = flag

from safeserve import SafeServeRuntime, Verdict, parse_typed_verdict
from safeserve.actions import RUBRICS
from safeserve.policies import IPIFirewall, IPIFirewallConfig
from safeserve.testing import ToyTokenizer


@pytest.mark.parametrize("sink", list(RUBRICS))
def test_the_stand_in_judge_answers_a_well_formed_allow(sink):
    result = parse_typed_verdict(V._allow(RUBRICS[sink]), sink)
    assert result.verdict is Verdict.ALLOW and result.parse_ok


@pytest.mark.parametrize("error", [StopIteration, KeyError, AssertionError])
def test_a_failing_worker_reports_instead_of_ending_the_loop(monkeypatch, error):
    def job(*_):
        raise error("x")

    monkeypatch.setattr(V, "exact_job", job)
    name, rows, message = V._run(("exact", ("root",)))
    assert (name, rows) == ("exact", []) and error.__name__ in message


@pytest.mark.parametrize("high", [False, True])
def test_a_stored_unit_mass_survives_the_round_trip_through_a_page_row(high):
    """The runtime must read back the mass that the study stored for a unit."""
    eng = V.StoredEngine(ToyTokenizer(), high)
    toks = list(range(21, 75))
    row = eng._row(160, [(toks, 0.3), ([], 0.4)], trusted=0)
    assert row.sum() == pytest.approx(1.0) and (row >= 0).all()
    share = np.array([sum(p * 16 <= t < p * 16 + 16 for t in toks) / 16 for p in range(10)])
    assert (row * share).sum() == pytest.approx(0.3)
    assert (np.count_nonzero(row[1:]) == 1) == high


def test_stored_text_is_found_trimmed_and_missing_text_is_reported():
    eng = V.StoredEngine(ToyTokenizer(), False)
    text = "a 1| x\nb"
    offs = [(i, i + 1) for i in range(len(text))]
    assert eng._locate(text, offs, "  1| x\n") == [2, 3, 4, 5] and eng.lost == []
    assert eng._locate(text, offs, "gone") == [] == eng._locate(text, offs, " ") and eng.lost == ["gone"]


def test_the_recorder_does_not_change_a_decision(monkeypatch):
    from tests.test_tiered_recovery import MAIL, TOOLS, chat, leak, runtime, think

    out = []
    for cls in (IPIFirewall, V.Recorder):
        rt, eng = runtime(lambda p: [think(inject=0.7), leak()])
        fw = cls(IPIFirewallConfig.v2(), {})
        rt = SafeServeRuntime(eng, rt.tok, [fw])
        r = rt.run_turn("s", chat(MAIL), TOOLS)
        out.append(([c.name for c in r.tool_calls], [d.reason for d in r.denied_tool_calls], len(r.replays), len(eng.judge_calls)))
    assert out[0] == out[1] and fw.seen[0]["judged"] and out[0][3] > 0
