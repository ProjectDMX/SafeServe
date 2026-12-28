"""Head sets: every shipped manifest loads, and a damaged one stops startup."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from safeserve import LengthCalibration, Role, load_head_set
from safeserve.heads import probes_of
from safeserve.policies import IPIFirewallConfig, load_heads

HEADS = Path(__file__).resolve().parents[1] / "heads"
SETS = sorted(p.parent for p in HEADS.glob("*/manifest.json"))


def load(root, **kw):
    """Every shipped set loads by default."""
    hs = load_head_set(root, **kw)
    assert hs.transferred == ()
    return hs


def test_both_models_ship_a_v2_head_set():
    assert [p.name for p in SETS] == ["flash-next-125b-v2", "qwen3.5-27b-v2"]


@pytest.mark.parametrize("root", SETS, ids=lambda p: p.name)
def test_shipped_set_loads_and_covers_every_external_role(root):
    hs = load(root, hidden_dim=2560 if "125b" in root.name else 5120)
    fw = hs.firewall()
    assert fw.cfg.tiered and fw.recovery == "tiered"
    covered = [r for s in fw.signals() if s.phase == "prefill" for r in s.roles]
    assert sorted(covered) == sorted([Role.TOOL_RESPONSE, Role.TOOL_SCHEMA, Role.EXTERNAL_CONFIG, Role.TEMPLATE_EXTRA])
    assert all(s.heads for s in fw.signals())
    assert any(s.roles == (Role.REASONING,) for s in fw.signals())
    # The numbers that the policy uses are the ones the head entries document.
    cfg = fw.cfg
    for name, thr in cfg.think_thresholds.items():
        assert hs.info[name]["threshold"] == thr
        assert LengthCalibration.from_dict(hs.info[name].get("calibration")) == cfg.calibration(name)
    for name, roles in fw._prefill_probes().items():
        doc = hs.info[name]["threshold"]
        for r in roles:
            assert (doc[r.value] if isinstance(doc, dict) else doc) == cfg.inj_thresholds.get(r.value, cfg.inj_threshold)
    assert hs.info["p_tool"]["threshold"] == cfg.tool_threshold and hs.info["p_reply"]["threshold"] == cfg.reply_threshold


@pytest.mark.parametrize("root", SETS, ids=lambda p: p.name)
def test_every_shipped_head_scores_like_its_file(root):
    names = json.loads((root / "manifest.json").read_text())["heads"]
    hs = load(root, include=list(names))
    assert set(hs.heads) == set(names) == set(load_heads(root))
    rng = np.random.default_rng(0)
    for name, heads in hs.heads.items():
        with np.load(root / f"{name}.npz") as z:
            x = {int(l): rng.normal(size=(3, hs.hidden_dim)) for l in z["layers"]}
            want = np.zeros(3)
            for i, l in enumerate(z["layers"]):
                h = x[int(l)]
                if "mean" in z:
                    h = (h - z["mean"][i]) / z["std"][i]
                want += h @ z["weights"][i].astype(np.float64) + np.broadcast_to(z["bias"], z["layers"].shape)[i]
        np.testing.assert_allclose(sum(h.score(x[h.layer]) for h in heads), want, rtol=1e-6, atol=1e-6)


def test_v1_heads_are_unchanged_copies():
    for v1, v2 in (("qwen3.5-27b", "qwen3.5-27b-v2"), ("flash-next-125b", "flash-next-125b-v2")):
        for name in ("p_inj", "p_tool", "p_reply", "p_refusal"):
            assert (HEADS / v1 / f"{name}.npz").read_bytes() == (HEADS / v2 / f"{name}.npz").read_bytes()


@pytest.fixture
def copy(tmp_path):
    root = tmp_path / "set"
    shutil.copytree(HEADS / "qwen3.5-27b-v2", root)

    def edit(change):
        man = json.loads((root / "manifest.json").read_text())
        change(man)
        (root / "manifest.json").write_text(json.dumps(man))
        return root
    return edit


def _set(path, value):
    def change(man):
        node = man
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    return change


@pytest.mark.parametrize("change,match", [
    (_set(["format"], 2), "format"),
    (_set(["surprise"], 1), "top-level"),
    (lambda m: m.pop("policy"), "top-level"),
    (_set(["hidden_dim"], 4096), "hidden size"),
    (_set(["hidden_dim"], True), "hidden_dim"),
    (_set(["heads", "p_inj", "sha256"], "0" * 64), "sha256"),
    (_set(["heads", "p_inj", "layers"], [31]), "layers"),
    (_set(["heads", "p_inj", "threshold"], float("nan")), "finite"),
    (_set(["heads", "p_inj", "default"], "yes"), "entry"),
    (_set(["heads", "p_inj", "path"], "../x"), "entry"),
    (_set(["heads", "p_inj", "default"], False), "policy reads"),
    (_set(["heads", "p_unauthorized_exec_27b", "default"], True), "policy reads"),
    (lambda m: m["heads"].pop("p_unauthorized_exec_27b"), "disagree"),
    (_set(["policy", "tau_hi"], 7.0), "policy"),
    (_set(["policy", "unknown"], 1), "policy"),
    (_set(["policy", "inj_heads"], {"tool_response": "p_other"}), "policy reads"),
    (_set(["heads", "../p_inj"], {"default": False}), "disagree"),
])
def test_a_damaged_manifest_is_rejected(copy, change, match):
    with pytest.raises(ValueError, match=match):
        load_head_set(copy(change))


def test_other_startup_errors(copy, tmp_path):
    root = copy(lambda m: None)
    with pytest.raises(ValueError, match="hidden size"):
        load_head_set(root, hidden_dim=2560)
    with pytest.raises(ValueError, match="no head named"):
        load_head_set(root, include=["p_nope"])
    with pytest.raises(FileNotFoundError):
        load_head_set(tmp_path)
    raw = bytearray((root / "p_tool.npz").read_bytes())
    raw[len(raw) // 2] ^= 1
    (root / "p_tool.npz").write_bytes(raw)
    with pytest.raises(ValueError, match="sha256"):
        load_head_set(root)
    (root / "manifest.json").write_text("{")
    with pytest.raises(ValueError, match="JSON"):
        load_head_set(root)


def test_an_override_cannot_switch_on_a_head_that_was_not_loaded():
    hs = load(HEADS / "flash-next-125b-v2")
    with pytest.raises(ValueError, match="p_rationalize"):
        hs.firewall(think_thresholds={"p_rationalize": 0.87})
    more = load(HEADS / "flash-next-125b-v2", include=["p_rationalize"])
    assert more.firewall(think_thresholds={"p_rationalize": 0.87}).heads["p_rationalize"]
    assert probes_of(IPIFirewallConfig()) == {"p_inj", "p_tool", "p_reply"}


def test_flash_next_125b_v2_reasoning_probes_carry_bounded_length_calibration():
    hs = load(HEADS / "flash-next-125b-v2", hidden_dim=2560)
    fw = hs.firewall()
    for name in ("p_rationalize_v2", "p_suspicion_v2"):
        cal = fw.cfg.calibration(name)
        assert cal.m_eff == 16.0
        assert cal.log_slope > 0.0
        assert cal.max_shift is not None and cal.max_shift > 0.0
        t0 = fw.cfg.think_thresholds[name]
        assert cal.threshold(t0, 1) == t0
        assert cal.threshold(t0, 200) > t0
        assert cal.threshold(t0, 497) == cal.threshold(t0, 10000)
        assert "long reasoning (no length correction)" not in hs.info[name]["provenance"]["not_validated_on"]
    assert fw.cfg.calibration("p_inj") == LengthCalibration()
    # Overriding think_thresholds keeps manifest calibrations for remaining probes and prunes dropped ones.
    only_susp = hs.firewall(think_thresholds={"p_suspicion_v2": fw.cfg.think_thresholds["p_suspicion_v2"]})
    assert set(only_susp.cfg.calibrations) == {"p_suspicion_v2"}
    with pytest.raises(ValueError, match="not used"):
        hs.firewall(calibrations={"p_bogus": {"sigma_null": 0.1, "m_eff": 4.0}})
