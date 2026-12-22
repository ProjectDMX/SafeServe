"""Startup fails closed (A13): malformed probe heads and probe geometry are rejected at load or registration."""
import pathlib

import numpy as np
import pytest

from safeserve.policies import IPIFirewall, load_heads
from safeserve import ProbeRegistry, ProbeSignal, Role
from safeserve.probes import LinearHead, ProbeSpec

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _save(directory, name="p_inj", **arrays):
    base = {"layers": np.array([15, 23]), "weights": np.ones((2, 4), dtype=np.float32),
            "bias": np.zeros(2, dtype=np.float32)}
    base.update(arrays)
    np.savez(directory / f"{name}.npz", **{k: v for k, v in base.items() if v is not None})


def test_a13_valid_heads_load_with_their_stored_dtype(tmp_path):
    _save(tmp_path, mean=np.zeros((2, 4), dtype=np.float32), std=np.full((2, 4), 2.0, dtype=np.float32))
    heads = load_heads(tmp_path)["p_inj"]
    assert [h.layer for h in heads] == [15, 23]
    assert heads[0].weight.dtype == np.float32 and heads[0].std.shape == (4,)
    _save(tmp_path, bias=np.array([0.5], dtype=np.float32))               # one shared bias broadcasts
    assert [h.bias for h in load_heads(tmp_path)["p_inj"]] == [0.5, 0.5]


@pytest.mark.parametrize("arrays,match", [
    ({"weights": np.array([[1.0, np.nan, 0, 0], [1, 1, 1, 1]])}, "non-finite weights"),
    ({"weights": np.array([[1.0, np.inf, 0, 0], [1, 1, 1, 1]])}, "non-finite weights"),
    ({"bias": np.array([0.0, np.nan])}, "non-finite bias"),
    ({"bias": np.zeros(3)}, "bias shape"),
    ({"std": np.zeros((2, 4))}, "std must be positive"),
    ({"std": np.full((2, 4), -1.0)}, "std must be positive"),
    ({"std": np.array([[1.0, 1, 1, np.nan], [1, 1, 1, 1]])}, "non-finite std"),
    ({"std": np.ones((2, 3))}, "std shape"),
    ({"std": np.ones((1, 4))}, "std shape"),
    ({"mean": np.ones((2, 5))}, "mean shape"),
    ({"mean": np.array([[np.inf, 0, 0, 0], [0, 0, 0, 0]])}, "non-finite mean"),
    ({"weights": np.ones((3, 4))}, "weights shape"),
    ({"weights": np.ones((2, 0))}, "weights shape"),
    ({"layers": np.array([15, 15])}, "duplicate layers"),
    ({"layers": np.array([15.5, 23.0])}, "layers must be integers"),
    ({"layers": np.array(["a", "b"])}, "layers must be integers"),
    ({"layers": np.array([-1, 23])}, "non-negative"),
    ({"layers": None}, "missing 'layers'"),
])
def test_a13_malformed_heads_raise_at_load(tmp_path, arrays, match):
    _save(tmp_path, **arrays)
    with pytest.raises(ValueError, match=match):
        load_heads(tmp_path)
    with pytest.raises(ValueError):          # allow_missing never admits a malformed head
        load_heads(tmp_path, allow_missing=True)


def test_a13_a_malformed_optional_head_also_fails(tmp_path):
    _save(tmp_path)
    _save(tmp_path, name="p_reply", std=np.zeros((2, 4)))
    with pytest.raises(ValueError, match="p_reply"):
        load_heads(tmp_path)


def test_a13_shipped_heads_pass_validation():
    for model in ("flash-next-125b", "qwen3.5-27b"):
        heads = load_heads(ROOT / "heads" / model, required=("p_inj", "p_tool", "p_reply", "p_refusal"))
        assert all(np.isfinite(h.weight).all() for hs in heads.values() for h in hs)


@pytest.mark.parametrize("window,stride", [(0, 4), (-1, 4), (16, 0), (16, -2), (16.0, 4), (True, 4)])
def test_a13_probe_geometry_is_rejected_at_registration(window, stride):
    with pytest.raises(ValueError, match="positive integer"):
        ProbeSpec("p", (Role.TOOL_RESPONSE,), [], "window_peak", window, stride)
    with pytest.raises(ValueError, match="positive integer"):
        ProbeSignal("p", Role.TOOL_RESPONSE, [], "window_peak", window, stride, 0.0)
    spec = ProbeSignal("p", Role.TOOL_RESPONSE, [], "window_peak", 16, 4, 0.0)
    spec.window, spec.stride = window, stride          # mutated after construction
    registry = ProbeRegistry()
    with pytest.raises(ValueError, match="positive integer"):
        registry.register(spec)
    assert "p" not in registry and registry.version == 0


def test_a13_firewall_with_valid_heads_registers(tmp_path):
    _save(tmp_path)
    heads = load_heads(tmp_path)
    fw = IPIFirewall(heads=heads)
    specs = {s.name: s for s in fw.signals()}
    assert specs["p_inj"].heads == heads["p_inj"] and isinstance(specs["p_inj"].heads[0], LinearHead)
    registry = ProbeRegistry(fw.signals())
    assert "p_inj" in registry
