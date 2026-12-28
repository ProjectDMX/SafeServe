"""The shipped vLLM profiles: every one launches with full decode graphs and async scheduling, and
builds the runtime it describes."""
import os
import sys
import types
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from scripts import serve_vllm
from safeserve import Role

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [ROOT / "configs" / f for f in ("ipi_firewall_vllm.yaml", "ipi_firewall_v2_vllm.yaml")]
PROFILES = {name: path for path in CONFIGS for name in yaml.safe_load(path.read_text())["models"]}


class _Runtime(Exception):
    """Raised in place of serving, with what the launcher assembled."""


HF = {"27b": dict(model_type="qwen3_5", quantization_config={"quant_method": "fp8"},
                  text_config=dict(hidden_size=5120, num_hidden_layers=64)),
      "125b": dict(model_type="qwen4_exp", text_config=dict(hidden_size=2560, num_hidden_layers=48),
                   quantization_config={"quant_method": "modelopt", "config_groups": {
                       "a": {"weights": {"type": "float", "num_bits": 4}},
                       "b": {"weights": {"type": "float", "num_bits": 8}}}})}


def _launch(monkeypatch, tmp_path, profile, change=None, hf=None, args=None):
    cfg = yaml.safe_load(PROFILES[profile].read_text())
    cfg["environment"]["SAFESERVE_SHM_ROOT"] = str(tmp_path / "shm")
    for p in cfg["models"].values():
        p["heads"] = str(ROOT / p["heads"])
    if change:
        change(cfg["models"][profile])
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(os, "environ", os.environ.copy())
    seen = {}
    size = "125b" if "125b" in profile else "27b"
    hf = {**HF[size], **(hf or {})}
    hf = types.SimpleNamespace(**{**hf, "text_config": types.SimpleNamespace(**hf["text_config"])})
    if args is None:            # the 125B profiles name a local copy, so the launcher has to be told of what
        args = ["--checkpoint-id", "nvidia/Qwen3.8-Flash-Next-NVFP4"] if size == "125b" else []

    class LLM:
        def __init__(self, **kw):
            seen["llm"] = kw
            self.llm_engine = types.SimpleNamespace(model_config=types.SimpleNamespace(hf_config=hf))

        def get_tokenizer(self):
            return object()

    def runtime(client, tok, policies, **kw):
        seen.update(policies=policies, runtime=kw)
        raise _Runtime

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM))
    monkeypatch.setattr(serve_vllm, "HFTokenizer", lambda tok: tok)
    monkeypatch.setattr(serve_vllm, "VLLMEngineClient", lambda *a, **kw: None)
    monkeypatch.setattr(serve_vllm, "SafeServeRuntime", runtime)
    with pytest.raises(_Runtime):
        serve_vllm.main(["--config", str(path), "--profile", profile, *args])
    return seen


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_profile_launches_with_full_decode_graphs_and_async_scheduling(monkeypatch, tmp_path, profile):
    seen = _launch(monkeypatch, tmp_path, profile)
    assert seen["llm"]["async_scheduling"] is True
    assert seen["llm"]["compilation_config"] == {"cudagraph_mode": "FULL_AND_PIECEWISE"}
    fw, = seen["policies"]
    assert fw.cfg.tiered == profile.endswith("-v2")
    assert all(s.heads for s in fw.signals())


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_profile_settings_are_accepted_by_the_runtime(monkeypatch, tmp_path, profile):
    from safeserve import SafeServeRuntime
    from safeserve.template import SegmentedChatRenderer
    from safeserve.testing import SimulatedEngine, ToyTokenizer

    seen = _launch(monkeypatch, tmp_path, profile)
    tok = ToyTokenizer()
    rt = SafeServeRuntime(SimulatedEngine(tok, lambda text: []), tok, seen["policies"], **seen["runtime"])
    assert rt.tiered == profile.endswith("-v2") == isinstance(rt.renderer, SegmentedChatRenderer)
    want = {"turn", 2} if rt.tiered else {"atoms", 1}
    assert {rt.gate_mode, rt.max_retries} == want
    covered = {r for s in rt.registry if s.phase == "prefill" for r in s.roles}
    assert (Role.TEMPLATE_EXTRA in covered) == rt.tiered and Role.TOOL_RESPONSE in covered


def test_both_configs_cover_the_same_models_with_the_same_serving_settings():
    v1, v2 = (yaml.safe_load(p.read_text()) for p in CONFIGS)
    assert v1["environment"] == v2["environment"]
    assert {f"{name}-v2" for name in v1["models"]} == set(v2["models"])
    for name, old in v1["models"].items():
        new = v2["models"][f"{name}-v2"]
        assert {k: v for k, v in old.items() if k not in ("policy", "heads", "model", "allow_transferred_calibration")} \
            == {k: v for k, v in new.items() if k not in ("policy", "heads", "model", "allow_transferred_calibration")}


def test_synchronous_scheduling_stays_available(monkeypatch, tmp_path):
    for value in (False, None):
        def change(p):
            p.pop("async_scheduling")
            p.pop("cudagraph_mode")
            if value is not None:
                p["async_scheduling"] = value
        seen = _launch(monkeypatch, tmp_path, "qwen3.5-27b", change)
        assert seen["llm"]["async_scheduling"] is False
        assert seen["llm"]["compilation_config"] == {"cudagraph_mode": "PIECEWISE"}


def test_launcher_rejects_what_it_cannot_serve(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="async_scheduling"):
        _launch(monkeypatch, tmp_path, "qwen3.5-27b", lambda p: p.update(async_scheduling="yes"))
    with pytest.raises(ValueError, match="hidden size"):        # the heads of another model
        _launch(monkeypatch, tmp_path, "qwen3.5-27b-v2", hf={"text_config": HF["125b"]["text_config"]})
    with pytest.raises(KeyError):
        _launch(monkeypatch, tmp_path, "qwen3.5-27b", lambda p: p.pop("policy"))


def test_a_profile_can_override_single_manifest_settings(monkeypatch, tmp_path):
    seen = _launch(monkeypatch, tmp_path, "qwen3.5-27b-v2", lambda p: p.update(policy={"judge_read_only": True}))
    cfg = seen["policies"][0].cfg
    assert cfg.judge_read_only and cfg.inj_heads == {"tool_response": "p_inj_27b_fp8"}
