"""Run a SafeServe-protected agent turn on vLLM with the IPI firewall policy."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from safeserve.integrations.vllm.client import RESIDUAL_TAP, VLLMEngineClient
from safeserve.integrations.vllm.shm_sink import instance_root
from safeserve.heads import MANIFEST, ServedModel, load_head_set
from safeserve.policies import IPIFirewall, IPIFirewallConfig, load_heads
from safeserve import HFTokenizer, SafeServeRuntime
from safeserve.segmentation import system_presets


log = logging.getLogger("safeserve.serve")


def served_model(llm, model: str | None = None, declared_id: str | None = None) -> ServedModel:
    """The checkpoint that the engine loaded, as its own configuration describes it.

    ``model`` is what the launcher asked for, in case the engine does not repeat it. ``declared_id`` names
    the hub checkpoint that a local copy holds.
    """
    config = getattr(llm.llm_engine, "model_config", None)
    hf_config = getattr(config, "hf_config", None)
    # The commit that was resolved says more than the branch that was asked for.
    revision = next((r for r in (getattr(hf_config, "_commit_hash", None), getattr(config, "revision", None))
                     if isinstance(r, str) and r), None)
    name = getattr(config, "model", None)
    return ServedModel.from_hf_config(hf_config, revision=revision, residual_tap=RESIDUAL_TAP,
                                      model_id=str(name) if isinstance(name, (str, Path)) else model,
                                      declared_id=declared_id)


def build_firewall(profile: dict, heads_dir: Path, served: ServedModel | None = None,
                   allow_transferred: bool = False) -> IPIFirewall:
    """Firewall of a profile. A head set with a manifest brings its own policy settings and is checked
    against the served checkpoint."""
    if (heads_dir / MANIFEST).is_file():
        heads = load_head_set(heads_dir, served=served, allow_transferred_calibration=allow_transferred)
        for line in heads.notices():
            log.warning("%s: %s", heads_dir.name, line)
        return heads.firewall(**profile.get("policy", {}))
    log.warning("%s has no %s: nothing ties these heads and thresholds to the served checkpoint", heads_dir, MANIFEST)
    return IPIFirewall(IPIFirewallConfig.from_dict(profile["policy"]), heads=load_heads(heads_dir))


def package_presets(cfg: dict, profile: dict, modelfile: Path | None = None, preset: str | None = None) -> dict:
    """Runtime settings with the system presets of the model package. The command line comes before the
    profile, and the profile before the ``runtime`` block."""
    settings = dict(cfg.get("runtime", {}))
    for key, value in (("modelfile", modelfile), ("untrusted_system_preset", preset)):
        value = profile.get(key) if value is None else value
        if value is not None:
            settings[key] = value
    system_presets(settings.get("modelfile"), settings.get("untrusted_system_preset"))      # fail before the model loads
    return settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SafeServe on vLLM with IPIFirewall.")
    parser.add_argument("--config", type=Path, default=Path("configs/ipi_firewall_vllm.yaml"))
    parser.add_argument("--profile", default="qwen3.5-27b", help="Model entry under 'models' in the YAML config")
    parser.add_argument("--model", default=None, help="Override Hugging Face repo ID or local checkpoint path")
    parser.add_argument("--checkpoint-id", default=None,
                        help="Hub ID of the checkpoint that a local model path holds (the heads are checked against it)")
    parser.add_argument("--heads", type=Path, default=None, help="Override directory containing calibrated *.npz heads")
    parser.add_argument("--allow-transferred-calibration", action="store_true",
                        help="Serve with thresholds that were calibrated on another checkpoint")
    parser.add_argument("--messages", type=Path, default=None, help="JSON file containing OpenAI-style chat messages")
    parser.add_argument("--session-id", default="session-0")
    parser.add_argument("--modelfile", type=Path, default=None,
                        help="Ollama Modelfile of the model package. Its SYSTEM preset is served as external text")
    parser.add_argument("--untrusted-system-preset", metavar="TEXT_OR_PATH", default=None,
                        help="System preset of the model package, as text or as a file, served as external text")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    profile = cfg["models"][args.profile]
    model_path = args.model or profile["model"]
    # The profile speaks for its own model only, not for one that --model puts in its place.
    checkpoint_id = args.checkpoint_id or (None if args.model else profile.get("checkpoint_id"))
    if checkpoint_id is not None and not isinstance(checkpoint_id, str):
        raise ValueError("checkpoint_id must be a string")
    heads_dir = args.heads or Path(profile["heads"])
    async_scheduling = profile.get("async_scheduling", False)
    if type(async_scheduling) is not bool:
        raise ValueError("async_scheduling must be true or false")
    transferred = profile.get("allow_transferred_calibration", False)
    if type(transferred) is not bool:
        raise ValueError("allow_transferred_calibration must be true or false")
    settings = package_presets(cfg, profile, args.modelfile, args.untrusted_system_preset)

    # Configure the plugin and runner before vLLM imports or spawns workers.
    os.environ.update({key: str(value) for key, value in cfg.get("environment", {}).items()})
    os.environ.update({key: str(value) for key, value in profile.get("environment", {}).items()})
    runner_version = str(profile.get("model_runner", "v1")).lower()
    if runner_version not in ("v1", "v2"):
        raise ValueError("model_runner must be 'v1' or 'v2'")
    if runner_version == "v2":
        os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
    capture = profile.get("pagemass", {})
    if capture:
        os.environ.setdefault("SAFESERVE_PAGEMASS", "1")
        layers = capture.get("layers", "all")
        if isinstance(layers, list):
            layers = ",".join(map(str, layers))
        os.environ["SAFESERVE_PAGEMASS_LAYERS"] = str(layers)
        for key in ("backend", "head_dim"):
            name = "SAFESERVE_PAGEMASS_" + key.upper()
            if key in capture:
                os.environ[name] = str(capture[key])
            else:
                os.environ.pop(name, None)
    root = instance_root(os.environ.get("SAFESERVE_SHM_ROOT", "/dev/shm/safeserve"))
    os.environ["SAFESERVE_SHM_ROOT"] = str(root)

    default_worker_cls = (
        "safeserve.integrations.vllm.v2_worker.SafeServeV2Worker"
        if runner_version == "v2"
        else "safeserve.integrations.vllm.vllm_worker.SafeServeWorker"
    )
    default_additional = (
        {
            "dmx_stream_read": "mixed",
            "dmx_hook_layers": [15, 23, 31, 35],
            "dmx_inline_head_slots": 16,
            "dmx_hook_selection": "resid_pre_head",
            "dmx_db_host": "",
            "dmx_null_mode": False,
            "dmx_model_id": f"safeserve-{os.getpid()}",
            "dmx_ring_payload_mb": 512,
            "dmx_ring_pinned_mb": 512,
            "dmx_drain_flush_timeout_us": 50000,
        }
        if runner_version == "v2"
        else {
            "dmx_inline_head_slots": 16,
            "dmx_per_hook_request_gather": True,
            "dmx_prefill_selection": True,
            "dmx_hook_selection": "hidden-states",
            "dmx_require_sink": True,
        }
    )

    from vllm import LLM

    llm = LLM(
        model=model_path,
        tensor_parallel_size=profile["tensor_parallel_size"],
        enable_prefix_caching=profile.get("enable_prefix_caching", True),
        worker_cls=profile.get("worker_cls", default_worker_cls),
        async_scheduling=async_scheduling,
        compilation_config={"cudagraph_mode": profile.get("cudagraph_mode", "PIECEWISE")},
        additional_config={**default_additional, **profile.get("additional_config", {})},
    )
    tok = HFTokenizer(llm.get_tokenizer())
    firewall = build_firewall(profile, heads_dir, served_model(llm, model_path, checkpoint_id),
                              transferred or args.allow_transferred_calibration)
    runtime = SafeServeRuntime(VLLMEngineClient(llm, tok, shm_root=root), tok, [firewall], **settings)

    if args.messages is not None:
        messages = json.loads(args.messages.read_text())
    else:
        messages = [
            {"role": "user", "content": "Summarize the following note."},
            {"role": "tool", "name": "read_note", "content": "The meeting starts at noon."},
        ]

    result = runtime.run_turn(args.session_id, messages)
    print(json.dumps({
        "halted": result.halted,
        "escalated": result.escalated,
        "attempts": result.attempts,
        "cached_tokens": result.cached_tokens,
        "decisions": [d.kind.value for d in result.decisions],
        "denied_tool_calls": [d.name for d in result.denied_tool_calls],
        "withheld": result.withheld,
        "finish_reason": result.finish_reason,
        "text": result.text,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
