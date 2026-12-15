"""Run a SafeServe-protected agent turn on vLLM with the IPI firewall policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from vllm import LLM

from integrations.vllm.client import VLLMEngineClient
from integrations.vllm.shm_sink import instance_root
from policies import IPIFirewall, IPIFirewallConfig, load_heads
from safeserve import HFTokenizer, SafeServeRuntime


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SafeServe on vLLM with IPIFirewall.")
    parser.add_argument("--config", type=Path, default=Path("configs/ipi_firewall_vllm.yaml"))
    parser.add_argument("--profile", default="qwen3.5-27b", help="Model entry under 'models' in the YAML config")
    parser.add_argument("--model", default=None, help="Override Hugging Face repo ID or local checkpoint path")
    parser.add_argument("--heads", type=Path, default=None, help="Override directory containing calibrated *.npz heads")
    parser.add_argument("--messages", type=Path, default=None, help="JSON file containing OpenAI-style chat messages")
    parser.add_argument("--session-id", default="session-0")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    profile = cfg["models"][args.profile]
    model_path = args.model or profile["model"]
    heads_dir = args.heads or Path(profile["heads"])

    # Allocate the per-instance shared-memory directory before spawning workers.
    root = instance_root()
    llm = LLM(
        model=model_path,
        tensor_parallel_size=profile["tensor_parallel_size"],
        enable_prefix_caching=profile.get("enable_prefix_caching", True),
        worker_cls="integrations.vllm.vllm_worker.SafeServeWorker",
        async_scheduling=False,
        compilation_config={"cudagraph_mode": profile.get("cudagraph_mode", "PIECEWISE")},
        additional_config={
            "dmx_inline_head_slots": 16,
            "dmx_per_hook_request_gather": True,
            "dmx_prefill_selection": True,
            "dmx_hook_selection": "hidden-states",
            "dmx_require_sink": True,
        },
    )
    tok = HFTokenizer(llm.get_tokenizer())
    firewall = IPIFirewall(
        IPIFirewallConfig.from_dict(profile["policy"]),
        heads=load_heads(heads_dir),
    )
    runtime = SafeServeRuntime(VLLMEngineClient(llm, tok, shm_root=root), tok, [firewall], **cfg["runtime"])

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
        "text": result.text,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
