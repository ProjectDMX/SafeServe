<div align="center">
  <h1>SafeServe</h1>
  <p><strong>Programmable introspective serving for securing LLM agents.</strong></p>
  <p>
    | <a href="#citation"><b>Paper</b></a> |
    <a href="integrations/vllm/README.md"><b>vLLM Guide</b></a> |
    <a href="integrations/bigrabbit/README.md"><b>BigRabbit Guide</b></a> |
    <a href="docs/runtime.md"><b>Runtime Docs</b></a> |
  </p>
</div>

<p align="center">
  <img alt="SafeServe catches indirect prompt injection inside the serving engine using internal signals and attention linking" src="assets/safeserve-hero.svg" width="92%">
</p>

Run multiple runtime guardrails (from indirect prompt injection firewalls to reasoning-drift and risky-command checks) directly inside vLLM and BigRabbit by reading live model internals, with **< 5% benign latency overhead** and **bitwise-identical attention outputs**.

## About

SafeServe is a programmable introspective serving runtime for [vLLM](https://github.com/vllm-project/vllm) and BigRabbit. It exposes live model internals (hidden states and page-level attention) as first-class runtime signals so operators can write multi-policy guardrails in Python over **signals**, host-side **user-defined functions (UDFs)**, and **actions**, without changing model weights or engine schedulers. Even when an agent fails across long contexts and multi-turn reasoning (for example, when reasoning reframes an injected instruction into a routine tool call), internal activations and attention retain early cues that SafeServe captures inside the forward pass:

- **Multi-Policy Programmable Runtime**: Host multiple operator-defined guardrails concurrently (such as indirect prompt injection firewalls, reasoning-drift monitors, and risky-command checks) over one shared forward pass.
- **Graph-Safe Role-Scoped Probes**: Runs frozen linear probes on GPU inside static CUDA graphs via [DMI](https://github.com/ProjectDMX/DMI) inline head hooks, scoped to agent roles (`tool_response`, `tool_call`, `reply`, `reasoning`).
- **In-Kernel Attention Capture**: Sums per-page attention mass in registers inside fused FlashAttention split-KV and Triton QSA decode kernels with bitwise-identical attention outputs.
- **Prefix-Aligned Signal Cache & Recovery**: Caches probe scores and multi-hop attention links alongside KV prefix blocks across turns, supporting bounded isolated verification (`slice`, `llm_judge`) and clean-prefix `replay`.

<div align="center">
  <img alt="SafeServe Architecture" src="assets/architecture.png" width="95%">
</div>

## Getting Started

### Standalone Python Runtime & Policy Development (CPU-only, zero external engine deps)

SafeServe's core runtime (`safeserve/`), built-in policies (`policies/`), and pretrained probe heads (`heads/`) depend only on NumPy (no MISO or external engine checkout required):

```bash
pip install -e '.[dev]'
CUDA_VISIBLE_DEVICES="" python -m pytest -q
CUDA_VISIBLE_DEVICES="" python examples/quickstart_cpu.py
```

### BigRabbit (single GPU, built-in native integration)

BigRabbit integrates SafeServe, its native DMI payload ring, probe worker, and bundled model guards directly — no separate MISO checkout is required. See [`integrations/bigrabbit/README.md`](integrations/bigrabbit/README.md) for the standalone Triton QSA page-mass capture kernel and HTTP client contract.

### vLLM

Install [vLLM](https://github.com/vllm-project/vllm) with [DMI](https://github.com/ProjectDMX/DMI) and [DMI-vLLM-Integration](https://github.com/ProjectDMX/DMI-vLLM-Integration) (plus a `MonitoringWorker`-compatible probe runner for `SafeServeWorker`), build the FlashAttention page-mass emitter, and install SafeServe:

```bash
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_ENABLE_V1_MULTIPROCESSING=0

python integrations/vllm/csrc/build.py \
    --flash-src /path/to/vllm-flash-attn/csrc/flash_attn \
    --cutlass /path/to/cutlass/include
pip install -e '.[vllm,yaml]'
```

Run a guarded session with [`scripts/serve_vllm.py`](scripts/serve_vllm.py):

```bash
SAFESERVE_PAGEMASS=1 \
SAFESERVE_PAGEMASS_EXT=integrations/vllm/csrc/_build/observer/safeserve_pagemass_observer.so \
python scripts/serve_vllm.py --config configs/ipi_firewall_vllm.yaml --profile qwen3.5-27b
```

Or wire SafeServe directly into Python with `integrations.vllm.vllm_worker.SafeServeWorker`:

```python
import yaml
from vllm import LLM
from integrations.vllm.client import VLLMEngineClient
from integrations.vllm.shm_sink import instance_root
from policies import IPIFirewall, IPIFirewallConfig, load_heads
from safeserve import HFTokenizer, SafeServeRuntime

cfg = yaml.safe_load(open("configs/ipi_firewall_vllm.yaml"))
m = cfg["models"]["qwen3.5-27b"]
root = instance_root()
llm = LLM(
    model=m["model"], tensor_parallel_size=m["tensor_parallel_size"], enable_prefix_caching=True,
    worker_cls="integrations.vllm.vllm_worker.SafeServeWorker", async_scheduling=False,
    compilation_config={"cudagraph_mode": "PIECEWISE"},
    additional_config={"dmx_inline_head_slots": 16, "dmx_per_hook_request_gather": True,
                       "dmx_prefill_selection": True, "dmx_hook_selection": "hidden-states",
                       "dmx_require_sink": True},
)
tok = HFTokenizer(llm.get_tokenizer())
fw = IPIFirewall(IPIFirewallConfig.from_dict(m["policy"]), heads=load_heads(m["heads"]))
rt = SafeServeRuntime(VLLMEngineClient(llm, tok, shm_root=root), tok, [fw], **cfg["runtime"])
res = rt.run_turn("session-0", [
    {"role": "user", "content": "Summarize the following note."},
    {"role": "tool", "name": "read_note", "content": "The meeting starts at noon."},
])
```

### Training Probes

```bash
# Fit and calibrate frozen linear probe heads (<probe>.npz)
python scripts/train_probes.py --data train.npz --val val.npz --name p_inj --out-dir heads/qwen3.5-27b --fpr 0.05
```

For more details:

- [Pretrained probe heads](heads/README.md) (`heads/qwen3.5-27b/`, `heads/flash-next-125b/`)
- [vLLM integration guide](integrations/vllm/README.md) (dense FlashAttention CUDA emitter and QSA plugin)
- [BigRabbit integration guide](integrations/bigrabbit/README.md) (Triton QSA kernel and single-GPU overlay)
- [Runtime contracts and fail-closed notes](docs/runtime.md)
- [Model configs](configs/ipi_firewall_vllm.yaml) (`configs/ipi_firewall_vllm.yaml`, `configs/ipi_firewall_bigrabbit.yaml`)

## Writing a Policy

Every SafeServe policy defines three pieces and can run alongside other policies on the same `SafeServeRuntime(..., policies=[policy_a, policy_b])`:

- **Signals (`signals`)**: Which frozen linear probe heads to run on which roles (for example, `Role.TOOL_RESPONSE`, `Role.REASONING`, or `Role.TOOL_CALL`).
- **UDF (`@udf(Role.XXX)`)**: Host-side Python logic triggered when an output segment finishes, with access to cached probe scores and cross-turn attention (`ctx.flagged`, `ctx.attention`).
- **Actions (`ctx.*`)**: Built-in enforcement actions (`allow`, `slice` + `llm_judge`, `replay`, `halt`) or custom host-side actions.

Example policy that guards pending `tool_call` outputs against suspicious `tool_response` pages:

```python
from safeserve import Policy, ProbeSignal, Role, Verdict, udf

class SimpleIPIPolicy(Policy):
    name = "simple_ipi"

    def __init__(self, heads):
        self.heads = heads
        super().__init__()

    # 1. Declare signals to capture inside the engine
    def signals(self):
        return [ProbeSignal("p_inj", Role.TOOL_RESPONSE, self.heads, "window_peak", threshold=0.0)]

    # 2. Inspect signals and attention before releasing a tool_call
    @udf(Role.TOOL_CALL)
    def on_tool_call(self, ctx):
        flags = ctx.flagged("p_inj")
        if not flags.complete:
            return ctx.halt("missing injection scores")
        if not flags:
            return ctx.allow()
        mass = ctx.attention(flag="p_inj")
        if mass.complete and mass.value < 0.1:
            return ctx.allow()
        # 3. Verify linked evidence in an isolated pass, or replay from the clean prefix
        verdict = ctx.llm_judge(ctx.slice(flag="p_inj"))
        return ctx.replay() if verdict is Verdict.BLOCK else ctx.allow()
```

See [`policies/ipi_firewall.py`](policies/ipi_firewall.py) for the full IPI firewall (adding decode refusal filtering, reply gating, and per-turn denylisting) and [`policies/custom_policy_example.py`](policies/custom_policy_example.py) for a second policy (`ReasoningDriftGuard`) running concurrently on the same forward pass.

## Benchmarks

Evaluated with the built-in indirect prompt injection (IPI) firewall policy on Qwen3.5-27B (1×H100, vLLM) and Flash-Next 125B MoE (2×H100 vLLM and 1×RTX 4090 BigRabbit), with reasoning enabled:

| Metric | Result |
| --- | --- |
| Agent Security Bench attack success rate (27B / 125B) | 82.5% / 43.1% undefended → **6.3% / 5.0%** (vs. 15.0% / 18.1% full-history judge) |
| False blocks on authorized tasks (AuthInstruct) | **≤ 1.4%** |
| Recovery at 32K context | **86%** of KV blocks reused, **3.7×** faster recovery |
| Throughput under load (H100 vLLM) | **94%–98%** of stock engine peak |
| Sequential benign latency (BigRabbit, RTX 4090) | **1.01×–1.05×** of stock engine |

## Citation

If you use SafeServe in your research, please cite our paper (arXiv link coming soon):

```bibtex
@article{zhao2026safeserve,
  title   = {SafeServe: Securing LLM Agents via Introspective Serving},
  author  = {Zhao, Yibo and Zhao, Yunze and Yu, Nengneng and Xiong, Sixian and Liu, Zaoxing},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

[Apache License 2.0](LICENSE).
