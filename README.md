<div align="center">
  <h1>SafeServe</h1>
  <p><strong>Secure LLM agents by reading what the model computes, not just what it outputs.</strong></p>
  <p>
    | <a href="#citation"><b>Paper</b></a> |
    <a href="integrations/vllm/README.md"><b>vLLM Guide</b></a> |
    <a href="integrations/bigrabbit/README.md"><b>BigRabbit Guide</b></a> |
    <a href="docs/runtime.md"><b>Runtime Docs</b></a> |
    <a href="https://github.com/ProjectDMX/MISO"><b>MISO</b></a> |
    <a href="https://github.com/ProjectDMX/BigRabbit"><b>BigRabbit</b></a> |
  </p>
</div>

Stop indirect prompt injections inside the serving engine with up to **8× lower attack success**, **≤ 1.4% false blocks** on authorized tasks, and **< 5% benign latency overhead** on 27B–125B reasoning models.

## About

SafeServe is an introspective serving runtime for [vLLM](https://github.com/vllm-project/vllm) and [BigRabbit](https://github.com/ProjectDMX/BigRabbit). Even when an agent gets hijacked over long contexts and multi-turn reasoning, the model's internal activations already carry early signs of suspicious instructions and resistance before reasoning reframes the injection into a routine call. SafeServe captures those signals directly inside the forward pass so guardrails can verify actions before they execute:

- **Graph-Safe Role-Scoped Probes**: Runs frozen linear probes on GPU inside static CUDA graphs via [MISO](https://github.com/ProjectDMX/MISO) and [DMI](https://github.com/ProjectDMX/DMI), scoped to agent roles (`tool_response`, `tool_call`, `reply`, `reasoning`).
- **In-Kernel Attention Capture**: Sums per-page attention mass in registers inside fused FlashAttention split-KV and Triton QSA decode kernels with bitwise-identical attention outputs.
- **Prefix-Aligned Signal Cache**: Caches probe scores and multi-hop attention links alongside KV prefix blocks so multi-turn prefix hits reuse prior signals without re-prefilling.
- **Programmable Policies & Clean-Prefix Replay**: Express guardrails as short Python UDFs (`allow`, `slice`, `llm_judge`, `replay`) that isolate linked evidence pages for verification and recover from the longest clean KV prefix on a block.

<div align="center">
  <img alt="SafeServe Architecture" src="assets/architecture.png" width="95%">
</div>

## Policy in 15 Lines

```python
from safeserve import Policy, ProbeSignal, Role, Verdict, udf

class SimpleIPIPolicy(Policy):
    name = "simple_ipi"

    def __init__(self, heads):
        self.heads = heads
        super().__init__()

    def signals(self):
        return [ProbeSignal("p_inj", Role.TOOL_RESPONSE, self.heads, "window_peak", threshold=0.0)]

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
        verdict = ctx.llm_judge(ctx.slice(flag="p_inj"))
        return ctx.replay() if verdict is Verdict.BLOCK else ctx.allow()
```

See [`policies/ipi_firewall.py`](policies/ipi_firewall.py) for the full IPI firewall (adding decode refusal filtering, reply gating, and per-turn denylisting) and [`policies/custom_policy_example.py`](policies/custom_policy_example.py) for a second policy running concurrently on the same forward pass.

## Getting Started

### vLLM

Install [MISO](https://github.com/ProjectDMX/MISO#setup) (vLLM, DMI, DMI-vLLM-Integration, and MISO), build the FlashAttention page-mass emitter, and install SafeServe:

```bash
source /path/to/MISO/env.sh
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

### BigRabbit (single GPU)

Run Flash-Next 125B locally on a single 24 GB RTX 4090 with QSA sparse attention and MoE CPU offloading:

```bash
pip install -e '.[bigrabbit]'
export PYTHONPATH=$PWD:$PWD/integrations/bigrabbit:$PYTHONPATH
SAFESERVE_SERVE=1 SAFESERVE_PAGEMASS=1 SAFESERVE_QSA_LAYERS=15,19,23 \
    python -m miso.serve --config configs/miso_qwen38_flash_next_bigrabbit.json
```

### Training Probes & Running Tests

```bash
# Fit and calibrate frozen linear probe heads (<probe>.npz)
python scripts/train_probes.py --data train.npz --val val.npz --name p_inj --out-dir heads/qwen3.5-27b --fpr 0.05

# Run the offline CPU test suite (and optional no-GPU walkthrough)
pip install -e '.[dev]'
CUDA_VISIBLE_DEVICES="" python -m pytest -q
CUDA_VISIBLE_DEVICES="" python examples/quickstart_cpu.py
```

For more details:

- [vLLM integration guide](integrations/vllm/README.md) (dense FlashAttention CUDA emitter and QSA plugin)
- [BigRabbit integration guide](integrations/bigrabbit/README.md) (Triton QSA kernel and single-GPU overlay)
- [Runtime contracts and fail-closed notes](docs/runtime.md)
- [Model configs](configs/ipi_firewall_vllm.yaml) (`configs/ipi_firewall_vllm.yaml`, `configs/ipi_firewall_bigrabbit.yaml`)

## Benchmarks

Measured on Qwen3.5-27B (1×H100, vLLM) and Flash-Next 125B MoE (2×H100 vLLM and 1×RTX 4090 BigRabbit), with reasoning enabled:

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
