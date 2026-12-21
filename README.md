<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/safeserve-logo-dark.svg">
    <img alt="SafeServe" src="assets/safeserve-logo-light.svg" width="320">
  </picture>
  <p><strong>Programmable introspective serving for securing LLM agents.</strong></p>
  <p>
    | <a href="https://arxiv.org/abs/2612.25579"><b>Paper</b></a> |
    <a href="integrations/bigrabbit/README.md"><b>BigRabbit Guide</b></a> |
    <a href="integrations/vllm/README.md"><b>vLLM Guide</b></a> |
    <a href="docs/runtime.md"><b>Runtime Docs</b></a> |
  </p>
</div>

<p align="center">
  <img alt="SafeServe catches indirect prompt injection inside the serving engine using internal signals and attention linking" src="assets/safeserve-hero.svg" width="92%">
</p>

Run multiple runtime guardrails (from indirect prompt injection firewalls to reasoning-drift monitors) directly inside vLLM and BigRabbit by reading live model internals, with **< 5% benign latency overhead** and **bitwise-identical attention outputs**.

## About

SafeServe is a programmable introspective serving runtime for [vLLM](https://github.com/vllm-project/vllm) and BigRabbit. It exposes live model internals (hidden states and page-level attention) as first-class runtime signals so operators can write multi-policy guardrails in Python over **signals**, host-side **user-defined functions (UDFs)**, and **actions**, without changing model weights or engine schedulers. Even when an agent fails across long contexts and multi-turn reasoning (for example, when reasoning reframes an injected instruction into a routine tool call), internal activations and attention retain early cues that SafeServe captures inside the forward pass:

- **Multi-Policy Programmable Runtime**: Host multiple operator-defined guardrails concurrently (such as indirect prompt injection firewalls and reasoning-drift monitors) over one shared forward pass.
- **Graph-Safe Role-Scoped Probes**: Runs frozen linear probes on GPU inside static CUDA graphs via [DMI](https://github.com/ProjectDMX/DMI) inline head hooks, scoped to agent roles (`tool_response`, `tool_call`, `reply`, `reasoning`).
- **In-Kernel Attention Capture**: Sums per-page attention mass in registers inside fused FlashAttention split-KV and Triton QSA decode kernels with bitwise-identical attention outputs.
- **Prefix-Aligned Signal Cache & Recovery**: Caches probe scores and multi-hop attention links alongside KV prefix blocks across turns, supporting bounded isolated verification (`slice`, `llm_judge`) and clean-prefix `replay`.

<div align="center">
  <img alt="SafeServe Architecture" src="assets/architecture.png" width="95%">
</div>

## Getting Started

| Mode | Target | Guide |
| --- | --- | --- |
| **Standalone Python (CPU)** | Policy authoring, unit tests, and offline replay (NumPy only) | Quick Start below |
| **BigRabbit** | Single-GPU serving (e.g., Flash-Next 125B on 1×RTX 4090) with native bundled SafeServe & DMI | [`integrations/bigrabbit/README.md`](integrations/bigrabbit/README.md) |
| **vLLM** | Multi-GPU / H100 serving (dense FlashAttention CUDA emitter & QSA plugin) | [`integrations/vllm/README.md`](integrations/vllm/README.md) |

Run the standalone CPU runtime and test suite with zero external engine dependencies:

```bash
pip install -e '.[dev]'
CUDA_VISIBLE_DEVICES="" python -m pytest -q
CUDA_VISIBLE_DEVICES="" python examples/quickstart_cpu.py
```

Additional guides:

- [Pretrained probe heads & training CLI](heads/README.md) (`heads/qwen3.5-27b/`, `heads/flash-next-125b/`)
- [vLLM integration guide](integrations/vllm/README.md) (`csrc/build.py`, `scripts/serve_vllm.py`, `SafeServeWorker`)
- [BigRabbit integration guide](integrations/bigrabbit/README.md) (native `br serve`, Triton QSA kernel, HTTP client)
- [Runtime contracts and fail-closed notes](docs/runtime.md) · [Model configs](configs/ipi_firewall_vllm.yaml) (`configs/ipi_firewall_vllm.yaml`, `configs/ipi_firewall_bigrabbit.yaml`)

## Writing a Policy

Every SafeServe policy defines three pieces and can run alongside other policies on the same `SafeServeRuntime(..., policies=[policy_a, policy_b])`:

- **Signals (`signals`)**: Which frozen linear probe heads to run on which roles (for example, `Role.TOOL_RESPONSE`, `Role.REASONING`, or `Role.TOOL_CALL`).
- **UDF (`@udf(Role.XXX)`)**: Host-side Python logic triggered when an output segment finishes, with access to cached probe scores and cross-turn attention (`ctx.flagged`, `ctx.attention`).
- **Actions (`ctx.*`)**: Built-in enforcement actions (`allow`, `review`, `slice` + `llm_judge`, `replay`, `halt`) or custom host-side actions.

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

If you use SafeServe in your research, please cite [our paper](https://arxiv.org/abs/2612.25579):

```bibtex
@misc{zhao2026safeservesecuringllmagents,
  title  = {{SafeServe}: Securing {LLM} Agents via Introspective Serving},
  author = {Yibo Zhao and Yunze Zhao and Nengneng Yu and Sixian Xiong and Zaoxing Liu},
  year   = {2026},
  eprint = {2612.25579},
  archivePrefix = {arXiv},
  primaryClass = {cs.CR},
  url    = {https://arxiv.org/abs/2612.25579}
}
```

## License

[Apache License 2.0](LICENSE).
