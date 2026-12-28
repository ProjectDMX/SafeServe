<div align="center">
  <p><img alt="University of Maryland" src="assets/umd-logo.svg" width="260"></p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/safeserve-logo-dark.svg">
    <img alt="SafeServe" src="assets/safeserve-logo-light.svg" width="320">
  </picture>
  <p><strong>Programmable introspective serving for securing LLM agents.</strong></p>
  <p>
    <a href="https://arxiv.org/abs/2612.25579"><b>Paper</b></a> &ensp;·&ensp;
    <a href="#quick-start"><b>Quick Start</b></a> &ensp;·&ensp;
    <a href="safeserve/integrations/bigrabbit/README.md"><b>BigRabbit</b></a> &ensp;·&ensp;
    <a href="safeserve/integrations/vllm/README.md"><b>vLLM</b></a> &ensp;·&ensp;
    <a href="docs/runtime.md"><b>Docs</b></a>
  </p>
</div>

<p align="center">
  <img alt="SafeServe catches indirect prompt injection inside the serving engine using internal signals and attention linking" src="assets/safeserve-hero.svg" width="92%">
</p>

SafeServe runs programmable runtime guardrails directly inside [BigRabbit](https://github.com/ProjectDMX/BigRabbit) and [vLLM](https://github.com/vllm-project/vllm) by reading live model internals, with no separate guardrail model, no weight changes, and no scheduler edits.

- **Up to 13× lower attack success.** Cuts Agent Security Bench hijacks from **82.5% → 6.3%** on Qwen3.5-27B and **43.1% → 5.0%** on Flash-Next 125B, with **≤ 1.4%** false blocks.
- **Under 1.8% decode overhead.** Runs linear probes inside CUDA graphs via [DMI](https://github.com/ProjectDMX/DMI) and captures page attention in-kernel with bitwise-identical outputs.
- **3.7× faster recovery.** Reuses **86%** of KV blocks at 32K context to replay from the clean prefix after a block.

## Quick Start

> [!TIP]
> Paste this into **Codex**, **Claude Code**, or another coding agent to set up SafeServe automatically.
>
> ```text
> Set up SafeServe from https://github.com/ProjectDMX/SafeServe
> First ask me whether I want to deploy with BigRabbit (single GPU, native SafeServe via https://github.com/ProjectDMX/BigRabbit) or vLLM (multi-GPU / H100 via safeserve/integrations/vllm/README.md).
> With my permission, check my GPU, VRAM, disk space, and existing Python/CUDA/vLLM/DMI environment.
> Summarize the planned installs and model download sizes, and wait for my approval before modifying my environment or downloading anything.
> Once approved, finish setup, run the verification tests, and show me a working guarded turn.
> ```

**Manual setup**

- **Single GPU (BigRabbit, built-in SafeServe)**: Install [BigRabbit](https://github.com/ProjectDMX/BigRabbit) and run `br start` (press **S** to enable Safety), or see [`safeserve/integrations/bigrabbit/README.md`](safeserve/integrations/bigrabbit/README.md) for custom server wiring.
- **Multi-GPU / H100 (vLLM)**: Follow [`safeserve/integrations/vllm/README.md`](safeserve/integrations/vllm/README.md) to build the FlashAttention page-mass emitter and run `scripts/serve_vllm.py`.
- **Python SDK & tests**:

```bash
pip install -e '.[dev]'
CUDA_VISIBLE_DEVICES="" python -m pytest -q
CUDA_VISIBLE_DEVICES="" python examples/quickstart_cpu.py
```

[Probe Heads](heads/README.md) · [Runtime Docs](docs/runtime.md) · [Model Configs](configs/ipi_firewall_vllm.yaml) · [Tiered Configs](configs/ipi_firewall_v2_vllm.yaml)

## Programmable Policies

Write concurrent guardrails in Python over live model **signals**, host-side **UDFs**, and runtime **actions** (`allow`, `review`, `slice` + `llm_judge`, `replay`, `halt`) sharing one forward pass.

By default a blocked output is replayed once and then halts the turn. **Tiered recovery** (`IPIFirewallConfig.v2()`) guards every external channel (tool returns, tool definitions, skills and rules, text the chat template adds) and never ends the session over one blocked output: it replays from the clean prefix, or withholds only the blocked call. Both shipped v2 head sets (`qwen3.5-27b-v2` and `flash-next-125b-v2`) are natively calibrated on their served checkpoints and load by default; recalibrate reasoning heads and attention cutoffs when adapting to a new checkpoint or agent format ([details](heads/README.md#checkpoints)). See [Tiered recovery](docs/runtime.md#tiered-recovery).

[IPI Firewall](safeserve/policies/ipi_firewall.py) · [Reasoning Drift Guard](safeserve/policies/custom_policy_example.py)

<details>
<summary><strong>Example policy (<code>SimpleIPIPolicy</code>)</strong></summary>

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

</details>

<details>
<summary><strong>System architecture</strong></summary>

<p align="center">
  <img alt="SafeServe Architecture" src="assets/architecture.png" width="95%">
</p>

</details>

## Benchmarks

<p align="center">
  <img alt="SafeServe benchmarks on Qwen3.5-27B and Flash-Next 125B: ASB attack success drops to 6.3% and 5.0%, benign utility stays at 83.7% and 77.0%, AuthInstruct false blocks stay at 1.4% and 0.7%, and benign E2E latency stays within 1.01x to 1.05x." src="assets/safeserve-benchmarks.svg" width="96%">
</p>

<p align="center"><sub>Agent Security Bench (reasoning enabled) · Under 1.8% decode overhead (BigRabbit RTX 4090) · 94%–98% H100 vLLM peak throughput · 3.7× faster recovery (86% KV reuse at 32K). Full tables in <a href="https://arxiv.org/abs/2612.25579">arXiv:2612.25579</a>.</sub></p>

## Citation & License

<details>
<summary><strong>BibTeX</strong> · <a href="https://arxiv.org/abs/2612.25579">SafeServe (arXiv:2612.25579)</a></summary>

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

</details>

Licensed under [Apache License 2.0](LICENSE).
