<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/safeserve-logo-dark.svg">
    <img alt="SafeServe" src="assets/safeserve-logo-light.svg" width="320">
  </picture>
  <p><strong>Programmable introspective serving for securing LLM agents.</strong></p>
  <p>
    <a href="https://arxiv.org/abs/2612.25579"><b>Paper</b></a> &ensp;·&ensp;
    <a href="#quick-start"><b>Quick Start</b></a> &ensp;·&ensp;
    <a href="integrations/bigrabbit/README.md"><b>BigRabbit</b></a> &ensp;·&ensp;
    <a href="integrations/vllm/README.md"><b>vLLM</b></a> &ensp;·&ensp;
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
> First ask me whether I want to deploy with BigRabbit (single GPU, native SafeServe via https://github.com/ProjectDMX/BigRabbit) or vLLM (multi-GPU / H100 via integrations/vllm/README.md).
> With my permission, check my GPU, VRAM, disk space, and existing Python/CUDA/vLLM/DMI environment.
> Summarize the planned installs and model download sizes, and wait for my approval before modifying my environment or downloading anything.
> Once approved, finish setup, run the verification tests, and show me a working guarded turn.
> ```

**Manual setup**

- **Single GPU (BigRabbit, built-in SafeServe)**: Install [BigRabbit](https://github.com/ProjectDMX/BigRabbit) and run `br start` (press **S** to enable Safety), or see [`integrations/bigrabbit/README.md`](integrations/bigrabbit/README.md) for custom server wiring.
- **Multi-GPU / H100 (vLLM)**: Follow [`integrations/vllm/README.md`](integrations/vllm/README.md) to build the FlashAttention page-mass emitter and run `scripts/serve_vllm.py`.
- **Python SDK & tests**:

```bash
pip install -e '.[dev]'
CUDA_VISIBLE_DEVICES="" python -m pytest -q
CUDA_VISIBLE_DEVICES="" python examples/quickstart_cpu.py
```

[Probe Heads](heads/README.md) · [Runtime Docs](docs/runtime.md) · [Model Configs](configs/ipi_firewall_vllm.yaml)

## Programmable Policies

Write concurrent guardrails in Python over live model **signals**, host-side **UDFs**, and runtime **actions** (`allow`, `review`, `slice` + `llm_judge`, `replay`, `halt`) sharing one forward pass.

[IPI Firewall](policies/ipi_firewall.py) · [Reasoning Drift Guard](policies/custom_policy_example.py)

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

Evaluated with the built-in indirect prompt injection firewall (reasoning enabled):

| Metric | Qwen3.5-27B (vLLM, 1×H100) | Flash-Next 125B (BigRabbit 4090 / vLLM 2×H100) |
| --- | --- | --- |
| Attack success (ASB) | 82.5% → **6.3%** *(15.0% full-history judge)* | 43.1% → **5.0%** *(18.1% full-history judge)* |
| False blocks (AuthInstruct) | **1.4%** | **0.7%** |
| Benign latency | **1.02×–1.05×** | **1.01×–1.05×** |

Across both models, SafeServe retains **94%–98%** of peak H100 vLLM throughput and reuses **86%** of KV blocks (**3.7×** faster recovery) at 32K context.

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
