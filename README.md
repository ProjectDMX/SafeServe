# SafeServe

**Securing LLM agents via introspective serving.**

[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)](pyproject.toml)
[![vLLM](https://img.shields.io/badge/engine-vLLM-4b32c3)](integrations/vllm/README.md)
[![BigRabbit](https://img.shields.io/badge/engine-BigRabbit-2f855a)](integrations/bigrabbit/README.md)

Large language model (LLM) agents execute privileged actions over untrusted external inputs, where
text-only guardrails struggle to stop attacks such as indirect prompt injection reliably and
efficiently. Inside the model, however, activations already carry signs of suspicious instructions
and early resistance before long contexts and multi-turn reasoning override that resistance and
reframe an injection into a routine action. Exposing these internal signals online is difficult
because modern serving engines rely on static CUDA graphs and fused attention kernels that discard
intermediate states as tokens are emitted.

SafeServe is an introspective serving runtime built on [vLLM](https://github.com/vllm-project/vllm)
(through [MISO](https://github.com/ProjectDMX/MISO) and [DMI](https://github.com/ProjectDMX/DMI))
and [BigRabbit](https://github.com/ProjectDMX/BigRabbit). It runs role-scoped linear probes inside
static CUDA graphs, captures page-level attention in registers inside fused dense and sparse decode
kernels with bitwise-identical attention outputs, caches both alongside KV prefix blocks across
turns, and lets operators express guardrails as Python policies over **signals**, **user-defined
functions (UDFs)**, and **actions**. For full design details and evaluation, see our
[paper](#citation) (arXiv link coming soon).

![SafeServe architecture](assets/architecture.png)

## Architecture

SafeServe runs four host components alongside the serving engine (`safeserve/runtime.py` connects
them through a small `EngineClient` interface, and `safeserve/channel.py` tracks token roles while
escaping control tokens in untrusted text):

- **Signal Processor** (`safeserve/signal_processor.py`). Compiles each step's observation plan
  from active request roles, ingests role-scoped probe scores and per-page attention mass
  (`alpha_t[p]` per 16-token page), and propagates attention backward through generated reasoning
  pages (multi-hop traceback).
- **Prefix-Aligned Signal Cache** (`safeserve/signal_cache.py`). Stores probe scores and
  propagated attention rows indexed by logical prefix hashes so multi-turn prefix-cache hits reuse
  prior signals without re-running prefill.
- **Policy / UDF Executor** (`safeserve/policy.py`). Binds operator-defined Python UDFs to output
  roles (`tool_call`, `reply`, `reasoning`) and invokes them off the GPU forward path when a
  segment completes.
- **Action Executor & Output Gate** (`safeserve/actions.py`, `safeserve/output_gate.py`). Holds
  actionable atoms until approved and executes `allow`, `slice` (bounded evidence), `llm_judge`
  (isolated pass on the same engine), and `replay` (regenerate from the longest clean KV prefix
  with attributed spans replaced).

Engine integrations live under [`integrations/vllm`](integrations/vllm/README.md) (FlashAttention
split-KV CUDA emitter and step-end reducer, Triton QSA plugin, MISO inline probe worker) and
[`integrations/bigrabbit`](integrations/bigrabbit/README.md) (Triton QSA page-mass kernel, server
overlay, and HTTP client).

| Model | Engine | Page-mass backend |
| --- | --- | --- |
| Qwen3.5-27B (dense full attention) | vLLM | FlashAttention split-KV CUDA emitter (`integrations/vllm/csrc`, `plugin.py`) |
| Flash-Next 125B (QSA) | vLLM | Triton QSA capture plugin (`integrations/vllm/qsa_plugin.py`) |
| Flash-Next 125B (QSA) | BigRabbit | Triton QSA capture overlay (`integrations/bigrabbit`) |

## Writing a Policy

A simplified indirect prompt injection firewall fits in 15 lines of Python:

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

[`policies/ipi_firewall.py`](policies/ipi_firewall.py) implements the full IPI firewall:

1. **Flag at prefill.** `p_inj` scores `tool_response` tokens in 16-token sliding windows (stride 4)
   and weights each flagged page by its flagged-token fraction `w_p`.
2. **Trace at decode.** Each candidate `tool_call` (tool name and argument spans separately) or
   `reply` accumulates top-`k` (`k=6`) attention mass landing on flagged pages, propagating mass
   through intermediate `reasoning` spans back to source input pages.
3. **Gate.** Clean sessions take the fast path (`allow`). High attention (`a(S) >= tau_hi`) or
   lower attention paired with a decode probe (`a(S) >= tau_lo`) escalates; a fail-closed decode
   refusal probe suppresses redundant escalations on explicit refusals.
4. **Verify & recover.** `slice` packs the user goal, candidate action, and linked pages (at most
   18 pages) into an isolated pass on the same engine (`llm_judge`). On `BLOCK`, `replay` replaces
   attributed spans and regenerates from the longest clean KV prefix (at most one retry per turn,
   with per-turn denylisting).

[`policies/custom_policy_example.py`](policies/custom_policy_example.py) shows a second policy
(`ReasoningDriftGuard`) running concurrently over the same forward pass and Signal Cache.

## Setup & Serving

### vLLM

Follow the [MISO serving setup](https://github.com/ProjectDMX/MISO#setup) to install vLLM, DMI,
DMI-vLLM-Integration, and MISO, then build the FlashAttention page-mass extension and install
SafeServe:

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

Or embed SafeServe directly in Python using `integrations.vllm.vllm_worker.SafeServeWorker`:

```python
import yaml
from vllm import LLM
from integrations.vllm.client import VLLMEngineClient
from integrations.vllm.shm_sink import instance_root
from policies import IPIFirewall, IPIFirewallConfig, load_heads
from safeserve import HFTokenizer, SafeServeRuntime

cfg = yaml.safe_load(open("configs/ipi_firewall_vllm.yaml"))
m = cfg["models"]["qwen3.5-27b"]
root = instance_root()  # allocate before spawning workers
llm = LLM(
    model=m["model"],
    tensor_parallel_size=m["tensor_parallel_size"],
    enable_prefix_caching=True,
    worker_cls="integrations.vllm.vllm_worker.SafeServeWorker",
    async_scheduling=False,
    compilation_config={"cudagraph_mode": "PIECEWISE"},
    additional_config={
        "dmx_inline_head_slots": 16,
        "dmx_per_hook_request_gather": True,
        "dmx_prefill_selection": True,
        "dmx_hook_selection": "hidden-states",
        "dmx_require_sink": True,
    },
)
tok = HFTokenizer(llm.get_tokenizer())
firewall = IPIFirewall(IPIFirewallConfig.from_dict(m["policy"]), heads=load_heads(m["heads"]))
runtime = SafeServeRuntime(VLLMEngineClient(llm, tok, shm_root=root), tok, [firewall], **cfg["runtime"])
result = runtime.run_turn("session-0", [
    {"role": "user", "content": "Summarize the following note."},
    {"role": "tool", "name": "read_note", "content": "The meeting starts at noon."},
])
```

See [`integrations/vllm/README.md`](integrations/vllm/README.md) for backend details and
[`docs/runtime.md`](docs/runtime.md) for runtime contracts and fail-closed guarantees.

### BigRabbit (single-GPU local serving)

For local serving of Flash-Next 125B on a 24 GB RTX 4090 with MoE CPU offloading, see
[`integrations/bigrabbit/README.md`](integrations/bigrabbit/README.md):

```bash
pip install -e '.[bigrabbit]'
export PYTHONPATH=$PWD:$PWD/integrations/bigrabbit:$PYTHONPATH
SAFESERVE_SERVE=1 SAFESERVE_PAGEMASS=1 SAFESERVE_QSA_LAYERS=15,19,23 \
    python -m miso.serve --config configs/miso_qwen38_flash_next_bigrabbit.json
```

### Training & Calibrating Probe Heads

All probe heads are frozen linear classifiers stored as `<probe>.npz` (`layers`, `weights`, `bias`,
and optional `mean`/`std`). Fit and calibrate heads from saved residual-stream activations with
[`scripts/train_probes.py`](scripts/train_probes.py):

```bash
python scripts/train_probes.py \
    --data /path/to/p_inj_train.npz \
    --val /path/to/p_inj_val.npz \
    --name p_inj \
    --out-dir heads/qwen3.5-27b \
    --method logistic \
    --fpr 0.05
```

Use `--method diff_in_means --refusal-margin-std 0.25` for single-layer difference-in-means refusal
heads, then update the threshold fields in `configs/ipi_firewall_vllm.yaml` or
`configs/ipi_firewall_bigrabbit.yaml`.

## Tests

```bash
pip install -e '.[dev]'
CUDA_VISIBLE_DEVICES="" python -m pytest -q
```

To step through a no-GPU control-flow walkthrough (injection detection, judge escalation, and
clean-prefix replay), run `CUDA_VISIBLE_DEVICES="" python examples/quickstart_cpu.py`.

## Benchmarks

Measured on Qwen3.5-27B (1×H100, vLLM) and Flash-Next 125B MoE (2×H100 vLLM and 1×RTX 4090
BigRabbit), with reasoning enabled:

| Metric | Result |
| --- | --- |
| Agent Security Bench attack success rate (27B / 125B) | 82.5% / 43.1% undefended → **6.3% / 5.0%** (vs. 15.0% / 18.1% full-history judge) |
| False blocks on authorized tasks (AuthInstruct) | **≤ 1.4%** |
| Recovery at 32K context | **86%** of KV blocks reused, **3.7×** faster recovery |
| Throughput under load (H100 vLLM) | **94% to 98%** of stock engine peak |
| Sequential benign latency (BigRabbit, RTX 4090) | **1.01× to 1.05×** of stock engine |

## Repository Layout

```text
safeserve/              Host runtime (signals, prefix cache, policy/UDF executor, actions, output gate)
policies/               IPI firewall (policies/ipi_firewall.py) and custom policy example
integrations/vllm/      FlashAttention split-KV CUDA emitter & reducer, QSA plugin, MISO worker, client
integrations/bigrabbit/ Triton QSA page-mass kernel, server overlay, HTTP client
scripts/                Probe training/calibration (train_probes.py) and vLLM entrypoint (serve_vllm.py)
configs/                YAML configs for vLLM (27B, 125B) and BigRabbit (RTX 4090)
docs/                   Runtime contracts and operational notes
tests/                  Unit, integration, and GPU kernel tests
```

## Citation

```bibtex
@article{zhao2026safeserve,
  title   = {SafeServe: Securing LLM Agents via Introspective Serving},
  author  = {Zhao, Yibo and Zhao, Yunze and Yu, Nengneng and Xiong, Sixian and Liu, Zaoxing},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
