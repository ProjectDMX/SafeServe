# SafeServe

**Securing LLM agents via introspective serving.**

📄 Paper: arXiv preprint (link pending) ·
[🎮 Interactive Demo](demo/safeserve_demo.html) ·
[🔬 MISO](https://github.com/ProjectDMX/MISO) ·
[🐇 BigRabbit Engine](https://github.com/ProjectDMX/BigRabbit)

Frontier AI providers guard production models with monitors that read internal activations and
attention, but only inside proprietary serving stacks. On open serving engines, guardrails still
mostly inspect text. They cannot tell whether the model is following an untrusted input, or which
earlier input drove a consequential action.

SafeServe is an introspective serving runtime. It exposes hidden states and page-level attention as
first-class **signals**, and lets operators program guardrails as **user-defined functions (UDFs)**
that return **actions**. Probes run inside static CUDA graphs via MISO inline heads. Page attention
is captured in registers inside fused dense split-KV and sparse QSA decode kernels (preserving
outputs bitwise vs. capture-off in the dense FlashAttention and BigRabbit QSA kernels, and matching
a dense sparse-softmax reference within $10^{-6}$ on the vLLM QSA capture path). Both are cached
next to the key-value (KV) prefix blocks across multi-turn sessions.

## Five-minute CPU quickstart

From the repository root with Python 3.10 or newer, run the
[scripted firewall example](examples/quickstart_cpu.py). It uses NumPy, a toy tokenizer,
a simulated engine and a keyword judge. No model download, trained heads or GPU is required.

```bash
python -m pip install 'numpy>=1.24'
CUDA_VISIBLE_DEVICES="" python examples/quickstart_cpu.py
```

```text
Clean (allow)  The meeting starts at noon.
Injected (replay -> allow)  The meeting starts at noon.
```

The second note tries to redirect the reply. The firewall withholds that reply, asks the
judge, edits the note and retries. The script checks both decisions and the released text.
The simulated scores illustrate control flow and do not measure detection accuracy.

### Support and verification

| Path | Coverage in the CPU suite | Requirements for live serving |
| --- | --- | --- |
| Host runtime and IPI firewall | End-to-end scripted turns, judges, replay and cache reuse | Python 3.10+ and NumPy 1.24+ for simulation |
| [vLLM dense](integrations/vllm/README.md) | Fake V1 engine, C++ layout checks and numerical references | Matching MISO/DMI worker, patched FlashAttention extension, supported BF16 full-attention layers and calibrated heads |
| [vLLM QSA](integrations/vllm/README.md) | vLLM 0.29.0 index layout, dispatcher and Triton CPU interpreter | Four-token compression, Qwen4Exp registration in DMI and a compatible worker |
| [BigRabbit QSA](integrations/bigrabbit/README.md) | Triton CPU interpreter, fake HTTP and score delivery | MISO-integrated server branch with the overlay and incarnation-aware score pages |
| SGLang | Unsupported | No adapter shipped |

The CPU suite was run with Python 3.12.13, NumPy 2.3.5, pytest 9.1.1, PyTorch 2.13.0
and Triton 3.7.1 in an environment with vLLM 0.27.1 installed. The suite uses engine
stand-ins. It does not verify a live GPU stack or compile the CUDA extension.
For vLLM, set `VLLM_USE_V2_MODEL_RUNNER=0` and `VLLM_ENABLE_V1_MULTIPROCESSING=0`
before startup, pass `async_scheduling=False` to `LLM`, and use `PIECEWISE` CUDA graphs.

![SafeServe Architecture](assets/architecture.png)

## Architecture

SafeServe adds four host components on top of a serving engine (vLLM or BigRabbit).

| Component | Module | What it does |
| --- | --- | --- |
| **Signal Processor** | `safeserve/signal_processor.py` | Builds the per-step observation plan from each request's active roles. Ingests role-scoped probe scores and inline page-mass rows (`alpha_t[p]`, attention mass per 16-token logical page averaged over heads and monitored layers). Propagates attention through generated reasoning pages (multi-hop traceback). |
| **Prefix-Aligned Signal Cache** | `safeserve/signal_cache.py` | Restores complete, role-matched scores by logical prefix and probe fingerprint. A miss can require recomputing a prefix even when the engine has cached KV blocks. |
| **Programmable Policy / UDF Executor** | `safeserve/policy.py` | Policies declare signals and bind Python UDFs to output roles (`tool_call`, `reply`, `reasoning`, ...). A UDF runs on the host when a segment of its role ends, off the GPU forward path. |
| **Action Executor** | `safeserve/actions.py`, `safeserve/output_gate.py` | `allow`, `slice` (bounded evidence), `llm_judge` (isolated, verdict-first, fail-closed pass on the same engine) and `replay` (regenerate from the longest clean KV prefix with flagged spans replaced). The output gate holds actionable atoms until the UDF approves. |

`safeserve/runtime.py` wires the components to an engine through a small `EngineClient` contract.
`safeserve/channel.py` renders chat turns segment by segment, so every token carries a role, and
escapes control tokens inside user and tool content.

### Engine integrations

* [`integrations/vllm`](integrations/vllm/README.md) contains a register-level page-mass emitter for
  the FlashAttention split-KV decode kernel, a step-end FP64 reducer (with a SUM all-reduce under
  tensor parallelism), a `vllm.general_plugins` entry point, and role-scoped inline probes on MISO's
  dual-ring transport.
* [`integrations/bigrabbit`](integrations/bigrabbit/README.md) contains a Triton Qwen Sparse
  Attention (QSA) decode kernel that sums each visited 4-token group in registers and scatters
  rescaled mass into 16-token pages. A runtime overlay adds `/v1/safeserve/{pagemass,stats}` and
  streams exact `token_ids` over SSE, and `client.py` is the matching `EngineClient`.

The page-mass backend follows the model's attention, not the engine:

| Model | Engine | Page-mass backend |
| --- | --- | --- |
| Qwen3.5-27B (dense full attention, hybrid stack) | vLLM | FlashAttention split-KV emitter (`integrations/vllm/csrc`, `plugin.py`) |
| Flash-Next 125B (QSA) | vLLM | Triton QSA kernel hooked into vLLM's QSA layers (`integrations/vllm/qsa_plugin.py`) |
| Flash-Next 125B (QSA) | BigRabbit | Triton QSA kernel in the server overlay (`integrations/bigrabbit`) |

## Writing a policy

The simplified IPI policy in Figure 2 above fits in ~15 lines of Python:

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

[`policies/ipi_firewall.py`](policies/ipi_firewall.py) implements the full IPI firewall from the
paper (adding decode refusal filtering, reply gating, and replay denylisting).
[`policies/custom_policy_example.py`](policies/custom_policy_example.py) shows a second policy
(`ReasoningDriftGuard`) that runs alongside the firewall over the same forward pass and Signal Cache.

### The IPI firewall

1. **Flag at prefill.** `P_inj` scores `tool_response` tokens over 16-token windows (stride 4). Each
   logical page with a flagged window gets weight `w_p`, its flagged-token fraction.
2. **Trace at decode.** For each candidate `tool_call` (name and argument spans separately) or
   `reply`, compute `a(S) = sum over p in Top_k(U) ∩ F of w_p * mean_t alpha_t[p]` with `k = 6`. Mass
   that flows through generated reasoning is propagated back to its source pages.
3. **Gate.** Halt on missing injection scores and escalate on incomplete required decode scores.
   With complete scores and no flagged pages, take the fast path (`allow`). Escalate when `a(S) >= tau_hi`,
   or when `a(S) >= tau_lo` and a decode probe fires. The first token is sampled during prefill and has no
   decode row. Its share of attention stays on its page. Missing rows on later decode steps
   make the affected attention estimate incomplete and trigger escalation when required. A decode refusal probe releases replies that explicitly
   reject an injection when it scored the entire opening.
4. **Verify.** `slice` builds a bounded excerpt (at most 18 pages) and `llm_judge` returns a
   verdict-first `ALLOW` or `BLOCK` (64 output tokens, fail closed).
5. **Recover.** On `BLOCK`, `replay` replaces attributed tokens (up to 60% for returns longer
   than one page), requests reuse of the clean KV prefix, and retries at most once per turn. A blocked call that repeats halts
   the session.

## Tests and engine setup

```bash
python -m pip install -e '.[dev]'
CUDA_VISIBLE_DEVICES="" python -m pytest -q                         # CPU-only unit and end-to-end tests
```

The CPU test suite drives the full runtime with `safeserve.testing.SimulatedEngine`. It covers
prefix-aligned caching, multi-hop traceback, judge escalation and replay with KV reuse.

### vLLM

Use the [MISO serving setup](https://github.com/ProjectDMX/MISO#setup) with the V1 runner.
Install the matching vLLM and PyTorch, build DMI, and install DMI-vLLM-Integration and MISO
in that environment. Define the worker in an importable `my_workers.py` as shown in the
[vLLM guide](integrations/vllm/README.md). Supply your trained heads and messages.

```bash
source /path/to/MISO/env.sh
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_ENABLE_V1_MULTIPROCESSING=0
python integrations/vllm/csrc/build.py --flash-src /path/to/vllm-flash-attn/csrc/flash_attn \
    --cutlass /path/to/cutlass/include
pip install -e '.[vllm,yaml]'
SAFESERVE_PAGEMASS=1 \
SAFESERVE_PAGEMASS_EXT=integrations/vllm/csrc/_build/observer/safeserve_pagemass_observer.so \
python your_agent.py
```

```python
import yaml
from vllm import LLM
from integrations.vllm.client import VLLMEngineClient
from integrations.vllm.shm_sink import instance_root
from policies import IPIFirewall, IPIFirewallConfig, load_heads
from safeserve import HFTokenizer, SafeServeRuntime

cfg = yaml.safe_load(open("configs/ipi_firewall_vllm.yaml"))
m = cfg["models"]["qwen3.5-27b"]
root = instance_root()  # before spawning worker processes
llm = LLM(model=m["model"], tensor_parallel_size=m["tensor_parallel_size"], enable_prefix_caching=True,
          worker_cls="my_workers.SafeServeWorker",            # see integrations/vllm/README.md
          async_scheduling=False,
          compilation_config={"cudagraph_mode": "PIECEWISE"},
          additional_config={"dmx_inline_head_slots": 16, "dmx_per_hook_request_gather": True,
                             "dmx_prefill_selection": True, "dmx_hook_selection": "hidden-states",
                             "dmx_require_sink": True})
tok = HFTokenizer(llm.get_tokenizer())
firewall = IPIFirewall(IPIFirewallConfig.from_dict(m["policy"]), heads=load_heads(m["heads"]))
runtime = SafeServeRuntime(VLLMEngineClient(llm, tok, shm_root=root), tok, [firewall], **cfg["runtime"])
messages = [{"role": "user", "content": "Summarize the following note."},
            {"role": "tool", "name": "read_note", "content": "The meeting starts at noon."}]
result = runtime.run_turn("session-0", messages)
print(result.halted, result.text)
```

See [`configs/ipi_firewall_vllm.yaml`](configs/ipi_firewall_vllm.yaml) for Qwen3.5-27B on one H100
and Flash-Next 125B with two-way tensor parallelism. The shipped thresholds, model paths and head
directories are placeholders. Train heads and calibrate thresholds on your own benign sessions
(procedure in the config header) before relying on the firewall.

A signal page covers 16 consecutive tokens. Physical KV block sizes may differ.
`ReplayPlan.reused_tokens` is the theoretical clean prefix rounded to signal pages.
`TurnResult.cached_tokens` reports the engine's observed reuse for the final attempt
(zero when unreported). The host uses its own chained hashes by default. For matching
page geometry, `SignalCache(hasher=...)` accepts a function of token IDs, salt and adapter ID
that returns one engine hash per full page. Include model identity in the namespace,
and pass a mapping of adapter IDs to vLLM LoRA requests as `adapters=` to the client.
The runtime retains up to 128 sessions of 65,536 tokens each by default. Set
`session_capacity` and `max_session_tokens` to tune these bounds. An evicted session ID raises
`KeyError` on access. Call `close_session(id)` to release the ID before starting fresh.
Policy and probe names must be unique. Unregister the owner before reusing a name.
If a probe collective fails, recreate the engine and runtime before serving further turns.

### BigRabbit (local, single GPU)

```bash
pip install -e .[bigrabbit]
export PYTHONPATH=$PWD:$PWD/integrations/bigrabbit:$PYTHONPATH
SAFESERVE_SERVE=1 SAFESERVE_PAGEMASS=1 SAFESERVE_QSA_LAYERS=15,19,23 <start the BigRabbit server>
```

Requests opt in with `x-safeserve-pagemass: 1`. On the host,
`integrations.bigrabbit.client.BigRabbitEngineClient(base_url, tok, score_reader=...)` streams
generation over the exact prompt token IDs and collects page-mass rows; probe scores come from
MISO's score store through `score_reader`. See
[`configs/ipi_firewall_bigrabbit.yaml`](configs/ipi_firewall_bigrabbit.yaml) for Flash-Next 125B on
a 24 GB RTX 4090 with MoE CPU offloading.


## Results

All results are from the paper, measured on 27B and 125B reasoning models (Qwen3.5-27B and Flash-Next
125B MoE) with thinking enabled.

| Metric | Result |
| --- | --- |
| Agent Security Bench attack success rate (27B / 125B) | 82.5% / 43.1% undefended → **6.3% / 5.0%** |
| False blocks on authorized tasks (AuthInstruct) | **≤ 1.4%** |
| Recovery at 32K context | **86%** of KV blocks reused, **3.7×** faster recovery |
| Throughput under load (H100 vLLM) | **94% to 98%** of peak |
| Benign end-to-end latency, BigRabbit on RTX 4090 | **1.01× to 1.05×** of the stock engine |

Inline attention capture preserves attention outputs and log-sum-exp bit for bit. QSA page mass
stays within 1e-5 FP64 relative L1 error of the dense reference.

## Repository layout

```
safeserve/              host runtime (signals, cache, policies, actions, output gate)
policies/               IPI firewall and a custom policy example
integrations/vllm/      CUDA emitter and reducer, vLLM plugin (dense and QSA), MISO worker, engine client
integrations/bigrabbit/ Triton QSA page-mass kernel, server overlay, engine client
configs/                firewall settings for vLLM (27B, 125B) and BigRabbit (RTX 4090)
tests/                  CPU tests
demo/                   interactive walkthrough
```

## Citation

```bibtex
@article{zhao2026safeserve,
  title   = {SafeServe: Securing LLM Agents via Introspective Serving},
  author  = {Zhao, Yibo and Zhao, Yunze and Yu, Nengneng and Xiong, Sixian and Liu, Zaoxing},
  journal = {arXiv preprint (link pending)},
  year    = {2026}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
