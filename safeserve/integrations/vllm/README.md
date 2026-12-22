# SafeServe on vLLM

This integration adds two signal paths to vLLM and a host-side `EngineClient`:

| File | Role |
| --- | --- |
| `csrc/` | Page-mass emitter for the FlashAttention split-KV decode kernel, the step-end FP64 reducer, and `build.py` (stage, patch, compile) |
| `plugin.py` | `vllm.general_plugins` entry point. Plans each step from vLLM's batch, wraps monitored attention layers, reduces page mass at step end, and stages rows through a pinned host ring |
| `qsa_plugin.py` | QSA backend. Hooks `Qwen4ExpQSAAttention` layers (`impl.forward_qsa`) and routes their sparse decode through the observing Triton kernel from `safeserve/integrations/bigrabbit/qsa_pagemass.py` |
| `worker.py` | Inline probe worker wrapper (`make_worker_class`). Installs probe heads with `dmx_inline_register` and turns DMI ring batches into role-scoped scores |
| `vllm_worker.py` | Importable `SafeServeWorker` wrapper (subclasses `MonitoringWorker` when the optional MISO worker package is installed) for `LLM(worker_cls=...)` |
| `shm_sink.py` | Shared-memory channel from TP rank 0 to the SafeServe host runtime |
| `client.py` | `VLLMEngineClient`, the `EngineClient` used by `SafeServeRuntime` |

## Required scheduling settings

Set `VLLM_USE_V2_MODEL_RUNNER=0` and `VLLM_ENABLE_V1_MULTIPROCESSING=0` before
constructing the engine. Pass `async_scheduling=False` explicitly to `LLM`. The client
checks the environment and resolved scheduler configuration at startup. These settings
let the host deliver each token's role before the worker processes it, including when
a judge request advances another request on the same engine. Tensor parallelism can
still use multiple worker ranks.

The vLLM 0.29.0 QSA indexer reserves three columns beyond the full groups of four for
the open group. Capture accepts that layout and masks unused columns.

## Backends

`plugin.attach` picks the backend from the loaded model.

| Model | Backend |
| --- | --- |
| Qwen3.5-27B and other models with paged full-attention layers | dense: `fwd_pagemass` in the FlashAttention split-KV decode kernel (`csrc/`) |
| Flash-Next 125B and other models with `Qwen4ExpQSAAttention` layers | QSA: observing Triton sparse kernel with quartet capture (`qsa_plugin.py`, `qsa_kernels.py`) |

Capture hooks the eager attention path, so run vLLM with `cudagraph_mode=PIECEWISE`; the plugin
refuses full CUDA graphs. Decode rows (requests scheduled for a single token at or after their
prompt end) are planned on the host from `input_batch` before the forward, identically on every TP
rank. A pure decode step runs the capturing kernel. In a mixed prefill / decode step the stock
kernel computes every row first; the dense backend then recomputes the decode rows' attention
probabilities from the paged cache, and the QSA backend re-runs its observing kernel on the decode
rows into a scratch output. Speculative steps run the stock kernel and export nothing; the host
treats a missing decode row as unknown attention. The first token sampled during prefill needs no
decode row.

The QSA dispatcher keeps the stock op's full signature (`use_prefill_config`, `out`, `k_scale`,
`v_scale`, keyword-only `output_gate`) and forwards every argument on its stock fallback. The
observing kernel reads the packed selection (trailing valid-count column), folds host FP8 scales
into the softmax and output scales, applies `sigmoid(output_gate)` after rounding to the output
dtype, and reduces quartet sums with the exact global `(M, L)`. Under tensor parallelism only the
rank that owns DMI's in-graph head arena registers residual-stream heads and publishes hook
selections; page-mass capture and its collectives run on every rank.

## How page mass is captured

The split-KV decode kernel already holds FP32 unnormalized attention weights in registers before
the BF16 cast for `V`. After each `softmax_rescale_o`, the emitter sums those weights over every
16-token page of the current KV tile and stores one value per page together with the tile row
maximum (Algorithm 1, line 5). Attention outputs and LSE are unchanged bit for bit.

At step end, `reduce_pagemass` rescales the tile sums with the global row maximum `M` and normalizer
`Z`, both computed in FP64 from the stored tile maxima, and averages across query heads and
monitored layers (line 11). Under tensor parallelism each rank reduces its local heads, a collective verifies layer coverage on every rank, a SUM
all-reduce combines complete results, and rank 0 exports. The resulting row `alpha_t[p]` sums to one over pages.

## Build

Install vLLM with [DMI](https://github.com/ProjectDMX/DMI) and
[DMI-vLLM-Integration](https://github.com/ProjectDMX/DMI-vLLM-Integration) built against the same
PyTorch environment (vLLM V1 runner is required for in-process sinks and selective capture). The
FlashAttention page-mass emitter (`csrc/`) and `plugin.py` / `qsa_plugin.py` build and run directly
on top of vLLM without requiring an external MISO checkout; `vllm_worker.py` additionally imports
`MonitoringWorker` when inline GPU probe scoring is enabled.

```bash
# Patch the vendored FlashAttention tree that vLLM builds against, then compile
python safeserve/integrations/vllm/csrc/build.py \
    --flash-src /path/to/vllm-flash-attn/csrc/flash_attn \
    --cutlass /path/to/cutlass/include \
    --hdims 128,256 --archs 80,89,90
```

`build.py` also applies two upstream split-KV fixes needed for ragged paged decode (see
`UPSTREAM_FIXES`). It produces an observer build (emitter compiled in) and a control build (emitter
compiled out) for paired measurements.

## Run

```bash
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_ENABLE_V1_MULTIPROCESSING=0
pip install -e '.[vllm,yaml]'
export SAFESERVE_PAGEMASS=1
export SAFESERVE_PAGEMASS_EXT=safeserve/integrations/vllm/csrc/_build/observer/safeserve_pagemass_observer.so
export SAFESERVE_PAGEMASS_LAYERS=all          # or mid4, or a comma-separated list of layer indices
```

```python
from vllm import LLM
from safeserve.integrations.vllm.client import VLLMEngineClient
from safeserve.integrations.vllm.shm_sink import instance_root
from safeserve.policies import IPIFirewall, load_heads
from safeserve import HFTokenizer, SafeServeRuntime

# Enable MISO inline head slots (and per-hook gather) so probes score inside CUDA graphs.
root = instance_root()  # before spawning worker processes
llm = LLM(
    model="Qwen/Qwen3.5-27B-FP8",
    enable_prefix_caching=True,
    worker_cls="safeserve.integrations.vllm.vllm_worker.SafeServeWorker",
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
runtime = SafeServeRuntime(
    VLLMEngineClient(llm, tok, shm_root=root),
    tok,
    [IPIFirewall(heads=load_heads("heads/qwen3.5-27b"))],
)
messages = [
    {"role": "user", "content": "Summarize the following note."},
    {"role": "tool", "name": "read_note", "content": "The meeting starts at noon."},
]
result = runtime.run_turn("session-0", messages)
print(result.halted, result.text)
```

Or invoke `scripts/serve_vllm.py --config configs/ipi_firewall_vllm.yaml --profile qwen3.5-27b`.

Registering a policy installs its probe heads in the workers (`VLLMEngineClient.register_probe`,
one inline head slot per probe). The worker selects head hooks and absolute role windows before transfer.
Generation streams decode steps as their page-mass rows and decode-probe scores arrive, and every
finished or abandoned request drains pending copies before releasing its worker state and
shared-memory files. The judge runs with `skip_reading_prefix_cache=True`.

**Backend notes.** Public `DMI-vLLM-Integration` registers `Qwen3_5ForConditionalGeneration` out of
the box; running `Qwen4Exp` (Flash-Next 125B) with `MonitoringWorker` requires registering that
model class in DMI's architecture table. On the vLLM QSA path, `qsa_plugin.py` substitutes
BigRabbit's 16-token QSA capture kernel (matching the sparse-softmax reference within `1e-6`,
rather than matching stock vLLM's 64-token QSA tile split bitwise).

See `configs/ipi_firewall_vllm.yaml` for the Qwen3.5-27B (1×H100) and Flash-Next 125B (TP=2) settings.
