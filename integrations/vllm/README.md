# SafeServe on vLLM

This integration adds two signal paths to vLLM and a host-side `EngineClient`:

| File | Role |
| --- | --- |
| `csrc/` | Page-mass emitter for the FlashAttention split-KV decode kernel, the step-end FP64 reducer, and `build.py` (stage, patch, compile) |
| `plugin.py` | `vllm.general_plugins` entry point. Plans each step from vLLM's batch, wraps monitored attention layers, reduces page mass at step end, and stages rows through a pinned host ring |
| `qsa_plugin.py` | QSA backend. Hooks `Qwen4ExpQSAAttention` layers (`impl.forward_qsa`) and routes their sparse decode through the observing Triton kernel from `integrations/bigrabbit/qsa_pagemass.py` |
| `worker.py` | MISO worker subclass. Installs probe heads with `dmx_inline_register` and turns MISO's ring batches into role-scoped scores (prefill heads on input roles, decode heads on generated tokens only) |
| `shm_sink.py` | Shared-memory channel from TP rank 0 to the SafeServe host runtime |
| `client.py` | `VLLMEngineClient`, the `EngineClient` used by `SafeServeRuntime` |

## Backends

`plugin.attach` picks the backend from the loaded model.

| Model | Backend |
| --- | --- |
| Qwen3.5-27B and other models with paged full-attention layers | dense: `fwd_pagemass` in the FlashAttention split-KV decode kernel (`csrc/`) |
| Flash-Next 125B and other models with `Qwen4ExpQSAAttention` layers | QSA: Triton sparse decode kernel with group capture (`qsa_plugin.py`) |

Capture hooks the eager attention path, so run vLLM with `cudagraph_mode=PIECEWISE`; the plugin
refuses full CUDA graphs. A step is observed only when every scheduled row is a single decode token
(planned on the host from `input_batch` before the forward, identically on every TP rank). Prefill,
mixed and speculative steps run the stock kernel and export nothing; the host treats the missing
row as unknown attention, so the IPI firewall escalates instead of reading zero.

## How page mass is captured

The split-KV decode kernel already holds FP32 unnormalized attention weights in registers before
the BF16 cast for `V`. After each `softmax_rescale_o`, the emitter sums those weights over every
16-token page of the current KV tile and stores one value per page together with the tile row
maximum (Algorithm 1, line 5). Attention outputs and LSE are unchanged bit for bit.

At step end, `reduce_pagemass` rescales the tile sums with the global row maximum `M` and normalizer
`Z`, both computed in FP64 from the stored tile maxima, and averages across query heads and
monitored layers (line 11). Under tensor parallelism each rank reduces its local heads, one SUM
all-reduce combines them, and rank 0 exports. The resulting row `alpha_t[p]` sums to one over pages.

## Build

```bash
# Patch the vendored FlashAttention tree that vLLM builds against, then compile
python integrations/vllm/csrc/build.py \
    --flash-src /path/to/vllm-flash-attn/csrc/flash_attn \
    --cutlass /path/to/cutlass/include \
    --hdims 128,256 --archs 80,89,90
```

`build.py` also applies two upstream split-KV fixes needed for ragged paged decode (see
`UPSTREAM_FIXES`). It produces an observer build (emitter compiled in) and a control build (emitter
compiled out) for paired measurements.

## Run

```bash
pip install -e .[vllm]
export SAFESERVE_PAGEMASS=1
export SAFESERVE_PAGEMASS_EXT=integrations/vllm/csrc/_build/observer/safeserve_pagemass_observer.so
export SAFESERVE_PAGEMASS_LAYERS=all          # or mid4, or a comma-separated list of layer indices
export SAFESERVE_SHM_ROOT=/dev/shm/safeserve
```

```python
# my_workers.py: an importable module, so every worker process resolves the same class
from integrations.vllm.worker import make_worker_class

SafeServeWorker = make_worker_class()      # subclasses miso.vllm_worker.MonitoringWorker
```

```python
from vllm import LLM
from integrations.vllm.client import VLLMEngineClient
from policies import IPIFirewall, load_heads
from safeserve import HFTokenizer, SafeServeRuntime

# Enable MISO inline head slots (and per-hook gather) so probes score inside CUDA graphs.
llm = LLM(model="Qwen/Qwen3.5-27B", enable_prefix_caching=True, worker_cls="my_workers.SafeServeWorker",
          compilation_config={"cudagraph_mode": "PIECEWISE"},
          additional_config={"dmx_inline_head_slots": 4})
tok = HFTokenizer(llm.get_tokenizer())
runtime = SafeServeRuntime(VLLMEngineClient(llm, tok), tok,
                           [IPIFirewall(heads=load_heads("heads/qwen3.5-27b"))])
result = runtime.run_turn("session-0", messages, tools)
```

Registering a policy installs its probe heads in the workers (`VLLMEngineClient.register_probe`,
one inline head slot per probe) and filters delivered scores by token role on the worker/host side.
Generation streams decode steps as their page-mass rows and decode-probe scores arrive, and every
finished or abandoned request drains pending copies before releasing its worker state and
shared-memory files. The judge runs with `skip_reading_prefix_cache=True`.

**Backend notes.** Public `DMI-vLLM-Integration` registers `Qwen3_5ForConditionalGeneration` out of
the box; running `Qwen4Exp` (Flash-Next 125B) with `MonitoringWorker` requires registering that
model class in DMI's architecture table. On the vLLM QSA path, `qsa_plugin.py` substitutes
BigRabbit's 16-token QSA capture kernel (matching the sparse-softmax reference within `1e-6`,
rather than matching stock vLLM's 64-token QSA tile split bitwise).

See `configs/ipi_firewall_vllm.yaml` for the Qwen3.5-27B (1×H100) and Flash-Next 125B (TP=2) settings.
