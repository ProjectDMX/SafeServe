# SafeServe on vLLM

This integration adds two signal paths to vLLM and a host-side `EngineClient`:

| File | Role |
| --- | --- |
| `csrc/` | Page-mass emitter for the FlashAttention split-KV decode kernel, the step-end FP64 reducer, and `build.py` (stage, patch, compile) |
| `plugin.py` | `vllm.general_plugins` entry point. Wraps monitored attention layers, reduces page mass at step end, and stages rows through a pinned host ring |
| `worker.py` | Role-scoped probe consumer on MISO's dual-ring transport (inline prefill heads, decode heads on generated tokens only) |
| `shm_sink.py` | Shared-memory channel from TP rank 0 to the SafeServe host runtime |
| `client.py` | `VLLMEngineClient`, the `EngineClient` used by `SafeServeRuntime` |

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
from vllm import LLM
from integrations.vllm.client import VLLMEngineClient
from integrations.vllm.worker import ProbeBinding, make_worker_class
from policies import IPIFirewall, load_heads
from safeserve import HFTokenizer, SafeServeRuntime

worker_cls = make_worker_class(MisoWorker, probes=[...])     # MISO's GPU worker class
llm = LLM(model="Qwen/Qwen3.5-27B", enable_prefix_caching=True, worker_cls=worker_cls)
tok = HFTokenizer(llm.get_tokenizer())
runtime = SafeServeRuntime(VLLMEngineClient(llm, tok), tok,
                           [IPIFirewall(heads=load_heads("heads/qwen3.5-27b"))])
result = runtime.run_turn("session-0", messages, tools)
```

See `configs/ipi_firewall_vllm.yaml` for the Qwen3.5-27B (1×H100) and Flash-Next 125B (TP=2) settings.
