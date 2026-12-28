# SafeServe on vLLM

This integration adds two signal paths to vLLM and a host-side `EngineClient`:

| File | Role |
| --- | --- |
| `csrc/` | Page-mass emitter for the FlashAttention split-KV decode kernel, the step-end FP64 reducer, and `build.py` (stage, patch, compile) |
| `plugin.py` | `vllm.general_plugins` entry point. Plans each step from vLLM's batch, wraps monitored attention layers, reduces page mass at step end, and stages rows through a pinned host ring |
| `qsa_plugin.py` | QSA backend. Hooks `Qwen4ExpQSAAttention` layers (`impl.forward_qsa`) and routes their sparse decode through the observing kernel |
| `qsa_abi.py` | The two known call interfaces of vLLM's sparse attention op, and the startup check that matches the installed op to one of them |
| `qsa_kernels.py` | Observing Triton kernels for both interfaces |
| `worker.py` | Inline probe worker wrapper (`make_worker_class`). Installs probe heads with `dmx_inline_register` and turns DMI ring batches into role-scoped scores |
| `vllm_worker.py` | Importable `SafeServeWorker` wrapper (subclasses `MonitoringWorker` when the optional MISO worker package is installed) for V1-runner models (`LLM(worker_cls=...)`) |
| `v2_worker.py` | Importable `SafeServeV2Worker` wrapper (`DMXV2GPUWorker` + `LayerSumScoreConsumer` + `attach_v2`) for models that run on vLLM's V2 model runner (such as Flash-Next 125B / `Qwen4Exp` on vLLM >= 0.31) |
| `shm_sink.py` | Shared-memory channel from TP rank 0 to the SafeServe host runtime |
| `client.py` | `VLLMEngineClient`, the `EngineClient` used by `SafeServeRuntime` |
| `../delivery.py` | Binds each delivered row and score to one token position and rejects conflicting repeats |

## Required scheduling settings

Set `VLLM_ENABLE_V1_MULTIPROCESSING=0` before constructing the engine, and pass `async_scheduling`
to `LLM` as an explicit `True` or `False` (`VLLM_USE_V2_MODEL_RUNNER=0` with `vllm_worker.SafeServeWorker`
for V1-runner models such as Qwen3.5-27B; `VLLM_USE_V2_MODEL_RUNNER=1` with `v2_worker.SafeServeV2Worker`
for V2-runner models such as Flash-Next 125B on vLLM >= 0.31, which `scripts/serve_vllm.py` sets
automatically when `model_runner: v2` is declared in the profile).
The client checks the environment and the resolved scheduler configuration at startup.
Tensor parallelism can still use multiple worker ranks.

- **`async_scheduling=True`** lets the engine run a step ahead of the host. A row or score can
  then reach the host before the token it belongs to has a role. Both are matched to tokens by
  request ID and absolute position, never by step order. Each request registers the positions it may
  generate, and an early score waits until the host has sent the role of its token. Rows of a
  token that was computed but never delivered (the step after a stop token) are dropped.
- **`async_scheduling=False`** delivers each token's role before the worker processes it, also
  when a judge request advances another request on the same engine.

### Delivery and request IDs

- **Repeats.** The first value for a position is the one the runtime reads. The same value again is
  ignored. A different page-mass row for the same position fails the request, and so does a score that
  differs by more than rounding (`ScoreLog.RTOL` and `ATOL`, an allowance and not a measured bound).
- **Reused IDs.** A finished or aborted request passes DMI's delivery barrier before its state is dropped.
  If the barrier fails, its ID cannot be registered again until a later barrier succeeds. Page rows carry
  the step in which they were computed, so a late row of an earlier request with the same ID is dropped and
  counted in `stale_rows`.

## Backends

`plugin.attach` picks the backend from the loaded model.

| Model | Backend |
| --- | --- |
| Qwen3.5-27B and other models with paged full-attention layers | dense: `fwd_pagemass` in the FlashAttention split-KV decode kernel (`csrc/`) |
| Flash-Next 125B and other models with `Qwen4ExpQSAAttention` layers | QSA: observing Triton sparse kernel with quartet capture (`qsa_plugin.py`, `qsa_kernels.py`) |

### CUDA graphs

Capture works under `PIECEWISE` and inside full decode graphs (`FULL_AND_PIECEWISE`,
`FULL_DECODE_ONLY`), with or without `torch.compile`.

- **Fixed buffers.** All workspaces are allocated at model load, for
  `max(max_num_seqs, largest captured graph)` rows and `ceil(max_model_len / 16)` pages. A captured
  graph therefore always writes to the same device addresses.
- **Capture runs.** While vLLM records a graph, the observing kernels run with every row
  enabled and nothing reads the result. No kernel waits for the host or copies to it.
- **Replay.** A replayed graph runs no Python. The plugin wraps vLLM's graph wrapper and records which
  graphs were captured with the observing kernels. A step exports rows only if its graph is one of them.
- **Step end.** Reduction, the tensor-parallel all-reduce and the pinned-ring copy run in
  `execute_model` after the graph, on the live batch's request count.
- **Plain `FULL`** records one graph per size from a mixed batch, which cannot tell decode rows
  apart. The plugin switches it to separate decode graphs and logs a warning.
- **`SAFESERVE_PAGEMASS_MAX_ROWS`** caps the buffers. Graphs larger than the cap export nothing.

A step without rows is never read as zero attention: the host treats a missing decode row as an
incomplete signal, and the policy sends the output to the judge.

Decode rows (requests scheduled for a single token at or after their
prompt end) are planned on the host from `input_batch` before the forward, identically on every TP
rank. There are three cases:

- **Every request runs one token.** The capturing kernel observes the whole batch, eagerly or inside a
  decode graph, and only the decode rows are exported. This also covers a batch where some requests run
  the last token of their prompt.
- **Other mixes of prefill and decode.** The stock kernel computes every row first. The dense backend then
  recomputes the decode rows' attention probabilities from the paged cache, and the QSA backend re-runs its
  observing kernel on the decode rows into a scratch output.
- **Speculative steps** run the stock kernel and export nothing.

The host treats a missing decode row as unknown attention. The first token sampled during prefill needs no
decode row.

Under tensor parallelism only the rank that owns DMI's in-graph head arena registers residual-stream heads
and publishes hook selections; page-mass capture and its collectives run on every rank.

### Sparse attention interfaces

vLLM builds disagree on the arguments of `qsa_sparse_paged_attention`, on the last column of the selection,
and on who applies the output gate:

| Interface | Arguments after `token_to_req` | Last index column | Output gate |
| --- | --- | --- | --- |
| plain (vLLM 0.29.0) | `out=None` | a token, or `-1` | applied by the caller |
| packed | `use_prefill_config, out=None, k_scale=None, v_scale=None, *, output_gate` | number of valid entries | applied by the op |

`attach_qsa` compares the whole signature of the installed op and the selection width of every monitored
layer with these two. Anything else raises `ValueError` at startup, before a layer or the op is wrapped. Calls
that are not observed reach the stock op with exactly the arguments they were made with.

In vLLM 0.29.0 the selection has three columns beyond the full groups of four, for the open group. Capture
reads them as tokens. Layers may have selections of different widths.

The split-K scratch is reserved at startup for every monitored layer. If a call needs more, the kernel
allocates it, `scratch_fallbacks` in the capture stats counts it, and the first one is logged.

**What was tested.** On CPU, the plain kernel returns bit for bit what the 0.29.0 op returns (FP32, Triton
interpreter), and its page mass matches a reference within `1e-6`. On A100 GPUs (vLLM 0.31.0, TP=2, BF16 /
NVFP4), the packed observing QSA kernel matches the stock op bit for bit across decode batch widths `1..16`
(`max_abs_err = 0.0` over `1,824` layer calls) while matching an FP64 page-mass reference within `1.2e-7`.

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
    async_scheduling=True,              # or async_scheduling=False
    compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE"},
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

For tiered recovery over every external channel, load a v2 head set. It brings its own policy
settings, and the runtime switches to the package's chat template and whole-turn gating:

```python
from safeserve import load_head_set
runtime = SafeServeRuntime(
    VLLMEngineClient(llm, tok, shm_root=root), tok, [load_head_set("heads/qwen3.5-27b-v2").firewall()],
)
```

Launch it with `scripts/serve_vllm.py --config configs/ipi_firewall_v2_vllm.yaml --profile qwen3.5-27b-v2`
(or `flash-next-125b-v2`, see the backend notes below and
[Checkpoints](../../../heads/README.md#checkpoints)). The launcher compares the head set with the loaded
checkpoint, its ID included, and logs every threshold that was not validated for it. For a local copy of the
checkpoint, name the original with `--checkpoint-id`.

**System presets.** If the model package ships a system prompt, pass it with `--modelfile path/to/Modelfile` (its
`SYSTEM` directive) or `--untrusted-system-preset TEXT_OR_PATH`, or set `modelfile` / `untrusted_system_preset` in the
profile. The runtime then adds it to every prompt as external text (`external_config`, source `model_preset`). Do not
paste it into the `system` message and do not let a gateway in front of the engine prepend it. Text in that message
is trusted. See [Tiered recovery](../../../docs/runtime.md#tiered-recovery).

Registering a policy installs its probe heads in the workers (`VLLMEngineClient.register_probe`,
one inline head slot per probe). The worker selects head hooks and absolute role windows before transfer.
Generation streams decode steps as their page-mass rows and decode-probe scores arrive, and every
finished or abandoned request drains pending copies before releasing its worker state and
shared-memory files. The judge runs with `skip_reading_prefix_cache=True`.

**Backend notes.** Public `DMI-vLLM-Integration` registers `Qwen3_5ForConditionalGeneration` out of
the box; running `Qwen4Exp` (Flash-Next 125B) with `MonitoringWorker` requires registering that
model class in DMI's architecture table. vLLM 0.31.0 runs `Qwen4Exp` on the V2 model runner only
(`VLLM_USE_V2_MODEL_RUNNER=1`). The worker in this package patches the V1 runner, so on that model it needs an
adapter that forwards the same calls to the V2 runner. With two GPUs and CUDA graphs, leave
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` unset: CUDA cannot share those buffers between processes and
vLLM fails during graph capture.

See `configs/ipi_firewall_vllm.yaml` for the Qwen3.5-27B (1×H100) and Flash-Next 125B (TP=2) settings.
