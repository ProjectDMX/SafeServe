# SafeServe on BigRabbit

BigRabbit serves large MoE models on one consumer GPU with Qwen Sparse Attention (QSA) and MoE CPU
offloading. SafeServe runs Flash-Next 125B on a single 24 GB RTX 4090 alongside Qwen4-35B-A3B and
GLM-5.3-Flash.

## Native Integration (Recommended)

Current BigRabbit releases bundle SafeServe, the native [DMI](https://github.com/ProjectDMX/DMI)
payload ring, inline probe workers, and pre-calibrated guard plans directly inside the BigRabbit
runtime wheel — **no separate MISO or DMI checkout is required**. Launch any checkpoint with a
bundled guard directly via BigRabbit (`br serve --model <checkpoint>`) and pair it with interactive
approval (`br launch dsh -y`).

## Standalone Kernel & External Overlay Reference

This directory keeps the standalone Triton QSA page-mass kernel and HTTP client/overlay reference
used when wiring SafeServe into a custom BigRabbit server process:

| File | Role |
| --- | --- |
| `qsa_pagemass.py` | Triton QSA sparse decode kernel with in-register page-mass capture, the split-K merge, and the group-to-page epilogue |
| `runtime_overlay.py` | Post-import overlay that swaps the observing kernel into monitored QSA layers, buffers opted-in rows, and exposes `/v1/safeserve/*` HTTP endpoints |
| `sitecustomize.py` | Optional shim that calls `runtime_overlay.activate()` at interpreter start |
| `client.py` | `BigRabbitEngineClient`, an `EngineClient` implementation supporting streamed exact prompt token IDs, incremental page-mass polling, pluggable `score_reader`, and isolated judge calls |

> **External overlay note.** `qsa_pagemass.py` hooks `bigrabbit.attention.qsa_sparse` and
> `bigrabbit.engine.engine` directly. `runtime_overlay.py` targets servers exposing the
> OpenAI-compatible streaming loop and request-UID mapping (`cmpl-<uid>`), and `client.py` accepts
> any `score_reader` implementing the paginated score-event contract below (no separate MISO repo
> clone is needed for standalone use). Use the same tokenizer and monitor versions on both sides.

## Setup (Standalone Reference)

```bash
pip install -e '.[bigrabbit]'
export PYTHONPATH=$PWD:$PWD/integrations/bigrabbit:$PYTHONPATH
```

## Sparse page mass

QSA visits only a selected top-k set of 4-token KV groups per query. Inside the online-softmax
loop, the kernel sums the unnormalized `exp2` weights of each active group in registers and stores
one FP32 partial sum per group together with the running tile maximum (Algorithm 1, line 5). After the
split-K merge produces the final log-sum-exp, an epilogue rescales each group by
`2^(m_tile - LSE)`, averages over heads and monitored layers, and scatters it into logical page
`i // 16` with atomic adds (line 11). Unvisited groups contribute zero mass, so capture cost
scales with the top-k budget rather than context length. Outputs and LSE match the
non-observing kernel bitwise.

## Run (External Overlay)

When running an external server that loads `sitecustomize.py` / `runtime_overlay.py`, enable
page-mass capture with:

```bash
export SAFESERVE_SERVE=1            # /v1/safeserve/* routes and streamed token IDs
export SAFESERVE_PAGEMASS=1         # in-kernel QSA page-mass capture
export SAFESERVE_QSA_LAYERS=15,19,23
```

The client opts in with `x-safeserve-pagemass: 1` and a fresh 32-byte hex `x-safeserve-owner` secret. GET and DELETE require the same owner header. `BigRabbitEngineClient(api_key=...)` (default: `MISO_API_KEY` from the environment) sends `Authorization: Bearer <key>` on the stream, page-mass GET / DELETE and judge requests. Every streamed chunk then carries
`choices[0].token_ids`, the exact server tokens behind the text delta, so the host runtime tracks
roles on the same token stream that produced the signals. After a segment ends, fetch its rows:

```
GET /v1/safeserve/pagemass?request_id=<id>&pop=1
-> {"found": true, "complete": false, "positions": [...], "shape": [n, pages],
    "dtype": "float16", "page_mass_b64": "..."}
DELETE /v1/safeserve/pagemass?request_id=<id>
GET /v1/safeserve/stats
```

`pop=1` hands over the buffered rows but keeps the request registered, so rows of later steps are
still recorded; `complete` turns true once the request finished. `DELETE` drops the registration.
`runtime_overlay.decode_payload` turns the response into `(positions, page_mass)`.

The capture kernel reads BF16 or INT8 KV caches (with the engine's per-token, per-head scales),
takes the local query-head count of each tensor-parallel rank from `num_qo_heads`, and uses the
engine's own split-K rule, so it computes the same attention as the stock QSA path.

```python
from integrations.bigrabbit.client import BigRabbitEngineClient

client = BigRabbitEngineClient("http://127.0.0.1:8000", tok, score_reader=read_scores,
                               monitors={"p_tool": "ipi_tool"})
runtime = SafeServeRuntime(client, tok, [firewall], **cfg["runtime"])
```

`score_reader(request_id, *, after, final=True)` must return a rendered MISO score page
with `events`, `next_cursor`, `missed`, `incarnation` and `complete`. Preserve the integer
incarnation assigned at request admission on every page, including empty pages.
The client rejects missing or changed incarnations before merging scores. Use the delivery stream's completion
flag after the last page. A raw ScoreStore snapshot alone cannot establish completion.
For a long-lived store, expose `score_reader.watermark()` to snapshot the cursor before submission. Use one scalar ScoreEvent per token and pin `monitor_versions={probe: version}` (default 0).
The client buffers tokens until both page mass and scores complete. A delivery gap,
invalid event, incompatible monitor version or timeout aborts the turn. Missing required
scores halt or escalate. Text prompt compatibility mode requires echoed prompt IDs.
The client forwards `cache_salt` and `adapter_id` in the request body. Only use those
options with a server that implements both identities. Transport calls must have finite timeouts.
