# SafeServe on BigRabbit

[BigRabbit](https://github.com/ProjectDMX/BigRabbit) serves large MoE models on one consumer GPU
with Qwen Sparse Attention (QSA) and MoE CPU offloading. SafeServe runs Flash-Next 125B on a 24 GB
RTX 4090 at batch size 1.

| File | Role |
| --- | --- |
| `qsa_pagemass.py` | Triton QSA sparse decode kernel with in-register page-mass capture, the split-K merge, the group-to-page epilogue |
| `runtime_overlay.py` | Post-import overlay for the BigRabbit server. Swaps the observing kernel into monitored QSA layers, buffers opted-in rows, and adds the HTTP endpoints |
| `sitecustomize.py` | Shim that calls `runtime_overlay.activate()` at interpreter start |
| `client.py` | `BigRabbitEngineClient`, the host `EngineClient`: streamed generation over exact prompt token IDs, incremental page-mass polling, MISO score reader, isolated judge |

> **Integration note.** The QSA page-mass kernel hooks `bigrabbit.attention.qsa_sparse` and
> `bigrabbit.engine.engine` directly. The HTTP `/v1/safeserve/*` routes and streamed `token_ids`
> attach to MISO's BigRabbit server modules (`miso.bigrabbit_app`, `miso.bigrabbit_serve`,
> `miso.bigrabbit_engine`), which ship in [ProjectDMX/MISO](https://github.com/ProjectDMX/MISO)
> `main` and run on [ProjectDMX/DMI-BigRabbit-Integration](https://github.com/ProjectDMX/DMI-BigRabbit-Integration).
> MISO serves request IDs as BigRabbit's decimal uid (response IDs `cmpl-<uid>`), the form
> `uid_from_rid` maps back to the engine, and every score page carries the request's
> `incarnation`. Use the same tokenizer and monitor versions on both sides.

## Setup

Clone the four BigRabbit-stack repositories inside the MISO checkout and install them as
described in MISO's [`docs/bigrabbit.md`](https://github.com/ProjectDMX/MISO/blob/main/docs/bigrabbit.md)
(one Python 3.12 environment with torch 2.11 and CUDA 13.0):

```bash
git clone git@github.com:ProjectDMX/MISO.git && cd MISO
git clone git@github.com:ProjectDMX/BigRabbit.git BigRabbit
git clone git@github.com:ProjectDMX/DMI.git DMI
git clone git@github.com:ProjectDMX/DMI-BigRabbit-Integration.git DMI-BigRabbit-Integration
git -C BigRabbit checkout 5c28a0b && git -C DMI checkout 86e937b
git -C DMI-BigRabbit-Integration checkout 2d29c5d
# install BigRabbit, DMI (with its native build) and the integration: see MISO docs/bigrabbit.md
MISO_ENGINE=bigrabbit source env.sh        # MISO, DMI, DMI-BigRabbit-Integration, BigRabbit on PYTHONPATH
export PYTHONPATH=/path/to/SafeServe:/path/to/SafeServe/integrations/bigrabbit:$PYTHONPATH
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

## Run

```bash
export SAFESERVE_SERVE=1            # /v1/safeserve/* routes and streamed token IDs
export SAFESERVE_PAGEMASS=1         # in-kernel QSA page-mass capture
export SAFESERVE_QSA_LAYERS=15,19,23
export MISO_API_KEY=...             # edit "model" in the config to your local checkpoint first
python -m miso.serve --config configs/miso_qwen38_flash_next_bigrabbit.json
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
