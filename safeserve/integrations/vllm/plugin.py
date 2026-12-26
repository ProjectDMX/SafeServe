"""vLLM plugin: inline page-mass capture and asynchronous step-end delivery to the SafeServe host.

Two capture backends share one step pipeline (``StepCapture``); ``attach`` picks the backend from
the loaded model:

* **dense** (this module, for example Qwen3.5-27B): every monitored full-attention layer runs
  ``fwd_pagemass``, the stock BF16 FlashAttention split-KV decode kernel with the register
  emitter compiled in (``csrc/``), and writes per-tile page sums and tile maxima into static
  buffers;
* **QSA** (``qsa_plugin.py``, Flash-Next 125B): every monitored Qwen Sparse Attention layer runs
  the observing Triton QSA kernel, which sums each visited 4-token group in registers.

Per decode step:
  1. before the forward, the batch vLLM actually runs (``input_batch`` after its update) is
     planned on the host: the decode rows (requests scheduled for exactly one token at or after
     their prompt end) are observed when they fit the static buffers. Every TP rank derives the
     same plan from the same scheduler output;
  2. when every request runs exactly one token, observed layers write all rows into static buffers
     from the capturing kernel. vLLM classifies such a batch by its shape and may replay a decode
     graph for it, although a row can be the last prompt token of a request rather than a decode
     token, so step end gathers the decode rows by position. On any other prefill / decode mix the
     stock kernel computes every row and the decode rows' page mass is computed separately after it
     (the dense backend recomputes the decode rows' attention probabilities; the QSA backend re-runs
     its observing kernel on the decode rows into a scratch output). Other steps (speculative
     verification, oversized batches) export nothing, which the host treats as missing capture (the
     IPI firewall then escalates instead of reading zero attention);
  3. at step end the layers are merged into one FP32 row per request, ``alpha_t[p]`` averaged
     across query heads and monitored layers; under tensor parallelism a coverage vote precedes the SUM of
     the ranks' local heads and rank 0 exports;
  4. rows are staged in a pinned host ring slot on a side stream ordered by a CUDA event; the
     host drains finished slots in FIFO order into the shared-memory sink. The copy runs asynchronously.

Rows are keyed by the external request ID: vLLM's scheduler IDs carry a random 8-hex suffix,
which is stripped exactly like the DMI integration does.

CUDA graphs. Observed layers write only into buffers allocated at model load, so the observing
kernels can be recorded inside a FULL decode graph. While vLLM captures a graph the hooks run the
observing kernel on the padded dummy batch, without host synchronization or delivery, and record
which layers that graph covers (``GraphCoverage``). A replayed graph runs no Python, so step end takes
its layer evidence from the coverage of exactly the graph that was replayed. A graph that does not
cover every monitored layer exports nothing. The reduce, the tensor-parallel all-reduce and the D2H
copy always run after the forward, outside every captured graph, on the live rows only. PIECEWISE
graphs and eager steps keep attention in Python and use the per-call path.
Hybrid models (Gated-DeltaNet plus full attention) are supported: only paged-KV attention layers
are monitored. Enable with ``SAFESERVE_PAGEMASS=1``; the plugin is registered through the
``vllm.general_plugins`` entry point (see ``pyproject.toml``).
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import logging
import os
import re
import types
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    import torch
except ImportError:  # CPU-only installs import the pure-Python helpers below
    torch = None  # type: ignore[assignment]

from .shm_sink import ShmSink

logger = logging.getLogger("safeserve.vllm")
PAGE = 16


# ------------------------------------------------------------------------------ geometry
def kblock_n_for_head_dim(head_dim: int) -> int:
    """Key tile width of the stock FlashAttention split-KV dispatch."""
    return 256 if head_dim <= 64 else (128 if head_dim <= 128 else 64)


def pages_per_tile(head_dim: int) -> int:
    return kblock_n_for_head_dim(head_dim) // PAGE


def max_tiles(max_model_len: int, head_dim: int) -> int:
    kb = kblock_n_for_head_dim(head_dim)
    return (max_model_len + kb - 1) // kb


def stock_num_splits(work: int, sms: int, blocks: int, max_splits: int = 128) -> int:
    """FlashAttention's split-KV heuristic: fewest splits within 85% of the best wave efficiency."""
    if work >= 0.8 * sms:
        return 1
    max_splits = min(max_splits, sms, blocks)

    def ceildiv(a: int, b: int) -> int:
        return (a + b - 1) // b

    def eligible(s: int) -> bool:
        return s == 1 or ceildiv(blocks, s) != ceildiv(blocks, s - 1)

    eff = []
    for s in range(1, max_splits + 1):
        waves = work * s / sms
        eff.append(waves / np.ceil(waves) if eligible(s) else 0.0)
    best = max(eff) if eff else 0.0
    for s in range(1, max_splits + 1):
        if eligible(s) and eff[s - 1] >= 0.85 * best:
            return s
    return 1


def local_heads(n_q: int, n_kv: int, tp: int) -> Tuple[int, int]:
    """Per-rank query and KV heads (KV heads replicate when ``tp > n_kv``)."""
    if n_q % tp:
        raise ValueError(f"{n_q} query heads are not divisible by tensor parallel size {tp}")
    return n_q // tp, max(1, n_kv // tp)


def head_norm(n_layers: int, n_q_local: int, tp: int) -> int:
    """Each rank divides by the global head count so one SUM all-reduce yields the mean."""
    return n_layers * n_q_local * tp


# --------------------------------------------------------------------- batch metadata
_REQ_ID_SUFFIX = re.compile(r"-[0-9a-f]{8}$")


def normalize_request_id(req_id: str) -> str:
    """External request ID of a vLLM scheduler request ID (random 8-hex suffix removed)."""
    try:
        from dmi_vllm_integration.adapter import normalize_vllm_request_id  # type: ignore[import-not-found]
        return str(normalize_vllm_request_id(str(req_id)))
    except ImportError:
        if os.environ.get("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION", "0") not in ("", "0"):
            return str(req_id)
        return _REQ_ID_SUFFIX.sub("", str(req_id))


def plan_decode_items(req_ids: Sequence[str], query_start_loc: Sequence[int], num_computed: Sequence[int],
                      num_prompt: Sequence[int]) -> Tuple[List[Tuple[str, int]], bool]:
    """``([(external_request_id, query_position)], pure_decode)`` for one batch in row order.

    A decode row is a request scheduled for exactly one token at or after its prompt end; the
    step is pure decode when every request in the batch is a decode row.
    """
    items: List[Tuple[str, int]] = []
    pure = len(req_ids) > 0
    for i, rid in enumerate(req_ids):
        n = int(query_start_loc[i + 1]) - int(query_start_loc[i])
        pos = int(num_computed[i])
        if n == 1 and pos >= int(num_prompt[i]):
            items.append((normalize_request_id(rid), pos))
        else:
            pure = False
    return items, pure


def plan_decode_rows(req_ids: Sequence[str], query_start_loc: Sequence[int], num_computed: Sequence[int],
                     num_prompt: Sequence[int]) -> Tuple[List[Tuple[str, int]], List[Tuple[int, int]], bool]:
    """Like ``plan_decode_items``, plus ``(request_index, query_row)`` of every decode item."""
    items, pure = plan_decode_items(req_ids, query_start_loc, num_computed, num_prompt)
    rows: List[Tuple[int, int]] = []
    for i in range(len(req_ids)):
        n = int(query_start_loc[i + 1]) - int(query_start_loc[i])
        if n == 1 and int(num_computed[i]) >= int(num_prompt[i]):
            rows.append((i, int(query_start_loc[i])))
    return items, rows, pure


def split_kv_cache(kv_cache: Any, head_dim: int) -> Tuple[Any, Any]:
    """``(key_cache, value_cache)`` as ``[num_blocks, block_size, H_kv, D]`` views.

    vLLM's FlashAttention cache is ``[num_blocks, H_kv, block_size, 2 * D]`` (K and V split on the
    last dimension); the older layout is ``[2, num_blocks, block_size, H_kv, D]``.
    """
    if kv_cache.dim() == 4 and int(kv_cache.shape[-1]) == 2 * head_dim:
        k, v = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
        return k, v
    if kv_cache.dim() == 5 and int(kv_cache.shape[0]) == 2 and int(kv_cache.shape[-1]) == head_dim:
        return kv_cache[0], kv_cache[1]
    raise ValueError(f"unsupported KV cache layout {tuple(kv_cache.shape)} for head_dim {head_dim}")


# --------------------------------------------------------------------- layer discovery
@dataclass(frozen=True)
class AttentionLayer:
    index: int
    name: str
    module: Any


def discover_attention_layers(model: Any) -> List[AttentionLayer]:
    """Paged-KV full-attention layers, in model order (linear-attention layers are skipped)."""
    out: List[AttentionLayer] = []
    for name, mod in model.named_modules():
        if type(mod).__name__ == "Attention" and hasattr(mod, "impl") and hasattr(mod, "kv_cache"):
            out.append(AttentionLayer(len(out), name, mod))
    return out


def resolve_layers(spec: Optional[str], n_layers: int) -> List[int]:
    """``all`` (default), ``mid4`` (four evenly spaced middle layers), or a comma-separated list."""
    if not spec or spec == "all":
        return list(range(n_layers))
    if spec == "mid4":
        return sorted({int(round(n_layers * f)) for f in (0.375, 0.5, 0.625, 0.75)} & set(range(n_layers)))
    idx = [int(x) for x in spec.split(",") if x.strip()]
    bad = [i for i in idx if not 0 <= i < n_layers]
    if bad:
        raise ValueError(f"layer indices {bad} out of range for {n_layers} attention layers")
    return idx


# ------------------------------------------------------------------------- host ring
class HostRing:
    """Pinned host slots filled by async D2H copies on a side stream, drained in FIFO order."""

    def __init__(self, n_slots: int, max_rows: int, max_pages: int, device: Any):
        self.host = [torch.empty(max_rows * max_pages, dtype=torch.float32, pin_memory=True) for _ in range(n_slots)]
        self.events = [torch.cuda.Event() for _ in range(n_slots)]
        self.meta: List[Optional[Any]] = [None] * n_slots
        self.stream = torch.cuda.Stream(device=device)
        self.next = 0      # slot the next stage writes
        self.oldest = 0    # slot the next poll reads
        self.dropped = 0
        self.waits = 0
        self.last_copy: Optional[Any] = None  # event on copy stream so compute waits before overwriting device out

    def wait_device_ready(self) -> None:
        """Ensure the previous async D2H copy finished reading the shared device output buffer."""
        if self.last_copy is not None:
            torch.cuda.current_stream().wait_event(self.last_copy)

    def stage(self, rows: Any, meta: Any) -> bool:
        slot = self.next
        if self.meta[slot] is not None:
            self.dropped += 1  # host fell a full ring behind; never block decode
            return False
        n, p = rows.shape
        # Pack first: only a contiguous copy into pinned memory runs without blocking the host.
        packed = rows.contiguous().view(-1)
        done = torch.cuda.Event()
        done.record()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(done)
            self.host[slot][: n * p].copy_(packed, non_blocking=True)
            self.events[slot].record(self.stream)
            self.last_copy = self.events[slot]
        packed.record_stream(self.stream)
        self.meta[slot] = (meta, n, p)
        self.next = (slot + 1) % len(self.host)
        return True

    def full(self) -> bool:
        return self.meta[self.next] is not None

    def wait_oldest(self) -> None:
        """Backpressure: block until the oldest staged copy has landed (only when every slot is in use)."""
        if self.meta[self.oldest] is not None:
            self.events[self.oldest].synchronize()
            self.waits += 1

    def poll(self, wait: bool = False) -> List[Tuple[Any, np.ndarray]]:
        out = []
        while self.meta[self.oldest] is not None:
            slot = self.oldest
            if wait:
                self.events[slot].synchronize()
            elif not self.events[slot].query():
                break
            meta, n, p = self.meta[slot]
            out.append((meta, self.host[slot][: n * p].view(n, p).numpy().copy()))
            self.meta[slot] = None
            self.oldest = (slot + 1) % len(self.host)
        return out


# ---------------------------------------------------------------------- step pipeline
def load_extension(path: str) -> Any:
    loader = importlib.machinery.ExtensionFileLoader(os.path.basename(path).split(".")[0], path)
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


@dataclass
class GraphCoverage:
    """What one captured FULL graph observes: layer slots, their host-side kernel settings, padded rows."""

    rows: int = 0
    layers: Set[int] = field(default_factory=set)
    settings: Dict[int, Any] = field(default_factory=dict)
    committed: bool = False


class StepCapture:
    """Step planning, step-end export and delivery shared by the dense and QSA backends.

    Subclasses hook their attention layers, call ``note_layer`` once per observed layer call,
    and implement ``reduce(rows)`` returning the ``[rows, pages]`` page-mass tensor of the step.

    ``in_band_coverage`` (tensor parallelism) carries each rank's completeness vote in an extra column of
    the page-mass all-reduce, which the host checks at delivery. The default exchanges the vote
    first and reads it back, which stalls the stream every step and so defeats async scheduling.
    """

    prewarm_graphs = False   # run each graph body once eagerly before it is captured (lazy kernel loads)

    def __init__(self, n_layers: int, *, max_rows: int, max_pages: int, sink: Optional[ShmSink], device: Any,
                 tp_size: int = 1, tp_rank: int = 0, all_reduce: Optional[Callable[[Any], None]] = None,
                 ring_slots: int = 8, in_band_coverage: bool = False):
        self.n_layers = n_layers
        self.device = device
        self.in_band_coverage = bool(in_band_coverage) and tp_size > 1
        self.max_rows = max_rows
        self.max_pages = max_pages
        self.sink = sink
        self.tp_size, self.tp_rank = tp_size, tp_rank
        self.all_reduce = all_reduce
        cols = max_pages + int(self.in_band_coverage)
        self.ring = HostRing(ring_slots, max_rows, cols, device) if tp_rank == 0 and sink is not None else None
        self.payload = torch.zeros((max_rows, cols), dtype=torch.float32, device=device) \
            if self.in_band_coverage else None
        self.graphs: Dict[Any, GraphCoverage] = {}   # batch descriptor -> coverage of its latest capture
        self._capture: Optional[GraphCoverage] = None
        self._replayed: Optional[GraphCoverage] = None
        # request ID -> last step whose rows are stale: ``None`` while the request is retired, a step
        # number once the same ID was admitted again
        self._retired: "OrderedDict[str, Optional[int]]" = OrderedDict()
        self._step = 0
        self.observe = False
        self.mixed = False
        self.supports_mixed = False
        self._items: List[Tuple[str, int]] = []
        self._rows: List[Tuple[int, int]] = []
        self._batch_rows = 0                # query rows of an observed batch of one-token requests
        self._row_index: Any = None
        self._seq_lens: List[int] = []
        self._hits = set()
        self.stats: Dict[str, int] = {"captured_steps": 0, "skipped_steps": 0, "incomplete_steps": 0,
                                      "rows_exported": 0, "mixed_steps": 0, "graphs_captured": 0,
                                      "graphs_uncovered": 0, "graph_replays": 0, "uncovered_replays": 0,
                                      "partial_coverage_rows": 0, "stale_rows": 0}

    # ---------------------------------------------------------------- planning
    def plan_step(self, items: Sequence[Tuple[str, int]], pure_decode: bool,
                  rows: Optional[Sequence[Tuple[int, int]]] = None, uniform_rows: int = 0) -> None:
        """Decide before the forward whether this step is observed (identical on every TP rank).

        ``rows`` gives ``(request_index, query_row)`` of every decode item. ``uniform_rows`` is the
        number of query rows when every request of the batch runs exactly one token: the capturing
        kernel then observes the whole batch, eagerly or inside a decode graph, and only the decode
        rows are exported. Any other step that is not ``pure_decode`` is observed only with ``rows``
        and a backend that supports mixed capture.
        """
        self._step += 1
        self._items = list(items)
        self._rows = [(int(r), int(t)) for r, t in rows] if rows is not None else \
            [(i, i) for i in range(len(self._items))]
        self._row_index = None
        self._seq_lens = [pos + 1 for _, pos in self._items]
        self._hits = set()
        self._replayed = None
        known = rows is not None and len(self._rows) == len(self._items)
        self._batch_rows = len(self._items) if pure_decode else int(uniform_rows) if known else 0
        self.mixed = bool(not self._batch_rows and known and self.supports_mixed)
        fits = bool(self._items and max(len(self._items), self._batch_rows) <= self.max_rows
                    and max(self._seq_lens) <= self.max_pages * PAGE)
        self.observe = fits and (self._batch_rows > 0 or self.mixed)
        if not self.observe:
            self.mixed = False
        elif self.mixed:
            self.begin_mixed()

    def plan_from_runner(self, runner: Any) -> None:
        if torch.cuda.is_current_stream_capturing():
            self.plan_step([], False)
            return
        batch = runner.input_batch
        nr = int(batch.num_reqs)
        req_ids = list(batch.req_ids[:nr])
        num_prompt = [int(getattr(runner.requests.get(r), "num_prompt_tokens", 0) or 0) for r in req_ids]
        starts = runner.query_start_loc.np[: nr + 1]
        items, rows, pure = plan_decode_rows(req_ids, starts, batch.num_computed_tokens_cpu[:nr], num_prompt)
        self.plan_step(items, pure, rows, uniform_rows=nr if (np.diff(starts) == 1).all() else 0)

    def rows_ok(self, rows: int) -> bool:
        """Whether an attention call of ``rows`` query rows is the observed batch of one-token requests,
        or the padded decode batch of the FULL graph being captured."""
        if self._capture is not None:
            return 0 < rows <= self.max_rows
        return self.observe and not self.mixed and rows == self._batch_rows

    def mixed_rows_ok(self, rows: int) -> bool:
        """Whether an attention call of ``rows`` query rows is the observed mixed step."""
        return self._capture is None and self.observe and self.mixed and bool(self._rows) \
            and max(t for _, t in self._rows) < rows

    def decode_row_index(self, device: Any) -> Any:
        """Device tensor of the decode items' query rows (built once per step)."""
        if self._row_index is None or self._row_index.device != torch.device(device):
            self._row_index = torch.tensor([t for _, t in self._rows], dtype=torch.long, device=device)
        return self._row_index

    def begin_mixed(self) -> None:
        """Backend hook run when a mixed step is planned (before the forward)."""

    def note_layer(self, slot: int, rows: int = 0, settings: Any = None) -> None:
        cap = self._capture
        hits = self._hits if cap is None else cap.layers
        if slot in hits:
            hits.add(-1)
        hits.add(slot)
        if cap is not None:
            cap.settings[slot] = settings
            cap.rows = rows if len(cap.layers) == 1 or cap.rows == rows else -1

    # ---------------------------------------------------------------- FULL decode graphs
    @property
    def capturing_graph(self) -> bool:
        return self._capture is not None

    def run_graph(self, wrapper: Any, call: Callable[[], Any], run_eager: Callable[[], Any]) -> Any:
        """``CUDAGraphWrapper.__call__`` of a FULL graph: capture with coverage, or replay with evidence."""
        from vllm.forward_context import get_forward_context, is_forward_context_available

        if not is_forward_context_available():
            return call()
        ctx = get_forward_context()
        desc = getattr(ctx, "batch_descriptor", None)
        if desc is None or getattr(ctx, "cudagraph_runtime_mode", None) != wrapper.runtime_mode:
            return call()  # eager or piecewise step: the wrapper only passes through
        entry = wrapper.concrete_cudagraph_entries.get(desc)
        if entry is not None and entry.cudagraph is not None:
            out = call()
            self.graph_replayed(desc)
            return out
        with self.graph_capture(desc):
            if self.prewarm_graphs:
                run_eager()
                self._capture.layers.clear()
            return call()

    @contextmanager
    def graph_capture(self, desc: Any) -> Iterator[GraphCoverage]:
        """Record the coverage of one graph. An aborted capture leaves the descriptor uncovered."""
        if self._capture is not None:
            raise RuntimeError("nested FULL CUDA graph capture")
        self.graphs.pop(desc, None)      # a new capture never inherits earlier evidence
        cov = self._capture = GraphCoverage()
        try:
            yield cov
            cov.committed = cov.rows > 0 and cov.layers == set(range(self.n_layers))
            self.graphs[desc] = cov
            self.stats["graphs_captured" if cov.committed else "graphs_uncovered"] += 1
        finally:
            self._capture = None

    def graph_replayed(self, desc: Any) -> None:
        """A FULL graph replaced this step's Python forward: take the layer evidence from its capture."""
        self.stats["graph_replays"] += 1
        cov = self.graphs.get(desc)
        if self.observe and cov is not None and cov.committed and not self.mixed and self._batch_rows <= cov.rows:
            self._replayed = cov
        elif self.observe:
            self.stats["uncovered_replays"] += 1

    def restore_settings(self, settings: Dict[int, Any]) -> None:
        """Backend hook: host-side kernel settings of the replayed graph, needed by ``reduce``."""

    # ---------------------------------------------------------------- step end
    def reduce(self, rows: int) -> Any:  # pragma: no cover - backend specific
        raise NotImplementedError

    def reduce_mixed(self, rows: int) -> Any:
        """Page mass of the decode rows of a mixed step (default: the pure decode reduce)."""
        return self.reduce(rows)

    def _reduce_items(self, mixed: bool) -> Any:
        """Page mass of the step's decode items, in item order."""
        if mixed:
            return self.reduce_mixed(len(self._items))
        out = self.reduce(self._batch_rows)
        if [t for _, t in self._rows] == list(range(self._batch_rows)):
            return out
        return out.index_select(0, self.decode_row_index(out.device))

    def end_step(self) -> None:
        if not self.observe:
            self.stats["skipped_steps"] += 1  # prefill, mixed or verify step: the stock path ran
            return
        rows = len(self._items)
        self.observe = False
        mixed, self.mixed = self.mixed, False
        replayed, self._replayed = self._replayed, None
        if replayed is not None:
            # A replayed graph runs no hook. Python evidence in the same step means two forwards ran.
            complete = not self._hits
            self.restore_settings(replayed.settings)
        else:
            complete = self._hits == set(range(self.n_layers))
        if self.in_band_coverage:
            self._export_in_band(rows, mixed, complete)
            return
        if self.tp_size > 1:
            if self.all_reduce is None:
                raise RuntimeError("TP capture requires a collective")
            # All ranks vote before touching potentially stale workspace rows.
            vote = torch.tensor([[float(complete)]], device=self.device)
            self.all_reduce(vote)
            complete = vote.item() == self.tp_size
        if not complete:
            self.stats["incomplete_steps"] += 1
            return
        out = self._reduce_items(mixed)
        if self.tp_size > 1:
            self.all_reduce(out)
        self.stats["captured_steps"] += 1
        self.stats["mixed_steps"] += int(mixed or self._batch_rows > rows)
        self._stage(out[:, :self._live_pages()])

    def _live_pages(self) -> int:
        return (max(self._seq_lens) + PAGE - 1) // PAGE

    def _export_in_band(self, rows: int, mixed: bool, complete: bool) -> None:
        """Every rank joins one all-reduce of ``[rows, coverage + pages]``. An incomplete rank adds zeros,
        so its missing coverage reaches the host with the rows and the host discards them."""
        if self.all_reduce is None:
            raise RuntimeError("TP capture requires a collective")
        if self.ring is not None:
            self.ring.wait_device_ready()
        pages = self._live_pages()
        payload = self.payload.view(-1)[:rows * (pages + 1)].view(rows, pages + 1)
        payload.zero_()
        if complete:
            out = self._reduce_items(mixed)
            payload[:, 0] = 1.0
            payload[:, 1:].copy_(out[:, :pages])
        self.all_reduce(payload)
        self.stats["captured_steps" if complete else "incomplete_steps"] += 1
        self.stats["mixed_steps"] += int(complete and (mixed or self._batch_rows > rows))
        self._stage(payload)

    def _stage(self, rows: Any) -> None:
        if self.ring is None:
            return
        if self.ring.full():
            self.drain()
            if self.ring.full():
                self.ring.wait_oldest()     # never drop a row: a missing row would escalate a clean turn
                self.drain()
        self.ring.stage(rows, (self._step, list(self._items)))

    def drain(self, wait: bool = False) -> int:
        """Move finished ring slots into the sink. Runs on the host, never blocks decode."""
        if self.ring is None or self.sink is None:
            return 0
        n = 0
        for (step, items), rows in self.ring.poll(wait):
            for (req_id, pos), row in zip(items, rows):
                stale = self._retired.get(req_id, -1)
                if stale is None or step <= stale:
                    self.stats["stale_rows"] += 1    # the step ran before its request ended
                    continue
                if self.in_band_coverage:
                    if row[0] != self.tp_size:
                        self.stats["partial_coverage_rows"] += 1
                        continue
                    row = row[1:]
                self.sink.append_pagemass(req_id, pos, row)
                n += 1
        self.stats["rows_exported"] += n
        return n

    def flush(self) -> int:
        """Delivery barrier: wait for every staged slot and drain it."""
        return self.drain(wait=True)

    def admit(self, req_id: str) -> None:
        """A request with this ID starts. Rows of the steps that ran for an earlier request of the same
        ID stay stale, whenever their copies land."""
        if req_id in self._retired:
            self._retired[req_id] = self._step

    def retire(self, req_id: str) -> None:
        self._retired[req_id] = None
        self._retired.move_to_end(req_id)
        if len(self._retired) > 4096:
            self._retired.popitem(last=False)
        if self.sink is not None:
            self.sink.retire_prefix(req_id)

    def wrap_runner(self, runner: Any) -> None:
        """Plan each step after vLLM updated its batch (``_model_forward``) and export after it."""
        orig = runner._model_forward
        cap = self

        def _model_forward(_self, *args, **kwargs):
            cap.plan_from_runner(_self)
            try:
                out = orig(*args, **kwargs)
            except BaseException:
                cap.observe = False     # a failed forward leaves nothing to export
                raise
            cap.end_step()
            cap.drain()
            return out

        runner._model_forward = types.MethodType(_model_forward, runner)
        return hook_full_graphs(self, getattr(runner, "model", None))


# ------------------------------------------------------------------- FULL graph entry
_GRAPH_ENTRY_CLASSES: Dict[type, type] = {}


def _graph_entry_class(base: type) -> type:
    """Subclass of a graph wrapper whose ``__call__`` reports to the capture stored on the instance."""
    cls = _GRAPH_ENTRY_CLASSES.get(base)
    if cls is None:
        def __call__(self, *args, **kwargs):
            cap = self.__dict__.get("_safeserve_capture")
            if cap is None:
                return base.__call__(self, *args, **kwargs)
            return cap.run_graph(self, lambda: base.__call__(self, *args, **kwargs),
                                 lambda: self.runnable(*args, **kwargs))

        cls = type(base.__name__, (base,), {"__call__": __call__, "__module__": base.__module__,
                                            "_safeserve_graph_entry": True})
        _GRAPH_ENTRY_CLASSES[base] = cls
    return cls


def hook_full_graphs(cap: StepCapture, model: Any) -> int:
    """Hook every FULL-mode ``CUDAGraphWrapper`` around the runner's model; returns how many were found.

    vLLM captures FULL graphs inside the wrapper's ``__call__`` (from ``_dummy_run``, not from
    ``_model_forward``), so this is the one place that sees both capture and replay.
    """
    n, seen, obj = 0, set(), model
    while obj is not None and id(obj) not in seen:
        seen.add(id(obj))
        state = getattr(obj, "__dict__", {})
        if "concrete_cudagraph_entries" in state and getattr(state.get("runtime_mode"), "name", None) == "FULL":
            if not getattr(type(obj), "_safeserve_graph_entry", False):
                obj.__class__ = _graph_entry_class(type(obj))
            state["_safeserve_capture"] = cap
            n += 1
        obj = state.get("runnable")
    return n


def supported_dense(impl, layer, md, kv_cache):
    """Only full, unquantized FlashAttention decoder calls match this kernel."""
    if type(impl).__name__ not in ("FlashAttentionImpl", "FlashAttentionBackendImpl"):
        return False
    if kv_cache is None or kv_cache.dtype != torch.bfloat16 or kv_cache.stride(-1) != 1:
        return False
    if getattr(md, "use_cascade", False) or not getattr(md, "causal", True):
        return False
    for obj in (impl, layer, md):
        if (getattr(obj, "sliding_window", None) not in (None, (-1, -1), [-1, -1])
                or getattr(obj, "alibi_slopes", None) is not None or getattr(obj, "sinks", None) is not None
                or getattr(obj, "logits_soft_cap", None) not in (None, 0)
                or getattr(obj, "softcap", None) not in (None, 0)
                or getattr(obj, "kv_cache_dtype", "auto") not in ("auto", "bfloat16", "bf16", torch.bfloat16)
                or getattr(obj, "attn_type", "decoder") != "decoder"):
            return False
    return True


class PageMassCapture(StepCapture):
    """Dense backend: ``fwd_pagemass`` in the FlashAttention split-KV decode kernel."""

    def __init__(self, ext: Any, layers: Sequence[AttentionLayer], *, n_q: int, n_kv: int, head_dim: int,
                 max_rows: int, max_model_len: int, sink: Optional[ShmSink], device: Any,
                 tp_size: int = 1, tp_rank: int = 0, all_reduce: Optional[Callable[[Any], None]] = None,
                 ring_slots: int = 8, in_band_coverage: bool = False):
        L, T, ppt = len(layers), max_tiles(max_model_len, head_dim), pages_per_tile(head_dim)
        super().__init__(L, max_rows=max_rows, max_pages=T * ppt, sink=sink, device=device, tp_size=tp_size,
                         tp_rank=tp_rank, all_reduce=all_reduce, ring_slots=ring_slots,
                         in_band_coverage=in_band_coverage)
        self.ext = ext
        self.max_model_len = int(max_model_len)
        self.layers = list(layers)
        self.n_q, self.n_kv = local_heads(n_q, n_kv, tp_size)
        self.head_dim = head_dim
        f32 = dict(dtype=torch.float32, device=device)
        self.raw = torch.zeros((L, max_rows, self.n_q, T, ppt), **f32)
        self.m = torch.zeros((L, max_rows, self.n_q, T), **f32)
        self.lse = torch.zeros((L, self.n_q * max_rows), **f32)   # contiguous [H_q, rows] prefix per layer
        splits = 128
        self.partial_lse = torch.zeros(splits * max_rows * self.n_q, **f32)
        self.accum = torch.zeros(splits * max_rows * self.n_q * head_dim, **f32)
        self.out = torch.zeros((max_rows, self.max_pages), **f32)
        self.ws = torch.zeros((L, max_rows, self.n_q, 2), dtype=torch.float64, device=device)
        self.seq_lens = torch.zeros(max_rows, dtype=torch.int32, device=device)
        self.norm = head_norm(L, self.n_q, tp_size)
        self.bridge = torch.zeros((max_rows, self.max_pages), **f32)   # mixed-step decode rows
        self.supports_mixed = True

    def wrap_layers(self) -> None:
        for slot, layer in enumerate(self.layers):
            self._wrap_impl(slot, layer.module.impl)

    def _wrap_impl(self, slot: int, impl: Any) -> None:
        orig = impl.forward
        cap = self

        def forward(_self, layer, query, key, value, kv_cache, attn_metadata, output=None, *args, **kwargs):
            md = attn_metadata
            if md is not None and cap.mixed_rows_ok(int(getattr(md, "num_actual_tokens", 0))):
                res = orig(layer, query, key, value, kv_cache, md, output, *args, **kwargs)
                if supported_dense(_self, layer, md, kv_cache) and query.dtype == torch.bfloat16:
                    try:
                        cap.bridge_decode_rows(slot, query, kv_cache, md, float(_self.scale))
                    except ValueError:
                        pass  # the layer stays unobserved and the step is reported incomplete
                return res
            if md is None or output is None or args or any(v is not None for v in kwargs.values()) or \
                    int(getattr(md, "max_query_len", 0)) != 1 or not cap.rows_ok(int(md.num_actual_tokens)) or \
                    query.dtype != torch.bfloat16 or query.shape[-1] != cap.head_dim or \
                    output.dtype != query.dtype or not supported_dense(_self, layer, md, kv_cache):
                return orig(layer, query, key, value, kv_cache, md, output, *args, **kwargs)
            rows = int(md.num_actual_tokens)
            try:
                key_cache, value_cache = split_kv_cache(kv_cache, cap.head_dim)
            except ValueError:
                return orig(layer, query, key, value, kv_cache, md, output, *args, **kwargs)
            if key_cache.shape[2] != cap.n_kv or query.stride(-1) != 1 or not output.is_contiguous():
                return orig(layer, query, key, value, kv_cache, md, output, *args, **kwargs)
            if cap.capturing_graph and int(md.max_seq_len) < cap.max_model_len:
                # The recorded kernel keeps this key length forever, so it must cover every later step.
                return orig(layer, query, key, value, kv_cache, md, output, *args, **kwargs)
            q = query[:rows].view(rows, cap.n_q, cap.head_dim)
            o = output[:rows].view(rows, cap.n_q, cap.head_dim)
            lse = cap.lse[slot, : cap.n_q * rows].view(cap.n_q, rows)
            cap.ext.fwd_pagemass(
                q, key_cache, value_cache, md.block_table[:rows], md.seq_lens[:rows],
                o, lse, cap.partial_lse, cap.accum,
                cap.raw[slot, :rows], cap.m[slot, :rows], float(_self.scale), int(md.max_seq_len), True)
            if slot == 0:
                cap.seq_lens[:rows].copy_(md.seq_lens[:rows])
            cap.note_layer(slot, rows)
            return output

        impl.forward = types.MethodType(forward, impl)

    def begin_mixed(self) -> None:
        if self.ring is not None:
            self.ring.wait_device_ready()  # the previous step's copy may still read the bridge rows
        self.bridge.zero_()

    def bridge_decode_rows(self, slot: int, query: Any, kv_cache: Any, md: Any, scale: float) -> None:
        """Mixed step: recompute the decode rows' attention probabilities from the paged KV cache
        (after the stock kernel ran) and add their head-averaged page mass to ``bridge``."""
        key_cache, _ = split_kv_cache(kv_cache, self.head_dim)
        if key_cache.shape[2] != self.n_kv:
            raise ValueError("unexpected KV head count")
        block = int(key_cache.shape[1])
        g = self.n_q // self.n_kv
        for i, (req, row) in enumerate(self._rows):
            seq = self._seq_lens[i]    # planned on the host: reading md.seq_lens back would stall the stream
            nb = -(-seq // block)
            blocks = md.block_table[req, :nb].long()
            k = key_cache.index_select(0, blocks).reshape(nb * block, self.n_kv, self.head_dim)[:seq].float()
            q = query[row].reshape(self.n_q, self.head_dim).float()
            scores = torch.einsum("hgd,thd->hgt", q.view(self.n_kv, g, self.head_dim), k) * scale
            probs = torch.softmax(scores, dim=-1).reshape(self.n_q, seq)
            pages = -(-seq // PAGE)
            if pages > self.max_pages:
                raise ValueError("decode row longer than the page buffer")
            padded = torch.nn.functional.pad(probs.sum(0), (0, pages * PAGE - seq))
            self.bridge[i, :pages] += padded.view(pages, PAGE).sum(-1) / self.norm
        self.note_layer(slot)

    def reduce_mixed(self, rows: int) -> Any:
        return self.bridge[:rows]

    def reduce(self, rows: int) -> Any:
        if self.ring is not None:
            self.ring.wait_device_ready()
        out = self.out[:rows]
        self.ext.reduce_pagemass(self.raw[:, :rows], self.m[:, :rows], self.seq_lens[:rows], out, self.ws, self.norm)
        return out


# ---------------------------------------------------------------------- registration
def _tp_all_reduce(t: Any) -> None:
    from vllm.distributed import tensor_model_parallel_all_reduce

    t.copy_(tensor_model_parallel_all_reduce(t))


def graph_safe_mode(runner: Any) -> str:
    """Resolve the CUDA graph mode for capture and return its name (``""`` when unknown).

    The observing kernels are decode kernels, so a FULL graph can observe a step only when decode has
    its own graph. ``FULL`` records one graph per size from a mixed batch and replays it for decode,
    which would export nothing. It is changed to the separate-decode mode vLLM itself falls back to for
    attention backends limited to uniform batches. This runs at model load, before vLLM creates
    its graph keys.
    """
    config = getattr(runner, "compilation_config", None)
    mode = getattr(config, "cudagraph_mode", None)
    if mode is None:
        return ""
    if getattr(mode, "name", str(mode)) == "FULL":
        split = getattr(config, "splitting_ops_contain_attention", None)
        name = "FULL_AND_PIECEWISE" if callable(split) and split() else "FULL_DECODE_ONLY"
        logger.warning("SafeServe page-mass capture needs separate decode graphs: cudagraph_mode FULL -> %s", name)
        mode = config.cudagraph_mode = type(mode)[name]
    return str(getattr(mode, "name", mode))


def capture_rows(runner: Any, mode: str) -> int:
    """Static buffer rows: the live batch bound, plus the largest captured graph when FULL graphs exist."""
    rows = int(runner.scheduler_config.max_num_seqs)
    if mode.startswith("FULL"):
        config = runner.compilation_config
        sizes = [int(s) for s in getattr(config, "cudagraph_capture_sizes", None) or ()]
        rows = max([rows, int(getattr(config, "max_cudagraph_capture_size", None) or 0), *sizes])
    limit = os.environ.get("SAFESERVE_PAGEMASS_MAX_ROWS")
    if limit:
        # Graphs beyond the limit stay uncovered. Live batches never exceed max_num_seqs.
        rows = max(int(runner.scheduler_config.max_num_seqs), min(rows, int(limit)))
    return rows


def attach(runner: Any) -> StepCapture:
    """Attach capture to a loaded ``GPUModelRunner`` using ``SAFESERVE_*`` environment settings.

    Models with Qwen Sparse Attention layers get the QSA backend (``qsa_plugin``); every other
    model gets the dense FlashAttention backend.
    """
    mode = graph_safe_mode(runner)
    cfg = runner.model_config
    tp_size = runner.parallel_config.tensor_parallel_size
    tp_rank = torch.distributed.get_rank() if tp_size > 1 else 0
    all_reduce = _tp_all_reduce if tp_size > 1 else None
    sink = ShmSink(os.environ.get("SAFESERVE_SHM_ROOT", "/dev/shm/safeserve")) if tp_rank == 0 else None
    hf = cfg.hf_text_config
    max_rows = capture_rows(runner, mode)
    in_band = bool(getattr(runner.scheduler_config, "async_scheduling", False))

    from . import qsa_plugin

    backend = "qsa" if qsa_plugin.find_qsa_layers(runner.model) else "dense"
    expected = os.environ.get("SAFESERVE_PAGEMASS_BACKEND")
    if expected and expected != backend:
        raise ValueError(f"configured page-mass backend {expected!r} does not match model backend {backend!r}")
    head_dim = os.environ.get("SAFESERVE_PAGEMASS_HEAD_DIM")
    if head_dim is not None and int(head_dim) != cfg.get_head_size():
        raise ValueError("configured page-mass head_dim does not match the model")
    if backend == "qsa":
        cap: StepCapture = qsa_plugin.attach_qsa(runner.model, n_q=hf.num_attention_heads, max_rows=max_rows,
                                                 max_model_len=cfg.max_model_len, sink=sink, device=runner.device,
                                                 tp_size=tp_size, tp_rank=tp_rank, all_reduce=all_reduce,
                                                 layers=os.environ.get("SAFESERVE_PAGEMASS_LAYERS"),
                                                 in_band_coverage=in_band)
    else:
        ext = load_extension(os.environ["SAFESERVE_PAGEMASS_EXT"])
        layers = discover_attention_layers(runner.model)
        chosen = resolve_layers(os.environ.get("SAFESERVE_PAGEMASS_LAYERS"), len(layers))
        dense = PageMassCapture(
            ext, [layers[i] for i in chosen], n_q=hf.num_attention_heads, n_kv=hf.num_key_value_heads,
            head_dim=cfg.get_head_size(), max_rows=max_rows, max_model_len=cfg.max_model_len, sink=sink,
            device=runner.device, tp_size=tp_size, tp_rank=tp_rank, all_reduce=all_reduce,
            in_band_coverage=in_band)
        dense.wrap_layers()
        logger.info("SafeServe dense page-mass capture on %d/%d attention layers", len(chosen), len(layers))
        cap = dense
    hooked = cap.wrap_runner(runner)
    if mode.startswith("FULL") and not hooked:
        raise RuntimeError(f"cudagraph_mode {mode} captures FULL graphs, but the runner's model has no FULL graph "
                           "wrapper to observe")
    return cap


def register() -> None:
    """``vllm.general_plugins`` entry point."""
    if os.environ.get("SAFESERVE_PAGEMASS") != "1":
        return
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    if getattr(GPUModelRunner, "_safeserve_patched", False):
        return
    orig_load = GPUModelRunner.load_model

    def load_model(self, *args, **kwargs):
        out = orig_load(self, *args, **kwargs)
        self.safeserve_capture = attach(self)
        return out

    GPUModelRunner.load_model = load_model
    GPUModelRunner._safeserve_patched = True
