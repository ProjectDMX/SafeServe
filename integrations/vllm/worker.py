"""Role-scoped probe capture on MISO's vLLM worker.

MISO's worker (``miso.vllm_worker.MonitoringWorker``, built on the DMI vLLM integration's
``DMXGPUWorker``) evaluates registered linear heads inside the forward pass without recapturing
static CUDA graphs and hands every captured hook batch to an in-process sink. SafeServe plugs into
that public contract:

* **sink**: ``init_device`` registers a sink factory (``dmi_vllm_integration.sinks``) whose sink
  carries a native ``BatchQueue`` as ``ring_sink``; the ring's drain thread pushes whole-hook
  batches into it without the GIL, and ``safeserve_pump`` drains it with ``drain_batches``;
* **inline heads**: ``safeserve_register_probe`` writes one head per layer into an in-graph head
  slot with ``dmx_inline_register`` (no recapture), so prefill probes export scalar per-token
  scores in contiguous bulk arrays instead of raw hidden states;
* **role scoping**: each request carries its role codes; prompt roles arrive at registration and
  generated roles are appended during decode. A probe's scores are kept only on tokens of its
  target roles;
* **cross-layer completion**: a probe with heads on several layers sums one contribution per
  layer; a token's score is final once every layer's contribution and its role have arrived.

``RingScoreConsumer`` is engine-independent and CPU-testable. ``make_worker_class`` wraps MISO's
worker class; head rows are replicated across tensor-parallel ranks, so rank 0 exports them.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from safeserve.types import Role

from .shm_sink import ShmSink

HEAD_ACT = "blocks.hook_resid_pre_head"   # MISO's in-graph head hook: rows are [tokens, head_slots] FP32


@dataclass(frozen=True)
class ProbeBinding:
    """A probe as the worker sees it: per-layer inline head slots and target roles."""

    name: str
    layers: Tuple[int, ...]
    roles: Tuple[Role, ...]
    slot: int = 0               # inline head slot carrying this probe's per-layer partial logit


@dataclass
class _RequestState:
    role_codes: np.ndarray                                   # per-token Role codes (prompt + generated)
    partial: Dict[str, Dict[int, np.ndarray]] = field(default_factory=dict)  # probe -> layer -> scores
    have: Dict[str, Dict[int, np.ndarray]] = field(default_factory=dict)     # probe -> layer -> bool mask
    emitted: Dict[str, np.ndarray] = field(default_factory=dict)            # probe -> emitted positions


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Maximal ``[start, end)`` runs of True in ``mask``."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _grow(d: Dict[Any, np.ndarray], key: Any, n: int, dtype: Any) -> np.ndarray:
    cur = d.get(key)
    if cur is None or cur.shape[0] < n:
        new = np.zeros(n, dtype=dtype)
        if cur is not None:
            new[: cur.shape[0]] = cur
        d[key] = cur = new
    return cur


class RingScoreConsumer:
    """Turns MISO ring batches into role-scoped per-token probe scores.

    Batch items follow the DMI ``BatchQueue`` layout ``(model_id, shard_rank, act_name, layer,
    node_id, step_seq, last_in_step, tensor[rows, slots], req_ids, segments[n_req, 4], ...)``
    where segment ``(row_offset, start, end, orig_pos)`` maps tensor rows
    ``[row_offset, row_offset + end - start)`` to absolute positions ``[start, end)``. Positions are
    absolute, so a request whose prefix came from the KV cache starts mid-sequence.
    """

    def __init__(self, probes: Iterable[ProbeBinding] = (), sink: Optional[ShmSink] = None,
                 head_act: str = HEAD_ACT):
        self.probes: Dict[str, ProbeBinding] = {}
        self.by_layer: Dict[int, List[ProbeBinding]] = {}
        for p in probes:
            self.add_probe(p)
        self.sink = sink
        self.head_act = head_act
        self.requests: Dict[str, _RequestState] = {}
        self.ready: Dict[str, Dict[str, List[Tuple[int, np.ndarray]]]] = {}
        self.stats = {"rows": 0, "unmapped": 0, "dropped_role": 0, "nonfinite": 0, "other_act": 0}

    # ---------------------------------------------------------------- probe lifecycle
    def add_probe(self, binding: ProbeBinding) -> None:
        self.remove_probe(binding.name)
        self.probes[binding.name] = binding
        for layer in binding.layers:
            self.by_layer.setdefault(layer, []).append(binding)

    def remove_probe(self, name: str) -> Optional[ProbeBinding]:
        old = self.probes.pop(name, None)
        if old is not None:
            for layer in old.layers:
                self.by_layer[layer] = [p for p in self.by_layer.get(layer, []) if p.name != name]
        return old

    # ---------------------------------------------------------------- request lifecycle
    def register(self, req_id: str, roles: Sequence[Role]) -> None:
        self.requests[req_id] = _RequestState(np.array([Role(r).code for r in roles], dtype=np.int8))

    def extend_roles(self, req_id: str, roles: Sequence[Role]) -> None:
        """Append roles of newly generated tokens (from the decode role tracker)."""
        st = self.requests.get(req_id)
        if st is None:
            return
        st.role_codes = np.concatenate([st.role_codes, np.array([Role(r).code for r in roles], dtype=np.int8)])
        for name in list(st.partial):
            if name in self.probes:
                self._flush(req_id, st, self.probes[name])

    def release(self, req_id: str) -> None:
        self.requests.pop(req_id, None)
        self.ready.pop(req_id, None)

    def plan(self, req_id: str, phase: str) -> Dict[str, Tuple[int, ...]]:
        """Observation plan for one request step: probe -> layers whose target roles are present."""
        st = self.requests[req_id]
        present = {Role.from_code(int(c)) for c in np.unique(st.role_codes)}
        input_roles = {Role.SYSTEM, Role.USER, Role.TOOL_RESPONSE}
        out = {}
        for p in self.probes.values():
            roles = set(p.roles) & present
            if phase == "prefill":
                roles &= input_roles
            else:
                roles -= input_roles
            if roles:
                out[p.name] = p.layers
        return out

    # ---------------------------------------------------------------- ingestion
    def ingest_item(self, item: Sequence[Any]) -> None:
        """One ``BatchQueue`` item."""
        self.ingest(item[2], item[3], item[7], item[8], item[9])

    def ingest(self, act_name: str, layer: int, tensor: Any, req_ids: Sequence[str], segments: Any) -> None:
        if act_name != self.head_act:
            self.stats["other_act"] += 1
            return
        if hasattr(tensor, "detach"):
            tensor = tensor.detach().float().cpu().numpy()
        rows = np.asarray(tensor, dtype=np.float32)
        segs = np.asarray(segments, dtype=np.int64).reshape(len(req_ids), -1)[:, :3]
        for rid, (off, start, end) in zip(req_ids, segs):
            rid = str(rid)
            st = self.requests.get(rid)
            if st is None:
                self.stats["unmapped"] += int(end - start)
                continue
            for probe in self.by_layer.get(int(layer), ()):
                vals = rows[off:off + (end - start), probe.slot]
                self._accumulate(rid, st, probe, int(layer), int(start), vals)
            self.stats["rows"] += int(end - start)

    def _accumulate(self, rid: str, st: _RequestState, probe: ProbeBinding, layer: int, start: int,
                    vals: np.ndarray) -> None:
        end = start + vals.shape[0]
        part = _grow(st.partial.setdefault(probe.name, {}), layer, end, np.float32)
        have = _grow(st.have.setdefault(probe.name, {}), layer, end, bool)
        part[start:end] = vals
        have[start:end] = np.isfinite(vals)
        self.stats["nonfinite"] += int((~np.isfinite(vals)).sum())
        self._flush(rid, st, probe)

    def _flush(self, rid: str, st: _RequestState, probe: ProbeBinding) -> None:
        """Emit every position whose layers and role have all arrived and that was not emitted yet."""
        part = st.partial[probe.name]
        if set(part) != set(probe.layers):
            return
        n = min(min(a.shape[0] for a in st.have[probe.name].values()), st.role_codes.shape[0])
        done = np.logical_and.reduce([st.have[probe.name][l][:n] for l in probe.layers])
        emitted = _grow(st.emitted, probe.name, n, bool)
        for lo, hi in _runs(done & ~emitted[:n]):
            total = np.sum([part[l][lo:hi] for l in probe.layers], axis=0).astype(np.float64)
            allowed = np.isin(st.role_codes[lo:hi], [r.code for r in probe.roles])
            self.stats["dropped_role"] += int((~allowed).sum())
            total[~allowed] = np.nan
            emitted[lo:hi] = True
            self.ready.setdefault(rid, {}).setdefault(probe.name, []).append((lo, total))
            if self.sink is not None:
                self.sink.append_scores(f"{rid}.{probe.name}", lo, hi, total.astype(np.float32))

    def take(self, req_id: str, probe: str) -> List[Tuple[int, np.ndarray]]:
        """Pop completed ``(start, scores)`` runs for one request and probe."""
        return self.ready.get(req_id, {}).pop(probe, [])


def drain_queue(queue: Any, consumer: RingScoreConsumer, timeout_ms: int = 0, max_items: int = 64) -> int:
    """Move everything a native ``BatchQueue`` holds into ``consumer`` (non-blocking by default)."""
    n = 0
    while True:
        items = queue.drain_batches(max_items, int(timeout_ms))
        if not items:
            return n
        for item in items:
            consumer.ingest_item(item)
        n += len(items)
        timeout_ms = 0


class SafeServeSink:
    """In-process sink for ``dmi_vllm_integration.sinks.register_sink_factory``.

    ``ring_sink`` is the native queue the ring delivers to and ``dmx_batch_submit`` selects the
    whole-hook batch handoff. ``finalize_request`` runs after a finished request's last rows
    reached the queue.
    """

    dmx_batch_submit = True

    def __init__(self, queue: Any, consumer: RingScoreConsumer):
        self.ring_sink = queue
        self.consumer = consumer
        self.finalized: List[str] = []

    def finalize_request(self, req_id: str, valid: bool = True) -> None:
        self.finalized.append(str(req_id))


def head_entries(binding: ProbeBinding, weights: Sequence[Sequence[float]] = (), biases: Sequence[float] = (),
                 retire: bool = False) -> List[Dict[str, Any]]:
    """``dmx_inline_register`` entries: one single-layer head per layer in the probe's slot."""
    out = []
    for i, layer in enumerate(binding.layers):
        e: Dict[str, Any] = {"hook": [HEAD_ACT, int(layer)], "slot": int(binding.slot)}
        if retire:
            e["retire"] = True
        else:
            e.update(weight=np.asarray(weights[i], dtype=np.float32).tobytes(), bias=float(biases[i]), mode="single")
        out.append(e)
    return out


def make_worker_class(base: Optional[type] = None, probes: Sequence[ProbeBinding] = (),
                      queue_bytes: int = 256 << 20) -> type:
    """Subclass MISO's vLLM worker (default ``miso.vllm_worker.MonitoringWorker``) with a SafeServe
    score sink. Host-side calls arrive via ``LLM.collective_rpc``."""
    if base is None:
        from miso.vllm_worker import MonitoringWorker as base  # type: ignore[no-redef]

    class SafeServeWorker(base):  # type: ignore[misc, valid-type]
        def init_device(self):
            from dmi.transport import native  # type: ignore[import-not-found]
            from dmi_vllm_integration.sinks import clear_sink_factory, register_sink_factory  # type: ignore

            rank0 = int(getattr(self, "rank", 0)) == 0
            root = os.environ.get("SAFESERVE_SHM_ROOT", "/dev/shm/safeserve")
            self.safeserve_shm = ShmSink(root) if rank0 else None
            self.safeserve_consumer = RingScoreConsumer(probes, self.safeserve_shm)

            def make_sink():
                self.safeserve_queue = native.BatchQueue(max_bytes=int(queue_bytes))
                return SafeServeSink(self.safeserve_queue, self.safeserve_consumer)

            register_sink_factory(make_sink)
            try:
                return super().init_device()
            finally:
                clear_sink_factory()

        def safeserve_register_probe(self, name: str, layers: Sequence[int], weights: Sequence[Sequence[float]],
                                     biases: Sequence[float], roles: Sequence[str], slot: int = 0) -> Dict[str, Any]:
            binding = ProbeBinding(name, tuple(int(x) for x in layers), tuple(Role(r) for r in roles), int(slot))
            reply = self.dmx_inline_register(head_entries(binding, weights, biases))
            self.safeserve_consumer.add_probe(binding)
            return {"probe": name, "layers": list(binding.layers), "slot": binding.slot, "engine": reply}

        def safeserve_unregister_probe(self, name: str) -> Dict[str, Any]:
            old = self.safeserve_consumer.remove_probe(name)
            if old is not None:
                self.dmx_inline_register(head_entries(old, retire=True))
            return {"probe": name, "retired": old is not None}

        def safeserve_register_request(self, req_id: str, roles: Sequence[str]) -> None:
            self.safeserve_consumer.register(req_id, [Role(r) for r in roles])

        def safeserve_extend_roles(self, req_id: str, roles: Sequence[str]) -> None:
            self.safeserve_consumer.extend_roles(req_id, [Role(r) for r in roles])

        def safeserve_pump(self) -> int:
            return drain_queue(self.safeserve_queue, self.safeserve_consumer)

        def safeserve_flush(self, timeout_ms: int = 5000) -> int:
            """Delivery barrier: every captured head row and page-mass row reaches the sink."""
            status = self.dmx_drain_to_sink(int(timeout_ms))
            n = self.safeserve_pump()
            capture = getattr(getattr(self, "model_runner", None), "safeserve_capture", None)
            if capture is not None:
                capture.flush()
            if status != 0:
                raise RuntimeError(f"SafeServe delivery barrier failed (status={status})")
            return n

        def safeserve_release(self, req_id: str) -> None:
            """Request finished: drain pending copies, drop consumer state, and retire shm files."""
            capture = getattr(getattr(self, "model_runner", None), "safeserve_capture", None)
            if capture is not None:
                capture.flush()
                capture.retire(req_id)
            self.safeserve_pump()
            self.safeserve_consumer.release(req_id)
            if self.safeserve_shm is not None:
                self.safeserve_shm.retire_prefix(req_id)

    SafeServeWorker.__name__ = SafeServeWorker.__qualname__ = f"SafeServe{base.__name__}"
    return SafeServeWorker
