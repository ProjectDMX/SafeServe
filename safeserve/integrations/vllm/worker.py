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
  target roles. Under async scheduling the engine feeds a generated token before the host has
  seen it, so its role is unknown at the forward. Such requests register a decode horizon: every
  possible output position is selected for the output-role probes, and rows wait in the consumer, keyed by
  ``(request, absolute position)``, until the host sends the roles;
* **one request per ID**: a released request ID can be registered again only once a delivery barrier has
  shown that no row of the earlier request is still on its way, because the native queue names rows
  by request ID alone;
* **cross-layer completion**: MISO accumulates first/mid/last contributions in the
  probe slot. The host reads the summed logit from the last layer.

``RingScoreConsumer`` is engine-independent and CPU-testable. ``make_worker_class`` wraps MISO's
worker class. Under tensor parallelism residual-stream head rows are identical on every rank, and
only the owner rank (the rank holding DMI's in-graph head arena, rank 0 by default) registers and
retires inline heads, tracks requests and publishes hook selections; the other ranks answer
``{"owner": False}``. Page-mass capture still runs on every rank, so its collectives and delivery
barriers stay rank-symmetric.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ...types import OUTPUT_ROLES, Role

from .shm_sink import ShmSink, score_key
from .plugin import normalize_request_id

HEAD_ACT = "blocks.hook_resid_pre_head"   # MISO's in-graph head hook: rows are [tokens, head_slots] FP32


@dataclass(frozen=True)
class ProbeBinding:
    """A probe as the worker sees it: per-layer inline head slots and target roles."""

    name: str
    layers: Tuple[int, ...]
    roles: Tuple[Role, ...]
    slot: int = 0               # inline head slot carrying this probe's per-layer partial logit


HEAD_TYPE = 24  # dmi.hooks.catalog hook_resid_pre_head


class RingScoreConsumer:
    """Consume only the emitting layer of each MISO in-graph head."""

    def __init__(self, probes: Iterable[ProbeBinding] = (), sink: Optional[ShmSink] = None):
        self.probes = {p.name: p for p in probes}
        self.sink = sink
        self.requests: Dict[str, List[Role]] = {}
        self.unfenced = set()                # released IDs whose last rows may still arrive
        self.tainted = set()
        self.windows = {}
        self.limits: Dict[str, int] = {}     # async requests: positions the engine may run ahead to
        self.pending: Dict[str, List[Tuple[int, int, np.ndarray]]] = {}   # (layer, start, rows) without roles
        self.stats = {"rows": 0, "unmapped": 0, "dropped_role": 0, "nonfinite": 0, "other_act": 0,
                      "early_rows": 0, "unclaimed_rows": 0}

    def register(self, req_id, roles, decode_horizon: int = 0):
        """Track a request. ``decode_horizon`` is the number of tokens it may generate when rows can
        arrive before their roles (async scheduling); 0 keeps the strict synchronous contract."""
        if req_id in self.requests:
            raise ValueError("duplicate request")
        if req_id in self.unfenced:
            raise ValueError(f"request ID {req_id!r} was released before its captures were delivered: rows of the "
                             "earlier request could be taken for this one")
        self.requests[req_id] = []
        self.windows[req_id] = {}
        self.extend_roles(req_id, roles)
        if decode_horizon > 0:
            start = len(self.requests[req_id])
            self.limits[req_id] = start + int(decode_horizon)
            self.pending[req_id] = []
            for p in self.probes.values():
                if set(p.roles) & (set(OUTPUT_ROLES) | {Role.CONTROL}):
                    for layer in p.layers:
                        spans = self.windows[req_id].setdefault((HEAD_TYPE, layer), [])
                        if not spans or spans[-1][1] <= start:
                            if spans and spans[-1][1] == start:
                                spans[-1] = (spans[-1][0], self.limits[req_id])
                            else:
                                spans.append((start, self.limits[req_id]))

    def extend_roles(self, req_id, roles):
        current = self.requests[req_id]
        windows = self.windows[req_id]
        start = len(current)
        current.extend(map(Role, roles))
        if req_id in self.limits:
            if len(current) > self.limits[req_id]:
                self.tainted.add(req_id)    # more tokens than the request may generate
            self._claim_pending(req_id)
            return                          # every output position is already selected
        for i in range(start, len(current)):
            for hook in {(HEAD_TYPE, layer) for p in self.probes.values() if current[i] in p.roles
                         for layer in p.layers}:
                spans = windows.setdefault(hook, [])
                if spans and spans[-1][1] == i:
                    spans[-1] = (spans[-1][0], i + 1)
                else:
                    spans.append((i, i + 1))

    def release(self, req_id, fenced: bool = False):
        """Forget a request. ``fenced`` states that a delivery barrier succeeded after its last forward and
        that the queue was drained since. The barrier covers every request, so it clears earlier ones too."""
        if fenced:
            self.unfenced.clear()
        elif req_id in self.requests:
            self.unfenced.add(req_id)
        self.requests.pop(req_id, None)
        self.windows.pop(req_id, None)
        self.limits.pop(req_id, None)
        # A forward launched before the stop token was seen leaves rows no token will ever claim.
        self.stats["unclaimed_rows"] += sum(len(rows) for _, _, rows in self.pending.pop(req_id, ()))
        self.tainted.discard(req_id)

    def invalidate(self, rid):
        key = normalize_request_id(str(rid))
        if key in self.requests:
            self.tainted.add(key)

    def drain(self, queue):
        count = 0
        while True:
            items = queue.drain_batches(64, 0)
            if not items:
                break
            for item in items:
                self.ingest(item[2], item[3], item[7], item[8], item[9])
            count += len(items)
        while True:
            drops = queue.drain_drop_notices(4096)
            notices = drops.get("notices") or ()
            if drops.get("sticky") or drops.get("overflow"):
                self.tainted.update(self.requests)
            for notice in notices:
                if len(notice) <= 8 or not notice[8]:
                    self.tainted.update(self.requests)
                else:
                    for rid in notice[8]:
                        self.invalidate(rid)
            if len(notices) < 4096:
                return count

    def ingest(self, act_name, layer, tensor, req_ids, segments):
        if act_name != HEAD_ACT:
            self.stats["other_act"] += 1
            return
        if hasattr(tensor, "detach"):
            tensor = tensor.detach().float().cpu().numpy()
        rows = np.asarray(tensor, dtype=np.float32)
        for rid, (off, start, end, *_) in zip(req_ids, np.asarray(segments).reshape(len(req_ids), -1)):
            rid = normalize_request_id(str(rid))
            roles = self.requests.get(rid)
            if roles is None:
                self.stats["unmapped"] += end - start
                continue
            known = len(roles)
            if not 0 <= start < end <= self.limits.get(rid, known) or off < 0 or off + end - start > len(rows):
                self.invalidate(rid)
                continue
            chunk = rows[off:off + end - start]
            if start < known:
                self._emit(rid, layer, start, chunk[:known - start])
            if end > known and any(p.layers[-1] == layer for p in self.probes.values()):
                first = max(start, known)
                self.pending[rid].append((layer, first, chunk[first - start:].copy()))
                self.stats["early_rows"] += end - first
            self.stats["rows"] += end - start

    def _emit(self, rid, layer, start, rows):
        """Publish rows whose roles are all known."""
        end = start + len(rows)
        roles = self.requests[rid][start:end]
        for probe in self.probes.values():
            if probe.layers[-1] != layer:
                continue
            vals = rows[:, probe.slot].copy()
            allowed = np.array([r in probe.roles for r in roles])
            self.stats["dropped_role"] += (~allowed).sum()
            self.stats["nonfinite"] += (~np.isfinite(vals[allowed])).sum()
            vals[~allowed] = np.nan
            if self.sink is not None and allowed.any():
                self.sink.append_scores(score_key(rid, probe.name), start, end, vals)

    def _claim_pending(self, rid):
        known, waiting = len(self.requests[rid]), []
        for layer, start, rows in self.pending.get(rid, ()):
            ready = min(len(rows), max(0, known - start))
            if ready:
                self._emit(rid, layer, start, rows[:ready])
            if ready < len(rows):
                waiting.append((layer, start + ready, rows[ready:]))
        self.pending[rid] = waiting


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

    def finalize_request(self, req_id: str, valid: bool = True) -> None:
        if not valid:
            self.consumer.invalidate(req_id)


def head_entries(binding: ProbeBinding, weights: Sequence[Sequence[float]] = (), biases: Sequence[float] = (),
                 retire: bool = False) -> List[Dict[str, Any]]:
    """``dmx_inline_register`` entries: one accumulator per probe, bias at emission."""
    out = []
    for i, layer in enumerate(binding.layers):
        e: Dict[str, Any] = {"hook": [HEAD_ACT, int(layer)], "slot": int(binding.slot)}
        if retire:
            e["retire"] = True
        else:
            mode = "single"
            if len(binding.layers) > 1:
                mode = "first" if i == 0 else "last" if layer == binding.layers[-1] else "mid"
                e["acc"] = binding.slot
            e.update(weight=np.asarray(weights[i], dtype="<f4").tobytes(), mode=mode,
                     bias=float(sum(biases)) if mode in ("last", "single") else 0.0)
        out.append(e)
    return out


def make_worker_class(base: Optional[type] = None, probes: Sequence[ProbeBinding] = (),
                      queue_bytes: int = 256 << 20) -> type:
    """Subclass MISO's vLLM worker (default ``miso.vllm_worker.MonitoringWorker``) with a SafeServe
    score sink. Host-side calls arrive via ``LLM.collective_rpc``."""
    if base is None:
        from miso.vllm_worker import MonitoringWorker as base  # type: ignore[no-redef]

    class SafeServeWorker(base):  # type: ignore[misc, valid-type]
        def safeserve_owner(self) -> bool:
            """Whether this rank owns the residual-stream heads (DMI's in-graph head arena)."""
            for obj in (self, getattr(getattr(self, "adaptor", None), "selection", None)):
                if obj is not None and hasattr(obj, "_head_arena"):
                    return obj._head_arena is not None
            return int(getattr(self, "rank", 0)) == 0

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
            if not self.safeserve_owner():
                return {"probe": name, "owner": False}
            binding = ProbeBinding(name, tuple(int(x) for x in layers), tuple(Role(r) for r in roles), int(slot))
            old = self.safeserve_consumer.probes.get(name)
            entries = head_entries(binding, weights, biases)
            if old:
                entries.extend(e for e in head_entries(old, retire=True) if e["hook"][1] not in binding.layers)
            # Retain the binding even on partial installation so a rollback
            # can retire every attempted layer.
            self.safeserve_consumer.probes[name] = binding
            reply = self.dmx_inline_register(entries)
            return {"probe": name, "layers": list(binding.layers), "slot": binding.slot, "engine": reply,
                    "owner": True}

        def safeserve_unregister_probe(self, name: str) -> Dict[str, Any]:
            if not self.safeserve_owner():
                return {"probe": name, "owner": False}
            old = self.safeserve_consumer.probes.get(name)
            if old is not None:
                self.dmx_inline_register(head_entries(old, retire=True))
                del self.safeserve_consumer.probes[name]
            return {"probe": name, "retired": old is not None, "owner": True}

        def _select(self):
            if not self.safeserve_owner():
                return
            windows = self.safeserve_consumer.windows
            self.dmx_set_hook_request_selection({r: list(w) for r, w in windows.items()},
                                                default=[], token_windows=windows)

        def safeserve_register_request(self, req_id: str, roles: Sequence[str], decode_horizon: int = 0) -> None:
            owner = self.safeserve_owner()
            if owner:
                self.safeserve_consumer.register(req_id, roles, int(decode_horizon))
            capture = getattr(getattr(self, "model_runner", None), "safeserve_capture", None)
            if capture is not None and hasattr(capture, "admit"):
                capture.admit(req_id)
            if owner:
                self._select()

        def safeserve_extend_roles(self, req_id: str, roles: Sequence[str]) -> None:
            if not self.safeserve_owner():
                return
            self.safeserve_consumer.extend_roles(req_id, roles)
            if req_id not in self.safeserve_consumer.limits:
                self._select()

        def safeserve_pump(self) -> int:
            c = self.safeserve_consumer
            n = c.drain(self.safeserve_queue)
            if not self.safeserve_owner():
                return n  # no head rows are selected here; nothing to validate
            selection = getattr(getattr(self, "adaptor", None), "selection", None)
            if selection is not None:
                c.tainted.update(rid for rid in c.requests if selection.is_tainted(rid))
            if c.tainted:
                raise RuntimeError("invalid or dropped MISO capture")
            return n

        def safeserve_flush(self, timeout_ms: int = 5000, finished: Optional[str] = None) -> int:
            """Delivery barrier: every captured head row and page-mass row reaches the sink."""
            if finished is None:
                status = self.dmx_drain_to_sink(int(timeout_ms))
            else:
                status = self._finalize(finished, int(timeout_ms))
            n = self.safeserve_pump()
            capture = getattr(getattr(self, "model_runner", None), "safeserve_capture", None)
            if capture is not None:
                capture.flush()
            if status != 0:
                raise RuntimeError(f"SafeServe delivery barrier failed (status={status})")
            return n

        def _finalize(self, req_id: str, timeout_ms: int) -> int:
            """Producer barrier for a request that runs no further forward; 0 once its rows are queued."""
            # vLLM can report scheduler completion one step after the final public token.
            # DMI reads the timeout from the worker. Scope it to this serialized RPC.
            previous = self._dmx_finalize_drain_timeout_ms
            self._dmx_finalize_drain_timeout_ms = timeout_ms
            try:
                result = self.dmx_finalize_requests([req_id])
            finally:
                self._dmx_finalize_drain_timeout_ms = previous
            if req_id in result["pending"]:
                self.safeserve_consumer.invalidate(req_id)
                return result["status"] or 1
            return result["status"]

        def safeserve_release(self, req_id: str, timeout_ms: int = 5000) -> None:
            """The request finished or was aborted: fence its producers, drop its state and retire its files.

            An aborted request can still have a forward in flight, so it passes the same barrier as a
            finished one. If the barrier fails, the ID stays closed until a later barrier succeeds."""
            capture = getattr(getattr(self, "model_runner", None), "safeserve_capture", None)
            fenced = False
            try:
                if capture is not None:
                    capture.flush()
                delivered = self._finalize(req_id, int(timeout_ms)) == 0
                self.safeserve_consumer.drain(self.safeserve_queue)
                fenced = delivered
            finally:
                self.safeserve_consumer.release(req_id, fenced=fenced)
                if capture is not None:
                    capture.retire(req_id)
                if self.safeserve_shm is not None:
                    self.safeserve_shm.retire_prefix(req_id)
                self._select()

    SafeServeWorker.__name__ = SafeServeWorker.__qualname__ = f"SafeServe{base.__name__}"
    return SafeServeWorker
