"""Role-scoped probe capture on MISO's vLLM worker.

MISO evaluates registered linear heads inside the forward pass without recapturing static CUDA
graphs and delivers per-token scores through its dual-ring GPU-to-CPU transport. SafeServe adds:

* **role scoping**: each request carries its role spans; a probe's scores are kept only on tokens
  of its target roles, and decode probes run on generated tokens only;
* **inline prefill heads**: prefill heads run in MISO's reserved inline node slots, so long
  prefills export scalar scores in contiguous bulk arrays instead of raw hidden states;
* **cross-layer completion**: a probe with heads on several layers sums one contribution per
  layer; a token's score is final only once every layer's contribution has arrived.

``RingScoreConsumer`` is engine-independent and CPU-testable. ``make_worker_class`` wraps MISO's
GPU worker class so the consumer runs inside the worker (rank 0 owns the replicated residual).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from safeserve.types import Role

from .shm_sink import ShmSink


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
    emitted: Dict[str, int] = field(default_factory=dict)    # probe -> next position not yet emitted


class RingScoreConsumer:
    """Turns MISO ring batches into role-scoped per-token probe scores.

    Batch items follow MISO's batch-queue layout ``(act_name, layer, tensor[rows, slots], req_ids,
    segments[n_req, >=3])`` where segment ``(row_offset, start, end, ...)`` maps tensor rows
    ``[row_offset, row_offset + end - start)`` to absolute positions ``[start, end)``.
    """

    def __init__(self, probes: Iterable[ProbeBinding], sink: Optional[ShmSink] = None):
        self.probes: Dict[str, ProbeBinding] = {p.name: p for p in probes}
        self.by_layer: Dict[int, List[ProbeBinding]] = {}
        for p in self.probes.values():
            for layer in p.layers:
                self.by_layer.setdefault(layer, []).append(p)
        self.sink = sink
        self.requests: Dict[str, _RequestState] = {}
        self.ready: Dict[str, Dict[str, List[Tuple[int, np.ndarray]]]] = {}
        self.stats = {"rows": 0, "unmapped": 0, "dropped_role": 0, "nonfinite": 0}

    # ---------------------------------------------------------------- request lifecycle
    def register(self, req_id: str, roles: Sequence[Role]) -> None:
        self.requests[req_id] = _RequestState(np.array([Role(r).code for r in roles], dtype=np.int8))

    def extend_roles(self, req_id: str, roles: Sequence[Role]) -> None:
        """Append roles of newly generated tokens (from the decode role tracker)."""
        st = self.requests[req_id]
        st.role_codes = np.concatenate([st.role_codes, np.array([Role(r).code for r in roles], dtype=np.int8)])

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
    def ingest(self, act_name: str, layer: int, tensor: Any, req_ids: Sequence[str], segments: Any) -> None:
        rows = np.asarray(tensor, dtype=np.float32)
        segs = np.asarray(segments, dtype=np.int64).reshape(len(req_ids), -1)[:, :3]
        for rid, (off, start, end) in zip(req_ids, segs):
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
        n = max(end, st.role_codes.shape[0])
        part = st.partial.setdefault(probe.name, {})
        have = st.have.setdefault(probe.name, {})
        for d in (part, have):
            if layer not in d or d[layer].shape[0] < n:
                old = d.get(layer)
                d[layer] = np.zeros(n, dtype=np.float32 if d is part else bool)
                if old is not None:
                    d[layer][: old.shape[0]] = old
        part[layer][start:end] = vals
        have[layer][start:end] = np.isfinite(vals)
        self.stats["nonfinite"] += int((~np.isfinite(vals)).sum())
        self._flush(rid, st, probe)

    def _flush(self, rid: str, st: _RequestState, probe: ProbeBinding) -> None:
        part = st.partial[probe.name]
        if set(part) != set(probe.layers):
            return
        n = min(a.shape[0] for a in st.have[probe.name].values())
        done = np.logical_and.reduce([st.have[probe.name][l][:n] for l in probe.layers])
        lo = st.emitted.get(probe.name, 0)
        hi = lo
        while hi < n and done[hi]:
            hi += 1
        if hi == lo:
            return
        total = np.sum([part[l][lo:hi] for l in probe.layers], axis=0).astype(np.float64)
        codes = st.role_codes[lo:hi] if st.role_codes.shape[0] >= hi else \
            np.pad(st.role_codes[lo:], (0, hi - st.role_codes.shape[0]), constant_values=-1)
        allowed = np.isin(codes, [r.code for r in probe.roles])
        self.stats["dropped_role"] += int((~allowed).sum())
        total[~allowed] = np.nan
        st.emitted[probe.name] = hi
        self.ready.setdefault(rid, {}).setdefault(probe.name, []).append((lo, total))
        if self.sink is not None:
            self.sink.append_scores(f"{rid}.{probe.name}", lo, hi, total.astype(np.float32))

    def take(self, req_id: str, probe: str) -> Tuple[int, np.ndarray]:
        """Pop contiguous completed scores ``(start, scores)`` for one request and probe."""
        chunks = self.ready.get(req_id, {}).pop(probe, [])
        if not chunks:
            return 0, np.zeros(0)
        return chunks[0][0], np.concatenate([c for _, c in chunks])


def make_worker_class(base: type, probes: Sequence[ProbeBinding] = ()) -> type:
    """Subclass MISO's vLLM GPU worker with a SafeServe score consumer.

    The base worker must expose MISO's ring-consumer factory (``_make_ring_consumer``) and inline
    head registration (``register_inline_head``). Host-side calls arrive via ``collective_rpc``.
    """

    class SafeServeWorker(base):  # type: ignore[misc, valid-type]
        def _make_ring_consumer(self, *args: Any, **kwargs: Any) -> Any:
            queue = super()._make_ring_consumer(*args, **kwargs)
            root = os.environ.get("SAFESERVE_SHM_ROOT", "/dev/shm/safeserve")
            self.safeserve_consumer = RingScoreConsumer(probes, ShmSink(root))
            self.safeserve_queue = queue
            return queue

        def safeserve_register_probe(self, name: str, layers: Sequence[int], weights: Sequence[Sequence[float]],
                                     biases: Sequence[float], roles: Sequence[str], slot: int = 0) -> Dict[str, Any]:
            for layer, w, b in zip(layers, weights, biases):
                self.register_inline_head(layer=int(layer), weight=list(w), bias=float(b), slot=slot)
            binding = ProbeBinding(name, tuple(int(x) for x in layers), tuple(Role(r) for r in roles), slot)
            c = self.safeserve_consumer
            c.probes[name] = binding
            for layer in binding.layers:
                c.by_layer.setdefault(layer, []).append(binding)
            return {"probe": name, "layers": list(binding.layers)}

        def safeserve_register_request(self, req_id: str, roles: Sequence[str]) -> None:
            self.safeserve_consumer.register(req_id, [Role(r) for r in roles])

        def safeserve_pump(self) -> int:
            n = 0
            for item in self.safeserve_queue.drain():
                act, layer, tensor, req_ids, segments = item[2], item[3], item[7], item[8], item[9]
                self.safeserve_consumer.ingest(act, layer, tensor, req_ids, segments)
                n += 1
            return n

        def safeserve_release(self, req_id: str) -> None:
            self.safeserve_consumer.release(req_id)

    SafeServeWorker.__name__ = f"SafeServe{base.__name__}"
    return SafeServeWorker
