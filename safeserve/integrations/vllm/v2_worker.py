"""SafeServe worker for vLLM's V2 model runner (e.g., Flash-Next 125B / Qwen4Exp on vLLM >= 0.31).

vLLM 0.31+ runs ``Qwen4Exp`` architectures on the V2 model runner (``VLLM_USE_V2_MODEL_RUNNER=1``),
where ``DMXV2GPUWorker`` exports independent per-layer head rows without in-graph cross-layer slot
accumulation. Reused unchanged from the V1 integration: every ``safeserve_*`` RPC contract, role
scoping, ``ShmSink``, ``attach_qsa`` with its observing Triton kernels, and ``StepCapture``. Added here:

* ``LayerSumScoreConsumer``: sums a multi-layer probe's per-layer partial logits on the host before
  applying role scoping, including rows delivered ahead of their roles under ``async_scheduling=True``;
* ``plan_v2`` and ``attach_v2``: plan decode steps from V2's ``InputBatch`` and record/replay FULL
  decode CUDA graphs through ``CudaGraphManager``;
* ``make_v2_worker_class`` / ``SafeServeV2Worker``: importable ``worker_cls`` subclassing
  ``DMXV2GPUWorker`` (resolved lazily so CPU tests need neither ``vllm`` nor ``dmi_vllm_integration``).
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from ...types import Role
from . import plugin as P, qsa_plugin
from .plugin import normalize_request_id
from .shm_sink import ShmSink, score_key
from .worker import HEAD_ACT, ProbeBinding, RingScoreConsumer, make_worker_class

QUEUE_BYTES = 1 << 30      # each queued item is charged >= 64 KiB, bounding total queued items
_ACTIVE_GRAPH_CAPTURE: Optional[P.StepCapture] = None


class LayerSumScoreConsumer(RingScoreConsumer):
    """Host-side cross-layer sum and role filter for independent per-layer head rows."""

    def __init__(self, probes: Iterable[ProbeBinding] = (), sink: Optional[ShmSink] = None):
        super().__init__(probes, sink)
        self.partial: Dict[tuple, Dict[int, np.ndarray]] = {}
        self.stats.update(layer_dup=0, bad_segment=0)

    def ingest(self, act_name: str, layer: int, tensor: Any, req_ids: Sequence[Any], segments: Any) -> None:
        if act_name != HEAD_ACT:
            self.stats["other_act"] += 1
            return
        if hasattr(tensor, "detach"):
            tensor = tensor.detach().float().cpu().numpy()
        rows, layer = np.asarray(tensor, dtype=np.float32), int(layer)
        for rid, (off, start, end, *_) in zip(req_ids, np.asarray(segments).reshape(len(req_ids), -1)):
            rid, off, start, end = normalize_request_id(str(rid)), int(off), int(start), int(end)
            roles = self.requests.get(rid)
            if roles is None:
                self.stats["unmapped"] += end - start
                continue
            if not 0 <= start < end <= self.limits.get(rid, len(roles)) or off < 0 or off + end - start > len(rows):
                self.stats["bad_segment"] += 1
                self.invalidate(rid)
                continue
            for probe in self.probes.values():
                if layer not in probe.layers:
                    continue
                got = self.partial.setdefault((rid, probe.name, start, end), {})
                if layer in got:
                    self.stats["layer_dup"] += 1
                    self.invalidate(rid)
                    continue
                got[layer] = rows[off:off + end - start, probe.slot].copy()
                if len(got) == len(probe.layers):
                    del self.partial[(rid, probe.name, start, end)]
                    total = np.zeros(end - start, dtype=np.float32)
                    for l in probe.layers:
                        total += got[l]
                    self._route(rid, probe, start, total)
            self.stats["rows"] += end - start

    def _route(self, rid: str, probe: ProbeBinding, start: int, vals: np.ndarray) -> None:
        """Publish values whose roles are known and hold early async rows until roles arrive."""
        known = max(0, len(self.requests[rid]) - start)
        if known:
            self._publish(rid, probe, start, vals[:known])
        if known < len(vals):
            self.pending[rid].append((probe.name, start + known, vals[known:]))  # type: ignore[arg-type]
            self.stats["early_rows"] += len(vals) - known

    def _publish(self, rid: str, probe: ProbeBinding, start: int, vals: np.ndarray) -> None:
        vals = vals.copy()
        allowed = np.array([r in probe.roles for r in self.requests[rid][start:start + len(vals)]], dtype=bool)
        self.stats["dropped_role"] += int((~allowed).sum())
        self.stats["nonfinite"] += int((~np.isfinite(vals[allowed])).sum())
        vals[~allowed] = np.nan
        if self.sink is not None and allowed.any():
            self.sink.append_scores(score_key(rid, probe.name), start, start + len(vals), vals)

    def _claim_pending(self, rid: str) -> None:
        known, waiting = len(self.requests[rid]), []
        for name, start, vals in self.pending.get(rid, ()):  # type: ignore[misc]
            ready = min(len(vals), max(0, known - start))
            if ready and name in self.probes:
                self._publish(rid, self.probes[name], start, vals[:ready])  # type: ignore[index]
            if ready < len(vals):
                waiting.append((name, start + ready, vals[ready:]))
        self.pending[rid] = waiting  # type: ignore[assignment]

    def release(self, req_id: str, fenced: bool = False) -> None:
        super().release(req_id, fenced)
        for k in [k for k in self.partial if k[0] == req_id]:
            del self.partial[k]


def plan_v2(ib: Any):
    """``(items, rows, pure, uniform_rows)`` of a V2 ``InputBatch`` (contract of ``plan_from_runner``)."""
    n = int(ib.num_reqs)
    sched = [int(x) for x in ib.num_scheduled_tokens[:n]]
    items, rows = [], []
    for i in range(n):
        if sched[i] == 1 and not bool(ib.is_prefilling_np[i]):
            items.append((normalize_request_id(str(ib.req_ids[i])), int(ib.num_computed_tokens_np[i])))
            rows.append((i, int(ib.query_start_loc_np[i])))
    return items, rows, 0 < n == len(items), n if all(s == 1 for s in sched) else 0


def hook_graph_manager(cap: P.StepCapture) -> None:
    """Wrap V2's ``CudaGraphManager.capture`` and ``ModelCudaGraphManager.run_fullgraph`` idempotently."""
    global _ACTIVE_GRAPH_CAPTURE
    _ACTIVE_GRAPH_CAPTURE = cap
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu import cudagraph_utils as C

    if getattr(C.CudaGraphManager.capture, "_safeserve_v2_hooked", False):
        return
    capture, replay = C.CudaGraphManager.capture, C.ModelCudaGraphManager.run_fullgraph

    def patched_capture(self, create_forward_fn, *args, **kwargs):
        def create(desc, warmup):
            fn = create_forward_fn(desc, warmup=warmup)
            active = _ACTIVE_GRAPH_CAPTURE
            if active is None or desc.cg_mode is not CUDAGraphMode.FULL:
                return fn

            def run(mode):
                with active.graph_capture(desc):
                    return fn(mode)
            return run
        return capture(self, create, *args, **kwargs)

    def patched_replay(self, desc):
        out = replay(self, desc)
        active = _ACTIVE_GRAPH_CAPTURE
        if active is not None:
            active.graph_replayed(desc)
        return out

    patched_capture._safeserve_v2_hooked = True  # type: ignore[attr-defined]
    C.CudaGraphManager.capture = patched_capture
    C.ModelCudaGraphManager.run_fullgraph = patched_replay


def attach_v2(runner: Any) -> Any:
    """Attach QSA page-mass capture and CUDA-graph tracking to a vLLM V2 model runner."""
    import torch

    P.graph_safe_mode(runner)
    cfg, sched = runner.model_config, runner.scheduler_config
    tp = runner.parallel_config.tensor_parallel_size
    rank = torch.distributed.get_rank() if tp > 1 else 0
    root = os.environ.get("SAFESERVE_SHM_ROOT", "/dev/shm/safeserve")
    sink = ShmSink(root) if rank == 0 else None
    cap = qsa_plugin.attach_qsa(runner.model, n_q=cfg.hf_text_config.num_attention_heads,
                                max_rows=int(sched.max_num_seqs), max_model_len=cfg.max_model_len, sink=sink,
                                device=runner.device, tp_size=tp, tp_rank=rank,
                                all_reduce=P._tp_all_reduce if tp > 1 else None,
                                layers=os.environ.get("SAFESERVE_PAGEMASS_LAYERS"),
                                in_band_coverage=bool(sched.async_scheduling))
    prepare, execute = runner.prepare_inputs, runner.execute_model

    def prepare_inputs(*args, **kwargs):
        ib = prepare(*args, **kwargs)
        items, rows, pure, uniform = plan_v2(ib)
        cap.plan_step(items, pure, rows, uniform_rows=uniform)
        return ib

    def execute_model(*args, **kwargs):
        cap.plan_step([], False)            # dummy and empty steps are never observed
        try:
            out = execute(*args, **kwargs)
        except BaseException:
            cap.observe = False
            raise
        cap.end_step()
        cap.drain()
        return out

    runner.prepare_inputs, runner.execute_model = prepare_inputs, execute_model
    hook_graph_manager(cap)
    return cap


def make_v2_worker_class(base: Optional[type] = None, probes: Sequence[ProbeBinding] = (),
                         queue_bytes: int = QUEUE_BYTES) -> type:
    """Subclass DMI's V2 worker (default ``dmi_vllm_integration.v2.adapter.DMXV2GPUWorker``) for SafeServe."""
    if base is None:
        from dmi_vllm_integration.v2.adapter import DMXV2GPUWorker as base  # type: ignore[no-redef]

    wrapped = make_worker_class(base=base, probes=probes, queue_bytes=queue_bytes)

    class SafeServeV2Worker(wrapped):  # type: ignore[misc, valid-type]
        _dmx_finalize_drain_timeout_ms = 5000

        def _make_dmx_ring_consumer(self):
            from dmi.transport import native  # type: ignore[import-not-found]
            self.safeserve_queue = native.BatchQueue(max_bytes=int(queue_bytes))
            return self.safeserve_queue

        def safeserve_owner(self) -> bool:
            return int(getattr(self, "rank", 0)) == 0

        def init_device(self):
            root = os.environ.get("SAFESERVE_SHM_ROOT", "/dev/shm/safeserve")
            self.safeserve_shm = ShmSink(root) if self.safeserve_owner() else None
            self.safeserve_consumer = LayerSumScoreConsumer(probes, self.safeserve_shm)
            return base.init_device(self)  # type: ignore[union-attr]

        def load_model(self, *args, **kwargs):
            out = super().load_model(*args, **kwargs)
            if os.environ.get("SAFESERVE_PAGEMASS") == "1":
                self.model_runner.safeserve_capture = attach_v2(self.model_runner)
            return out

        def safeserve_register_probe(self, name: str, layers: Sequence[int], weights: Sequence[Sequence[float]],
                                     biases: Sequence[float], roles: Sequence[str], slot: int = 0) -> Dict[str, Any]:
            b = ProbeBinding(name, tuple(int(x) for x in layers), tuple(Role(r) for r in roles), int(slot))
            old = self.safeserve_consumer.probes.get(name)
            entries: List[Dict[str, Any]] = [
                {"hook": [HEAD_ACT, l], "slot": b.slot, "mode": "single",
                 "weight": np.asarray(w, dtype="<f4").tobytes(), "bias": float(c)}
                for l, w, c in zip(b.layers, weights, biases)
            ]
            if old is not None:
                entries += [{"hook": [HEAD_ACT, l], "slot": old.slot, "retire": True} for l in old.layers
                            if l not in b.layers or old.slot != b.slot]
            self.safeserve_consumer.probes[name] = b
            return {"probe": name, "engine": self.dmx_inline_register(entries), "owner": self.safeserve_owner()}

        def safeserve_unregister_probe(self, name: str) -> Dict[str, Any]:
            old = self.safeserve_consumer.probes.pop(name, None)
            if old is not None:
                self.dmx_inline_register([{"hook": [HEAD_ACT, l], "slot": old.slot, "retire": True}
                                          for l in old.layers])
            return {"probe": name, "retired": old is not None, "owner": self.safeserve_owner()}

        def _select(self):
            """V2 ring engine delivers all registered head rows; ``LayerSumScoreConsumer`` filters by role."""

        def dmx_drain_to_sink(self, timeout_ms: int = 0) -> int:
            engine = getattr(self.adaptor, "ring_engine", None) if self.adaptor is not None else None
            if engine is None:
                return -1
            before = int(getattr(engine, "submit_exceptions", 0) or 0)
            ok = engine.drain_to_sink_and_wait(int(timeout_ms))
            if getattr(engine, "sink_failed", False) or int(getattr(engine, "submit_exceptions", 0) or 0) > before:
                return 2
            return 0 if ok else 1

        def dmx_finalize_requests(self, request_ids: Sequence[str]) -> Dict[str, Any]:
            status = self.dmx_drain_to_sink(self._dmx_finalize_drain_timeout_ms)
            return {"status": status, "pending": [] if status == 0 else sorted(map(str, request_ids))}

    SafeServeV2Worker.__name__ = SafeServeV2Worker.__qualname__ = f"SafeServeV2{base.__name__}"
    return SafeServeV2Worker


if TYPE_CHECKING:
    SafeServeFlashNextWorker: Any
    SafeServeV2Worker: Any


def __getattr__(name: str) -> Any:
    if name in ("SafeServeV2Worker", "SafeServeFlashNextWorker"):
        cls = make_v2_worker_class()
        cls.__name__ = cls.__qualname__ = name
        globals()[name] = cls
        return cls
    raise AttributeError(name)


__all__ = [
    "QUEUE_BYTES",
    "LayerSumScoreConsumer",
    "SafeServeFlashNextWorker",
    "SafeServeV2Worker",
    "attach_v2",
    "hook_graph_manager",
    "make_v2_worker_class",
    "plan_v2",
]
