"""Runtime overlay that adds SafeServe signal capture to a BigRabbit server.

The overlay patches the engine after import, so BigRabbit itself stays unmodified:

* ``bigrabbit.attention.qsa_sparse``: monitored QSA layers run the observing sparse kernel
  (:mod:`integrations.bigrabbit.qsa_pagemass`) on decode steps. On a mixed prefill / decode step
  the stock kernel computes every row and the observing kernel then re-runs the leading decode
  rows into a scratch output, so decode rows keep their page mass while a prefill is batched in;
* ``bigrabbit.engine.engine``: after each step, the page-mass rows of opted-in requests are
  mapped to request positions and staged on the device; a ring of pinned host slots receives
  them with non-blocking copies ordered by CUDA events and is drained in FIFO order into a
  bounded host store, so an observed step never waits on a device-to-host copy. The ring is
  flushed before a request is marked complete;
* ``miso.bigrabbit_engine`` / ``miso.bigrabbit_serve``: requests opt in with the header
  ``x-safeserve-pagemass: 1``, registered before the scheduler can see the request;
* ``miso.bigrabbit_app``: adds ``GET /v1/safeserve/pagemass`` (``pop=1`` hands over the buffered
  rows, the request stays registered until it completes), ``DELETE /v1/safeserve/pagemass``
  (drop a request's registration) and ``GET /v1/safeserve/stats``, and attaches the exact server
  token IDs to every streamed chunk (``choices[0].token_ids``), so the client tracks roles on the
  same token stream that produced the signals (see :mod:`integrations.bigrabbit.client`).

Activate it by putting this directory's ``sitecustomize.py`` shim on ``PYTHONPATH`` or by calling
:func:`activate` before the server imports BigRabbit. Configuration comes from ``SAFESERVE_*``
environment variables (see :class:`OverlayConfig`).
"""
from __future__ import annotations

import base64
import contextvars
import importlib.abc
import os
import re
import secrets
import sys
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

PAGE = 16


@dataclass
class OverlayConfig:
    layers: Tuple[int, ...] = (15, 19, 23)
    max_rows: int = 128
    max_pages: int = 2048
    max_requests: int = 256
    max_bytes: int = 512 << 20
    ttl_s: float = 120.0

    @classmethod
    def from_env(cls, env=os.environ) -> "OverlayConfig":
        layers = env.get("SAFESERVE_QSA_LAYERS")
        return cls(
            layers=tuple(sorted({int(x) for x in layers.split(",") if x.strip()})) if layers else cls.layers,
            max_rows=int(env.get("SAFESERVE_MAX_ROWS", cls.max_rows)),
            max_pages=int(env.get("SAFESERVE_MAX_PAGES", cls.max_pages)),
            max_requests=int(env.get("SAFESERVE_MAX_REQUESTS", cls.max_requests)),
            max_bytes=int(env.get("SAFESERVE_MAX_BYTES", cls.max_bytes)),
            ttl_s=float(env.get("SAFESERVE_TTL_S", cls.ttl_s)),
        )


def uid_from_rid(rid) -> Optional[int]:
    m = re.fullmatch(r"(?:(?:chat)?cmpl-)?(0|[1-9][0-9]{0,18})", str(rid))
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------- host store
@dataclass
class _Entry:
    owner: str = ""
    failed: bool = False
    rows: Dict[int, np.ndarray] = field(default_factory=dict)
    nbytes: int = 0
    opted: bool = False
    updated: float = 0.0
    completed_at: Optional[float] = None


class PageMassStore:
    """Bounded per-request buffer of decode-step page-mass rows (FP16), opt-in only."""

    def __init__(self, max_requests: int = 256, max_bytes: int = 512 << 20, ttl_s: float = 120.0,
                 clock: Callable[[], float] = time.monotonic):
        self.max_requests, self.max_bytes, self.ttl_s, self.clock = max_requests, max_bytes, ttl_s, clock
        self._lock = threading.Lock()
        self._e: "OrderedDict[int, _Entry]" = OrderedDict()
        self._bytes = 0
        self.stats = {"rows_recorded": 0, "rows_rejected": 0, "evicted": 0, "expired": 0, "fetches": 0}

    def _drop(self, uid: int) -> None:
        e = self._e.pop(uid, None)
        if e is not None:
            self._bytes -= e.nbytes

    def _enforce_caps(self) -> None:
        while self._e and (len(self._e) > self.max_requests or self._bytes > self.max_bytes):
            self._drop(next(iter(self._e)))
            self.stats["evicted"] += 1

    def opt_in(self, uid: int, owner: str = "") -> None:
        with self._lock:
            if uid in self._e:
                raise ValueError("duplicate BigRabbit request id")
            e = self._e[uid] = _Entry(owner=owner, updated=self.clock())
            e.opted = True
            self._e.move_to_end(uid)
            self._enforce_caps()

    def is_opted(self, uid: int) -> bool:
        e = self._e.get(uid)
        return e is not None and e.opted and e.completed_at is None

    @property
    def live(self) -> bool:
        return any(e.opted and e.completed_at is None for e in self._e.values())

    def record(self, rows: Sequence[Tuple[int, int, np.ndarray]]) -> int:
        """``rows = [(uid, position, page_mass)]``; a later write to the same position replaces it."""
        now, n = self.clock(), 0
        with self._lock:
            for uid, pos, vec in rows:
                e = self._e.get(uid)
                if e is None or not e.opted or e.completed_at is not None:
                    self.stats["rows_rejected"] += 1
                    continue
                v = np.asarray(vec, dtype=np.float16).copy()
                old = e.rows.get(int(pos))
                delta = v.nbytes - (old.nbytes if old is not None else 0)
                e.rows[int(pos)] = v
                e.nbytes += delta
                self._bytes += delta
                e.updated = now
                self._e.move_to_end(uid)
                n += 1
            self._enforce_caps()
            self.stats["rows_recorded"] += n
        return n

    def complete(self, uid: int, failed: bool = False) -> None:
        with self._lock:
            e = self._e.get(uid)
            if e is not None:
                e.completed_at = self.clock()
                e.failed = failed
        self.sweep()

    def sweep(self) -> None:
        now = self.clock()
        with self._lock:
            for uid in [u for u, e in self._e.items() if e.completed_at is not None and now - e.completed_at > self.ttl_s]:
                self._drop(uid)
                self.stats["expired"] += 1

    def unregister(self, uid: int, owner: str = "") -> bool:
        """Drop a request's registration and buffered rows."""
        with self._lock:
            entry = self._e.get(uid)
            if entry is None or not secrets.compare_digest(entry.owner, owner):
                return False
            self._drop(uid)
            return True

    def snapshot(self, uid: int, pop: bool = True, owner: str = "") -> Tuple[List[int], Optional[np.ndarray], bool, bool]:
        """``(positions, page_mass[n, max_pages] fp16, found, complete)``.

        ``pop`` hands the buffered rows to the caller. A request still decoding keeps its opt-in
        registration, so its later rows are still recorded; a completed request is dropped.
        """
        with self._lock:
            self.stats["fetches"] += 1
            e = self._e.get(uid)
            if e is None or e.failed or not secrets.compare_digest(e.owner, owner):
                return [], None, False, False
            rows = e.rows
            if pop:
                if e.completed_at is not None:
                    self._drop(uid)
                else:
                    self._bytes -= e.nbytes
                    e.rows, e.nbytes = {}, 0
            positions = sorted(rows)
            if not positions:
                return [], None, True, e.completed_at is not None
            width = max(v.shape[0] for v in rows.values())
            mat = np.zeros((len(positions), width), dtype=np.float16)
            for i, p in enumerate(positions):
                mat[i, : rows[p].shape[0]] = rows[p]
            return positions, mat, True, e.completed_at is not None

    def summary(self) -> Dict[str, int]:
        with self._lock:
            return {**self.stats, "requests": len(self._e), "bytes": int(self._bytes)}


def local_q_heads(config, backend=None) -> int:
    """Query heads of one tensor-parallel rank (``ModelConfig.num_qo_heads`` split over TP)."""
    local = getattr(backend, "num_q_heads", None)
    if local:
        return int(local)
    n = getattr(config, "num_qo_heads", None) or getattr(config, "num_attention_heads", None)
    if not n:
        raise ValueError("model config has no num_qo_heads")
    try:
        from bigrabbit.distributed import get_tp_info  # type: ignore[import-not-found]
        tp = int(get_tp_info().size)
    except ImportError:
        tp = 1
    if int(n) % tp:
        raise ValueError(f"{n} query heads are not divisible by tensor parallel size {tp}")
    return int(n) // tp


# ------------------------------------------------------------------------- row mapping
@dataclass
class RowMap:
    rows: List[Tuple[int, int, int]]  # (physical_row, request_index, position)
    dropped: int = 0


def map_rows(n_rows: int, positions: Sequence[int], query_requests: Optional[Sequence[int]], n_reqs: int,
             kind: str, decode_size: int = 0) -> RowMap:
    """Map attention rows of one step to requests.

    Decode steps without ``query_requests`` hold one row per request. In mixed steps only the leading
    decode rows are observed; prefill rows are never observed.
    """
    n = min(n_rows, len(positions))
    if kind == "prefill" or n <= 0:
        return RowMap([])
    if query_requests is None:
        if kind != "decode":
            return RowMap([], dropped=n)
        k = min(n, n_reqs)
        return RowMap([(i, i, int(positions[i])) for i in range(k)], dropped=n - k)
    rows = [(i, int(r), int(positions[i])) for i, r in enumerate(list(query_requests)[:n]) if 0 <= int(r) < n_reqs]
    if kind == "mixed":
        rows = [r for r in rows if r[1] < decode_size]
        if any(r[0] != j for j, r in enumerate(rows)):
            return RowMap([], dropped=n)
    return RowMap(rows, dropped=n - len(rows))


def host_decode_rows(batch) -> int:
    """Leading decode rows of a mixed batch: ``decode_size`` when each of the first ``decode_size``
    requests extends by exactly one token (one query row each), else 0 (not observed)."""
    n = int(getattr(batch, "decode_size", 0) or 0)
    reqs = list(getattr(batch, "reqs", ()))
    if n <= 0 or n > len(reqs) or any(int(getattr(r, "extend_len", 0) or 0) != 1 for r in reqs[:n]):
        return 0
    return n


class AsyncDelivery:
    """Ring of pinned host slots filled by non-blocking device-to-host copies.

    ``enqueue`` stages a step's ``[rows, pages]`` page mass (FP16) into the next slot with a
    non-blocking copy on the current stream and records a CUDA event; the copy is stream-ordered
    before any later kernel overwrites the device buffers. ``poll`` hands finished slots to the
    store in FIFO order; ``poll(wait=True)`` is the delivery barrier. A full ring waits for its
    oldest slot instead of dropping rows. CPU tensors copy synchronously (tests).
    """

    def __init__(self, store: "PageMassStore", n_slots: int = 4, max_rows: int = 128, max_pages: int = 2048):
        self.store, self.n_slots, self.max_rows, self.max_pages = store, int(n_slots), max_rows, max_pages
        self.host: List[object] = [None] * self.n_slots
        self.next = 0
        self.pending: "deque[Tuple[object, object, List[Tuple[int, int, int]]]]" = deque()
        self._lock = threading.Lock()
        self.stats = {"enqueued": 0, "delivered": 0, "ring_waits": 0}

    def enqueue(self, page_mass, entries: Sequence[Tuple[int, int, int]]) -> None:
        """``page_mass[rows, pages]`` (device) and ``entries = [(uid, position, row)]``."""
        import torch

        with self._lock:
            if len(self.pending) >= self.n_slots:
                self.stats["ring_waits"] += 1
                self._pop(wait=True)
            slot = self.next
            self.next = (slot + 1) % self.n_slots
            n, p = int(page_mass.shape[0]), int(page_mass.shape[1])
            buf = self.host[slot]
            if buf is None or buf.shape[0] < n or buf.shape[1] < p:
                buf = self.host[slot] = torch.empty((max(n, self.max_rows), max(p, self.max_pages)),
                                                    dtype=torch.float16, pin_memory=bool(page_mass.is_cuda))
            view = buf[:n, :p]
            cuda = bool(page_mass.is_cuda)
            view.copy_(page_mass.to(torch.float16), non_blocking=cuda)
            event = None
            if cuda:
                event = torch.cuda.Event()
                event.record()
            self.pending.append((event, view, list(entries)))
            self.stats["enqueued"] += 1

    def _pop(self, wait: bool) -> bool:
        if not self.pending:
            return False
        event, view, entries = self.pending[0]
        if event is not None:
            if wait:
                event.synchronize()
            elif not event.query():
                return False
        self.pending.popleft()
        rows = view.numpy()
        self.stats["delivered"] += self.store.record([(uid, pos, rows[r]) for uid, pos, r in entries])
        return True

    def poll(self, wait: bool = False) -> None:
        with self._lock:
            while self._pop(wait):
                pass


class EpochTracker:
    """Validate a device counter and layer records reset for this forward."""

    def __init__(self):
        self.stale = 0

    def complete(self, epoch, hits, rows, layers, n):
        if n <= 0 or epoch != layers or hits != [1] * layers or rows != [n] * layers:
            self.stale += 1
            return False
        return True


# ------------------------------------------------------------------- SSE token IDs
class TokStr(str):
    """A text delta that remembers the exact server token IDs that produced it."""

    token_ids: List[int]


def install_sse_token_ids(mod) -> bool:
    """Make every streamed choice of ``mod`` (the BigRabbit HTTP app) carry ``token_ids``."""
    if getattr(mod, "_safeserve_token_ids", False):
        return False
    base, real_json = mod._Detokenizer, mod.json

    class _Detokenizer(base):
        def __init__(self, tokenizer):
            super().__init__(tokenizer)
            self._pending: List[int] = []

        def push(self, token):
            self._pending.append(int(token))
            out = TokStr(super().push(token))
            out.token_ids = list(self._pending)
            if out:
                self._pending = []
            return out

    class _Json:
        def __getattr__(self, name):
            return getattr(real_json, name)

        @staticmethod
        def dumps(obj, *a, **kw):
            choices = obj.get("choices") if isinstance(obj, dict) else None
            if isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict):
                c0 = choices[0]
                text = c0.get("text")
                if text is None and isinstance(c0.get("delta"), dict):
                    text = c0["delta"].get("content")
                if isinstance(text, TokStr):
                    c0["token_ids"] = list(text.token_ids)
            return real_json.dumps(obj, *a, **kw)

    mod._Detokenizer, mod.json, mod._safeserve_token_ids = _Detokenizer, _Json(), True
    return True


# ------------------------------------------------------------------------ the overlay
class Overlay:
    def __init__(self, cfg: Optional[OverlayConfig] = None):
        self.cfg = cfg or OverlayConfig.from_env()
        self.slots = {layer: i for i, layer in enumerate(self.cfg.layers)}
        if not self.slots or len(self.slots) != len(self.cfg.layers):
            raise ValueError("expected distinct monitored layers")
        self.store = PageMassStore(self.cfg.max_requests, self.cfg.max_bytes, self.cfg.ttl_s)
        self.epoch = EpochTracker()
        self.backend = None
        self.delivery = AsyncDelivery(self.store, max_rows=self.cfg.max_rows, max_pages=self.cfg.max_pages)
        self.pending_optin = contextvars.ContextVar("safeserve_optin", default=None)
        self.stats: Dict[str, float] = {"steps_observed": 0, "steps_skipped": 0, "rows_dropped": 0, "copy_ms": 0.0}

    # --- bigrabbit.attention.qsa_sparse
    def patch_qsa_backend(self, mod) -> None:
        import torch
        from . import qsa_pagemass as Q

        B, ov = mod.QSASparseAttnBackend, self
        if getattr(B, "_safeserve_patched", False):
            return
        orig_init, orig_attend = B.__init__, B.attend

        def __init__(self, config):
            orig_init(self, config)
            ov.backend = None
            if not Q.supported_layout(self.select_width, self, config):
                return
            ov.backend = self
            n_heads = local_q_heads(config, self)
            n_layers = len(ov.cfg.layers)
            self._ss_ws = Q.QSAPageMassWorkspace.allocate(n_layers, ov.cfg.max_rows, int(n_heads),
                                                          self.select_width, ov.cfg.max_pages, self.device)
            self._ss_indices = torch.full((n_layers, ov.cfg.max_rows, self.select_width), -1,
                                          dtype=torch.int32, device=self.device)
            self._ss_epoch = torch.zeros(1, dtype=torch.int64, device=self.device)
            self._ss_hits = torch.zeros(n_layers, dtype=torch.int32, device=self.device)
            self._ss_rows = torch.zeros(n_layers, dtype=torch.int32, device=self.device)
            self._ss_active, self._ss_kind = False, "prefill"

        def attend(self, q, indices, md, layer_id, *, shared=False):
            if not hasattr(self, "_ss_ws") or shared:
                return orig_attend(self, q, indices, md, layer_id, shared=shared)
            slot = ov.slots.get(layer_id)
            capturing = torch.cuda.is_current_stream_capturing()
            kind = "decode" if capturing else self._ss_kind
            rows = int(q.shape[0])
            n_dec = int(getattr(self, "_ss_dec_rows", 0))
            if (kind == "mixed" and self._ss_active and not capturing and slot is not None
                    and 0 < n_dec <= min(rows, ov.cfg.max_rows) and self.kvcache.residency is None):
                out = orig_attend(self, q, indices, md, layer_id, shared=shared)
                try:  # decode rows lead the mixed batch: observe them into a scratch output
                    Q.qsa_attention_pagemass(q[:n_dec], self.kvcache.k_cache(layer_id),
                                             self.kvcache.v_cache(layer_id), indices[:n_dec], md.block_table,
                                             md.token_to_req[:n_dec], torch.empty_like(q[:n_dec]),
                                             ws=self._ss_ws, layer_slot=slot,
                                             k_scale=self.kvcache.k_scale(layer_id),
                                             v_scale=self.kvcache.v_scale(layer_id))
                except ValueError:
                    return out
                self._ss_indices[slot, :n_dec].copy_(indices[:n_dec])
                self._ss_hits[slot].add_(1)
                self._ss_rows[slot].fill_(n_dec)
                self._ss_epoch.add_(1)
                return out
            if (slot is None or not (capturing or self._ss_active) or kind not in ("decode", "verify")
                    or rows > ov.cfg.max_rows or self.kvcache.residency is not None):
                return orig_attend(self, q, indices, md, layer_id, shared=shared)
            try:
                out = Q.qsa_attention_pagemass(q, self.kvcache.k_cache(layer_id), self.kvcache.v_cache(layer_id),
                                               indices, md.block_table, md.token_to_req, torch.empty_like(q),
                                               ws=self._ss_ws, layer_slot=slot,
                                               k_scale=self.kvcache.k_scale(layer_id),
                                               v_scale=self.kvcache.v_scale(layer_id))
            except ValueError:
                return orig_attend(self, q, indices, md, layer_id, shared=shared)
            self._ss_indices[slot, :rows].copy_(indices[:rows])
            self._ss_hits[slot].add_(1)
            self._ss_rows[slot].fill_(rows)
            self._ss_epoch.add_(1)
            return out

        B.__init__, B.attend, B._safeserve_patched = __init__, attend, True

    # --- bigrabbit.engine.engine
    def patch_engine(self, mod) -> None:
        import torch

        E, ov = mod.Engine, self
        if getattr(E, "_safeserve_patched", False):
            return
        orig = E.compute_logits

        def kind_of(batch) -> str:
            if getattr(batch, "is_speculative_verify", False):
                return "verify"
            if getattr(batch, "is_decode_only", False):
                return "decode"
            return "mixed" if getattr(batch, "is_mixed", False) else "prefill"

        def compute_logits(self, batch):
            be = ov.backend
            if be is None or not hasattr(be, "_ss_ws"):
                return orig(self, batch)
            kind = kind_of(batch)
            be._ss_kind = kind
            n_dec = host_decode_rows(batch) if kind == "mixed" else 0
            be._ss_dec_rows = n_dec
            be._ss_active = any(ov.store.is_opted(int(getattr(r, "uid", -1))) for r in getattr(batch, "reqs", ()))
            active = (be._ss_active and (kind == "decode" or (kind == "mixed" and n_dec > 0))
                      and not torch.cuda.is_current_stream_capturing())
            if active:
                # Reset on the same stream immediately before this eager/graph forward.
                be._ss_hits.zero_()
                be._ss_rows.zero_()
                be._ss_epoch.zero_()
            try:
                logits = orig(self, batch)
            finally:
                be._ss_active = False
            if not active:
                ov.stats["steps_skipped"] += 1
                ov.delivery.poll()
                return logits
            t0 = time.perf_counter()
            from . import qsa_pagemass as Q
            n = n_dec if kind == "mixed" else int(batch.positions.shape[0])
            if not ov.epoch.complete(int(be._ss_epoch.item()), be._ss_hits.tolist(), be._ss_rows.tolist(),
                                     len(ov.slots), n):
                return logits
            Q.finalize_page_mass(be._ss_ws, list(be._ss_indices), n, ov.cfg.max_pages)
            qr = getattr(batch, "query_requests_device", None)
            res = map_rows(n, batch.positions[:n].tolist(), qr[:n].tolist() if qr is not None else None,
                           len(batch.reqs), kind, int(getattr(batch, "decode_size", 0)))
            ov.stats["rows_dropped"] += res.dropped
            if res.rows:
                reqs = batch.reqs
                max_len = max(int(reqs[ri].device_len) for _, ri, _ in res.rows)
                n_pages = min(ov.cfg.max_pages, (max_len + PAGE - 1) // PAGE + 1)
                n_rows = max(r for r, _, _ in res.rows) + 1
                # device staging + non-blocking copy into a pinned slot; drained in FIFO order
                ov.delivery.enqueue(be._ss_ws.page_mass[:n_rows, :n_pages],
                                    [(int(reqs[ri].uid), pos, r) for r, ri, pos in res.rows])
                ov.stats["steps_observed"] += 1
                ov.stats["mixed_steps"] = ov.stats.get("mixed_steps", 0) + int(kind == "mixed")
            ov.delivery.poll()
            ov.stats["copy_ms"] += (time.perf_counter() - t0) * 1e3
            return logits

        E.compute_logits, E._safeserve_patched = compute_logits, True

    # --- miso.bigrabbit_engine: opt in before the scheduler sees the request
    def patch_miso_engine(self, mod) -> None:
        E, ov = getattr(mod, "BigRabbitEngine", None), self
        if E is None or getattr(E, "_safeserve_patched", False):
            return
        orig = E.submit

        def submit(self, input_ids, sampling_params, on_event, *, prepare=None):
            owner = ov.pending_optin.get()
            registered = []
            if owner:
                inner = prepare

                def prepare(request_id, _inner=inner):
                    uid = uid_from_rid(request_id)
                    if uid is None:
                        raise ValueError("unsupported BigRabbit request id")
                    ov.store.opt_in(uid, owner)
                    registered.append(uid)
                    if _inner is not None:
                        _inner(request_id)
            try:
                return orig(self, input_ids, sampling_params, on_event, prepare=prepare)
            except BaseException:
                for uid in registered:
                    ov.store.unregister(uid, owner)
                raise

        E.submit, E._safeserve_patched = submit, True

    # --- miso.bigrabbit_serve
    def patch_serve(self, mod) -> None:
        D, ov = mod.BigRabbitDeployment, self
        if getattr(D, "_safeserve_patched", False):
            return
        orig_generate, orig_complete = D.generate, D._complete

        async def generate(self, request, body, *, chat):
            owner = None
            if request.headers.get("x-safeserve-pagemass") == "1":
                owner = request.headers.get("x-safeserve-owner", "")
                if not re.fullmatch("[a-f0-9]{64}", owner):
                    raise ValueError("missing SafeServe request owner")
            token = ov.pending_optin.set(owner)
            try:
                return await orig_generate(self, request, body, chat=chat)
            finally:
                ov.pending_optin.reset(token)

        def _complete(self, rid, failed=False):
            uid = uid_from_rid(rid)
            if uid is not None:
                ov.delivery.poll(wait=True)  # every staged row reaches the store before completion
                ov.store.complete(uid, failed)
            return orig_complete(self, rid, failed=failed)

        D.generate, D._complete, D._safeserve_patched = generate, _complete, True

    # --- miso.bigrabbit_app
    def summary(self) -> Dict[str, object]:
        return {**self.stats, **self.store.summary(), **self.delivery.stats, "stale_epochs": self.epoch.stale,
                "layers": list(self.cfg.layers), "page_size": PAGE}

    def pagemass_payload(self, rid: str, pop: bool = True, owner: str = "") -> Tuple[Dict[str, object], int]:
        uid = uid_from_rid(rid)
        if uid is None:
            return {"error": f"bad request_id {rid!r}"}, 400
        self.delivery.poll()
        self.store.sweep()
        positions, mat, found, complete = self.store.snapshot(uid, pop=pop, owner=owner)
        return {
            "request_id": rid, "found": found, "complete": complete, "page_size": PAGE,
            "positions": positions, "shape": list(mat.shape) if mat is not None else [0, 0], "dtype": "float16",
            "page_mass_b64": base64.b64encode(mat.tobytes()).decode("ascii") if mat is not None else "",
        }, 200

    def install_routes(self, app) -> None:
        from starlette.responses import JSONResponse

        async def get_pagemass(request):
            body, status = self.pagemass_payload(request.query_params.get("request_id", ""),
                                                 request.query_params.get("pop", "1") != "0",
                                                 request.headers.get("x-safeserve-owner", ""))
            return JSONResponse(body, status_code=status)

        async def delete_pagemass(request):
            uid = uid_from_rid(request.query_params.get("request_id", ""))
            if uid is None:
                return JSONResponse({"error": "bad request_id"}, status_code=400)
            return JSONResponse({"found": self.store.unregister(uid, request.headers.get("x-safeserve-owner", ""))})

        async def get_stats(request):
            return JSONResponse(self.summary())

        app.add_route("/v1/safeserve/pagemass", get_pagemass, methods=["GET"])
        app.add_route("/v1/safeserve/pagemass", delete_pagemass, methods=["DELETE"])
        app.add_route("/v1/safeserve/stats", get_stats, methods=["GET"])

    def patch_app(self, mod) -> None:
        install_sse_token_ids(mod)
        if getattr(mod.build_app, "_safeserve_patched", False):
            return
        orig = mod.build_app

        def build_app(owner):
            app = orig(owner)
            self.install_routes(app)
            return app

        build_app._safeserve_patched = True
        mod.build_app = build_app

    def targets(self, capture: bool = True) -> Dict[str, Callable]:
        t = {"miso.bigrabbit_app": self.patch_app, "miso.bigrabbit_serve": self.patch_serve}
        if capture:
            t.update({"bigrabbit.attention.qsa_sparse": self.patch_qsa_backend,
                      "bigrabbit.engine.engine": self.patch_engine,
                      "miso.bigrabbit_engine": self.patch_miso_engine})
        return t


def decode_payload(payload: Dict[str, object]) -> Tuple[List[int], np.ndarray]:
    """Client side: turn a ``/v1/safeserve/pagemass`` response into ``(positions, page_mass)``."""
    shape = tuple(payload["shape"])
    if len(shape) != 2 or shape[0] != len(payload["positions"]) or payload["dtype"] != "float16":
        raise ValueError("invalid page-mass payload")
    raw = base64.b64decode(payload["page_mass_b64"], validate=True) if payload["page_mass_b64"] else b""
    return list(payload["positions"]), np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)


class PostImportHook(importlib.abc.MetaPathFinder):
    """Runs ``targets[name](module)`` right after ``name`` executes; other finders do the loading."""

    def __init__(self, targets: Dict[str, Callable]):
        self.targets = targets
        self._busy = threading.local()

    def find_spec(self, fullname, path=None, target=None):
        hook = self.targets.get(fullname)
        busy = getattr(self._busy, "names", None) or set()
        if hook is None or fullname in busy:
            return None
        self._busy.names = busy | {fullname}
        try:
            spec = next((s for f in sys.meta_path if f is not self and hasattr(f, "find_spec")
                         for s in [f.find_spec(fullname, path, target)] if s is not None and s.loader is not None), None)
        finally:
            self._busy.names = busy
        if spec is None:
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            hook(module)

        spec.loader.exec_module = exec_module
        return spec


_ACTIVE: List[Overlay] = []


def activate(env=os.environ) -> Optional[Overlay]:
    """Install the overlay when ``SAFESERVE_SERVE=1`` (routes, token IDs) or ``SAFESERVE_PAGEMASS=1`` (capture)."""
    if _ACTIVE:
        return _ACTIVE[0]
    capture = env.get("SAFESERVE_PAGEMASS") == "1"
    if not (capture or env.get("SAFESERVE_SERVE") == "1"):
        return None
    ov = Overlay(OverlayConfig.from_env(env))
    targets = ov.targets(capture)
    for name, hook in targets.items():
        if name in sys.modules:
            hook(sys.modules[name])
    sys.meta_path.insert(0, PostImportHook(targets))
    _ACTIVE.append(ov)
    return ov
