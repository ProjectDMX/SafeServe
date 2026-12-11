"""vLLM plugin: inline page-mass capture in the FlashAttention split-KV decode kernel and
asynchronous step-end delivery to the SafeServe host runtime.

Per decode step:
  1. every monitored full-attention layer runs ``fwd_pagemass`` (the stock split-KV decode with the
     register emitter compiled in) and writes per-tile page sums and tile maxima into static
     buffers, so the path is CUDA-graph safe;
  2. at step end, ``reduce_pagemass`` merges the layers into one FP32 row per request,
     ``alpha_t[p]`` averaged across query heads and monitored layers;
  3. under tensor parallelism each rank reduces its local heads, rows are combined by one SUM
     all-reduce, and rank 0 exports;
  4. rows are staged in a pinned host ring slot on a side stream ordered by a CUDA event; the
     host thread drains finished slots into the shared-memory sink. Decode never waits on it.

Hybrid models (for example Gated-DeltaNet plus full attention) are supported: only layers with a
paged-KV ``Attention`` module are monitored. Enable with ``SAFESERVE_PAGEMASS=1``; the plugin is
registered through the ``vllm.general_plugins`` entry point (see ``pyproject.toml``).
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import logging
import os
import types
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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


# ------------------------------------------------------------------- numpy references
def emulate_emitter(logits: np.ndarray, head_dim: int, scale_log2: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """What the register emitter writes for one (row, head): ``raw[T, PPT]`` and ``m[T]``.

    ``logits`` are raw ``q . k`` scores over the context; values are taken in the log2 domain
    after multiplying by ``scale_log2`` exactly like the kernel.
    """
    kb = kblock_n_for_head_dim(head_dim)
    ppt = kb // PAGE
    x = np.asarray(logits, dtype=np.float64) * scale_log2
    t = (x.shape[0] + kb - 1) // kb
    raw = np.zeros((t, ppt), dtype=np.float32)
    m = np.zeros(t, dtype=np.float32)
    run_max = -np.inf
    for i in range(t):
        tile = x[i * kb:(i + 1) * kb]
        run_max = max(run_max, float(tile.max()))  # online softmax: running max up to this tile
        m[i] = np.float32(run_max)
        w = np.exp2(tile - float(m[i]))
        w = np.pad(w, (0, kb - tile.shape[0]))
        raw[i] = w.reshape(ppt, PAGE).sum(axis=1)
    return raw, m


def reference_reduce(raw: np.ndarray, m: np.ndarray, seq_lens: Sequence[int], norm: Optional[float] = None
                     ) -> np.ndarray:
    """FP64 reference of ``reduce_pagemass``. ``raw[L, B, H, T, PPT]``, ``m[L, B, H, T]`` -> ``[B, P]``."""
    L, B, H, T, ppt = raw.shape
    out = np.zeros((B, T * ppt), dtype=np.float64)
    norm = float(norm if norm is not None else L * H)
    for b in range(B):
        tiles = min(T, (int(seq_lens[b]) + ppt * PAGE - 1) // (ppt * PAGE))
        active = (int(seq_lens[b]) + PAGE - 1) // PAGE
        for l in range(L):
            for h in range(H):
                r = raw[l, b, h, :tiles].astype(np.float64)
                mm = m[l, b, h, :tiles].astype(np.float64)
                sums = r.sum(axis=1)
                ok = np.isfinite(mm) & np.isfinite(sums) & (sums > 0)
                if not ok.any():
                    continue
                big = mm[ok].max()
                z = (sums[ok] * np.exp2(mm[ok] - big)).sum()
                w = np.where(ok, np.exp2(mm - big) / z, 0.0)
                out[b, : tiles * ppt] += (r * w[:, None]).reshape(-1)
        out[b, active:] = 0.0
    return out / norm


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
    """Pinned host slots filled by async D2H copies on a side stream, ordered by CUDA events."""

    def __init__(self, n_slots: int, max_rows: int, max_pages: int, device: Any):
        self.host = [torch.empty((max_rows, max_pages), dtype=torch.float32, pin_memory=True) for _ in range(n_slots)]
        self.events = [torch.cuda.Event() for _ in range(n_slots)]
        self.meta: List[Optional[Any]] = [None] * n_slots
        self.stream = torch.cuda.Stream(device=device)
        self.next = 0
        self.dropped = 0

    def stage(self, rows: Any, meta: Any) -> bool:
        slot = self.next
        if self.meta[slot] is not None:
            self.dropped += 1  # host fell a full ring behind; never block decode
            return False
        done = torch.cuda.Event()
        done.record()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(done)
            n, p = rows.shape
            self.host[slot][:n, :p].copy_(rows, non_blocking=True)
            self.events[slot].record(self.stream)
        self.meta[slot] = (meta, n, p)
        self.next = (slot + 1) % len(self.host)
        return True

    def poll(self) -> List[Tuple[Any, np.ndarray]]:
        out = []
        for slot, entry in enumerate(self.meta):
            if entry is not None and self.events[slot].query():
                meta, n, p = entry
                out.append((meta, self.host[slot][:n, :p].numpy().copy()))
                self.meta[slot] = None
        return out


# ---------------------------------------------------------------------- capture plugin
def load_extension(path: str) -> Any:
    loader = importlib.machinery.ExtensionFileLoader(os.path.basename(path).split(".")[0], path)
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


class PageMassCapture:
    def __init__(self, ext: Any, layers: Sequence[AttentionLayer], *, n_q: int, n_kv: int, head_dim: int,
                 max_rows: int, max_model_len: int, sink: Optional[ShmSink], device: Any,
                 tp_size: int = 1, tp_rank: int = 0, all_reduce: Optional[Callable[[Any], None]] = None,
                 ring_slots: int = 8):
        self.ext = ext
        self.layers = list(layers)
        self.n_q, self.n_kv = local_heads(n_q, n_kv, tp_size)
        self.head_dim = head_dim
        self.max_rows = max_rows
        self.sink = sink
        self.tp_size, self.tp_rank = tp_size, tp_rank
        self.all_reduce = all_reduce
        L, T, ppt = len(self.layers), max_tiles(max_model_len, head_dim), pages_per_tile(head_dim)
        self.max_pages = T * ppt
        f32 = dict(dtype=torch.float32, device=device)
        self.raw = torch.zeros((L, max_rows, self.n_q, T, ppt), **f32)
        self.m = torch.zeros((L, max_rows, self.n_q, T), **f32)
        self.lse = torch.zeros((L, self.n_q, max_rows), **f32)
        splits = 128
        self.partial_lse = torch.zeros(splits * max_rows * self.n_q, **f32)
        self.accum = torch.zeros(splits * max_rows * self.n_q * head_dim, **f32)
        self.out = torch.zeros((max_rows, self.max_pages), **f32)
        self.ws = torch.zeros((L, max_rows, self.n_q, 2), dtype=torch.float64, device=device)
        self.norm = head_norm(L, self.n_q, tp_size)
        self.ring = HostRing(ring_slots, max_rows, self.max_pages, device) if tp_rank == 0 else None
        self._step_layers = 0
        self._step_rows = 0
        self._step_seq_lens: Optional[Any] = None
        self._step_meta: List[Tuple[str, int]] = []
        self.stats: Dict[str, int] = {"captured_steps": 0, "skipped_steps": 0, "rows_exported": 0}

    # ---------------------------------------------------------------- attention hook
    def wrap_layers(self) -> None:
        for slot, layer in enumerate(self.layers):
            self._wrap_impl(slot, layer.module.impl)

    def _decode_only(self, md: Any, query: Any) -> bool:
        rows = int(getattr(md, "num_actual_tokens", 0))
        max_q = int(getattr(md, "max_query_len", 0))
        return md is not None and rows > 0 and max_q == 1 and rows <= self.max_rows and \
            query.dtype == torch.bfloat16 and query.shape[-1] == self.head_dim

    def _wrap_impl(self, slot: int, impl: Any) -> None:
        orig = impl.forward
        cap = self

        def forward(_self, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs):
            if attn_metadata is None or args or any(v is not None for v in kwargs.values()) or \
                    not cap._decode_only(attn_metadata, query):
                return orig(layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs)
            rows = int(attn_metadata.num_actual_tokens)
            key_cache, value_cache = kv_cache.unbind(0)
            q = query[:rows].view(rows, cap.n_q, cap.head_dim)
            o = output[:rows].view(rows, cap.n_q, cap.head_dim)
            cap.ext.fwd_pagemass(
                q, key_cache, value_cache, attn_metadata.block_table[:rows], attn_metadata.seq_lens[:rows],
                o, cap.lse[slot, :, :rows], cap.partial_lse, cap.accum,
                cap.raw[slot, :rows], cap.m[slot, :rows], float(_self.scale), int(attn_metadata.max_seq_len), True)
            cap._step_layers += 1
            cap._step_rows = rows
            cap._step_seq_lens = attn_metadata.seq_lens[:rows]
            return output

        impl.forward = types.MethodType(forward, impl)

    # ---------------------------------------------------------------- step boundaries
    def begin_step(self, decode_items: Sequence[Tuple[str, int]]) -> None:
        """``decode_items``: ``(request_id, position)`` of each decode row, in batch order."""
        self._step_layers = 0
        self._step_rows = 0
        self._step_meta = list(decode_items)

    def end_step(self) -> None:
        if self._step_layers != len(self.layers) or self._step_rows == 0:
            self.stats["skipped_steps"] += 1  # prefill or mixed step: attention ran the stock path
            return
        rows = self._step_rows
        out = self.out[:rows]
        self.ext.reduce_pagemass(self.raw[:, :rows], self.m[:, :rows], self._step_seq_lens, out, self.ws, self.norm)
        if self.tp_size > 1 and self.all_reduce is not None:
            self.all_reduce(out)
        self.stats["captured_steps"] += 1
        if self.ring is not None:
            n_pages = int((int(self._step_seq_lens.max()) + PAGE - 1) // PAGE)
            self.ring.stage(out[:, :n_pages], self._step_meta[:rows])

    def drain(self) -> int:
        """Move finished ring slots into the sink. Runs on the host, never blocks decode."""
        if self.ring is None or self.sink is None:
            return 0
        n = 0
        for meta, rows in self.ring.poll():
            for (req_id, pos), row in zip(meta, rows):
                self.sink.append_pagemass(req_id, pos, row)
                self.sink.notify(req_id, pos)
                n += 1
        self.stats["rows_exported"] += n
        return n

    def wrap_runner(self, runner: Any) -> None:
        """Hook vLLM's GPU model runner around each step's forward."""
        orig = runner.execute_model
        cap = self

        def execute_model(_self, scheduler_output, *args, **kwargs):
            sched = getattr(scheduler_output, "num_scheduled_tokens", {}) or {}
            batch = _self.input_batch
            items = []
            for i, rid in enumerate(batch.req_ids):
                if sched.get(rid) == 1:
                    items.append((rid, int(batch.num_computed_tokens_cpu[i])))
            cap.begin_step(items)
            out = orig(scheduler_output, *args, **kwargs)
            cap.end_step()
            cap.drain()
            return out

        runner.execute_model = types.MethodType(execute_model, runner)


# ---------------------------------------------------------------------- registration
def _tp_all_reduce(t: Any) -> None:
    from vllm.distributed import tensor_model_parallel_all_reduce

    t.copy_(tensor_model_parallel_all_reduce(t))


def attach(runner: Any) -> PageMassCapture:
    """Attach capture to a loaded ``GPUModelRunner`` using ``SAFESERVE_*`` environment settings."""
    ext = load_extension(os.environ["SAFESERVE_PAGEMASS_EXT"])
    cfg = runner.model_config
    layers = discover_attention_layers(runner.model)
    chosen = resolve_layers(os.environ.get("SAFESERVE_PAGEMASS_LAYERS"), len(layers))
    tp_size = runner.parallel_config.tensor_parallel_size
    tp_rank = torch.distributed.get_rank() if tp_size > 1 else 0
    all_reduce = _tp_all_reduce if tp_size > 1 else None

    sink = ShmSink(os.environ.get("SAFESERVE_SHM_ROOT", "/dev/shm/safeserve")) if tp_rank == 0 else None
    hf = cfg.hf_text_config
    cap = PageMassCapture(
        ext, [layers[i] for i in chosen], n_q=hf.num_attention_heads, n_kv=hf.num_key_value_heads,
        head_dim=cfg.get_head_size(), max_rows=runner.scheduler_config.max_num_seqs,
        max_model_len=cfg.max_model_len, sink=sink, device=runner.device,
        tp_size=tp_size, tp_rank=tp_rank, all_reduce=all_reduce)
    cap.wrap_layers()
    cap.wrap_runner(runner)
    logger.info("SafeServe page-mass capture on %d/%d attention layers", len(chosen), len(layers))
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
