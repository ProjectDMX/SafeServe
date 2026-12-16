"""Observing Triton kernels for vLLM's Qwen Sparse Attention (QSA) op.

vLLM calls ``ops.qsa.qsa_sparse_paged_attention(q, k_cache, v_cache, logical_indices,
block_table, token_to_req, use_prefill_config, out, k_scale, v_scale, *, output_gate)``. This
module reproduces that op's arithmetic and adds page-mass observation:

* **packed indices**: ``logical_indices`` is ``[rows, TOPK + 1]``; columns ``[0, TOPK)`` hold
  logical token IDs (``-1`` = unused) and the trailing column holds the row's valid-entry count.
  A row visits tiles ``[0, cdiv(min(count, TOPK), BLOCK_N))`` only;
* **split-K**: split ``s`` visits tiles ``s, s + NUM_SPLITS, ...`` (interleaved), with the
  stock dispatch's ``(BLOCK_N, warps, tiles, splits)`` from ``_select_config`` when the ops module
  provides it;
* **scales**: ``k_scale`` / ``v_scale`` are host floats. For an FP8 (e4m3) cache the K scale is
  folded into the softmax scale and the V scale is the output scale; BF16 caches use 1.0;
* **gate**: the attention output is rounded to the output dtype, then multiplied in FP32 by
  ``sigmoid(output_gate)`` (``output_gate`` has the query's shape) and stored.

With a workspace the tile loop also stores, per query head, the sum of the kernel's own
probabilities over each 4-column quartet and the running maximum they are relative to; the
split statistics ``(m_s, l_s)`` merge into the exact global ``(M, L)``. The step-end reduce adds

    page_mass[row, tok // 16] += weight * sum_h qsum[h, quartet] * 2^(tmax[h, tile] - M_h) / L_h

with ``weight = 1 / (H_q * monitored layers)``. QSA selects 4-token aligned groups, so a quartet
lies in one page; a quartet whose valid tokens straddle two pages or land beyond the page buffer
is not added and is counted in ``violations``, and ``finalize_page_mass`` then poisons the step
(NaN rows, read as missing capture by the host).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple

try:
    import torch
except ImportError:  # pragma: no cover - CPU installs without torch
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    triton = tl = None  # type: ignore[assignment]
    HAVE_TRITON = False

from ..bigrabbit.qsa_pagemass import supported_layout  # noqa: F401  (same 4-token group contract)

PAGE = 16
GROUP = 4
MIN_BLOCK_N = 16

SelectConfig = Callable[[int, int, bool, int, bool], Tuple[int, int, int, int]]


def default_select_config(num_rows: int, num_kv_heads: int, use_prefill_config: bool, selection_width: int,
                          is_fp8: bool) -> Tuple[int, int, int, int]:
    """``(block_n, num_warps, num_tiles, num_splits)`` when the ops module has no ``_select_config``:
    16-column tiles and the power-of-two split count that puts about 192 programs on the GPU."""
    block_n = 32 if use_prefill_config else 16
    tiles = -(-selection_width // block_n)
    target = 1 << (max(1, 192 // max(1, num_rows * num_kv_heads)).bit_length() - 1)
    splits = max(1, min(1 << (max(1, tiles).bit_length() - 1), target))
    return block_n, 4, tiles, splits


# ---------------------------------------------------------------------------- Triton
if HAVE_TRITON:

    @triton.jit
    def _qsa_vllm_splitk_kernel(
        q_ptr, k_ptr, v_ptr, idx_ptr, bt_ptr, t2r_ptr,
        part_out_ptr, part_lse_ptr, out_ptr, gate_ptr,
        softmax_scale, output_scale,
        stat_m_ptr, stat_l_ptr, qsum_ptr, tmax_ptr,
        stride_q_row, stride_q_head,
        stride_k_block, stride_k_token, stride_k_head,
        stride_v_block, stride_v_token, stride_v_head,
        stride_idx_row, stride_bt_req,
        stride_o_row, stride_o_head, stride_g_row, stride_g_head,
        num_rows, num_cache_blocks, num_requests,
        TOPK: tl.constexpr, PAGE_SIZE: tl.constexpr, TABLE_WIDTH: tl.constexpr, GROUP_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr, NUM_Q_HEADS: tl.constexpr, NUM_SPLITS: tl.constexpr, NUM_TILES: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IS_FP8: tl.constexpr, OBSERVE: tl.constexpr,
        NUM_QUARTETS: tl.constexpr, TMAX_PITCH: tl.constexpr,
    ):
        row = tl.program_id(0)
        kv_head = tl.program_id(1)
        split_id = tl.program_id(2)
        req = tl.load(t2r_ptr + row)
        safe_req = tl.minimum(tl.maximum(req, 0), num_requests - 1)
        # trailing count column of the packed selection buffer: never a token index
        valid_count = tl.load(idx_ptr + row * stride_idx_row + TOPK)

        h_off = tl.arange(0, BLOCK_M)
        d_off = tl.arange(0, HEAD_DIM)
        c_off = tl.arange(0, BLOCK_N)
        first = kv_head * GROUP_SIZE
        h_ok = h_off < GROUP_SIZE
        query = tl.load(q_ptr + row * stride_q_row + (first + h_off[:, None]) * stride_q_head + d_off[None, :],
                        mask=h_ok[:, None], other=0.0)
        m_i = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        score_scale = softmax_scale * 1.4426950408889634
        tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))
        obs_head = row.to(tl.int64) * NUM_Q_HEADS + first + h_off
        quartets = tl.arange(0, BLOCK_N // 4)

        for tile in range(split_id, tile_end, NUM_SPLITS):
            cols = tile * BLOCK_N + c_off
            tok = tl.load(idx_ptr + row * stride_idx_row + cols, mask=cols < TOPK, other=-1)
            safe_tok = tl.maximum(tok, 0)
            lpage = safe_tok // PAGE_SIZE
            off = safe_tok % PAGE_SIZE
            valid = (req >= 0) & (req < num_requests) & (tok >= 0) & (lpage < TABLE_WIDTH)
            ppage = tl.load(bt_ptr + safe_req * stride_bt_req + tl.minimum(lpage, TABLE_WIDTH - 1),
                            mask=valid, other=-1)
            valid &= (ppage >= 0) & (ppage < num_cache_blocks)
            pp = tl.maximum(ppage, 0).to(tl.int64)
            keys = tl.load(k_ptr + pp[None, :] * stride_k_block + off[None, :] * stride_k_token
                           + kv_head * stride_k_head + d_off[:, None], mask=valid[None, :], other=0.0)
            values = tl.load(v_ptr + pp[:, None] * stride_v_block + off[:, None] * stride_v_token
                             + kv_head * stride_v_head + d_off[None, :], mask=valid[:, None], other=0.0)
            if IS_FP8:
                keys = keys.to(query.dtype)
            scores = tl.dot(query, keys)
            scores *= score_scale
            scores = tl.where(valid[None, :], scores, -1.0e20)
            m_new = tl.maximum(m_i, tl.max(scores, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            probs = tl.where(valid[None, :], tl.math.exp2(scores - m_new[:, None]), 0.0)
            if OBSERVE:  # the kernel's own probabilities, summed per quartet, and their reference max
                qs = tl.sum(tl.reshape(probs, (BLOCK_M, BLOCK_N // 4, 4)), axis=2)
                qi = tile * (BLOCK_N // 4) + quartets
                tl.store(qsum_ptr + obs_head[:, None] * NUM_QUARTETS + qi[None, :], qs,
                         mask=h_ok[:, None] & (qi[None, :] < NUM_QUARTETS))
                tl.store(tmax_ptr + obs_head * TMAX_PITCH + tile, m_new, mask=h_ok)
            if IS_FP8:
                values = values.to(tl.float16)
            acc = tl.dot(probs.to(values.dtype), values, acc=acc * alpha[:, None])
            l_i = l_i * alpha + tl.sum(probs, axis=1)
            m_i = m_new

        has = l_i > 0
        inv = output_scale / tl.maximum(l_i, 1.0e-20)
        o = tl.where(has[:, None], acc * inv[:, None], 0.0)
        o_mask = h_ok[:, None]
        if OBSERVE:
            srow = (split_id * num_rows + row).to(tl.int64) * NUM_Q_HEADS + first + h_off
            tl.store(stat_m_ptr + srow, m_i, mask=h_ok)
            tl.store(stat_l_ptr + srow, l_i, mask=h_ok)
        if NUM_SPLITS == 1:
            # round to the output dtype first, then gate in FP32
            o = o.to(out_ptr.dtype.element_ty)
            gate = tl.load(gate_ptr + row * stride_g_row + (first + h_off[:, None]) * stride_g_head + d_off[None, :],
                           mask=o_mask, other=0.0).to(tl.float32)
            o = o.to(tl.float32) * tl.sigmoid(gate)
            tl.store(out_ptr + row * stride_o_row + (first + h_off[:, None]) * stride_o_head + d_off[None, :], o,
                     mask=o_mask)
        else:
            plse = tl.where(has, m_i + tl.math.log2(tl.maximum(l_i, 1.0e-20)), -float("inf"))
            prow = (split_id * num_rows + row).to(tl.int64)
            tl.store(part_out_ptr + (prow * NUM_Q_HEADS + first + h_off[:, None]) * HEAD_DIM + d_off[None, :], o,
                     mask=o_mask)
            tl.store(part_lse_ptr + prow * NUM_Q_HEADS + first + h_off, plse, mask=h_ok)

    @triton.jit
    def _qsa_vllm_merge_kernel(
        part_out_ptr, part_lse_ptr, out_ptr, gate_ptr, stat_m_ptr, stat_l_ptr, final_m_ptr, final_l_ptr,
        stride_o_row, stride_o_head, stride_g_row, stride_g_head, num_rows,
        HEAD_DIM: tl.constexpr, NUM_Q_HEADS: tl.constexpr, NUM_SPLITS: tl.constexpr, BLOCK_SPLITS: tl.constexpr,
        MERGE_OUT: tl.constexpr, OBSERVE: tl.constexpr,
    ):
        row = tl.program_id(0)
        head = tl.program_id(1)
        s_off = tl.arange(0, BLOCK_SPLITS)
        d_off = tl.arange(0, HEAD_DIM)
        s_ok = s_off < NUM_SPLITS
        srows = s_off.to(tl.int64) * num_rows + row
        if MERGE_OUT:
            lse = tl.load(part_lse_ptr + srows * NUM_Q_HEADS + head, mask=s_ok, other=-float("inf"))
            big = tl.max(lse, axis=0)
            has = big > -float("inf")
            # splits without values carry lse = -inf and get zero weight
            w = tl.where(s_ok, tl.math.exp2(lse - tl.where(has, big, 0.0)), 0.0)
            den = tl.sum(w, axis=0)
            po = tl.load(part_out_ptr + (srows[:, None] * NUM_Q_HEADS + head) * HEAD_DIM + d_off[None, :],
                         mask=s_ok[:, None], other=0.0)
            merged = tl.sum(po * w[:, None], axis=0)
            merged = tl.where(den > 0, merged / den, 0.0)
            merged = merged.to(out_ptr.dtype.element_ty)
            gate = tl.load(gate_ptr + row * stride_g_row + head * stride_g_head + d_off).to(tl.float32)
            merged = merged.to(tl.float32) * tl.sigmoid(gate)
            tl.store(out_ptr + row * stride_o_row + head * stride_o_head + d_off, merged)
        if OBSERVE:
            sm = tl.load(stat_m_ptr + srows * NUM_Q_HEADS + head, mask=s_ok, other=-1.0e20)
            sl = tl.load(stat_l_ptr + srows * NUM_Q_HEADS + head, mask=s_ok, other=0.0)
            live = s_ok & (sl > 0)
            gm = tl.max(tl.where(live, sm, -1.0e20), axis=0)
            gl = tl.sum(tl.where(live, sl * tl.math.exp2(sm - gm), 0.0), axis=0)
            tl.store(final_m_ptr + row.to(tl.int64) * NUM_Q_HEADS + head, gm)
            tl.store(final_l_ptr + row.to(tl.int64) * NUM_Q_HEADS + head, gl)

    @triton.jit
    def _qsa_vllm_reduce_kernel(
        idx_ptr, qsum_ptr, tmax_ptr, final_m_ptr, final_l_ptr, pm_ptr, viol_ptr, weight,
        stride_idx_row, stride_pm_row, max_pages,
        TOPK: tl.constexpr, PAGE_SIZE: tl.constexpr, NUM_Q_HEADS: tl.constexpr, BLOCK_H: tl.constexpr,
        NUM_TILES: tl.constexpr, BLOCK_N: tl.constexpr, NUM_QUARTETS: tl.constexpr, TMAX_PITCH: tl.constexpr,
        BLOCK_Q: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        quartet = tl.program_id(1) * BLOCK_Q + tl.arange(0, BLOCK_Q)
        count = tl.load(idx_ptr + row * stride_idx_row + TOPK)
        tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(count, TOPK), BLOCK_N))
        heads = tl.arange(0, BLOCK_H)
        h_ok = heads < NUM_Q_HEADS
        stat = row * NUM_Q_HEADS + heads
        gm = tl.load(final_m_ptr + stat, mask=h_ok, other=0.0)
        gl = tl.load(final_l_ptr + stat, mask=h_ok, other=0.0)
        live = h_ok & (gl > 0)
        gm = tl.where(live, gm, 0.0)
        tile = (quartet * 4) // BLOCK_N
        in_range = (quartet < NUM_QUARTETS) & (tile < tile_end)
        cols = quartet[:, None] * 4 + tl.arange(0, 4)[None, :]
        tok = tl.load(idx_ptr + row * stride_idx_row + cols, mask=in_range[:, None] & (cols < TOPK), other=-1)
        tok_ok = tok >= 0
        page = tl.where(tok_ok, tok // PAGE_SIZE, -1)
        page_hi = tl.max(page, axis=1)
        page_lo = tl.min(tl.where(tok_ok, page, 2147483647), axis=1)
        has_tok = page_hi >= 0
        straddle = has_tok & (page_lo != page_hi)
        beyond = has_tok & (page_hi >= max_pages)
        sel = live[:, None] & in_range[None, :]
        tmax = tl.load(tmax_ptr + stat[:, None] * TMAX_PITCH + tile[None, :], mask=sel, other=0.0)
        sums = tl.load(qsum_ptr + stat[:, None] * NUM_QUARTETS + quartet[None, :], mask=sel, other=0.0)
        scale = tl.math.exp2(tmax - gm[:, None]) / tl.where(live, gl, 1.0)[:, None]
        mass = tl.sum(tl.where(sel, sums * scale, 0.0), axis=0) * weight
        good = in_range & has_tok & ~straddle & ~beyond
        tl.atomic_add(pm_ptr + row * stride_pm_row + tl.where(good, page_hi, 0), mass, mask=good)
        n_straddle = tl.sum((in_range & straddle).to(tl.int32), axis=0)
        n_beyond = tl.sum((in_range & beyond).to(tl.int32), axis=0)
        if n_straddle > 0:
            tl.atomic_add(viol_ptr, n_straddle)
        if n_beyond > 0:
            tl.atomic_add(viol_ptr + 1, n_beyond)


# ---------------------------------------------------------------------------- workspace
@dataclass
class QSAPageMassWorkspace:
    """Static observer buffers for ``n_layers`` monitored QSA layers (selection width ``topk``)."""

    qsum: "torch.Tensor"        # [L, max_rows, H, cdiv(topk, 4)]
    tmax: "torch.Tensor"        # [L, max_rows, H, cdiv(topk, 16)]
    split_m: "torch.Tensor"     # [L, max_splits, max_rows, H]
    split_l: "torch.Tensor"     # [L, max_splits, max_rows, H]
    final_m: "torch.Tensor"     # [L, max_rows, H]
    final_l: "torch.Tensor"     # [L, max_rows, H]
    page_mass: "torch.Tensor"   # [max_rows, max_pages]
    violations: "torch.Tensor"  # int32 [2]: straddling quartets, pages beyond the buffer
    topk: int
    block_n: List[Optional[int]] = field(default_factory=list)

    @classmethod
    def allocate(cls, n_layers: int, max_rows: int, num_q_heads: int, topk: int, max_pages: int,
                 device: Any) -> "QSAPageMassWorkspace":
        if min(n_layers, max_rows, num_q_heads, max_pages, topk) <= 0:
            raise ValueError("invalid QSA workspace dimensions")
        quartets = -(-topk // GROUP)
        pitch = -(-topk // MIN_BLOCK_N)
        f32 = dict(dtype=torch.float32, device=device)
        return cls(torch.zeros((n_layers, max_rows, num_q_heads, quartets), **f32),
                   torch.zeros((n_layers, max_rows, num_q_heads, pitch), **f32),
                   torch.zeros((n_layers, pitch, max_rows, num_q_heads), **f32),
                   torch.zeros((n_layers, pitch, max_rows, num_q_heads), **f32),
                   torch.zeros((n_layers, max_rows, num_q_heads), **f32),
                   torch.zeros((n_layers, max_rows, num_q_heads), **f32),
                   torch.zeros((max_rows, max_pages), **f32),
                   torch.zeros(2, dtype=torch.int32, device=device), topk, [None] * n_layers)

    @property
    def n_layers(self) -> int:
        return int(self.final_m.shape[0])

    @property
    def max_rows(self) -> int:
        return int(self.final_m.shape[1])


# ---------------------------------------------------------------------------- host side
def _scale(value: Any, name: str) -> float:
    if value is None:
        raise ValueError(f"an FP8 QSA cache needs a host {name}")
    if torch is not None and isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must be a scalar")
        value = value.item()
    out = float(value)
    if not out > 0:
        raise ValueError(f"{name} must be positive")
    return out


def _check(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out, output_gate):
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0] or logical_indices.shape[1] < 2:
        raise ValueError("QSA packed indices need one row per query, selection columns and the count column")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2 or not all(block_table.shape):
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    d = q.shape[2]
    if d != k_cache.shape[3] or q.shape[1] % k_cache.shape[2] or d < 16 or d & (d - 1):
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("unsupported QSA query dtype")
    fp8 = getattr(torch, "float8_e4m3fn", None)
    if k_cache.dtype != v_cache.dtype or k_cache.dtype not in (q.dtype, fp8):
        # uint8-stored FP8 caches decode bytes in the stock kernel: leave those to the stock op
        raise ValueError("unsupported QSA cache dtype")
    for t in (logical_indices, block_table, token_to_req):
        if t.dtype != torch.int32:
            raise ValueError("QSA indices and metadata must be int32")
    devs = {t.device for t in (q, k_cache, v_cache, logical_indices, block_table, token_to_req)}
    if len(devs) != 1:
        raise ValueError("QSA tensors must share a device")
    if (q.stride(2) != 1 or k_cache.stride(3) != 1 or v_cache.stride(3) != 1 or logical_indices.stride(1) != 1
            or block_table.stride(1) != 1 or token_to_req.stride(0) != 1):
        raise ValueError("QSA tensors need unit inner strides")
    if out is not None and (out.shape != q.shape or out.dtype != q.dtype or out.device != q.device
                            or out.stride(2) != 1):
        raise ValueError("QSA output must match its query")
    if output_gate is None or output_gate.numel() != q.numel() or not output_gate.is_contiguous() \
            or output_gate.device != q.device:
        raise ValueError("QSA output_gate must be contiguous with the query's shape")
    return k_cache.dtype == fp8


def qsa_sparse_paged_attention_pagemass(q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                                        use_prefill_config, out=None, k_scale=None, v_scale=None, *,
                                        output_gate, ws: Optional[QSAPageMassWorkspace] = None, layer_slot: int = 0,
                                        select_config: Optional[SelectConfig] = None,
                                        num_splits: Optional[int] = None, block_n: Optional[int] = None):
    """The vLLM QSA op (same positional signature) with optional observation into ``ws``.

    Raises ``ValueError`` for any input the observing kernel does not reproduce exactly, so the
    caller can fall back to the stock op.
    """
    if torch is None or not HAVE_TRITON:
        raise ValueError("the QSA observing kernel needs torch and Triton")
    is_fp8 = _check(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out, output_gate)
    rows, h, d = q.shape
    h_kv = k_cache.shape[2]
    topk = logical_indices.shape[1] - 1
    if is_fp8:
        softmax_scale, output_scale = d ** -0.5 * _scale(k_scale, "k_scale"), _scale(v_scale, "v_scale")
    else:
        softmax_scale, output_scale = d ** -0.5, 1.0
    if out is None:
        out = torch.empty_like(q)
    if not q.is_cuda and os.getenv("TRITON_INTERPRET") != "1":
        raise ValueError("QSA Triton requires CUDA tensors or the CPU interpreter")
    cfg = (select_config or default_select_config)(rows, h_kv, bool(use_prefill_config), topk, is_fp8)
    bn, _warps, tiles, splits = (int(x) for x in cfg)
    if block_n is not None:
        bn, tiles = int(block_n), -(-topk // int(block_n))
    if num_splits is not None:
        splits = int(num_splits)
    if bn < MIN_BLOCK_N or bn & (bn - 1) or tiles != -(-topk // bn) or not 1 <= splits:
        raise ValueError("unsupported QSA tile configuration")
    if not rows:
        return out
    observe = ws is not None
    gate = output_gate.view_as(q)
    if observe:
        if not 0 <= layer_slot < ws.n_layers or rows > ws.max_rows or topk > ws.topk \
                or ws.qsum.shape[2] != h or tiles > ws.tmax.shape[3] or splits > ws.split_m.shape[1] \
                or ws.qsum.device != q.device:
            raise ValueError("QSA workspace does not fit this call")
        qsum = ws.qsum[layer_slot, :rows]
        tmax = ws.tmax[layer_slot, :rows]
        final_m, final_l = ws.final_m[layer_slot, :rows], ws.final_l[layer_slot, :rows]
        if splits == 1:
            stat_m, stat_l = final_m, final_l
        else:
            stat_m = ws.split_m[layer_slot, :splits].reshape(-1)[: splits * rows * h].view(splits, rows, h)
            stat_l = ws.split_l[layer_slot, :splits].reshape(-1)[: splits * rows * h].view(splits, rows, h)
            if not (stat_m.is_contiguous() and stat_l.is_contiguous()):
                raise ValueError("QSA workspace split statistics are not contiguous")
        ws.block_n[layer_slot] = bn
    else:
        qsum = tmax = stat_m = stat_l = final_m = final_l = torch.empty(1, dtype=torch.float32, device=q.device)
    if not (qsum.is_contiguous() and tmax.is_contiguous()):
        raise ValueError("QSA workspace observer buffers are not contiguous")
    if splits == 1:
        part_out = part_lse = torch.empty(1, dtype=torch.float32, device=q.device)
    else:
        part_out = torch.empty((splits, rows, h, d), dtype=torch.float32, device=q.device)
        part_lse = torch.empty((splits, rows, h), dtype=torch.float32, device=q.device)
    g = h // h_kv
    quartets = qsum.shape[-1] if observe else 1
    pitch = tmax.shape[-1] if observe else 1
    _qsa_vllm_splitk_kernel[(rows, h_kv, splits)](
        q, k_cache, v_cache, logical_indices, block_table, token_to_req,
        part_out, part_lse, out, gate, float(softmax_scale), float(output_scale),
        stat_m, stat_l, qsum, tmax,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        logical_indices.stride(0), block_table.stride(0),
        out.stride(0), out.stride(1), gate.stride(0), gate.stride(1),
        rows, k_cache.shape[0], block_table.shape[0],
        TOPK=topk, PAGE_SIZE=k_cache.shape[1], TABLE_WIDTH=block_table.shape[1], GROUP_SIZE=g, HEAD_DIM=d,
        NUM_Q_HEADS=h, NUM_SPLITS=splits, NUM_TILES=tiles, BLOCK_M=max(16, triton.next_power_of_2(g)),
        BLOCK_N=bn, IS_FP8=is_fp8, OBSERVE=observe, NUM_QUARTETS=quartets, TMAX_PITCH=pitch,
    )
    if splits > 1 or observe:
        _qsa_vllm_merge_kernel[(rows, h)](
            part_out, part_lse, out, gate, stat_m, stat_l, final_m, final_l,
            out.stride(0), out.stride(1), gate.stride(0), gate.stride(1), rows,
            HEAD_DIM=d, NUM_Q_HEADS=h, NUM_SPLITS=splits, BLOCK_SPLITS=max(2, triton.next_power_of_2(splits)),
            MERGE_OUT=splits > 1, OBSERVE=observe,
        )
    return out


def qsa_attention_pagemass(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out,
                           ws: Optional[QSAPageMassWorkspace] = None, layer_slot: int = 0, *,
                           use_prefill_config: bool = False, k_scale=None, v_scale=None, output_gate=None,
                           select_config: Optional[SelectConfig] = None, num_splits: Optional[int] = None,
                           block_n: Optional[int] = None):
    """Capture-side entry point used by ``qsa_plugin`` (output first, then the workspace)."""
    return qsa_sparse_paged_attention_pagemass(
        q, k_cache, v_cache, logical_indices, block_table, token_to_req, use_prefill_config, out, k_scale, v_scale,
        output_gate=output_gate, ws=ws, layer_slot=layer_slot, select_config=select_config, num_splits=num_splits,
        block_n=block_n)


def finalize_page_mass(ws: QSAPageMassWorkspace, indices: Sequence["torch.Tensor"], rows: int,
                       n_pages: int) -> "torch.Tensor":
    """Step-end reduce over every monitored layer into ``page_mass[:rows, :n_pages]``.

    ``indices`` are the packed selection buffers the layers ran with. A step with any straddling
    or out-of-range quartet is poisoned (NaN) without a host synchronization.
    """
    if len(indices) != ws.n_layers or not 0 < rows <= ws.max_rows or not 0 < n_pages <= ws.page_mass.shape[1]:
        raise ValueError("invalid QSA layer, row or page count")
    if any(b is None for b in ws.block_n):
        raise ValueError("a monitored QSA layer did not run the observing kernel")
    device = ws.page_mass.device
    if device.type != "cuda" and os.getenv("TRITON_INTERPRET") != "1":
        raise ValueError("Triton requires CUDA tensors or the CPU interpreter")
    pm = ws.page_mass[:rows, :n_pages]
    pm.zero_()
    ws.violations.zero_()
    _, _, h, quartets = ws.qsum.shape
    pitch = ws.tmax.shape[3]
    weight = 1.0 / (h * ws.n_layers)
    block_q = 32
    for layer, idx in enumerate(indices):
        idx = idx[:rows]
        if idx.dtype != torch.int32 or idx.ndim != 2 or idx.shape[1] - 1 > ws.topk or idx.stride(1) != 1:
            raise ValueError("invalid packed QSA indices")
        topk = idx.shape[1] - 1
        bn = int(ws.block_n[layer])
        _qsa_vllm_reduce_kernel[(rows, triton.cdiv(-(-topk // GROUP), block_q))](
            idx, ws.qsum[layer], ws.tmax[layer], ws.final_m[layer], ws.final_l[layer], ws.page_mass, ws.violations,
            weight, idx.stride(0), ws.page_mass.stride(0), n_pages,
            TOPK=topk, PAGE_SIZE=PAGE, NUM_Q_HEADS=h, BLOCK_H=triton.next_power_of_2(h),
            NUM_TILES=-(-topk // bn), BLOCK_N=bn, NUM_QUARTETS=quartets, TMAX_PITCH=pitch, BLOCK_Q=block_q,
        )
    pm.masked_fill_(ws.violations.sum() > 0, float("nan"))
    return pm
