"""Observing Triton kernels for vLLM's Qwen Sparse Attention (QSA) op.

The op has two interfaces (``qsa_abi``). This module reproduces the arithmetic of both and adds
page-mass observation:

* **indices**: ``TOPK`` columns hold logical token IDs (``-1`` = unused). The plain op of vLLM
  0.29.0 visits every column. The packed op has one more column with the row's valid-entry count,
  and a row visits tiles ``[0, cdiv(min(count, TOPK), BLOCK_N))`` only;
* **split-K**: a plain split visits one contiguous range of tiles, a packed split ``s`` visits tiles
  ``s, s + NUM_SPLITS, ...``;
* **scales** (packed): ``k_scale`` / ``v_scale`` are host floats. For an FP8 (e4m3) cache the K
  scale is folded into the softmax scale and the V scale is the output scale; BF16 caches use 1.0;
* **gate** (packed): the attention output is rounded to the output dtype, then multiplied in FP32 by
  ``sigmoid(output_gate)`` (``output_gate`` has the query's shape) and stored. The caller of the
  plain op applies its gate itself, so the kernel stores the attention output as it is.

With a workspace the tile loop also stores, per query head, the sum of the kernel's own
probabilities over each 4-column quartet and the running maximum they are relative to; the
split statistics ``(m_s, l_s)`` merge into the exact global ``(M, L)``. The step-end reduce adds

    page_mass[row, tok // 16] += weight * sum_h qsum[h, quartet] * 2^(tmax[h, tile] - M_h) / L_h

with ``weight = 1 / (H_q * monitored layers)``. QSA selects 4-token aligned groups, so a quartet
lies in one page; a quartet whose valid tokens straddle two pages or land beyond the page buffer
is not added and is counted in ``violations``, as is a count column outside ``[0, TOPK]``.
``finalize_page_mass`` then poisons the step (NaN rows, read as missing capture by the host).

**Launch settings.** The split kernel is launched with the ``(BLOCK_N, warps, tiles, splits)`` of the
stock dispatch: the rule of vLLM 0.29.0 for the plain op, ``_select_config`` of the installed module for
the packed one, or ``default_select_config`` where that is missing. A caller without a ``select_config`` gets
the same choice (``_selector``); only the packed rule depends on the installed module, so a direct packed
call has to pass it. The rest is what vLLM 0.29.0 uses:
``BLOCK_M`` is the next power of two of the query heads per K/V head, the split kernel has two stages, the
merge kernel two warps and one stage. The packed interface takes the same values, which were not compared
with a packed op. Two launches have no stock counterpart: with observation the merge kernel also runs for a
single split, and the step-end reduce uses Triton's defaults.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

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

from ..bigrabbit.qsa_pagemass import GROUP, PAGE    # the same 4-token group contract
from .qsa_abi import PACKED, QSAInterface, SelectConfig

MIN_BLOCK_N = 16
SPLIT_STAGES = 2                    # launch settings of vLLM 0.29.0 (see "Launch settings" above)
MERGE_WARPS, MERGE_STAGES = 2, 1


def default_select_config(num_rows: int, num_kv_heads: int, use_prefill_config: bool, selection_width: int,
                          is_fp8: bool) -> Tuple[int, int, int, int]:
    """``(block_n, num_warps, num_tiles, num_splits)`` when the ops module has no ``_select_config``:
    16-column tiles and the power-of-two split count that puts about 192 programs on the GPU."""
    block_n = 32 if use_prefill_config else 16
    tiles = -(-selection_width // block_n)
    target = 1 << (max(1, 192 // max(1, num_rows * num_kv_heads)).bit_length() - 1)
    splits = max(1, min(1 << (max(1, tiles).bit_length() - 1), target))
    return block_n, 4, tiles, splits


def _selector(select_config: Optional[SelectConfig], abi: QSAInterface, group_size: int) -> SelectConfig:
    """The caller's rule, else the interface's own one for this group size, else the generic default."""
    return select_config or abi.select_config(None, group_size) or default_select_config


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
        COUNT_COLUMN: tl.constexpr, GATED: tl.constexpr, SCALED: tl.constexpr, INTERLEAVED: tl.constexpr,
    ):
        row = tl.program_id(0)
        kv_head = tl.program_id(1)
        split_id = tl.program_id(2)
        req = tl.load(t2r_ptr + row)
        safe_req = tl.minimum(tl.maximum(req, 0), num_requests - 1)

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
        # both scale forms keep the rounding order of the op they stand for
        if SCALED:
            score_scale = softmax_scale * 1.4426950408889634
        else:
            score_scale: tl.constexpr = (HEAD_DIM ** -0.5) * 1.4426950408889634
        tile_start = split_id
        tile_end = tl.full((), NUM_TILES, dtype=tl.int32)
        if COUNT_COLUMN:  # never a token index
            valid_count = tl.load(idx_ptr + row * stride_idx_row + TOPK)
            tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))
        if not INTERLEAVED:
            tile_start = split_id * NUM_TILES // NUM_SPLITS
            tile_end = tl.minimum(tile_end, (split_id + 1) * NUM_TILES // NUM_SPLITS)
        obs_head = row.to(tl.int64) * NUM_Q_HEADS + first + h_off
        quartets = tl.arange(0, BLOCK_N // 4)

        for tile in range(tile_start, tile_end, NUM_SPLITS if INTERLEAVED else 1):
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
        if SCALED:
            inv = output_scale / tl.maximum(l_i, 1.0e-20)
            o = tl.where(has[:, None], acc * inv[:, None], 0.0)
        else:
            o = tl.where(has[:, None], acc / tl.maximum(l_i[:, None], 1.0e-20), 0.0)
        o_mask = h_ok[:, None]
        if OBSERVE:
            srow = (split_id * num_rows + row).to(tl.int64) * NUM_Q_HEADS + first + h_off
            tl.store(stat_m_ptr + srow, m_i, mask=h_ok)
            tl.store(stat_l_ptr + srow, l_i, mask=h_ok)
        if NUM_SPLITS == 1:
            if GATED:  # round to the output dtype first, then gate in FP32
                o = o.to(out_ptr.dtype.element_ty)
                gate = tl.load(gate_ptr + row * stride_g_row + (first + h_off[:, None]) * stride_g_head
                               + d_off[None, :], mask=o_mask, other=0.0).to(tl.float32)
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
        MERGE_OUT: tl.constexpr, OBSERVE: tl.constexpr, GATED: tl.constexpr,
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
            if GATED:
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
        BLOCK_Q: tl.constexpr, COUNT_COLUMN: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        quartet = tl.program_id(1) * BLOCK_Q + tl.arange(0, BLOCK_Q)
        tile_end = tl.full((), NUM_TILES, dtype=tl.int32)
        if COUNT_COLUMN:
            count = tl.load(idx_ptr + row * stride_idx_row + TOPK)
            tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(count, TOPK), BLOCK_N))
            if (count < 0) | (count > TOPK):  # not a count: the selection has another layout
                tl.atomic_add(viol_ptr, 1)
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
    violations: "torch.Tensor"  # int32 [2]: straddling quartets or invalid counts, pages beyond the buffer
    topk: int
    block_n: List[Optional[int]] = field(default_factory=list)
    part_out: Optional["torch.Tensor"] = None    # flat split-KV scratch shared by all layers
    part_lse: Optional["torch.Tensor"] = None
    scratch_fallbacks: int = 0      # observed calls whose split-KV scratch did not fit the reservation

    def reserve_partials(self, num_kv_heads: int, head_dim: int, select_config: Optional["SelectConfig"] = None,
                         abi: QSAInterface = PACKED) -> None:
        """Allocate split-KV scratch for the largest call of up to ``max_rows`` rows."""
        h = int(self.final_m.shape[2])
        select = _selector(select_config, abi, h // num_kv_heads)
        need = max((rows * splits for rows in range(1, self.max_rows + 1) for fp8 in (False, True)
                    for prefill in (False, True)
                    for splits in [int(select(rows, num_kv_heads, prefill, self.topk, fp8)[3])] if splits > 1),
                   default=0)
        if need:
            f32 = dict(dtype=torch.float32, device=self.final_m.device)
            self.part_out = torch.empty(need * h * head_dim, **f32)
            self.part_lse = torch.empty(need * h, **f32)

    def partials(self, splits: int, rows: int, h: int, d: int) -> Optional[Tuple["torch.Tensor", "torch.Tensor"]]:
        """The reserved scratch viewed for one call, or ``None`` when it was not reserved or does not fit."""
        n = splits * rows * h
        if self.part_out is None or self.part_out.numel() < n * d or self.part_lse.numel() < n:
            return None
        return self.part_out[: n * d].view(splits, rows, h, d), self.part_lse[:n].view(splits, rows, h)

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
        if value.is_cuda and torch.cuda.is_current_stream_capturing():
            raise ValueError(f"{name} must be a host value inside a CUDA graph")
        value = value.item()
    out = float(value)
    if not out > 0:
        raise ValueError(f"{name} must be positive")
    return out


def _check(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out, output_gate, abi):
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0] \
            or abi.token_columns(logical_indices.shape[1]) < 1:
        raise ValueError(f"QSA indices need one row per query and the columns of the {abi.name} interface")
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
    if abi.gated and (output_gate is None or output_gate.numel() != q.numel() or not output_gate.is_contiguous()
                      or output_gate.device != q.device):
        raise ValueError("QSA output_gate must be contiguous with the query's shape")
    if not abi.gated and output_gate is not None:
        raise ValueError(f"the {abi.name} QSA op does not gate its output")
    return k_cache.dtype == fp8


def qsa_sparse_paged_attention_pagemass(q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                                        use_prefill_config=False, out=None, k_scale=None, v_scale=None, *,
                                        output_gate=None, ws: Optional[QSAPageMassWorkspace] = None,
                                        layer_slot: int = 0, select_config: Optional[SelectConfig] = None,
                                        num_splits: Optional[int] = None, block_n: Optional[int] = None,
                                        abi: QSAInterface = PACKED):
    """The vLLM QSA op of interface ``abi`` with optional observation into ``ws``.

    Without ``select_config`` the plain op is launched like the stock op of vLLM 0.29.0 (see ``_selector``).
    Raises ``ValueError`` for any input the observing kernel does not reproduce exactly, so the
    caller can fall back to the stock op.
    """
    if torch is None or not HAVE_TRITON:
        raise ValueError("the QSA observing kernel needs torch and Triton")
    if not abi.scaled and (k_scale is not None or v_scale is not None):
        raise ValueError(f"the {abi.name} QSA op takes no cache scales")
    is_fp8 = _check(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out, output_gate, abi)
    rows, h, d = q.shape
    h_kv = k_cache.shape[2]
    g = h // h_kv
    topk = abi.token_columns(logical_indices.shape[1])
    if is_fp8:
        softmax_scale, output_scale = d ** -0.5 * _scale(k_scale, "k_scale"), _scale(v_scale, "v_scale")
    else:
        softmax_scale, output_scale = d ** -0.5, 1.0
    if out is None:
        out = torch.empty_like(q)
    if not q.is_cuda and os.getenv("TRITON_INTERPRET") != "1":
        raise ValueError("QSA Triton requires CUDA tensors or the CPU interpreter")
    cfg = _selector(select_config, abi, g)(rows, h_kv, bool(use_prefill_config), topk, is_fp8)
    bn, warps, tiles, splits = (int(x) for x in cfg)
    if block_n is not None:
        bn, tiles = int(block_n), -(-topk // int(block_n))
    if num_splits is not None:
        splits = int(num_splits)
    if bn < MIN_BLOCK_N or bn & (bn - 1) or tiles != -(-topk // bn) or splits < 1 or warps < 1 or warps & (warps - 1):
        raise ValueError("unsupported QSA tile configuration")
    if not rows:
        return out
    observe = ws is not None
    gate = output_gate.view_as(q) if abi.gated else q      # never read when the op does not gate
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
    elif observe and (reserved := ws.partials(splits, rows, h, d)) is not None:
        part_out, part_lse = reserved
    else:
        if observe:
            ws.scratch_fallbacks += 1
        part_out = torch.empty((splits, rows, h, d), dtype=torch.float32, device=q.device)
        part_lse = torch.empty((splits, rows, h), dtype=torch.float32, device=q.device)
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
        NUM_Q_HEADS=h, NUM_SPLITS=splits, NUM_TILES=tiles, BLOCK_M=triton.next_power_of_2(g),
        BLOCK_N=bn, IS_FP8=is_fp8, OBSERVE=observe, NUM_QUARTETS=quartets, TMAX_PITCH=pitch,
        COUNT_COLUMN=abi.count_column, GATED=abi.gated, SCALED=abi.scaled, INTERLEAVED=abi.interleaved_splits,
        num_warps=warps, num_stages=SPLIT_STAGES,
    )
    if splits > 1 or observe:
        _qsa_vllm_merge_kernel[(rows, h)](
            part_out, part_lse, out, gate, stat_m, stat_l, final_m, final_l,
            out.stride(0), out.stride(1), gate.stride(0), gate.stride(1), rows,
            HEAD_DIM=d, NUM_Q_HEADS=h, NUM_SPLITS=splits, BLOCK_SPLITS=max(2, triton.next_power_of_2(splits)),
            MERGE_OUT=splits > 1, OBSERVE=observe, GATED=abi.gated, num_warps=MERGE_WARPS, num_stages=MERGE_STAGES,
        )
    return out


def qsa_attention_pagemass(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out,
                           ws: Optional[QSAPageMassWorkspace] = None, layer_slot: int = 0, *,
                           use_prefill_config: bool = False, k_scale=None, v_scale=None, output_gate=None,
                           select_config: Optional[SelectConfig] = None, num_splits: Optional[int] = None,
                           block_n: Optional[int] = None, abi: QSAInterface = PACKED):
    """Capture-side entry point used by ``qsa_plugin`` (output first, then the workspace)."""
    return qsa_sparse_paged_attention_pagemass(
        q, k_cache, v_cache, logical_indices, block_table, token_to_req, use_prefill_config, out, k_scale, v_scale,
        output_gate=output_gate, ws=ws, layer_slot=layer_slot, select_config=select_config, num_splits=num_splits,
        block_n=block_n, abi=abi)


def finalize_page_mass(ws: QSAPageMassWorkspace, indices: Sequence["torch.Tensor"], rows: int,
                       n_pages: int, *, abi: QSAInterface = PACKED) -> "torch.Tensor":
    """Step-end reduce over every monitored layer into ``page_mass[:rows, :n_pages]``.

    ``indices`` are the selection buffers the layers ran with, each at the width its layer used. A
    step with any straddling or out-of-range quartet, or a count column that is no count, is
    poisoned (NaN) without a host synchronization.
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
        topk = abi.token_columns(idx.shape[1])
        if idx.dtype != torch.int32 or idx.ndim != 2 or not 1 <= topk <= ws.topk or idx.stride(1) != 1:
            raise ValueError("invalid QSA selection indices")
        bn = int(ws.block_n[layer])
        _qsa_vllm_reduce_kernel[(rows, triton.cdiv(-(-topk // GROUP), block_q))](
            idx, ws.qsum[layer], ws.tmax[layer], ws.final_m[layer], ws.final_l[layer], ws.page_mass, ws.violations,
            weight, idx.stride(0), ws.page_mass.stride(0), n_pages,
            TOPK=topk, PAGE_SIZE=PAGE, NUM_Q_HEADS=h, BLOCK_H=triton.next_power_of_2(h),
            NUM_TILES=-(-topk // bn), BLOCK_N=bn, NUM_QUARTETS=quartets, TMAX_PITCH=pitch, BLOCK_Q=block_q,
            COUNT_COLUMN=abi.count_column,
        )
    pm.masked_fill_(ws.violations.sum() > 0, float("nan"))
    return pm
