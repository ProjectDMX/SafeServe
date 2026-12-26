"""Inline page-mass capture for Qwen Sparse Attention (QSA) decode in Triton.

QSA visits only a selected top-``k`` set of 4-token KV groups per query. The kernel lowers
Algorithm 1 into that sparse loop:

* line 5: inside the online-softmax tile loop, the unnormalized exp2 weights of each active
  4-token group are summed in registers; one FP32 partial sum per group and the running tile
  maximum are stored (``OBSERVE``);
* line 11: after the split-K merge produces the final log2-sum-exp, an epilogue rescales each
  group sum by ``2^(m_tile - LSE)``, averages over query heads and monitored layers, and scatters
  it into logical page ``i // 16`` with atomic adds. Groups never straddle a 16-token page.

Attention outputs and LSE are bitwise identical with ``OBSERVE`` on or off: the added code only
reads the probabilities already in registers. Unvisited groups contribute zero mass, so capture
cost scales with the top-``k`` budget rather than with context length.

The kernel reads the same paged caches as the stock QSA kernels of BigRabbit and vLLM
(``[num_blocks, block_size, H_kv, D]``, BF16 or INT8 with per-(token, head) ``k_scale`` /
``v_scale`` of shape ``[num_blocks, block_size, H_kv]``) and picks its split-K count with the
same rule as BigRabbit's dispatcher (``qsa_num_splits``). Warps and stages are Triton's defaults, not
matched to a stock launch.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import os

try:
    import torch
except ImportError:
    torch = None

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # CPU-only environments use the NumPy references
    triton = tl = None  # type: ignore[assignment]
    HAVE_TRITON = False

PAGE = 16
GROUP = 4


# ---------------------------------------------------------------------------- Triton
if HAVE_TRITON:

    @triton.jit(do_not_specialize=["num_splits"])
    def _qsa_splitk_kernel(
        q_ptr, k_ptr, v_ptr, k_scale_ptr, v_scale_ptr, indices_ptr, block_table_ptr, token_to_req_ptr,
        part_out_ptr, part_lse_ptr, group_raw_ptr, tile_max_ptr,
        stride_q_row, stride_q_head,
        stride_k_block, stride_k_token, stride_k_head,
        stride_v_block, stride_v_token, stride_v_head,
        stride_ks_block, stride_ks_token, stride_vs_block, stride_vs_token,
        stride_idx_row, stride_bt_req,
        num_rows, num_requests, num_cache_blocks, num_splits,
        TOPK: tl.constexpr, KV_BLOCK: tl.constexpr, TABLE_WIDTH: tl.constexpr,
        GROUP_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, NUM_Q_HEADS: tl.constexpr,
        NUM_TILES: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, OBSERVE: tl.constexpr,
        INT8: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        kv_head = tl.program_id(1)
        split = tl.program_id(2)
        req = tl.load(token_to_req_ptr + row)
        safe_req = tl.minimum(tl.maximum(req, 0), num_requests - 1)

        h_off = tl.arange(0, BLOCK_M)
        h_ok = h_off < GROUP_SIZE
        d_off = tl.arange(0, HEAD_DIM)
        c_off = tl.arange(0, BLOCK_N)
        first = kv_head * GROUP_SIZE
        q = tl.load(q_ptr + row * stride_q_row + (first + h_off[:, None]) * stride_q_head + d_off[None, :],
                    mask=h_ok[:, None], other=0.0)

        m_i = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
        z_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        scale_log2: tl.constexpr = (HEAD_DIM ** -0.5) * 1.4426950408889634
        g_off = tl.arange(0, 4)

        for tile in range(split * NUM_TILES // num_splits, (split + 1) * NUM_TILES // num_splits):
            cols = tile * BLOCK_N + c_off
            tok = tl.load(indices_ptr + row * stride_idx_row + cols, mask=cols < TOPK, other=-1)
            safe_tok = tl.maximum(tok, 0)
            lpage = safe_tok // KV_BLOCK
            valid = (req >= 0) & (req < num_requests) & (tok >= 0) & (lpage < TABLE_WIDTH)
            ppage = tl.load(block_table_ptr + safe_req.to(tl.int64) * stride_bt_req + tl.minimum(lpage, TABLE_WIDTH - 1),
                            mask=valid, other=-1)
            valid &= (ppage >= 0) & (ppage < num_cache_blocks)
            pp = tl.where(valid, ppage, 0).to(tl.int64)
            off = safe_tok % KV_BLOCK
            k = tl.load(k_ptr + pp[None, :] * stride_k_block + off[None, :] * stride_k_token
                        + kv_head * stride_k_head + d_off[:, None], mask=valid[None, :], other=0.0)
            v = tl.load(v_ptr + pp[:, None] * stride_v_block + off[:, None] * stride_v_token
                        + kv_head * stride_v_head + d_off[None, :], mask=valid[:, None], other=0.0)
            if INT8:  # per-(token, head) dequantization, as in the stock INT8 QSA kernel
                ks = tl.load(k_scale_ptr + pp * stride_ks_block + off * stride_ks_token + kv_head,
                             mask=valid, other=0.0).to(tl.float32)
                vs = tl.load(v_scale_ptr + pp * stride_vs_block + off * stride_vs_token + kv_head,
                             mask=valid, other=0.0).to(tl.float32)
                k = (k.to(tl.float32) * ks[None, :]).to(q.dtype)
                v = (v.to(tl.float32) * vs[:, None]).to(q.dtype)
            s = tl.dot(q, k) * scale_log2
            s = tl.where(valid[None, :], s, -1.0e20)
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.where(h_ok[:, None] & valid[None, :], tl.math.exp2(s - m_new[:, None]), 0.0)
            if OBSERVE:  # Algorithm 1, line 5: per-group sums of the in-register weights
                grp = tl.sum(tl.reshape(p, (BLOCK_M, 4, 4)), axis=2)
                base = (row * NUM_Q_HEADS + first + h_off[:, None]) * (NUM_TILES * 4) + tile * 4 + g_off[None, :]
                tl.store(group_raw_ptr + base, grp, mask=h_ok[:, None])
                tl.store(tile_max_ptr + (row * NUM_Q_HEADS + first + h_off) * NUM_TILES + tile, m_new, mask=h_ok)
            acc = tl.dot(p.to(v.dtype), v, acc=acc * alpha[:, None])
            z_i = z_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        has = z_i > 0
        o = tl.where(has[:, None], acc / tl.maximum(z_i[:, None], 1.0e-20), 0.0)
        lse = tl.where(has, m_i + tl.math.log2(tl.maximum(z_i, 1.0e-20)), -float("inf"))
        slot = (split.to(tl.int64) * num_rows + row) * NUM_Q_HEADS + first
        tl.store(part_out_ptr + (slot + h_off[:, None]) * HEAD_DIM + d_off[None, :], o, mask=h_ok[:, None])
        tl.store(part_lse_ptr + slot + h_off, lse, mask=h_ok)

    @triton.jit
    def _qsa_merge_kernel(
        part_out_ptr, part_lse_ptr, out_ptr, lse_out_ptr, stride_o_row, stride_o_head, num_rows,
        HEAD_DIM: tl.constexpr, NUM_Q_HEADS: tl.constexpr, NUM_SPLITS: tl.constexpr, BLOCK_SPLITS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1)
        s_off = tl.arange(0, BLOCK_SPLITS)
        d_off = tl.arange(0, HEAD_DIM)
        s_ok = s_off < NUM_SPLITS
        lse = tl.load(part_lse_ptr + (s_off.to(tl.int64) * num_rows + row) * NUM_Q_HEADS + head,
                      mask=s_ok, other=-float("inf"))
        big = tl.max(lse, axis=0)
        has = big > -float("inf")
        w = tl.where(s_ok, tl.math.exp2(lse - tl.where(has, big, 0.0)), 0.0)
        den = tl.sum(w, axis=0)
        tl.store(lse_out_ptr + row * NUM_Q_HEADS + head,
                 tl.where(has & (den > 0), big + tl.math.log2(den), -float("inf")))
        po = tl.load(part_out_ptr + ((s_off[:, None].to(tl.int64) * num_rows + row) * NUM_Q_HEADS + head) * HEAD_DIM
                     + d_off[None, :], mask=s_ok[:, None], other=0.0)
        merged = tl.sum(po * w[:, None], axis=0)
        merged = tl.where(den > 0, merged / den, 0.0)
        tl.store(out_ptr + row * stride_o_row + head * stride_o_head + d_off, merged)

    @triton.jit
    def _group_to_page_kernel(
        group_raw_ptr, tile_max_ptr, lse_ptr, indices_ptr, pm_ptr,
        stride_idx_l, stride_idx_r, stride_ws_l, stride_pm_r, max_pages,
        N_LAYERS: tl.constexpr, NUM_Q_HEADS: tl.constexpr, BLOCK_H: tl.constexpr,
        NUM_TILES: tl.constexpr, TOPK: tl.constexpr, PAGE_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        tile = tl.program_id(1)
        layer = tl.program_id(2).to(tl.int64)
        h_off = tl.arange(0, BLOCK_H)
        h_ok = h_off < NUM_Q_HEADS
        grp = tile * 4 + tl.arange(0, 4)
        col = grp * 4
        tok = tl.load(indices_ptr + layer * stride_idx_l + row * stride_idx_r + col, mask=col < TOPK, other=-1)
        page = tok // PAGE_SIZE
        ok = (col < TOPK) & (tok >= 0) & (page < max_pages)
        # Check actual groups on device too, including graph replays. Poison
        # a malformed row so no partial, apparently normalized row can escape.
        aligned = (tok == -1) | ((tok >= 0) & (tok % 4 == 0))
        padding = tok == -1
        for j in tl.static_range(1, 4):
            other = tl.load(indices_ptr + layer * stride_idx_l + row * stride_idx_r + col + j,
                            mask=col + j < TOPK, other=-1)
            # vLLM compacts the open group immediately after the full
            # groups. The last 1-3 lanes may be padding even mid-buffer.
            aligned &= (other == -1) | ((~padding) & (other == tok + j))
            padding |= other == -1
        lr = layer * stride_ws_l + row * NUM_Q_HEADS + h_off
        lse = tl.load(lse_ptr + lr, mask=h_ok, other=-float("inf"))
        tmax = tl.load(tile_max_ptr + lr * NUM_TILES + tile, mask=h_ok, other=-1.0e20)
        # Algorithm 1, line 11: rescale by 2^(m - LSE) and average over heads and layers.
        w = tl.where(h_ok & (lse > -float("inf")), tl.math.exp2(tmax - lse), 0.0) / (NUM_Q_HEADS * N_LAYERS)
        raw = tl.load(group_raw_ptr + lr[:, None] * (NUM_TILES * 4) + grp[None, :],
                      mask=h_ok[:, None], other=0.0)
        mass = tl.sum(raw * w[:, None], axis=0)
        # Invalid table entries already have zero probability. A valid
        # contribution outside the output buffer must invalidate the row.
        aligned &= ok | (mass == 0.0)
        mass = tl.where(aligned, mass, float("nan"))
        tl.atomic_add(pm_ptr + row * stride_pm_r + tl.where(ok, page, 0), mass, mask=ok | (~aligned))


@dataclass
class QSAPageMassWorkspace:
    """Static per-layer buffers (graph safe) for ``n_layers`` monitored QSA layers."""

    group_raw: "torch.Tensor"   # [L, max_rows, H, tiles * 4]
    tile_max: "torch.Tensor"    # [L, max_rows, H, tiles]
    lse: "torch.Tensor"         # [L, max_rows, H] (log2 domain)
    page_mass: "torch.Tensor"   # [max_rows, max_pages]
    topk: int

    @classmethod
    def allocate(cls, n_layers: int, max_rows: int, num_q_heads: int, topk: int, max_pages: int,
                 device: "torch.device") -> "QSAPageMassWorkspace":
        if min(n_layers, max_rows, num_q_heads, max_pages) <= 0 or not supported_layout(topk):
            raise ValueError("invalid QSA workspace dimensions")
        tiles = (topk + 15) // 16
        f32 = dict(dtype=torch.float32, device=device)
        return cls(torch.zeros((n_layers, max_rows, num_q_heads, tiles * 4), **f32),
                   torch.full((n_layers, max_rows, num_q_heads, tiles), -1.0e20, **f32),
                   torch.full((n_layers, max_rows, num_q_heads), float("-inf"), **f32),
                   torch.zeros((max_rows, max_pages), **f32), topk)


def supported_layout(width, *configs):
    """The epilogue assigns one aligned four-token group to a logical page."""
    # vLLM reserves GROUP - 1 extra columns for the causal tail.
    if width <= 0 or width % GROUP not in (0, GROUP - 1):
        return False
    for cfg in configs:
        for attr in ("qsa_group_size", "index_group_size", "group_size", "compression_ratio",
                     "compress_ratio", "indexer_compress_ratio", "qsa_compression_ratio"):
            value = getattr(cfg, attr, None)
            if value is not None and value != GROUP:
                return False
    return True


def _tensor(t, dims, device, dtypes, *, dense=False):
    if (not isinstance(t, torch.Tensor) or t.ndim != dims or min(t.shape) < 1
            or t.device != device or t.dtype not in dtypes or t.stride(-1) != 1
            or (dense and not t.is_contiguous())):
        raise ValueError("unsupported QSA tensor shape, device, dtype or stride")


def _workspace(ws, device, rows, h, topk, layer):
    for t, rank in ((ws.group_raw, 4), (ws.tile_max, 4), (ws.lse, 3), (ws.page_mass, 2)):
        _tensor(t, rank, device, (torch.float32,), dense=True)
    layers, capacity, heads = ws.lse.shape
    tiles = (topk + 15) // 16
    if (not 0 <= layer < layers or not 0 < rows <= capacity or h != heads or topk != ws.topk
            or ws.group_raw.shape != (*ws.lse.shape, tiles * 4)
            or ws.tile_max.shape != (*ws.lse.shape, tiles) or ws.page_mass.shape[0] != capacity):
        raise ValueError("inconsistent QSA workspace")


def _indices(idx, device, rows, topk):
    _tensor(idx, 2, device, (torch.int32,))
    if idx.shape[0] < rows or idx.shape[1] != topk or not supported_layout(topk):
        raise ValueError("invalid QSA index dimensions")
    if device.type == "cpu":
        padded = torch.nn.functional.pad(idx[:rows], (0, -topk % GROUP), value=-1)
        groups = padded.reshape(-1, GROUP)
        first = groups[:, :1]
        padding = groups == -1
        aligned = (first >= 0) & (first % GROUP == 0) & (groups == first + torch.arange(GROUP))
        if not bool((padding | (aligned & (padding.cumsum(1) == 0))).all()):
            raise ValueError("misaligned QSA group")


def qsa_num_splits(rows: int, kv_heads: int, topk: int, block_n: int = 16) -> int:
    """Split-K count of BigRabbit's QSA dispatcher: the power of two that puts about 192 programs
    on the GPU, capped so no split is empty."""
    target = 1 << (max(1, 192 // max(1, rows * kv_heads)).bit_length() - 1)
    tiles = (topk + block_n - 1) // block_n
    return max(1, min(1 << (tiles.bit_length() - 1), target))


def qsa_attention_pagemass(q: "torch.Tensor", k_cache: "torch.Tensor", v_cache: "torch.Tensor",
                           indices: "torch.Tensor", block_table: "torch.Tensor", token_to_req: "torch.Tensor",
                           out: "torch.Tensor", ws: Optional[QSAPageMassWorkspace] = None, layer_slot: int = 0,
                           num_splits: Optional[int] = None, k_scale: Optional["torch.Tensor"] = None,
                           v_scale: Optional["torch.Tensor"] = None) -> "torch.Tensor":
    """Sparse paged GQA decode over QSA ``indices``; with ``ws`` it also captures group sums.

    ``q[rows, H, D]``, ``k_cache/v_cache[num_blocks, kv_block, H_kv, D]`` (BF16, or INT8 with
    ``k_scale/v_scale[num_blocks, kv_block, H_kv]``), ``indices[rows, topk]``. ``num_splits``
    defaults to the engine's own split-K rule.
    """
    device = q.device
    _tensor(q, 3, device, (torch.bfloat16, torch.float16, torch.float32))
    _tensor(out, 3, device, (q.dtype,), dense=True)
    _tensor(k_cache, 4, device, (q.dtype, torch.int8))
    _tensor(v_cache, 4, device, (k_cache.dtype,))
    _tensor(block_table, 2, device, (torch.int32,))
    _tensor(token_to_req, 1, device, (torch.int32,))
    _tensor(indices, 2, device, (torch.int32,))
    rows, h, d = q.shape
    if (out.shape != q.shape or k_cache.shape != v_cache.shape or k_cache.shape[-1] != d
            or h % k_cache.size(2) or d not in (16, 32, 64, 128, 256) or token_to_req.numel() < rows):
        raise ValueError("invalid QSA grouped-query, KV or output shape")
    _indices(indices, device, rows, indices.shape[1])
    if ws is not None:
        _workspace(ws, device, rows, h, indices.shape[1], layer_slot)
    # Let the same masked loads handle padded requests and invalid table
    # entries on the device and in the CPU interpreter.
    h_kv = k_cache.shape[2]
    topk = indices.shape[1]
    tiles = (topk + 15) // 16
    if num_splits is None:
        num_splits = qsa_num_splits(rows, h_kv, topk)
    if type(num_splits) is not int or not 1 <= num_splits <= tiles:
        raise ValueError("invalid split count")
    int8 = k_cache.dtype == torch.int8
    if int8:
        if k_scale is None or v_scale is None or k_scale.shape != k_cache.shape[:3] or v_scale.shape != k_cache.shape[:3]:
            raise ValueError("an INT8 QSA cache needs k_scale / v_scale of shape [num_blocks, block_size, H_kv]")
        for scale in (k_scale, v_scale):
            _tensor(scale, 3, device, (torch.float32, torch.float16, torch.bfloat16))
    else:
        if k_scale is not None or v_scale is not None:
            raise ValueError("unexpected scales on floating point cache")
        k_scale = v_scale = q
    if not HAVE_TRITON or (not q.is_cuda and os.getenv("TRITON_INTERPRET") != "1"):
        raise ValueError("QSA Triton requires CUDA tensors or the CPU interpreter")
    part_out = torch.empty((num_splits, rows, h, d), dtype=torch.float32, device=q.device)
    part_lse = torch.empty((num_splits, rows, h), dtype=torch.float32, device=q.device)
    observe = ws is not None
    raw = ws.group_raw[layer_slot] if observe else part_lse
    tmax = ws.tile_max[layer_slot] if observe else part_lse
    lse_out = ws.lse[layer_slot] if observe else torch.empty((rows, h), dtype=torch.float32, device=q.device)
    g = h // h_kv
    _qsa_splitk_kernel[(rows, h_kv, num_splits)](
        q, k_cache, v_cache, k_scale, v_scale, indices, block_table, token_to_req, part_out, part_lse, raw, tmax,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        k_scale.stride(0) if int8 else 0, k_scale.stride(1) if int8 else 0,
        v_scale.stride(0) if int8 else 0, v_scale.stride(1) if int8 else 0,
        indices.stride(0), block_table.stride(0),
        rows, block_table.shape[0], k_cache.shape[0], num_splits,
        TOPK=topk, KV_BLOCK=k_cache.shape[1], TABLE_WIDTH=block_table.shape[1], GROUP_SIZE=g, HEAD_DIM=d,
        NUM_Q_HEADS=h, NUM_TILES=tiles, BLOCK_M=max(16, triton.next_power_of_2(g)), BLOCK_N=16, OBSERVE=observe,
        INT8=int8,
    )
    _qsa_merge_kernel[(rows, h)](
        part_out, part_lse, out, lse_out, out.stride(0), out.stride(1), rows,
        HEAD_DIM=d, NUM_Q_HEADS=h, NUM_SPLITS=num_splits, BLOCK_SPLITS=max(2, triton.next_power_of_2(num_splits)),
    )
    return out


def finalize_page_mass(ws: QSAPageMassWorkspace, indices: Sequence["torch.Tensor"], rows: int,
                       n_pages: int) -> "torch.Tensor":
    """Step-end epilogue over all monitored layers; returns ``page_mass[:rows, :n_pages]``."""
    device = ws.group_raw.device
    n_layers, _, h, n_groups = ws.group_raw.shape
    _workspace(ws, device, rows, h, ws.topk, 0)
    if len(indices) != n_layers or not 0 < n_pages <= ws.page_mass.size(1):
        raise ValueError("invalid QSA layer or page count")
    for layer_idx in indices:
        _indices(layer_idx, device, rows, ws.topk)
    if not HAVE_TRITON or (device.type != "cuda" and os.getenv("TRITON_INTERPRET") != "1"):
        raise ValueError("Triton requires CUDA tensors or the CPU interpreter")
    idx = torch.stack([i[:rows] for i in indices]).contiguous()
    pm = ws.page_mass[:rows, :n_pages]
    pm.zero_()
    _group_to_page_kernel[(rows, n_groups // 4, n_layers)](
        ws.group_raw, ws.tile_max, ws.lse, idx, ws.page_mass,
        idx.stride(0), idx.stride(1), ws.lse.stride(0), ws.page_mass.stride(0), n_pages,
        N_LAYERS=n_layers, NUM_Q_HEADS=h, BLOCK_H=triton.next_power_of_2(h),
        NUM_TILES=n_groups // 4, TOPK=idx.shape[2], PAGE_SIZE=PAGE,
    )
    return pm
