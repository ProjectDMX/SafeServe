from typing import Tuple

import numpy as np

from safeserve.integrations.bigrabbit.qsa_pagemass import GROUP, PAGE

LOG2E = 1.4426950408889634


def masked_indices(indices, table, requests, block_size, num_blocks):
    """Keep only tokens with valid request, logical and physical block IDs."""
    selected = np.full_like(indices, -1)
    for row, req in enumerate(requests):
        if not 0 <= req < len(table):
            continue
        for col, token in enumerate(indices[row]):
            block = token // block_size
            if 0 <= block < table.shape[1] and 0 <= table[req, block] < num_blocks:
                selected[row, col] = token
    return selected


def reference_page_mass(q: np.ndarray, k: np.ndarray, indices: np.ndarray, page: int = PAGE) -> np.ndarray:
    """Exact head-averaged page mass of sparse attention for one layer.

    ``q[rows, H, D]``, ``k[rows, n_ctx, H_kv, D]`` (per-row logical keys), ``indices[rows, topk]``
    logical token ids (``-1`` = unused). Returns ``[rows, ceil(n_ctx / page)]``.
    """
    rows, h, d = q.shape
    n_ctx, h_kv = k.shape[1], k.shape[2]
    g = h // h_kv
    out = np.zeros((rows, (n_ctx + page - 1) // page))
    for r in range(rows):
        sel = indices[r][(indices[r] >= 0) & (indices[r] < n_ctx)]
        if not len(sel):
            continue
        for head in range(h):
            s = k[r, sel, head // g] @ q[r, head] / np.sqrt(d)
            p = np.exp(s - s.max())
            p /= p.sum()
            np.add.at(out[r], sel // page, p / h)
    return out


def emulate_kernel_layer(q: np.ndarray, k: np.ndarray, indices: np.ndarray, num_splits: int = 1,
                         block_n: int = 16) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the observing kernel stores for one layer: ``group_raw``, ``tile_max`` and the final LSE."""
    rows, h, d = q.shape
    h_kv = k.shape[2]
    g = h // h_kv
    topk = indices.shape[1]
    tiles = (topk + block_n - 1) // block_n
    raw = np.zeros((rows, h, tiles * (block_n // GROUP)))
    tmax = np.full((rows, h, tiles), -1e20)
    lse = np.full((rows, h), -np.inf)
    scale = LOG2E / np.sqrt(d)
    for r in range(rows):
        for head in range(h):
            parts = []
            for sp in range(num_splits):
                m, z = -1e20, 0.0
                for t in range(sp * tiles // num_splits, (sp + 1) * tiles // num_splits):
                    cols = indices[r, t * block_n:(t + 1) * block_n]
                    cols = np.pad(cols, (0, block_n - cols.shape[0]), constant_values=-1)
                    valid = (cols >= 0) & (cols < k.shape[1])
                    s = np.where(valid, k[r, np.where(valid, cols, 0), head // g] @ q[r, head] * scale, -1e20)
                    m_new = max(m, s.max())
                    p = np.where(valid, np.exp2(s - m_new), 0.0)
                    raw[r, head, t * 4:(t + 1) * 4] = p.reshape(4, GROUP).sum(axis=1)
                    tmax[r, head, t] = m_new
                    z = z * np.exp2(m - m_new) + p.sum()
                    m = m_new
                if z > 0:
                    parts.append(m + np.log2(z))
            if parts:
                big = max(parts)
                lse[r, head] = big + np.log2(sum(np.exp2(x - big) for x in parts))
    return raw, tmax, lse


def reference_group_reduce(raw: np.ndarray, tmax: np.ndarray, lse: np.ndarray, indices: np.ndarray,
                           n_pages: int, n_layers: int = 1, page: int = PAGE) -> np.ndarray:
    """NumPy version of the epilogue: rescale group sums and scatter into logical pages."""
    rows, h, n_groups = raw.shape
    out = np.zeros((rows, n_pages))
    for r in range(rows):
        for grp in range(n_groups):
            col = grp * GROUP
            if col >= indices.shape[1] or not 0 <= indices[r, col] < n_pages * page:
                continue
            tile = grp // (16 // GROUP)
            w = np.exp2(tmax[r, :, tile] - np.where(np.isfinite(lse[r]), lse[r], np.inf))
            out[r, indices[r, col] // page] += float((raw[r, :, grp] * w).sum()) / (h * n_layers)
    return out
