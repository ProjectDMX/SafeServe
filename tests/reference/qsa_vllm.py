"""NumPy reference for vLLM's packed, gated QSA op and its page mass."""
import numpy as np

PAGE = 16


def visited_columns(count: int, topk: int, block_n: int) -> int:
    """Columns the stock tile loop reads: whole ``block_n`` tiles up to the valid-entry count."""
    return min(-(-min(count, topk) // block_n) * block_n, topk)


def reference(q, k, v, packed, gate, block_n, softmax_scale=None, output_scale=1.0, page=PAGE):
    """``(out, page_mass)`` for ``q[rows, H, D]``, per-row logical ``k / v[rows, n_ctx, H_kv, D]``,
    ``packed[rows, TOPK + 1]`` (trailing count column) and ``gate[rows, H, D]``."""
    rows, h, d = q.shape
    n_ctx, h_kv = k.shape[1], k.shape[2]
    g = h // h_kv
    topk = packed.shape[1] - 1
    scale = d ** -0.5 if softmax_scale is None else softmax_scale
    out = np.zeros_like(q, dtype=np.float64)
    pm = np.zeros((rows, -(-n_ctx // page)))
    for r in range(rows):
        cols = packed[r, : visited_columns(int(packed[r, topk]), topk, block_n)]
        sel = cols[(cols >= 0) & (cols < n_ctx)]
        if not len(sel):
            continue
        for head in range(h):
            s = k[r, sel, head // g] @ q[r, head] * scale
            p = np.exp(s - s.max())
            p /= p.sum()
            out[r, head] = (p @ v[r, sel, head // g]) * output_scale
            np.add.at(pm[r], sel // page, p / h)
    out = out * (1.0 / (1.0 + np.exp(-gate)))
    return out, pm
