from typing import Optional, Sequence, Tuple

import numpy as np

from safeserve.integrations.vllm.plugin import PAGE, kblock_n_for_head_dim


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
