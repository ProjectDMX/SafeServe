"""Train and calibrate frozen linear probe heads for SafeServe policies.

Each input ``.npz`` file holds per-layer residual-stream activations and binary labels::

    layers: int64 [L]          (optional if --layer is given for single-layer [N, D] inputs)
    X:      float32 [L, N, D]  (or [N, D] when L == 1)
    y:      int64 [N]          (1 = positive class, 0 = negative class)

The fitted head is written as ``<output>/<name>.npz`` in the schema loaded by
``safeserve.policies.ipi_firewall.load_heads``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safeserve.offline import auroc, fit_diff_in_means, fit_logistic, refusal_threshold, threshold_at_fpr
from safeserve.probes import LinearHead


def _load_dataset(path: Path, default_layer: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(path)
    x = np.asarray(data["X"], dtype=np.float64)
    y = np.asarray(data["y"]).astype(np.int64)
    if x.ndim == 2:
        if "layers" in data:
            layers = np.atleast_1d(data["layers"]).astype(int)
        elif default_layer is not None:
            layers = np.asarray([default_layer], dtype=int)
        else:
            raise ValueError("2D activation array requires 'layers' in .npz or --layer")
        x = x[None, :, :]
    elif x.ndim == 3:
        if "layers" not in data:
            raise ValueError("3D activation array requires 'layers' in .npz")
        layers = np.atleast_1d(data["layers"]).astype(int)
    else:
        raise ValueError(f"expected 2D or 3D X array, got shape {x.shape}")
    if layers.shape[0] != x.shape[0]:
        raise ValueError(f"layers length {layers.shape[0]} != X.shape[0] {x.shape[0]}")
    if x.shape[1] != y.shape[0]:
        raise ValueError(f"X samples {x.shape[1]} != y length {y.shape[0]}")
    return layers, x, y


def fit_heads(
    layers: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    method: str = "logistic",
    l2: float = 1e-2,
) -> List[LinearHead]:
    heads: List[LinearHead] = []
    for i, layer in enumerate(layers):
        if method == "logistic":
            heads.append(fit_logistic(x[i], y, int(layer), l2=l2))
        elif method == "diff_in_means":
            heads.append(fit_diff_in_means(x[i], y, int(layer)))
        else:
            raise ValueError(f"unknown method: {method!r}")
    return heads


def score_heads(heads: List[LinearHead], x: np.ndarray) -> np.ndarray:
    total = np.zeros(x.shape[1], dtype=np.float64)
    for i, head in enumerate(heads):
        total += head.score(x[i])
    return total


def save_heads(path: Path, heads: List[LinearHead]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    layers = np.asarray([h.layer for h in heads], dtype=np.int64)
    weights = np.stack([h.weight for h in heads], axis=0).astype(np.float32)
    bias = np.asarray([h.bias for h in heads], dtype=np.float32)
    payload = {"layers": layers, "weights": weights, "bias": bias}
    if all(h.mean is not None and h.std is not None for h in heads):
        payload["mean"] = np.stack([h.mean for h in heads], axis=0).astype(np.float32)
        payload["std"] = np.stack([h.std for h in heads], axis=0).astype(np.float32)
    np.savez(path, **payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit and calibrate frozen linear probe heads.")
    parser.add_argument("--data", type=Path, required=True, help="Training activations (.npz with X, y, layers)")
    parser.add_argument("--name", required=True, help="Probe name (e.g., p_inj, p_tool, p_reply, p_refusal)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write <name>.npz")
    parser.add_argument("--method", choices=("logistic", "diff_in_means"), default="logistic")
    parser.add_argument("--l2", type=float, default=1e-2, help="L2 regularization strength for logistic regression")
    parser.add_argument("--layer", type=int, default=None, help="Layer index for 2D X arrays without 'layers'")
    parser.add_argument("--val", type=Path, default=None, help="Optional held-out validation/calibration .npz")
    parser.add_argument("--fpr", type=float, default=0.05, help="Target benign FPR for threshold calibration")
    parser.add_argument("--refusal-margin-std", type=float, default=None,
                        help="If set, calibrate a fail-closed refusal threshold (max negative + margin * std)")
    args = parser.parse_args(argv)

    layers, x_tr, y_tr = _load_dataset(args.data, args.layer)
    heads = fit_heads(layers, x_tr, y_tr, method=args.method, l2=args.l2)
    out_path = args.out_dir / f"{args.name}.npz"
    save_heads(out_path, heads)

    eval_layers, x_ev, y_ev = _load_dataset(args.val, args.layer) if args.val else (layers, x_tr, y_tr)
    if not np.array_equal(eval_layers, layers):
        raise ValueError(f"validation layers {eval_layers.tolist()} != training layers {layers.tolist()}")
    scores = score_heads(heads, x_ev)
    pos = scores[y_ev == 1]
    neg = scores[y_ev == 0]
    summary = {
        "probe": args.name,
        "output": str(out_path),
        "layers": layers.tolist(),
        "method": args.method,
        "auroc": auroc(pos, neg),
    }
    if neg.size > 0:
        summary["threshold_at_fpr"] = threshold_at_fpr(neg, args.fpr)
        if args.refusal_margin_std is not None:
            summary["refusal_threshold"] = refusal_threshold(neg, args.refusal_margin_std)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
