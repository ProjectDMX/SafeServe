"""Page-mass capture for vLLM models with Qwen Sparse Attention (QSA) layers.

``Qwen4ExpQSAAttention`` layers do not run FlashAttention for their main attention. The layer's
``impl.forward_qsa`` writes the KV cache separately and then calls
``ops.qsa.qsa_sparse_paged_attention(q, k_cache, v_cache, logical_indices, block_table,
token_to_req, use_prefill_config, out, k_scale, v_scale, *, output_gate)``: a sparse paged GQA
attention over the indexer's packed top-k logical token IDs (``-1`` = unused, trailing column =
valid-entry count), gated by ``sigmoid(output_gate)``. ``qsa_kernels.py`` reproduces that op with
an observing Triton kernel.

* Each monitored layer's ``forward_qsa`` is wrapped to mark which workspace slot is active.
* The op is looked up at call time, so ``ops.qsa.qsa_sparse_paged_attention`` is replaced with a
  dispatcher of the same signature. Monitored layers on an observed decode step run the observing
  kernel. On a mixed prefill / decode step the stock op computes every row and the observing
  kernel then re-runs only the decode rows into a scratch output. Every other call (prefill,
  unmonitored layers, unsupported inputs) runs the stock op with every argument forwarded.
* At step end the observer sums of all monitored layers are reduced to ``page_mass[rows, pages]``.
  Each tensor-parallel rank averages its local query heads, so the result is scaled by
  ``1 / tp_size`` before the all-reduce.

The QSA op is an opaque custom op that stays eager under ``cudagraph_mode=PIECEWISE``.
"""
from __future__ import annotations

import importlib
import logging
import threading
import types
from typing import Any, Callable, List, Optional, Sequence

try:
    import torch
except ImportError:  # pragma: no cover - CPU installs without torch
    torch = None  # type: ignore[assignment]

from .plugin import PAGE, AttentionLayer, StepCapture, resolve_layers

logger = logging.getLogger("safeserve.vllm.qsa")

QSA_LAYER_TYPE = "Qwen4ExpQSAAttention"
QSA_OPS_MODULE = "vllm.models.qwen4_exp.nvidia.ops.qsa"
QSA_OP_NAME = "qsa_sparse_paged_attention"


def find_qsa_layers(model: Any) -> List[AttentionLayer]:
    """QSA attention layers in model order."""
    out: List[AttentionLayer] = []
    for name, mod in model.named_modules():
        if type(mod).__name__ == QSA_LAYER_TYPE and hasattr(mod, "impl"):
            out.append(AttentionLayer(len(out), str(getattr(mod, "layer_name", name)), mod))
    return out


class QSAPageMassCapture(StepCapture):
    def __init__(self, layers: Sequence[AttentionLayer], *, n_q: int, topk: int, max_rows: int,
                 max_model_len: int, sink: Any, device: Any, tp_size: int = 1, tp_rank: int = 0,
                 all_reduce: Optional[Callable[[Any], None]] = None, ring_slots: int = 8,
                 kernels: Any = None):
        max_pages = (max_model_len + PAGE - 1) // PAGE
        super().__init__(len(layers), max_rows=max_rows, max_pages=max_pages, sink=sink, device=device,
                         tp_size=tp_size, tp_rank=tp_rank, all_reduce=all_reduce, ring_slots=ring_slots)
        import torch

        if kernels is None:
            from . import qsa_kernels as kernels
        self.Q = kernels
        self.layers = list(layers)
        self.n_q = n_q // tp_size
        self.ws = kernels.QSAPageMassWorkspace.allocate(len(layers), max_rows, self.n_q, topk, max_pages, device)
        # packed selections: up to ``topk`` token columns plus the trailing count column
        self.indices = torch.full((len(layers), max_rows, topk + 1), -1, dtype=torch.int32, device=device)
        self._width = topk + 1
        self._local = threading.local()
        self.stock: Optional[Callable[..., Any]] = None
        self.select_config: Optional[Callable[..., Any]] = None
        self.supports_mixed = True

    # ------------------------------------------------------------------ hooks
    def wrap_layers(self) -> None:
        for slot, layer in enumerate(self.layers):
            self._wrap_forward_qsa(slot, layer.module.impl)

    def _wrap_forward_qsa(self, slot: int, impl: Any) -> None:
        orig = impl.forward_qsa
        cap = self

        def forward_qsa(_self, *args, **kwargs):
            cap._local.slot = slot
            try:
                return orig(*args, **kwargs)
            finally:
                cap._local.slot = None

        impl.forward_qsa = types.MethodType(forward_qsa, impl)

    def install_dispatcher(self, ops: Any = None) -> None:
        """Route ``ops.qsa.qsa_sparse_paged_attention`` through :meth:`dispatch`."""
        ops = ops or importlib.import_module(QSA_OPS_MODULE)
        stock = getattr(ops, QSA_OP_NAME)
        self.stock = getattr(stock, "_safeserve_stock", stock)
        self.select_config = getattr(ops, "_select_config", None)
        cap = self

        def qsa_sparse_paged_attention(q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                                       use_prefill_config, out=None, k_scale=None, v_scale=None, *, output_gate):
            return cap.dispatch(q, k_cache, v_cache, logical_indices, block_table, token_to_req, use_prefill_config,
                                out, k_scale, v_scale, output_gate=output_gate)

        qsa_sparse_paged_attention._safeserve_stock = self.stock
        setattr(ops, QSA_OP_NAME, qsa_sparse_paged_attention)

    def dispatch(self, q, k_cache, v_cache, logical_indices, block_table, token_to_req, use_prefill_config,
                 out=None, k_scale=None, v_scale=None, *, output_gate):
        """Same signature as the stock op; the stock fallback receives every argument unchanged."""
        args = (q, k_cache, v_cache, logical_indices, block_table, token_to_req, use_prefill_config, out,
                k_scale, v_scale)
        slot = getattr(self._local, "slot", None)
        rows = int(q.shape[0])
        if slot is None or out is None or q.shape[1] != self.n_q:
            return self.stock(*args, output_gate=output_gate)
        if self.mixed_rows_ok(rows):
            res = self.stock(*args, output_gate=output_gate)
            self._observe_decode_rows(slot, *args, output_gate=output_gate)
            return res
        if not self.rows_ok(rows):
            return self.stock(*args, output_gate=output_gate)
        try:
            self.Q.qsa_attention_pagemass(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out,
                                          ws=self.ws, layer_slot=slot, use_prefill_config=use_prefill_config,
                                          k_scale=k_scale, v_scale=v_scale, output_gate=output_gate,
                                          select_config=self.select_config)
        except ValueError:
            return self.stock(*args, output_gate=output_gate)
        self._keep_indices(slot, logical_indices[:rows])
        self.note_layer(slot)
        return out

    def _observe_decode_rows(self, slot, q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                             use_prefill_config, out, k_scale, v_scale, *, output_gate) -> None:
        """Mixed step: re-run the observing kernel on the decode rows only, into a scratch output."""
        idx = self.decode_row_index(q.device)
        n = int(idx.numel())
        gate = output_gate.reshape(q.shape)
        try:
            self.Q.qsa_attention_pagemass(
                q.index_select(0, idx), k_cache, v_cache, logical_indices.index_select(0, idx).contiguous(),
                block_table, token_to_req.index_select(0, idx).contiguous(), torch.empty_like(q[:n]),
                ws=self.ws, layer_slot=slot, use_prefill_config=False, k_scale=k_scale, v_scale=v_scale,
                output_gate=gate.index_select(0, idx).contiguous(), select_config=self.select_config)
        except ValueError:
            return  # the layer stays unobserved and the step is reported incomplete
        self._keep_indices(slot, logical_indices.index_select(0, idx))
        self.note_layer(slot)

    def _keep_indices(self, slot: int, packed) -> None:
        rows, width = int(packed.shape[0]), int(packed.shape[1])
        if width > self.indices.shape[2]:
            raise ValueError("packed QSA selection wider than the capture buffer")
        self._width = width
        self.indices[slot, :rows, :width].copy_(packed)

    # ------------------------------------------------------------------ step end
    def reduce(self, rows: int) -> Any:
        if self.ring is not None:
            self.ring.wait_device_ready()
        pm = self.Q.finalize_page_mass(self.ws, [ix[:, : self._width] for ix in self.indices], rows, self.max_pages)
        if self.tp_size > 1:
            pm.div_(self.tp_size)  # each rank averaged its own heads; the all-reduce sums ranks
        return pm


def attach_qsa(model: Any, *, n_q: int, max_rows: int, max_model_len: int, sink: Any, device: Any,
               tp_size: int = 1, tp_rank: int = 0, all_reduce: Optional[Callable[[Any], None]] = None,
               layers: Optional[str] = None, ops: Any = None, kernels: Any = None) -> QSAPageMassCapture:
    found = find_qsa_layers(model)
    if not found:
        raise ValueError("the model has no QSA attention layers")
    chosen = [found[i] for i in resolve_layers(layers, len(found))]
    topk = int(chosen[0].module.topk_indices_buffer.shape[-1])
    from .qsa_kernels import supported_layout
    if n_q % tp_size or any(l.module.topk_indices_buffer.shape[-1] != topk or
                            not supported_layout(topk, l.module, l.module.impl, getattr(l.module, "indexer", None))
                            for l in chosen):
        logger.warning("Unsupported QSA layout, retaining stock attention")
        return StepCapture(len(chosen), max_rows=max_rows, max_pages=(max_model_len + PAGE - 1) // PAGE,
                           sink=None, device=device)
    cap = QSAPageMassCapture(chosen, n_q=n_q, topk=topk, max_rows=max_rows, max_model_len=max_model_len,
                             sink=sink, device=device, tp_size=tp_size, tp_rank=tp_rank, all_reduce=all_reduce,
                             kernels=kernels)
    cap.wrap_layers()
    cap.install_dispatcher(ops)
    logger.info("SafeServe QSA page-mass capture on %d/%d QSA layers (top-k %d)", len(chosen), len(found), topk)
    return cap
