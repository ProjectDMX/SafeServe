"""Page-mass capture for vLLM models with Qwen Sparse Attention (QSA) layers.

``Qwen4ExpQSAAttention`` layers do not run FlashAttention for their main attention. The layer's
``impl.forward_qsa`` writes the KV cache separately and then calls
``ops.qsa.qsa_sparse_paged_attention``: a sparse paged GQA attention over the indexer's top-k logical
token IDs (``-1`` = unused). vLLM builds have two interfaces for that op (``qsa_abi``): the one of vLLM
0.29.0, and one with a valid-count column and a fused output gate. ``qsa_kernels.py`` reproduces both
with an observing Triton kernel.

* ``attach_qsa`` matches the installed op and every monitored layer's selection buffer to one of the
  two interfaces before anything is wrapped, and raises when either does not fit.
* Each monitored layer's ``forward_qsa`` is wrapped to mark which workspace slot is active.
* The op is looked up at call time, so ``ops.qsa.qsa_sparse_paged_attention`` is replaced with a
  dispatcher that takes the same arguments. Monitored layers on an observed step of one-token
  requests run the observing kernel. On any other prefill / decode mix the stock op computes every
  row and the observing kernel then re-runs only the decode rows into a scratch output. Every other
  call (prefill, unmonitored layers, unsupported inputs) reaches the stock op exactly as it was made.
* At step end the observer sums of all monitored layers are reduced to ``page_mass[rows, pages]``.
  Each tensor-parallel rank averages its local query heads, so the result is scaled by
  ``1 / tp_size`` before the all-reduce.

Under PIECEWISE graphs the QSA op stays eager. Under a FULL decode graph it is recorded with the rest of the
forward: the dispatcher then runs once per graph, writes only static workspace buffers, and stores
each layer's tile width and selection width with the graph's coverage, because the step-end reduce
needs the settings of the graph that was replayed.
"""
from __future__ import annotations

import functools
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
from .qsa_abi import PACKED, QSACall, QSAInterface, detect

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
    prewarm_graphs = True   # Triton compiles and loads kernels lazily, which must not happen inside a capture

    def __init__(self, layers: Sequence[AttentionLayer], *, n_q: int, topk: int, max_rows: int,
                 max_model_len: int, sink: Any, device: Any, tp_size: int = 1, tp_rank: int = 0,
                 all_reduce: Optional[Callable[[Any], None]] = None, ring_slots: int = 8,
                 kernels: Any = None, in_band_coverage: bool = False, abi: QSAInterface = PACKED):
        max_pages = (max_model_len + PAGE - 1) // PAGE
        super().__init__(len(layers), max_rows=max_rows, max_pages=max_pages, sink=sink, device=device,
                         tp_size=tp_size, tp_rank=tp_rank, all_reduce=all_reduce, ring_slots=ring_slots,
                         in_band_coverage=in_band_coverage)
        import torch

        if kernels is None:
            from . import qsa_kernels as kernels
        self.Q = kernels
        self.layers = list(layers)
        self.n_q = n_q // tp_size
        self.ws = kernels.QSAPageMassWorkspace.allocate(len(layers), max_rows, self.n_q, topk, max_pages, device)
        self.abi = abi
        # selections: up to ``topk`` token columns, plus the count column of the packed interface
        width = topk + int(abi.count_column)
        self.indices = torch.full((len(layers), max_rows, width), -1, dtype=torch.int32, device=device)
        self._widths = [width] * len(layers)        # columns each layer's latest selection used
        self.stats["scratch_fallbacks"] = 0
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
        self.stock = stock_op(ops)
        if detect(self.stock) is not self.abi:
            raise ValueError(f"the installed QSA op does not have the {self.abi.name} interface")
        module = self.layers[0].module
        kv_heads, head_dim = getattr(module, "num_kv_heads", None), getattr(module, "head_dim", None)
        self.select_config = self.abi.select_config(ops, self.n_q // int(kv_heads or self.n_q))
        if kv_heads and head_dim:
            # one fixed scratch, so recorded graphs share its device pointer
            self.ws.reserve_partials(int(kv_heads), int(head_dim), self.select_config)
        cap = self

        @functools.wraps(self.stock)
        def qsa_sparse_paged_attention(*args, **kwargs):
            return cap.dispatch(*args, **kwargs)

        qsa_sparse_paged_attention._safeserve_stock = self.stock
        setattr(ops, QSA_OP_NAME, qsa_sparse_paged_attention)

    def dispatch(self, *args, **kwargs):
        """Takes the stock op's arguments; every call that is not observed reaches the stock op unchanged."""
        slot = getattr(self._local, "slot", None)
        if slot is None:
            return self.stock(*args, **kwargs)
        call = self.abi.bind(*args, **kwargs)
        rows = int(call.q.shape[0])
        if call.out is None or call.q.shape[1] != self.n_q:
            return self.stock(*args, **kwargs)
        if self.mixed_rows_ok(rows):
            res = self.stock(*args, **kwargs)
            index = self.decode_row_index(call.q.device)
            self._observe(slot, call.select(index, torch.empty_like(call.q[: int(index.numel())])))
            return res
        if self.rows_ok(rows) and self._observe(slot, call):
            return call.out
        return self.stock(*args, **kwargs)

    def _observe(self, slot: int, call: QSACall) -> bool:
        """Run the observing kernel for ``call`` and note the layer. False when the kernel does not
        reproduce this input: the layer stays unobserved and the step is reported incomplete."""
        rows, width = int(call.logical_indices.shape[0]), int(call.logical_indices.shape[1])
        if width > self.indices.shape[2]:
            return False
        try:
            self.Q.qsa_attention_pagemass(call.q, call.k_cache, call.v_cache, call.logical_indices, call.block_table,
                                          call.token_to_req, call.out, ws=self.ws, layer_slot=slot,
                                          use_prefill_config=call.use_prefill_config, k_scale=call.k_scale,
                                          v_scale=call.v_scale, output_gate=call.output_gate,
                                          select_config=self.select_config, abi=self.abi)
        except ValueError:
            return False
        if self.ws.scratch_fallbacks > self.stats["scratch_fallbacks"]:
            if not self.stats["scratch_fallbacks"]:
                logger.warning("a QSA call of %d rows needs more split scratch than was reserved; its kernel allocates "
                               "its own (counted in scratch_fallbacks)", rows)
            self.stats["scratch_fallbacks"] = self.ws.scratch_fallbacks
        self._widths[slot] = width
        self.indices[slot, :rows, :width].copy_(call.logical_indices)
        self.note_layer(slot, rows, (self.ws.block_n[slot], width))
        return True

    def restore_settings(self, settings) -> None:
        for slot, (block_n, width) in settings.items():
            self.ws.block_n[slot], self._widths[slot] = block_n, width

    # ------------------------------------------------------------------ step end
    def reduce(self, rows: int) -> Any:
        if self.ring is not None:
            self.ring.wait_device_ready()
        pm = self.Q.finalize_page_mass(self.ws, [ix[:, :w] for ix, w in zip(self.indices, self._widths)], rows,
                                       self.max_pages, abi=self.abi)
        if self.tp_size > 1:
            pm.div_(self.tp_size)  # each rank averaged its own heads; the all-reduce sums ranks
        return pm


def stock_op(ops: Any) -> Callable[..., Any]:
    """The engine's own op, also when a dispatcher already replaced it."""
    op = getattr(ops, QSA_OP_NAME)
    return getattr(op, "_safeserve_stock", op)


def attach_qsa(model: Any, *, n_q: int, max_rows: int, max_model_len: int, sink: Any, device: Any,
               tp_size: int = 1, tp_rank: int = 0, all_reduce: Optional[Callable[[Any], None]] = None,
               layers: Optional[str] = None, ops: Any = None, kernels: Any = None,
               in_band_coverage: bool = False) -> QSAPageMassCapture:
    """Capture on the model's QSA layers. Raises when the engine's op, a layer's selection buffer or its
    head count is not one the observing kernel reproduces: serving on would leave every row missing."""
    found = find_qsa_layers(model)
    if not found:
        raise ValueError("the model has no QSA attention layers")
    chosen = [found[i] for i in resolve_layers(layers, len(found))]
    if n_q % tp_size:
        raise ValueError(f"{n_q} query heads are not divisible by tensor parallel size {tp_size}")
    ops = ops or importlib.import_module(QSA_OPS_MODULE)
    abi = detect(stock_op(ops))
    topk = max(abi.check_layout(int(l.module.topk_indices_buffer.shape[-1]), l.module, l.module.impl,
                                getattr(l.module, "indexer", None)) for l in chosen)
    cap = QSAPageMassCapture(chosen, n_q=n_q, topk=topk, max_rows=max_rows, max_model_len=max_model_len,
                             sink=sink, device=device, tp_size=tp_size, tp_rank=tp_rank, all_reduce=all_reduce,
                             kernels=kernels, in_band_coverage=in_band_coverage, abi=abi)
    cap.wrap_layers()
    cap.install_dispatcher(ops)
    logger.info("SafeServe QSA page-mass capture on %d/%d QSA layers (%s op, %d token columns)", len(chosen),
                len(found), abi.name, topk)
    return cap
