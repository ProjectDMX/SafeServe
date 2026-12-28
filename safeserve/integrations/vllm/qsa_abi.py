"""The two call interfaces of vLLM's sparse attention op, and how a loaded engine is matched to one.

vLLM builds disagree on ``ops.qsa.qsa_sparse_paged_attention`` in three ways that no fallback can
paper over: the arguments, whether the last index column is a token or the row's valid-entry count,
and whether the op or its caller applies the sigmoid output gate.

============== ======================================== ===================== ==============
interface      arguments after ``token_to_req``         last index column     output gate
============== ======================================== ===================== ==============
``PLAIN``      ``out=None``                             a token (or ``-1``)   the caller's
``PACKED``     ``use_prefill_config, out=None,          valid-entry count     the op's
               k_scale=None, v_scale=None, *,
               output_gate``
============== ======================================== ===================== ==============

vLLM 0.29.0 ships ``PLAIN``. ``detect`` compares the whole signature, so an engine with any other op
is refused when capture is attached, before a layer or the op is wrapped.
"""
from __future__ import annotations

import inspect
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Callable, Optional, Tuple

from ..bigrabbit.qsa_pagemass import GROUP, supported_layout

SelectConfig = Callable[[int, int, bool, int, bool], Tuple[int, int, int, int]]


@dataclass(frozen=True)
class QSACall:
    """One call of the op, whichever interface it came through."""

    q: Any
    k_cache: Any
    v_cache: Any
    logical_indices: Any
    block_table: Any
    token_to_req: Any
    out: Any = None
    use_prefill_config: bool = False
    k_scale: Any = None
    v_scale: Any = None
    output_gate: Any = None

    def select(self, index: Any, out: Any) -> "QSACall":
        """The same call on the query rows ``index`` only, writing to ``out``."""
        gate = self.output_gate
        if gate is not None:
            gate = gate.reshape(self.q.shape).index_select(0, index).contiguous()
        return replace(self, q=self.q.index_select(0, index), out=out, use_prefill_config=False, output_gate=gate,
                       logical_indices=self.logical_indices.index_select(0, index).contiguous(),
                       token_to_req=self.token_to_req.index_select(0, index).contiguous())


def _plain(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out=None) -> QSACall:
    return QSACall(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out)


def _packed(q, k_cache, v_cache, logical_indices, block_table, token_to_req, use_prefill_config, out=None,
            k_scale=None, v_scale=None, *, output_gate) -> QSACall:
    return QSACall(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out, bool(use_prefill_config),
                   k_scale, v_scale, output_gate)


@dataclass(frozen=True)
class QSAInterface:
    """What the observing kernel must reproduce for one version of the op."""

    name: str
    bind: Callable[..., QSACall]    # has the op's exact signature
    count_column: bool              # the last index column holds the row's valid-entry count
    gated: bool                     # the op multiplies its output by ``sigmoid(output_gate)``
    scaled: bool                    # the op folds FP8 cache scales into the softmax and the output
    interleaved_splits: bool        # split ``s`` visits tiles ``s, s + n, ...`` instead of one range

    def token_columns(self, width: int) -> int:
        """Index columns that hold tokens in a selection buffer ``width`` columns wide."""
        return int(width) - int(self.count_column)

    def select_config(self, ops: Any, group_size: int) -> Optional[SelectConfig]:
        """The op's tile and split choice, or ``None`` when the ops module does not expose one."""
        if self is PLAIN:
            return partial(_plain_config, group_size)
        return getattr(ops, "_select_config", None)

    def check_layout(self, width: int, *configs: Any) -> int:
        """Token columns of a layer's selection buffer; raises when the buffer contradicts the interface.

        A row holds whole groups of four tokens and up to three columns for the open group. An
        indexer that names its budget (``token_topk``) and widths must agree with that exactly:
        ``output_width`` counts token columns, ``packed_output_width`` the whole buffer.
        """
        tokens = self.token_columns(width)
        problems = [] if supported_layout(tokens, *configs) else [f"{tokens} token columns"]
        for cfg in configs:
            budget = getattr(cfg, "token_topk", None)
            if budget is not None and tokens not in (int(budget), int(budget) + GROUP - 1):
                problems.append(f"token_topk {budget}")
            for name, columns in (("output_width", tokens), ("packed_output_width", int(width))):
                declared = getattr(cfg, name, None)
                if declared is not None and int(declared) != columns:
                    problems.append(f"{name} {declared}")
        if problems:
            raise ValueError(f"the QSA selection buffer is {width} columns wide, which does not fit the {self.name} "
                             f"interface in groups of {GROUP} ({', '.join(problems)})")
        return tokens


PLAIN = QSAInterface("plain", _plain, count_column=False, gated=False, scaled=False, interleaved_splits=False)
PACKED = QSAInterface("packed", _packed, count_column=True, gated=True, scaled=True, interleaved_splits=True)


def _shape(op: Callable[..., Any]) -> Tuple[Tuple[str, Any, bool], ...]:
    return tuple((p.name, p.kind, p.default is not p.empty) for p in inspect.signature(op).parameters.values())


def detect(op: Callable[..., Any]) -> QSAInterface:
    """The interface of a stock op. Any signature other than the two known ones is refused."""
    shape = _shape(op)
    for interface in (PLAIN, PACKED):
        if shape == _shape(interface.bind):
            return interface
    raise ValueError(f"unsupported QSA op signature {inspect.signature(op)}: page-mass capture knows the vLLM 0.29.0 "
                     "op and the packed, gated op, and reproduces no other")


def _plain_config(group_size: int, num_rows: int, num_kv_heads: int, use_prefill_config: bool, selection_width: int,
                  is_fp8: bool) -> Tuple[int, int, int, int]:
    """vLLM 0.29.0 picks ``(block_n, num_warps, num_tiles, num_splits)`` from the batch inside the op."""
    programs = num_rows * num_kv_heads
    if programs <= (8 if group_size <= 8 else 4):
        block_n, target, warps = 16, 64, 4
    elif programs < 32:
        block_n, target, warps = 16, 32, 4
    elif programs <= 512:
        block_n, target, warps = 64, 8 if programs <= 256 else 4, 2
    else:
        block_n, target, warps = 64, 1, 2
    tiles = -(-selection_width // block_n)
    return block_n, warps, tiles, min(1 << (tiles.bit_length() - 1), target)
