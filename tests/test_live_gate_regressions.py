"""Faults that only a live engine showed (2026-12-26 GPU gates), reproduced with the engine's own shapes."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("torch")

from safeserve.integrations.vllm import qsa_abi as A  # noqa: E402


def indexer(**changes):
    """The indexer of vLLM 0.31.0 on Flash-Next: 2048 selected tokens, an open group of three, a count column."""
    return NS(**{**dict(compress_ratio=4, token_topk=2048, output_width=2051, packed_output_width=2052), **changes})


def test_the_packed_layout_of_the_real_engine_is_accepted():
    assert A.PACKED.check_layout(2052, indexer()) == 2051


def test_the_plain_layout_is_accepted_with_the_same_token_columns():
    assert A.PLAIN.check_layout(2051, NS(compress_ratio=4, token_topk=2048, output_width=2051)) == 2051


@pytest.mark.parametrize("width,changes", [
    (2052, {"output_width": 2052}),            # token columns that would include the count column
    (2052, {"packed_output_width": 2051}),     # a buffer narrower than the indexer writes
    (2052, {"token_topk": 1024}),
    (2051, {}),                                # the count column is missing
])
def test_a_packed_layout_that_contradicts_the_indexer_is_refused(width, changes):
    with pytest.raises(ValueError, match="selection buffer"):
        A.PACKED.check_layout(width, indexer(**changes))
