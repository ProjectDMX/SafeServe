"""CUDA smoke tests. Build the dense observer as described in safeserve/integrations/vllm/README.md."""
import os
from pathlib import Path

import numpy as np
import pytest

from safeserve.integrations.bigrabbit import qsa_pagemass as Q
from safeserve.integrations.vllm import plugin as P
from tests.reference.qsa import masked_indices, reference_page_mass

torch = pytest.importorskip("torch")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


def test_dense_pagemass_and_pointer_alignment():
    path = os.getenv("SAFESERVE_PAGEMASS_EXT")
    if not path:
        observer = Path(P.__file__).parent / "csrc/_build/observer/safeserve_pagemass_observer.so"
        if not observer.is_file():
            pytest.skip("build the dense observer or set SAFESERVE_PAGEMASS_EXT")
        path = str(observer)
    ext = P.load_extension(path)
    dim = ext.head_dims[0]
    cap = P.PageMassCapture(ext, [None], n_q=4, n_kv=2, head_dim=dim, max_rows=1,
                            max_model_len=157, sink=None, device="cuda")
    rng = torch.Generator().manual_seed(9)
    q = torch.randn(1, 4, dim, generator=rng, dtype=torch.bfloat16)
    k = torch.randn(10, 16, 2, dim, generator=rng, dtype=torch.bfloat16)
    keys = k.flatten(0, 1)[:157].double().repeat_interleave(2, dim=1)
    logits = (keys * q.double()).sum(-1) * dim ** -.5
    probs = logits.softmax(dim=0).mean(dim=1)
    expected = torch.nn.functional.pad(probs, (0, cap.max_pages * 16 - 157)).view(-1, 16).sum(1)

    query, cache = q.cuda(), k.cuda()
    blocks = torch.arange(10, device="cuda", dtype=torch.int32).view(1, -1)
    cap.seq_lens.fill_(157)

    def forward(query, raw):
        ext.fwd_pagemass(query, cache, cache, blocks, cap.seq_lens, torch.empty_like(query),
                         cap.lse.view(4, 1), cap.partial_lse, cap.accum, raw, cap.m[0], dim ** -.5, 157, True)

    forward(query, cap.raw[0])
    torch.testing.assert_close(cap.reduce(1)[0].cpu(), expected.float(), rtol=1e-5, atol=1e-6)

    # Contiguous views can still violate the vector load/store alignment.
    def unaligned(t):
        return t.new_empty(t.numel() + 1)[1:].view_as(t)

    with pytest.raises(RuntimeError, match="aligned BF16"):
        forward(unaligned(query), cap.raw[0])
    with pytest.raises(RuntimeError, match="pm_raw must be 16-byte aligned"):
        forward(query, unaligned(cap.raw[0]))


@pytest.mark.skipif(not Q.HAVE_TRITON, reason="requires Triton")
@pytest.mark.parametrize("width", [35, 2051])
def test_qsa_open_group_and_invalid_blocks(width):
    # vLLM 0.29 reserves three trailing columns for an open four-token group.
    rng = torch.Generator().manual_seed(42)
    q = torch.randn(3, 4, 64, generator=rng, dtype=torch.bfloat16)
    k = torch.randn(3, 16, 2, 64, generator=rng, dtype=torch.bfloat16)
    indices = np.full((3, width), -1, dtype=np.int32)
    indices[:, :32] = np.arange(32)
    indices[1, :4] = np.arange(48, 52)  # logical block outside the table
    indices[:, -3:] = [32, 33, 34]
    table = np.array([[0, 1, 2], [0, -1, 3]], dtype=np.int32)
    requests = np.array([0, 1, -1], dtype=np.int32)
    valid = masked_indices(indices, table, requests, 16, len(k))
    keys = k.flatten(0, 1).expand(3, -1, -1, -1)
    expected = reference_page_mass(q.double().numpy(), keys.double().numpy(), valid)

    idx, blocks, reqs = (torch.from_numpy(x).cuda() for x in (indices, table, requests))
    query, cache = q.cuda(), k.cuda()
    ws = Q.QSAPageMassWorkspace.allocate(1, 3, 4, width, 3, query.device)
    out = torch.empty_like(query)
    Q.qsa_attention_pagemass(query, cache, cache, idx, blocks, reqs, out, ws)
    plain = Q.qsa_attention_pagemass(query, cache, cache, idx, blocks, reqs, torch.empty_like(query))
    assert torch.equal(out, plain)
    mass = Q.finalize_page_mass(ws, [idx], 3, 3)
    np.testing.assert_allclose(mass.cpu().numpy(), expected, atol=1e-6)
    assert torch.isfinite(out).all() and not out[2].any()
