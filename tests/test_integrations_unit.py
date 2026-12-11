"""CPU tests for the engine integrations: geometry, NumPy references, transport, overlay plumbing."""
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

from integrations.bigrabbit import qsa_pagemass as Q
from integrations.bigrabbit import runtime_overlay as O
from integrations.vllm import plugin as P
from integrations.vllm.shm_sink import ShmReader, ShmSink
from integrations.vllm.worker import ProbeBinding, RingScoreConsumer
from safeserve import Role

ROOT = Path(__file__).resolve().parents[1]


def _dense_page_mass(logits, page=16):
    """Head-and-layer mean of softmax(logits) summed per 16-token page. ``logits[L, H, n]``."""
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    n = logits.shape[-1]
    pad = (-n) % page
    return np.pad(p, ((0, 0), (0, 0), (0, pad))).reshape(*p.shape[:2], -1, page).sum(-1).mean(axis=(0, 1))


# ------------------------------------------------------------------------------ vLLM geometry
def test_split_kv_geometry():
    assert [P.kblock_n_for_head_dim(d) for d in (64, 128, 256)] == [256, 128, 64]
    assert P.pages_per_tile(256) == 4 and P.max_tiles(1000, 128) == 8
    assert P.local_heads(24, 4, 2) == (12, 2) and P.local_heads(24, 1, 2) == (12, 1)
    with pytest.raises(ValueError):
        P.local_heads(10, 2, 4)
    assert P.head_norm(4, 12, 2) == 96
    assert P.stock_num_splits(work=200, sms=132, blocks=64) == 1
    assert 1 <= P.stock_num_splits(work=2, sms=132, blocks=64) <= 64


def test_resolve_layers():
    assert P.resolve_layers(None, 4) == [0, 1, 2, 3] and P.resolve_layers("all", 2) == [0, 1]
    assert P.resolve_layers("mid4", 16) == [6, 8, 10, 12]
    assert P.resolve_layers("1,3", 4) == [1, 3]
    with pytest.raises(ValueError):
        P.resolve_layers("9", 4)


@pytest.mark.parametrize("head_dim", [128, 256])
def test_emitter_and_reducer_match_dense_softmax(head_dim):
    """Algorithm 1: per-tile page sums + tile maxima, rescaled in FP64, equal dense page mass."""
    rng = np.random.default_rng(head_dim)
    L, H, lens = 2, 3, [301, 77]
    T = P.max_tiles(max(lens), head_dim)
    ppt = P.pages_per_tile(head_dim)
    raw = np.zeros((L, len(lens), H, T, ppt), np.float32)
    m = np.full((L, len(lens), H, T), -np.inf, np.float32)
    dense = []
    for b, n in enumerate(lens):
        logits = rng.normal(0, 3, (L, H, n))
        dense.append(_dense_page_mass(logits))
        for l in range(L):
            for h in range(H):
                r, mm = P.emulate_emitter(logits[l, h] / np.log(2), head_dim)   # log2 domain
                raw[l, b, h, : r.shape[0]], m[l, b, h, : mm.shape[0]] = r, mm
    out = P.reference_reduce(raw, m, lens)
    for b, ref in enumerate(dense):
        np.testing.assert_allclose(out[b, : ref.shape[0]], ref, rtol=1e-5, atol=1e-7)
        assert out[b].sum() == pytest.approx(1.0) and not out[b, ref.shape[0]:].any()

    # Tensor parallelism: each rank reduces its local heads with the global norm; SUM gives the mean.
    ranks = [P.reference_reduce(raw[:, :, s:s + 1], m[:, :, s:s + 1], lens, norm=P.head_norm(L, 1, H))
             for s in range(H)]
    np.testing.assert_allclose(np.sum(ranks, axis=0), out, rtol=1e-12)


# ------------------------------------------------------------------------- shm transport
def test_shm_sink_roundtrip(tmp_path):
    sink, reader = ShmSink(str(tmp_path)), ShmReader(str(tmp_path))
    sink.append_pagemass("req/1", 10, np.array([0.25, 0.75], np.float32))
    sink.append_scores("req/1.p_inj", 0, 3, np.array([1.0, np.nan, 2.0], np.float32))
    sink.notify("req/1", 10)
    assert reader.poll_completions() == {"req/1": 10}
    pos, rows = reader.pagemass("req/1")
    assert pos == [10] and np.allclose(rows[0], [0.25, 0.75])
    ((s, e, sc),) = reader.scores("req/1.p_inj")
    assert (s, e) == (0, 3) and np.isnan(sc[1]) and sc[2] == 2.0
    sink.append_pagemass("req/1", 11, np.array([1.0], np.float32))
    assert reader.pagemass("req/1")[0] == [11]                     # incremental reads
    sink.retire("req/1")
    sink.close()
    assert not any(p.suffix == ".pm" for p in tmp_path.iterdir())


# ---------------------------------------------------------------------- worker consumer
def test_ring_consumer_completes_across_layers_and_scopes_roles(tmp_path):
    probe = ProbeBinding("p_inj", (3, 5), (Role.TOOL_RESPONSE,), slot=1)
    c = RingScoreConsumer([probe], ShmSink(str(tmp_path)))
    c.register("r", [Role.USER] * 4 + [Role.TOOL_RESPONSE] * 4)
    assert c.plan("r", "prefill") == {"p_inj": (3, 5)} and c.plan("r", "decode") == {}
    t3 = np.stack([np.zeros(8), np.arange(8.0)], axis=1)
    c.ingest("hidden", 3, t3, ["r", "ghost"], [[0, 0, 8], [0, 0, 2]])
    assert c.take("r", "p_inj")[1].size == 0                        # layer 5 still missing
    c.ingest("hidden", 5, t3 * 10, ["r"], [[0, 0, 8]])
    start, scores = c.take("r", "p_inj")
    assert start == 0 and np.isnan(scores[:4]).all()
    np.testing.assert_allclose(scores[4:], 11 * np.arange(4.0, 8.0))
    assert c.stats["unmapped"] == 2 and c.stats["dropped_role"] == 4
    ((s, e, sc),) = ShmReader(str(tmp_path)).scores("r.p_inj")
    assert (s, e) == (0, 8)


def test_ring_consumer_decode_probe_on_generated_tokens():
    c = RingScoreConsumer([ProbeBinding("p_tool", (7,), (Role.TOOL_CALL,))])
    c.register("r", [Role.USER] * 2)
    c.extend_roles("r", [Role.REASONING, Role.TOOL_CALL])
    assert c.plan("r", "decode") == {"p_tool": (7,)}
    c.ingest("hidden", 7, np.array([[0.5], [2.0]]), ["r"], [[0, 2, 4]])
    c.ingest("hidden", 7, np.array([[9.0], [9.0]]), ["r"], [[0, 0, 2]])
    start, scores = c.take("r", "p_tool")
    assert start == 0 and np.isnan(scores[:3]).all() and scores[3] == 2.0


# ------------------------------------------------------------------------- build patches
def _load_build():
    spec = importlib.util.spec_from_file_location("safeserve_build", ROOT / "integrations/vllm/csrc/build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_patches_synthetic_sources(tmp_path):
    B = _load_build()
    flash_h = "struct Flash_fwd_params {\n    int * __restrict__ seqused_k;\n    int h;\n};\n"
    out = B.patch_flash_h(flash_h)
    assert "safeserve_pm_raw_ptr" in out and out.index("seqused_k") < out.index("safeserve_pm_max_tiles")
    with pytest.raises(RuntimeError):
        B.patch_flash_h(out)

    rescale = "    softmax.template softmax_rescale_o<Is_first>(acc_s, acc_o, params.scale_softmax_log2);\n"
    kernel = ("template <typename T>\ninline __device__ void compute_attn_1rowblock(const Params &params) {\n"
              + rescale + "}\n"
              "template <typename Kernel_traits>\n"
              "inline __device__ void compute_attn_1rowblock_splitkv(const Params &params) {\n"
              + rescale + "    loop();\n" + rescale + "}\n")
    patched = B.patch_flash_fwd_kernel(kernel, "// EMITTER")
    assert patched.count("safeserve_emit_pagemass") == 2
    assert patched.index("// EMITTER") > patched.index("compute_attn_1rowblock(")
    assert patched.index("// EMITTER") < patched.index("compute_attn_1rowblock_splitkv")

    old, new = B.UPSTREAM_FIXES["flash_fwd_launch_template.h"]
    (tmp_path / "flash_fwd_launch_template.h").write_text(
        "void run_flash_fwd(" + old + ")\nvoid run_flash_splitkv_fwd(" + old + ")\n")
    (tmp_path / "utils.h").write_text(B.UPSTREAM_FIXES["utils.h"][0])
    B.apply_upstream_fixes(tmp_path)
    text = (tmp_path / "flash_fwd_launch_template.h").read_text()
    assert text.count("seqused_k == nullptr") == 1 and text.index("seqused_k") > text.index("splitkv")
    assert (tmp_path / "utils.h").read_text() == B.UPSTREAM_FIXES["utils.h"][1]


# ---------------------------------------------------------------------- BigRabbit QSA
def _qsa_case(rng, rows=2, h=4, h_kv=2, d=16, n_ctx=96, n_groups=7, topk=32):
    q = rng.standard_normal((rows, h, d))
    k = rng.standard_normal((rows, n_ctx, h_kv, d))
    idx = np.full((rows, topk), -1)
    for r in range(rows):
        g = np.sort(rng.choice(n_ctx // 4, n_groups, replace=False))
        idx[r, : 4 * n_groups] = (g[:, None] * 4 + np.arange(4)).ravel()
    return q, k, idx


@pytest.mark.parametrize("num_splits", [1, 2])
def test_qsa_group_reduce_matches_sparse_softmax(num_splits):
    q, k, idx = _qsa_case(np.random.default_rng(num_splits))
    ref = Q.reference_page_mass(q, k, idx)
    raw, tmax, lse = Q.emulate_kernel_layer(q, k, idx, num_splits=num_splits)
    got = Q.reference_group_reduce(raw, tmax, lse, idx, ref.shape[1])
    np.testing.assert_allclose(got, ref, atol=1e-12)
    np.testing.assert_allclose(ref.sum(axis=1), 1.0)
    visited = {int(t) // 16 for t in idx[0] if t >= 0}
    assert set(np.flatnonzero(ref[0])) <= visited                    # unvisited pages get no mass


@pytest.mark.skipif(not Q.HAVE_TRITON, reason="triton not installed")
def test_qsa_triton_kernel_in_interpreter():
    """Runs the Triton kernels on CPU through the Triton interpreter."""
    script = textwrap.dedent("""
        import numpy as np, torch
        from integrations.bigrabbit import qsa_pagemass as Q
        rng = np.random.default_rng(0)
        rows, h, hkv, d, n_ctx, kvb, topk = 2, 4, 2, 16, 96, 16, 32
        q = rng.standard_normal((rows, h, d)).astype(np.float32)
        k = rng.standard_normal((rows, n_ctx, hkv, d)).astype(np.float32)
        v = rng.standard_normal((rows, n_ctx, hkv, d)).astype(np.float32)
        idx = np.full((rows, topk), -1, np.int32)
        for r in range(rows):
            g = np.sort(rng.choice(n_ctx // 4, 7, replace=False))
            idx[r, :28] = (g[:, None] * 4 + np.arange(4)).ravel()
        nb = n_ctx // kvb
        kc = np.zeros((rows * nb, kvb, hkv, d), np.float32); vc = np.zeros_like(kc)
        bt = np.zeros((rows, nb), np.int32)
        for r in range(rows):
            for b in range(nb):
                p = r * nb + (nb - 1 - b); bt[r, b] = p
                kc[p] = k[r, b * kvb:(b + 1) * kvb]; vc[p] = v[r, b * kvb:(b + 1) * kvb]
        T = torch.from_numpy
        args = (T(q), T(kc), T(vc), T(idx), T(bt), torch.arange(rows, dtype=torch.int32))
        ws = Q.QSAPageMassWorkspace.allocate(1, rows, h, topk, 8, torch.device("cpu"))
        out = torch.zeros((rows, h, d)); plain = torch.zeros_like(out)
        Q.qsa_attention_pagemass(*args, out, ws, 0, num_splits=2)
        Q.qsa_attention_pagemass(*args, plain, None, 0, num_splits=2)
        ref = Q.reference_page_mass(q, k, idx)
        pm = Q.finalize_page_mass(ws, [T(idx)], rows, ref.shape[1]).numpy()
        print(float(np.abs(pm - ref).max()), bool(torch.equal(out, plain)))
    """)
    env = dict(os.environ, TRITON_INTERPRET="1", PYTHONPATH=str(ROOT))
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, cwd=ROOT,
                         timeout=600)
    if res.returncode != 0 and "torch" in res.stderr and "No module named" in res.stderr:
        pytest.skip("torch not installed")
    assert res.returncode == 0, res.stderr[-2000:]
    err, bitwise = res.stdout.split()
    assert float(err) < 1e-6 and bitwise == "True"


# ---------------------------------------------------------------------- BigRabbit overlay
def test_pagemass_store_opt_in_eviction_and_ttl():
    now = [0.0]
    store = O.PageMassStore(max_requests=2, ttl_s=10, clock=lambda: now[0])
    assert store.record([(1, 5, np.ones(3))]) == 0                    # not opted in
    store.opt_in(1)
    assert store.record([(1, 5, np.ones(3)), (1, 6, np.full(4, 0.5)), (1, 5, np.zeros(3))]) == 3
    pos, mat, found, complete = store.snapshot(1, pop=False)
    assert pos == [5, 6] and mat.shape == (2, 4) and mat.dtype == np.float16 and not mat[0].any()
    store.opt_in(2), store.opt_in(3)
    assert store.snapshot(1)[2] is False and store.stats["evicted"] == 1
    store.complete(2)
    now[0] = 11
    store.sweep()
    assert store.snapshot(2)[2] is False and store.stats["expired"] == 1


def test_map_rows_and_epochs():
    assert O.map_rows(3, [10, 20, 30], None, 2, "decode").rows == [(0, 0, 10), (1, 1, 20)]
    assert O.map_rows(3, [10, 20, 30], None, 3, "verify").rows == []
    mixed = O.map_rows(4, [10, 20, 5, 6], [0, 1, 2, 2], 3, "mixed", decode_size=2)
    assert mixed.rows == [(0, 0, 10), (1, 1, 20)] and mixed.dropped == 2
    assert O.map_rows(2, [1, 2], [2, 0], 3, "mixed", decode_size=2).rows == []   # decode rows not leading
    assert O.map_rows(4, [1, 2, 3, 4], None, 4, "prefill").rows == []
    ep = O.EpochTracker()
    assert ep.consume(1) and not ep.consume(1) and ep.consume(3) and ep.stale == 1


def test_sse_token_ids_shim():
    class Detok:
        def __init__(self, tokenizer):
            self.buf = []

        def push(self, token):                 # emits text only every second token (multi-token chars)
            self.buf.append(token)
            if len(self.buf) % 2:
                return ""
            return "".join(chr(97 + t) for t in self.buf[-2:])

    mod = types.SimpleNamespace(_Detokenizer=Detok, json=json)
    assert O.install_sse_token_ids(mod) and not O.install_sse_token_ids(mod)
    d = mod._Detokenizer(None)
    first, second = d.push(0), d.push(1)
    assert first == "" and second == "ab"
    chunk = json.loads(mod.json.dumps({"choices": [{"delta": {"content": second}}]}))
    assert chunk["choices"][0]["token_ids"] == [0, 1]
    assert "token_ids" not in json.loads(mod.json.dumps({"choices": [{"text": "plain"}]}))["choices"][0]


def test_pagemass_endpoint_payload_roundtrip():
    ov = O.Overlay(O.OverlayConfig(layers=(3,)))
    ov.store.opt_in(42)
    ov.store.record([(42, 100, np.array([0.5, 0.25, 0.25]))])
    body, status = ov.pagemass_payload("chatcmpl-42", pop=True)
    assert status == 200 and body["found"] and body["page_size"] == 16
    pos, pm = O.decode_payload(json.loads(json.dumps(body)))
    assert pos == [100] and np.allclose(pm, [[0.5, 0.25, 0.25]])
    assert ov.pagemass_payload("chatcmpl-42")[0]["found"] is False
    assert ov.pagemass_payload("bad")[1] == 400
    assert ov.summary()["rows_recorded"] == 1


def test_overlay_hooks_modules_after_import(tmp_path, monkeypatch):
    pkg = tmp_path / "miso"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "bigrabbit_app.py").write_text(textwrap.dedent("""
        import json
        class _Detokenizer:
            def __init__(self, tokenizer): pass
            def push(self, token): return str(token)
        def build_app(owner):
            class App:
                routes = []
                def add_route(self, path, fn, methods): self.routes.append(path)
            return App()
    """))
    monkeypatch.syspath_prepend(str(tmp_path))
    assert O.activate({}) is None
    monkeypatch.setattr(O, "_ACTIVE", [])
    finders = list(sys.meta_path)
    try:
        ov = O.activate({"SAFESERVE_SERVE": "1"})
        import miso.bigrabbit_app as app_mod
        assert app_mod._safeserve_token_ids
        pytest.importorskip("starlette")
        app = app_mod.build_app(None)
        assert {"/v1/safeserve/pagemass", "/v1/safeserve/stats"} <= set(app.routes)
        assert set(ov.targets(capture=False)) == {"miso.bigrabbit_app", "miso.bigrabbit_serve"}
    finally:
        sys.meta_path[:] = finders
        for name in [m for m in sys.modules if m == "miso" or m.startswith("miso.")]:
            del sys.modules[name]
