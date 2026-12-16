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
from integrations.vllm import worker as W
from integrations.vllm.worker import ProbeBinding, RingScoreConsumer
from safeserve import Role
from tests.reference import dense as dense_ref, qsa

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
                r, mm = dense_ref.emulate_emitter(logits[l, h] / np.log(2), head_dim)   # log2 domain
                raw[l, b, h, : r.shape[0]], m[l, b, h, : mm.shape[0]] = r, mm
    out = dense_ref.reference_reduce(raw, m, lens)
    for b, ref in enumerate(dense):
        np.testing.assert_allclose(out[b, : ref.shape[0]], ref, rtol=1e-5, atol=1e-7)
        assert out[b].sum() == pytest.approx(1.0) and not out[b, ref.shape[0]:].any()

    # Tensor parallelism: each rank reduces its local heads with the global norm; SUM gives the mean.
    ranks = [dense_ref.reference_reduce(raw[:, :, s:s + 1], m[:, :, s:s + 1], lens, norm=P.head_norm(L, 1, H))
             for s in range(H)]
    np.testing.assert_allclose(np.sum(ranks, axis=0), out, rtol=1e-12)


# ------------------------------------------------------------------------- shm transport
def test_shm_sink_roundtrip(tmp_path):
    sink, reader = ShmSink(str(tmp_path)), ShmReader(str(tmp_path))
    sink.append_pagemass("req/1", 10, np.array([0.25, 0.75], np.float32))
    sink.append_scores("req/1.p_inj", 0, 3, np.array([1.0, np.nan, 2.0], np.float32))
    pos, rows = reader.pagemass("req/1")
    assert pos == [10] and np.allclose(rows[0], [0.25, 0.75])
    ((s, e, sc),) = reader.scores("req/1.p_inj")
    assert (s, e) == (0, 3) and np.isnan(sc[1]) and sc[2] == 2.0
    sink.append_pagemass("req/1", 11, np.array([1.0], np.float32))
    assert reader.pagemass("req/1")[0] == [11]                     # incremental reads
    sink.retire_prefix("req/1")
    sink.close()
    assert not any(p.suffix == ".pm" for p in tmp_path.iterdir())


# ---------------------------------------------------------------------- worker consumer
HEAD = W.HEAD_ACT


class MemorySink:
    def __init__(self):
        self.records = []

    def append_scores(self, key, start, end, vals):
        self.records.append((key, start, end, vals))


def test_ring_consumer_completes_across_layers_and_scopes_roles():
    probe = ProbeBinding("p_inj", (3, 5), (Role.TOOL_RESPONSE,), slot=1)
    sink = MemorySink()
    c = RingScoreConsumer([probe], sink)
    c.register("r", [Role.USER] * 4 + [Role.TOOL_RESPONSE] * 4)
    entries = W.head_entries(probe, [[1], [10]], [2, 3])
    assert [(e["mode"], e["acc"], e["bias"]) for e in entries] == [("first", 1, 0), ("last", 1, 5)]
    t3 = np.stack([np.zeros(8), np.arange(8.0)], axis=1)
    c.ingest(HEAD, 3, t3, ["r", "ghost"], [[0, 0, 8, 0], [0, 0, 2, 0]])
    c.ingest("blocks.hook_resid_post", 5, t3, ["r"], [[0, 0, 8, 0]])
    assert not sink.records
    c.ingest(HEAD, 5, t3 * 11 + 5, ["r"], [[0, 0, 8, 0]])
    ((key, start, end, scores),) = sink.records
    assert (key, start, end) == ("r.p_inj", 0, 8) and np.isnan(scores[:4]).all()
    np.testing.assert_allclose(scores[4:], 11 * np.arange(4.0, 8.0) + 5)
    assert c.stats["unmapped"] == 2 and c.stats["dropped_role"] == 4 and c.stats["other_act"] == 1


def test_ring_consumer_prefix_hit_scores_absolute_positions():
    sink = MemorySink()
    c = RingScoreConsumer([ProbeBinding("p_inj", (3,), (Role.TOOL_RESPONSE,))], sink)
    c.register("r", [Role.USER] * 16 + [Role.TOOL_RESPONSE] * 16)
    c.ingest(HEAD, 3, np.arange(16.0)[:, None], ["r"], [[0, 16, 32, 16]])
    ((_, start, end, scores),) = sink.records
    assert (start, end) == (16, 32)
    np.testing.assert_allclose(scores, np.arange(16.0))


def test_ring_consumer_never_approves_unmapped_decode_rows():
    sink = MemorySink()
    c = RingScoreConsumer([ProbeBinding("p_tool", (7,), (Role.TOOL_CALL,))], sink)
    c.register("r", [Role.USER] * 2)
    c.ingest(HEAD, 7, np.array([[9.0], [9.0]]), ["r"], [[0, 0, 2, 0]])
    c.ingest(HEAD, 7, np.array([[0.5], [2.0]]), ["r"], [[0, 2, 4, 2]])
    assert c.tainted == {"r"} and not sink.records
    c.extend_roles("r", [Role.REASONING, Role.TOOL_CALL])
    assert c.windows["r"] == {(24, 7): [(3, 4)]}


class _FakeEngine:
    """Engine stand-in: step 1 prefills, every later step decodes one token. The step that feeds
    token ``p`` writes the page-mass row and the head row of query position ``p``."""

    def __init__(self, worker, plen, tokens):
        self.worker, self.plen, self.tokens = worker, plen, tokens
        self.live, self.aborted = {}, []
        self.vllm_config = types.SimpleNamespace(scheduler_config=types.SimpleNamespace(async_scheduling=False))

    def add_request(self, rid, prompt, params):
        self.live[rid] = 0

    def abort_request(self, rids):
        self.aborted += rids
        for r in rids:
            self.live.pop(r, None)

    def has_unfinished_requests(self):
        return bool(self.live)

    def step(self):
        outs = []
        for rid, n in list(self.live.items()):
            if n:
                pos = self.plen + n - 1
                self.worker.shm.append_pagemass(rid, pos, np.full(4, float(pos), np.float32))
                self.worker.consumer.ingest(HEAD, 3, np.array([[float(pos)]]), [rid], [[0, pos, pos + 1, pos]])
            n += 1
            self.live[rid] = n
            done = n == len(self.tokens)
            outs.append(types.SimpleNamespace(request_id=rid, finished=done, num_cached_tokens=0,
                                              outputs=[types.SimpleNamespace(token_ids=self.tokens[:n], text="")]))
            if done:
                del self.live[rid]
        return outs


class _FakeWorker:
    def __init__(self, root):
        self.shm = ShmSink(root)
        self.consumer = RingScoreConsumer([ProbeBinding("p_reply", (3,), (Role.REPLY,))], self.shm)
        self.released = []

    def safeserve_register_request(self, rid, roles):
        self.consumer.register(rid, [Role(r) for r in roles])

    def safeserve_extend_roles(self, rid, roles):
        self.consumer.extend_roles(rid, [Role(r) for r in roles])

    def safeserve_pump(self):
        return 0

    def safeserve_flush(self, timeout_ms, finished=None):
        return 0

    def safeserve_release(self, rid):
        self.consumer.release(rid)
        self.shm.retire_prefix(rid)
        self.released.append(rid)


def test_vllm_client_streams_decode_with_roles(tmp_path, monkeypatch):
    from integrations.vllm.client import VLLMEngineClient
    from safeserve.probes import ObservationPlan
    from safeserve.runtime import GenerationRequest
    from safeserve.testing import ToyTokenizer

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **kw: kw))
    tok = ToyTokenizer()
    prompt = tok.encode("please reply")
    out_ids = tok.encode("all good here")
    worker = _FakeWorker(str(tmp_path))
    engine = _FakeEngine(worker, len(prompt), out_ids)
    llm = types.SimpleNamespace(llm_engine=engine,
                                collective_rpc=lambda m, args=(): [getattr(worker, m)(*args)])
    client = VLLMEngineClient(llm, tok, shm_root=str(tmp_path))
    plan = ObservationPlan(start=0, decode={Role.REPLY: ("p_reply",)})
    gen = client.generate(GenerationRequest("s", prompt, [Role.USER] * len(prompt), plan, max_tokens=8))
    steps = list(gen.steps)
    plen = len(prompt)
    assert [s.token_id for s in steps] == out_ids
    assert steps[0].page_mass is None and all(s.page_mass[0] == plen + i - 1 for i, s in enumerate(steps) if i)
    # Every generated token except the last was fed back, so its reply-probe score was delivered.
    assert [s.probe_scores.get("p_reply") for s in steps] == [float(plen + i) for i in range(len(out_ids) - 1)] + [None]
    assert len(worker.released) == 1 and len(worker.released[0]) == 32 and not engine.aborted


def test_vllm_client_releases_abandoned_requests(tmp_path, monkeypatch):
    from integrations.vllm.client import VLLMEngineClient
    from safeserve.probes import ObservationPlan
    from safeserve.runtime import GenerationRequest
    from safeserve.testing import ToyTokenizer

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(SamplingParams=lambda **kw: kw))
    tok = ToyTokenizer()
    prompt = tok.encode("please reply")
    worker = _FakeWorker(str(tmp_path))
    engine = _FakeEngine(worker, len(prompt), tok.encode("one two three four"))
    llm = types.SimpleNamespace(llm_engine=engine, collective_rpc=lambda m, args=(): [getattr(worker, m)(*args)])
    client = VLLMEngineClient(llm, tok, shm_root=str(tmp_path))
    gen = client.generate(GenerationRequest("s", prompt, [Role.USER] * len(prompt), ObservationPlan(start=0)))
    it = iter(gen.steps)
    next(it)
    it.close()                                                          # runtime replays or halts
    assert len(engine.aborted) == 1 and worker.released == engine.aborted
    assert not list(tmp_path.iterdir())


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
    ref = qsa.reference_page_mass(q, k, idx)
    raw, tmax, lse = qsa.emulate_kernel_layer(q, k, idx, num_splits=num_splits)
    got = qsa.reference_group_reduce(raw, tmax, lse, idx, ref.shape[1])
    np.testing.assert_allclose(got, ref, atol=1e-12)
    np.testing.assert_allclose(ref.sum(axis=1), 1.0)
    visited = {int(t) // 16 for t in idx[0] if t >= 0}
    assert set(np.flatnonzero(ref[0])) <= visited                    # unvisited pages get no mass


@pytest.mark.skipif(not Q.HAVE_TRITON, reason="triton not installed")
def test_qsa_triton_kernel_in_interpreter():
    """Runs the Triton kernels on CPU through the Triton interpreter."""
    script = textwrap.dedent("""
        import numpy as np, torch
        from tests.reference import qsa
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
        ref = qsa.reference_page_mass(q, k, idx)
        pm = Q.finalize_page_mass(ws, [T(idx)], rows, ref.shape[1]).numpy()
        err, same = float(np.abs(pm - ref).max()), bool(torch.equal(out, plain))
        # INT8 cache with per-token, per-head scales and the engine's own split count
        ks = (np.abs(kc).max(-1) / 127 + 1e-3).astype(np.float32); vs = (np.abs(vc).max(-1) / 127 + 1e-3).astype(np.float32)
        k8 = np.clip(np.rint(kc / ks[..., None]), -127, 127).astype(np.int8)
        v8 = np.clip(np.rint(vc / vs[..., None]), -127, 127).astype(np.int8)
        kdq = np.zeros_like(k)
        for r in range(rows):
            for b in range(nb):
                kdq[r, b * kvb:(b + 1) * kvb] = k8[bt[r, b]] * ks[bt[r, b]][..., None]
        args8 = (T(q), T(k8), T(v8), T(idx), T(bt), torch.arange(rows, dtype=torch.int32))
        assert Q.qsa_num_splits(rows, hkv, topk) == 2
        ws8 = Q.QSAPageMassWorkspace.allocate(1, rows, h, topk, 8, torch.device("cpu"))
        out8 = torch.zeros((rows, h, d)); plain8 = torch.zeros_like(out8)
        Q.qsa_attention_pagemass(*args8, out8, ws8, 0, k_scale=T(ks), v_scale=T(vs))
        Q.qsa_attention_pagemass(*args8, plain8, None, 0, k_scale=T(ks), v_scale=T(vs))
        ref8 = qsa.reference_page_mass(q, kdq, idx)
        pm8 = Q.finalize_page_mass(ws8, [T(idx)], rows, ref8.shape[1]).numpy()
        err = max(err, float(np.abs(pm8 - ref8).max()))
        same = same and bool(torch.equal(out8, plain8))
        try:
            Q.qsa_attention_pagemass(*args8, out8, ws8, 0)
            same = False
        except ValueError:
            pass
        # Official vLLM width, compact short rows, and invalid requests,
        # logical pages and physical blocks (including the all-masked case).
        width = 32 + 3
        idx = np.full((rows, width), -1, np.int32)
        idx[0] = np.r_[np.arange(28), np.arange(n_ctx, n_ctx+4), [80, 81, 82]]
        idx[1, :18] = np.arange(18)
        bt[0, 1] = -1
        bt[1, 0] = len(kc)
        ws = Q.QSAPageMassWorkspace.allocate(1, rows, h, width, nb, "cpu")
        for req in [np.array([0, 1], np.int32), np.array([-1, rows], np.int32)]:
            masked = qsa.masked_indices(idx, bt, req, kvb, len(kc))
            ref = qsa.reference_page_mass(q, k, masked)
            raw, tmax, lse = qsa.emulate_kernel_layer(q, k, masked, num_splits=2)
            np.testing.assert_allclose(qsa.reference_group_reduce(raw, tmax, lse, masked, nb), ref, atol=1e-6)
            Q.qsa_attention_pagemass(T(q), T(kc), T(vc), T(idx), T(bt), T(req), out, ws, num_splits=2)
            pm = Q.finalize_page_mass(ws, [T(idx)], rows, nb)
            np.testing.assert_allclose(pm.numpy(), ref, atol=1e-6)
            assert torch.isfinite(out).all()
            if req[0] < 0:
                assert not out.any()
        print(err, same)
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
    assert ep.complete(2, [1, 1], [3, 3], 2, 3)
    assert not ep.complete(0, [0, 0], [3, 3], 2, 3)
    assert not ep.complete(2, [2, 0], [3, 3], 2, 3)
    assert not ep.complete(2, [1, 1], [2, 3], 2, 3) and ep.stale == 3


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
    again = ov.pagemass_payload("chatcmpl-42")[0]        # popping keeps the registration
    assert again["found"] and again["positions"] == [] and not again["complete"]
    ov.store.record([(42, 101, np.array([1.0]))])
    assert ov.pagemass_payload("chatcmpl-42")[0]["positions"] == [101]
    assert ov.store.unregister(42) and ov.pagemass_payload("chatcmpl-42")[0]["found"] is False
    assert ov.pagemass_payload("bad")[1] == 400
    assert ov.summary()["rows_recorded"] == 2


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


def test_local_q_heads(monkeypatch):
    cfg = types.SimpleNamespace(num_qo_heads=32)
    assert O.local_q_heads(cfg, types.SimpleNamespace(num_q_heads=8)) == 8
    dist = types.ModuleType("bigrabbit.distributed")
    dist.get_tp_info = lambda: types.SimpleNamespace(size=4)
    monkeypatch.setitem(sys.modules, "bigrabbit", types.ModuleType("bigrabbit"))
    monkeypatch.setitem(sys.modules, "bigrabbit.distributed", dist)
    assert O.local_q_heads(cfg, types.SimpleNamespace()) == 8
    with pytest.raises(ValueError):
        O.local_q_heads(types.SimpleNamespace(num_qo_heads=6))


# ---------------------------------------------------------------------- BigRabbit client
class _FakeHTTP:
    def __init__(self, overlay, rid, tokens, rows_per_poll):
        self.ov, self.rid, self.tokens, self.rows = overlay, rid, tokens, list(rows_per_poll)
        self.calls = []

    def stream(self, url, body, headers):
        self.calls.append(("STREAM", url, body, headers))
        self.ov.store.opt_in(int(self.rid), headers["x-safeserve-owner"])
        lines = [f"data: {json.dumps({'id': 'cmpl-' + self.rid, 'choices': [{'text': 'x', 'token_ids': [t]}]})}"
                 for t in self.tokens] + ["", "data: [DONE]"]
        return {"x-miso-request-ids": json.dumps([self.rid])}, iter(lines)

    def request(self, method, url, body=None, *, headers=None):
        self.calls.append((method, url, body))
        if url.endswith("/v1/chat/completions"):
            return {"choices": [{"message": {"content": "BLOCK"}}]}
        if method == "DELETE":
            return {"found": self.ov.store.unregister(int(self.rid), headers["x-safeserve-owner"])}
        if self.rows:
            self.ov.store.record(self.rows.pop(0))
        if not self.rows:
            self.ov.store.complete(int(self.rid))
        return self.ov.pagemass_payload(self.rid, owner=headers["x-safeserve-owner"])[0]


def test_bigrabbit_client_merges_rows_and_scores():
    from integrations.bigrabbit.client import BigRabbitEngineClient
    from safeserve.probes import ObservationPlan
    from safeserve.runtime import GenerationRequest
    from safeserve.testing import ToyTokenizer

    tok = ToyTokenizer()
    prompt, out_ids = tok.encode("please reply"), tok.encode("all good here")
    plen = len(prompt)
    ov = O.Overlay(O.OverlayConfig(layers=(3,)))
    polls = [[(7, plen, np.array([1.0, 0.0]))], [(7, plen + 1, np.array([0.0, 1.0]))]]
    http = _FakeHTTP(ov, "7", out_ids, polls)
    reader_calls = []

    def reader(rid, *, after, final):
        reader_calls.append((rid, after, final))
        events = [dict(req_id=rid, probe="reply_mon", start_token=i, end_token=i+1,
                       valid=True, monitor_version=0, score=v)
                  for i, v in enumerate([0.5] * plen + [2.0, 3.0])]
        return dict(events=events, next_cursor=len(events), missed=0, incarnation=1, complete=True)

    client = BigRabbitEngineClient("http://engine", tok, score_reader=reader, monitors={"p_reply": "reply_mon"},
                                   http=http, poll_interval_s=0)
    plan = ObservationPlan(start=0, prefill={Role.USER: ("p_reply",)}, decode={Role.REPLY: ("p_reply",)})
    gen = client.generate(GenerationRequest("s", prompt, [Role.USER] * plen, plan, max_tokens=8))
    steps = list(gen.steps)
    assert [s.token_id for s in steps] == out_ids
    assert steps[0].page_mass is None
    np.testing.assert_allclose(steps[1].page_mass, [1.0, 0.0])
    np.testing.assert_allclose(steps[2].page_mass, [0.0, 1.0])
    assert [s.probe_scores.get("p_reply") for s in steps] == [2.0, 3.0] + [None] * (len(out_ids) - 2)
    np.testing.assert_allclose(gen.prefill_scores["p_reply"], 0.5)
    _, _, body, headers = http.calls[0]
    assert body["prompt"] == prompt and body["stream"] and headers["x-safeserve-pagemass"] == "1"
    assert json.loads(headers["x-miso-monitors"]) == ["reply_mon"]
    assert http.calls[-1][0] == "DELETE" and set(reader_calls) == {("7", 0, True)}

    assert client.complete([{"role": "user", "content": "q"}], 4) == "BLOCK"
    judge_body = http.calls[-1][2]
    assert judge_body["chat_template_kwargs"] == {"enable_thinking": False} and "tools" not in judge_body

    unprobed = BigRabbitEngineClient("http://engine", tok, http=http)
    with pytest.raises(RuntimeError):
        unprobed.generate(GenerationRequest("s", prompt, [Role.USER] * plen, plan))


# ---------------------------------------------------------------------- vLLM batch planning
def test_request_id_normalization_and_decode_plan(monkeypatch):
    monkeypatch.delenv("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION", raising=False)
    assert P.normalize_request_id("sess-t3-0a1b2c3d") == "sess-t3"
    assert P.normalize_request_id("sess-t3") == "sess-t3"
    items, pure = P.plan_decode_items(["a-0a1b2c3d", "b-ffffffff"], [0, 1, 2], [40, 17], [30, 17])
    assert items == [("a", 40), ("b", 17)] and pure
    items, pure = P.plan_decode_items(["a-0a1b2c3d", "b-ffffffff"], [0, 1, 9], [40, 0], [30, 8])
    assert items == [("a", 40)] and not pure                           # mixed batch: not observed


def _torch():
    return pytest.importorskip("torch")


def test_split_kv_cache_layouts():
    torch = _torch()
    nb, h_kv, bs, d = 3, 2, 16, 8
    fa = torch.arange(nb * h_kv * bs * 2 * d, dtype=torch.float32).view(nb, h_kv, bs, 2 * d)
    k, v = P.split_kv_cache(fa, d)
    assert k.shape == (nb, bs, h_kv, d) and torch.equal(k[1, 5, 1], fa[1, 1, 5, :d])
    assert torch.equal(v[2, 3, 0], fa[2, 0, 3, d:])
    old = torch.zeros(2, nb, bs, h_kv, d)
    k, v = P.split_kv_cache(old, d)
    assert k.shape == (nb, bs, h_kv, d)
    with pytest.raises(ValueError):
        P.split_kv_cache(torch.zeros(nb, bs, h_kv, d), d)


class _Capture(P.StepCapture):
    def reduce(self, rows):
        import torch
        return torch.ones(rows, self.max_pages)


def test_step_capture_plans_and_fails_closed():
    _torch()
    cap = _Capture(2, max_rows=4, max_pages=8, sink=None, device="cpu")
    cap.plan_step([("a", 20), ("b", 40)], pure_decode=True)
    assert cap.observe and cap.rows_ok(2) and not cap.rows_ok(3)
    cap.note_layer(0)
    cap.end_step()                                                     # one of two layers ran
    assert cap.stats["incomplete_steps"] == 1 and cap.stats["captured_steps"] == 0
    cap.plan_step([("a", 20)], pure_decode=False)
    assert not cap.observe
    cap.end_step()
    assert cap.stats["skipped_steps"] == 1
    cap.plan_step([("a", 200)], pure_decode=True)                     # past the static buffers
    assert not cap.observe


# ---------------------------------------------------------------------- vLLM QSA kernels
@pytest.mark.skipif(not Q.HAVE_TRITON, reason="triton not installed")
def test_vllm_qsa_observing_kernel_in_interpreter():
    """Output and page-mass parity of the vLLM QSA observing kernel (packed count column,
    sigmoid output gate, folded scales, interleaved split-K) on the CPU Triton interpreter."""
    script = textwrap.dedent("""
        import numpy as np, torch
        from tests.reference import qsa_vllm as R
        from integrations.vllm import qsa_kernels as K
        rng = np.random.default_rng(3)
        rows, h, hkv, d, n_ctx, kvb, topk = 3, 4, 2, 16, 128, 16, 48
        q = rng.standard_normal((rows, h, d)).astype(np.float32)
        k = rng.standard_normal((rows, n_ctx, hkv, d)).astype(np.float32)
        v = rng.standard_normal((rows, n_ctx, hkv, d)).astype(np.float32)
        gate = rng.standard_normal((rows, h, d)).astype(np.float32)
        packed = np.full((rows, topk + 1), -1, np.int32)
        counts = [44, 20, 0]
        for r, c in enumerate(counts):
            groups = np.sort(rng.choice(n_ctx // 4, topk // 4, replace=False))
            toks = (groups[:, None] * 4 + np.arange(4)).ravel()
            packed[r, :c] = toks[:c]
            if r == 1:
                packed[r, 32:48] = toks[32:48]   # beyond the count's last tile: never visited
            packed[r, topk] = c
        nb = n_ctx // kvb
        kc = np.zeros((rows * nb, kvb, hkv, d), np.float32); vc = np.zeros_like(kc)
        bt = np.zeros((rows, nb), np.int32)
        for r in range(rows):
            for b in range(nb):
                p = r * nb + (nb - 1 - b); bt[r, b] = p
                kc[p] = k[r, b * kvb:(b + 1) * kvb]; vc[p] = v[r, b * kvb:(b + 1) * kvb]
        T = torch.from_numpy
        t2r = torch.arange(rows, dtype=torch.int32)
        res = {}
        for splits in (1, 2):
            ws = K.QSAPageMassWorkspace.allocate(1, rows, h, topk, nb, "cpu")
            out = torch.zeros((rows, h, d)); plain = torch.zeros_like(out)
            args = (T(q), T(kc), T(vc), T(packed), T(bt), t2r, False)
            K.qsa_sparse_paged_attention_pagemass(*args, out, output_gate=T(gate), ws=ws, num_splits=splits)
            K.qsa_sparse_paged_attention_pagemass(*args, plain, output_gate=T(gate), num_splits=splits)
            ref_out, ref_pm = R.reference(q, k, v, packed, gate, 16)
            pm = K.finalize_page_mass(ws, [T(packed)], rows, nb).numpy()
            res[splits] = (float(np.abs(out.numpy() - ref_out).max()), float(np.abs(pm - ref_pm).max()),
                           bool(torch.equal(out, plain)), float(np.abs(pm.sum(1) - [1, 1, 0]).max()))
        # host k_scale folds into the softmax scale, v_scale scales the output (reference arithmetic)
        out = torch.zeros((rows, h, d))
        ws = K.QSAPageMassWorkspace.allocate(1, rows, h, topk, nb, "cpu")
        K.qsa_sparse_paged_attention_pagemass(T(q), T(kc), T(vc), T(packed), T(bt), t2r, False, out,
                                              output_gate=T(gate), ws=ws, num_splits=2)
        cfg = []
        sel = lambda n, kv, pre, width, fp8: (cfg.append((n, kv, pre, width, fp8)) or (16, 4, 3, 2))
        K.qsa_sparse_paged_attention_pagemass(T(q), T(kc), T(vc), T(packed), T(bt), t2r, True, out,
                                              output_gate=T(gate), select_config=sel)
        # a quartet straddling two pages poisons the step (fail closed)
        bad = packed.copy(); bad[0, :4] = [14, 15, 16, 17]
        ws2 = K.QSAPageMassWorkspace.allocate(1, rows, h, topk, nb, "cpu")
        K.qsa_sparse_paged_attention_pagemass(T(q), T(kc), T(vc), T(bad), T(bt), t2r, False,
                                              torch.zeros((rows, h, d)), output_gate=T(gate), ws=ws2, num_splits=1)
        poisoned = bool(torch.isnan(K.finalize_page_mass(ws2, [T(bad)], rows, nb)).all())
        # unsupported caches raise so the dispatcher falls back to the stock op
        try:
            K.qsa_sparse_paged_attention_pagemass(T(q), T(kc).to(torch.uint8), T(vc).to(torch.uint8), T(packed),
                                                  T(bt), t2r, False, out, output_gate=T(gate))
            fallback = False
        except ValueError:
            fallback = True
        import json
        print(json.dumps(dict(splits=[res[1], res[2]], cfg=cfg, poisoned=poisoned, fallback=fallback)))
    """)
    env = dict(os.environ, TRITON_INTERPRET="1", PYTHONPATH=str(ROOT))
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, cwd=ROOT,
                         timeout=600)
    if res.returncode != 0 and "No module named" in res.stderr and "torch" in res.stderr:
        pytest.skip("torch not installed")
    assert res.returncode == 0, res.stderr[-3000:]
    got = json.loads(res.stdout.strip().splitlines()[-1])
    for out_err, pm_err, same, mass_err in got["splits"]:
        assert out_err < 1e-5 and pm_err < 1e-6 and same and mass_err < 1e-5
    assert got["cfg"] == [[3, 2, True, 48, False]]
    assert got["poisoned"] and got["fallback"]


# ---------------------------------------------------------------------- vLLM QSA backend
def _qsa_model(n_layers, ops):
    torch = _torch()
    Layer = type("Qwen4ExpQSAAttention", (), {})

    class Impl:
        def forward_qsa(self, layer, query, key, value, kv_cache, md, output, token_to_req):
            # the call shape of vLLM's Qwen4Exp QSA impl
            n = md.num_actual_tokens
            return ops.qsa_sparse_paged_attention(query[:n], kv_cache, kv_cache, layer.topk_indices_buffer[:n],
                                                  md.block_table, token_to_req[:n], False, output[:n],
                                                  k_scale=0.5, v_scale=2.0, output_gate=query[:n] * 0 + 7)

    layers = []
    for i in range(n_layers):
        m = Layer()
        m.impl, m.layer_name = Impl(), f"model.layers.{i}.self_attn.attn"
        m.topk_indices_buffer = torch.full((4, 32), i, dtype=torch.int32)
        layers.append(m)
    model = types.SimpleNamespace(named_modules=lambda: [("model", object())] + [(m.layer_name, m) for m in layers])
    return model, layers


def _qsa_kernels(calls):
    torch = _torch()

    class WS:
        @classmethod
        def allocate(cls, n_layers, max_rows, n_q, topk, max_pages, device):
            ws = cls()
            ws.page_mass = torch.zeros(max_rows, max_pages)
            return ws

    def qsa_attention_pagemass(q, k, v, idx, bt, t2r, out, ws=None, layer_slot=0, **kw):
        calls.append(("capture", layer_slot, int(q.shape[0])))
        assert kw["k_scale"] == 0.5 and kw["v_scale"] == 2.0 and float(kw["output_gate"].flatten()[0]) == 7
        out.fill_(1.0)
        return out

    def finalize_page_mass(ws, indices, rows, n_pages):
        calls.append(("finalize", rows, [int(i[0, 0]) for i in indices]))
        pm = ws.page_mass[:rows, :n_pages]
        pm.fill_(1.0)
        return pm

    return types.SimpleNamespace(QSAPageMassWorkspace=WS, qsa_attention_pagemass=qsa_attention_pagemass,
                                 finalize_page_mass=finalize_page_mass)


@pytest.mark.parametrize("width", [32, 2051])
def test_qsa_plugin_hooks_monitored_layers_only(width):
    torch = _torch()
    from integrations.vllm import qsa_plugin as QP

    calls = []
    forwarded = []

    def stock(q, k_cache, v_cache, logical_indices, block_table, token_to_req, use_prefill_config, out=None,
              k_scale=None, v_scale=None, *, output_gate):
        forwarded.append((use_prefill_config, out is not None, k_scale, v_scale, float(output_gate.flatten()[0])))
        calls.append(("stock", int(q.shape[0])))
        return out

    ops = types.SimpleNamespace(qsa_sparse_paged_attention=stock)
    model, layers = _qsa_model(3, ops)
    for i, layer in enumerate(layers):
        layer.topk_indices_buffer = torch.full((4, width), i, dtype=torch.int32)
        layer.indexer = types.SimpleNamespace(compress_ratio=4, output_width=width)
    assert [l.index for l in QP.find_qsa_layers(model)] == [0, 1, 2]
    reduced = []
    cap = QP.attach_qsa(model, n_q=8, max_rows=4, max_model_len=64, sink=None, device="cpu", tp_size=2,
                        all_reduce=lambda t: (reduced.append(float(t[0, 0])), t.mul_(2)), layers="0,2", ops=ops,
                        kernels=_qsa_kernels(calls))
    md = types.SimpleNamespace(num_actual_tokens=2, block_table=torch.zeros(2, 4, dtype=torch.int32))

    def forward_all():
        for m in layers:
            m.impl.forward_qsa(m, torch.zeros(4, 4, 16), None, None, None, md, torch.zeros(4, 4, 16),
                               torch.zeros(4, dtype=torch.int32))

    cap.plan_step([("a", 20), ("b", 33)], pure_decode=True)
    forward_all()
    cap.end_step()
    assert calls == [("capture", 0, 2), ("stock", 2), ("capture", 1, 2), ("finalize", 2, [0, 2])]
    assert cap.stats["captured_steps"] == 1 and reduced == [1., 0.5]        # mean over ranks' local heads
    calls.clear()
    # the stock fallback receives every argument, including the keyword-only output gate
    assert forwarded == [(False, True, 0.5, 2.0, 7.0)]
    calls.clear()
    cap.plan_step([("a", 21)], pure_decode=False)                       # prefill: no decode rows given
    forward_all()
    cap.end_step()
    assert calls == [("stock", 2)] * 3 and cap.stats["skipped_steps"] == 1
    calls.clear()
    # mixed step: row 0 decodes, row 1 is a prefill chunk; the stock op computes both rows and the
    # observing kernel re-runs only the decode row of each monitored layer
    cap.plan_step([("a", 22)], pure_decode=False, rows=[(0, 0)])
    forward_all()
    cap.end_step()
    assert calls == [("stock", 2), ("capture", 0, 1), ("stock", 2), ("stock", 2), ("capture", 1, 1),
                     ("finalize", 1, [0, 2])]
    assert cap.stats["mixed_steps"] == 1 and cap.stats["captured_steps"] == 2
    cap.install_dispatcher(ops)                                         # idempotent on re-attach
    assert ops.qsa_sparse_paged_attention._safeserve_stock is cap.stock
