"""FULL decode CUDA graphs, simulated on the CPU.

A CUDA graph records the device work of one forward and replays it on the same pointers without running
Python. ``Tape`` does the same for CPU tensors: it records every torch operation below the dispatcher,
replays them into the recorded outputs, and rejects any read-back to the host. The capture code, its
static buffers, its hooks and its step-end export are the real ones; only the attention kernels and the
CUDA stream primitives are stand-ins.

The sparse engine comes with both interfaces of its op: ``qsa`` makes the call of vLLM 0.29.0 (seven
positional arguments, every index column a token, gate outside), ``packed`` the one with a count column.
"""
import contextlib
import enum
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from safeserve.integrations.vllm import plugin as P  # noqa: E402
from safeserve.integrations.vllm import qsa_abi as ABI  # noqa: E402
from safeserve.integrations.vllm import qsa_plugin as QP  # noqa: E402

HEAD, N_Q, N_KV, BLOCK, MAX_LEN, LAYERS = 16, 4, 2, 16, 512, 3


# ------------------------------------------------------------------ the simulated graph
def _tensors(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (list, tuple)):
        for y in x:
            yield from _tensors(y)


class Tape(TorchDispatchMode):
    active = None

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, _types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if "_local_scalar_dense" in str(func) or "is_nonzero" in str(func):
            raise RuntimeError("host synchronization inside a CUDA graph")
        out = func(*args, **kwargs)
        self.ops.append((func, args, kwargs, out))
        return out

    def __enter__(self):
        Tape.active = self
        return super().__enter__()

    def __exit__(self, *exc):
        Tape.active = None
        return super().__exit__(*exc)

    def replay(self):
        for func, args, kwargs, out in self.ops:
            mine = {t.untyped_storage().data_ptr() for t in _tensors(list(args) + list(kwargs.values()))}
            for old, new in zip(_tensors(out), _tensors(func(*args, **kwargs))):
                if old.untyped_storage().data_ptr() not in mine:
                    old.copy_(new)


class Mode(enum.Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2
    FULL_DECODE_ONLY = 3
    FULL_AND_PIECEWISE = 4


CTX = NS(batch_descriptor=None, cudagraph_runtime_mode=Mode.NONE)


class CUDAGraphWrapper:
    """The dispatch rules of vLLM's wrapper: pass through, capture once per descriptor, or replay."""

    def __init__(self, runnable, runtime_mode=Mode.FULL):
        self.runnable, self.runtime_mode, self.concrete_cudagraph_entries = runnable, runtime_mode, {}

    def __getattr__(self, key):
        return getattr(self.__dict__["runnable"], key)

    def __call__(self, *args, **kwargs):
        if CTX.cudagraph_runtime_mode != self.runtime_mode:
            return self.runnable(*args, **kwargs)
        entry = self.concrete_cudagraph_entries.setdefault(CTX.batch_descriptor, NS(cudagraph=None, output=None))
        if entry.cudagraph is None:
            tape = Tape()
            with tape:
                out = self.runnable(*args, **kwargs)
            entry.output, entry.cudagraph = out, tape
            return out
        entry.cudagraph.replay()
        return entry.output


class Event:
    """Lands after ``lag`` queries, like a copy that is still in flight."""

    lag = 0

    def __init__(self):
        self.left = 0

    def record(self, stream=None):
        self.left = Event.lag

    def query(self):
        self.left -= 1
        return self.left < 0

    def synchronize(self):
        self.left = 0


@pytest.fixture(autouse=True)
def cuda(request, monkeypatch):
    if "real_vllm" in request.fixturenames:
        request.getfixturevalue("real_vllm")
    fake_cuda(monkeypatch)


def fake_cuda(monkeypatch):
    """Host stand-ins for the CUDA stream primitives and for vLLM's forward context."""
    CTX.batch_descriptor, CTX.cudagraph_runtime_mode, Event.lag = None, Mode.NONE, 0
    ctx = types.ModuleType("vllm.forward_context")
    ctx.get_forward_context, ctx.is_forward_context_available = lambda: CTX, lambda: True
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.forward_context", ctx)
    stream = NS(wait_event=lambda e: None)
    real_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **k: real_empty(*a, **k))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None, raising=False)
    for name, value in {"Event": Event, "Stream": lambda device=None: stream, "current_stream": lambda: stream,
                        "stream": lambda s: contextlib.nullcontext(),
                        "is_current_stream_capturing": lambda: Tape.active is not None}.items():
        monkeypatch.setattr(torch.cuda, name, value)


# ------------------------------------------------------------------ stand-in kernels (real arithmetic)
def _scores(q, key_cache, table, seq, scale, n):
    """``[rows, heads, n]`` attention logits read through the block table; keys past ``seq`` are masked."""
    pos = torch.arange(n)
    keys = key_cache[table[:, pos // BLOCK].long(), pos % BLOCK].float()            # rows, n, H_kv, D
    keys = keys.repeat_interleave(q.shape[1] // key_cache.shape[2], dim=2)
    s = torch.einsum("rhd,rnhd->rhn", q.float(), keys) * scale
    return s.masked_fill(pos[None, None] >= seq[:, None, None], -1e9)


class DenseExt:
    """``fwd_pagemass`` / ``reduce_pagemass``: per-tile page sums relative to the tile maximum."""

    def __init__(self):
        self.calls = 0

    def fwd_pagemass(self, q, kc, vc, table, seq, o, lse, partial_lse, accum, raw, m, scale, max_seq_len, causal):
        self.calls += 1
        rows, T, ppt = q.shape[0], m.shape[2], raw.shape[3]
        n = min(max_seq_len, T * ppt * 16)
        s = torch.full((rows, q.shape[1], T * ppt * 16), -1e9)
        s[:, :, :n] = _scores(q, kc, table, seq, scale, n)
        tiles = s.view(rows, -1, T, ppt, 16)
        top = tiles.amax((-1, -2))
        m.copy_(top)
        raw.copy_((tiles - top[..., None, None]).exp().sum(-1))
        lse.copy_(torch.logsumexp(s, -1).T)
        o.copy_(q * 0.5)

    def reduce_pagemass(self, raw, m, seq, out, ws, norm):
        w = raw * (m - m.amax(-1, keepdim=True)).exp()[..., None]
        out.copy_((w / w.sum((-1, -2), keepdim=True)).sum((0, 2)).flatten(1) / norm)


class SparseKernels:
    """QSA stand-in: softmax over the selected tokens, stored in units of the layer's tile width."""

    def __init__(self):
        self.calls = 0

    class QSAPageMassWorkspace:
        scratch_fallbacks = 0

        def reserve_partials(self, num_kv_heads, head_dim, select_config=None):
            pass

        @classmethod
        def allocate(cls, n_layers, max_rows, n_q, topk, max_pages, device):
            ws = cls()
            ws.mass, ws.block_n = torch.zeros(n_layers, max_rows, topk), [0] * n_layers
            ws.page_mass = torch.zeros(max_rows, max_pages)
            return ws

    def qsa_attention_pagemass(self, q, kc, vc, idx, table, t2r, out, *, ws, layer_slot, abi, output_gate=None, **kw):
        self.calls += 1
        assert (output_gate is not None) == abi.gated
        rows, topk = q.shape[0], abi.token_columns(idx.shape[1])
        tok = idx[:, :topk].long()
        at = tok.clamp(min=0)
        keys = kc[table[t2r.long()].gather(1, at // BLOCK).long(), at % BLOCK].float()
        keys = keys.repeat_interleave(q.shape[1] // kc.shape[2], dim=2)
        s = torch.einsum("rhd,rnhd->rhn", q.float(), keys).masked_fill(tok[:, None] < 0, -1e9)
        width = 64 if rows > 2 else 32              # like the real op, the tile width depends on the batch size
        ws.block_n[layer_slot] = width
        ws.mass[layer_slot, :rows, :topk].copy_(torch.softmax(s, -1).mean(1) * width)
        out.copy_(q * 0.5)
        return out

    def finalize_page_mass(self, ws, indices, rows, n_pages, *, abi):
        pm = ws.page_mass[:rows, :n_pages]
        pm.zero_()
        for slot, ix in enumerate(indices):
            tok = ix[:rows, :abi.token_columns(ix.shape[1])].long()
            mass = torch.where(tok >= 0, ws.mass[slot, :rows, :tok.shape[1]] / ws.block_n[slot], 0.0)
            pm.scatter_add_(1, tok.clamp(min=0) // 16, mass)
        return pm.div_(len(indices))


# ------------------------------------------------------------------ a runner with vLLM's static inputs
class Sink:
    def __init__(self):
        self.rows, self.retired = {}, []

    def append_pagemass(self, rid, pos, row):
        assert (rid, pos) not in self.rows
        self.rows[rid, pos] = np.array(row)

    def retire_prefix(self, rid):
        self.retired.append(rid)


class FlashAttentionImpl:
    scale = HEAD ** -0.5

    def __init__(self, n_q):
        self.n_q, self.stock = n_q, 0

    def forward(self, layer, query, key, value, kv_cache, md, output=None):
        self.stock += 1
        output.copy_(query * 0.5)
        return output


def stock_op(abi):
    """The engine's own op, with its real signature. Attention is ``q / 2``."""
    if abi is ABI.PLAIN:
        def qsa_sparse_paged_attention(q, k_cache, v_cache, logical_indices, block_table, token_to_req, out=None):
            return out.copy_(q * 0.5)
    else:
        def qsa_sparse_paged_attention(q, k_cache, v_cache, logical_indices, block_table, token_to_req,
                                       use_prefill_config, out=None, k_scale=None, v_scale=None, *, output_gate):
            return out.copy_(q * 0.5)
    return qsa_sparse_paged_attention


class Harness:
    """Requests with their own KV blocks, one decode token per step, padded to the graph sizes."""

    def __init__(self, kind, *, sizes=(4, 2, 1), max_rows=4, tp=(1, 0), all_reduce=None, sink=True, n_q=N_Q, lim=None,
                 ring_slots=8, columns=(35,) * LAYERS):
        gen = torch.Generator().manual_seed(7)
        self.kind, self.sizes, self.n_q = kind, sizes, n_q // tp[0]
        self.kv = [torch.randn((96, N_KV, BLOCK, 2 * HEAD), generator=gen).to(torch.bfloat16) for _ in range(LAYERS)]
        cap_rows = max(max_rows, *sizes) if lim is None else lim
        big = max(max_rows, *sizes)
        self.x = torch.zeros(big, self.n_q * HEAD, dtype=torch.bfloat16)
        self.table = torch.zeros(big, MAX_LEN // BLOCK, dtype=torch.int32)
        self.seq = torch.zeros(big, dtype=torch.int32)
        self.abi = ABI.PACKED if kind == "packed" else ABI.PLAIN
        self.columns = columns                      # token columns of each layer's selection
        self.select = [torch.full((big, n + self.abi.count_column), -1, dtype=torch.int32) for n in columns]
        self.sink = Sink() if sink else None
        common = dict(max_rows=cap_rows, max_model_len=MAX_LEN, sink=self.sink, device="cpu", tp_size=tp[0],
                      tp_rank=tp[1], all_reduce=all_reduce, in_band_coverage=tp[0] > 1, ring_slots=ring_slots)
        if kind == "dense":
            self.kernels = DenseExt()
            self.layers = [P.AttentionLayer(i, f"l{i}", NS(impl=FlashAttentionImpl(self.n_q))) for i in range(LAYERS)]
            self.cap = P.PageMassCapture(self.kernels, self.layers, n_q=n_q, n_kv=N_KV * tp[0], head_dim=HEAD, **common)
        else:
            self.kernels = SparseKernels()
            self.ops = NS(qsa_sparse_paged_attention=stock_op(self.abi))
            self.layers = [P.AttentionLayer(i, f"l{i}", NS(impl=NS(), num_kv_heads=N_KV, head_dim=HEAD))
                           for i in range(LAYERS)]
            for i, layer in enumerate(self.layers):
                layer.module.impl.forward_qsa = self.forward_plain if self.abi is ABI.PLAIN else self.forward_packed
            self.cap = QP.QSAPageMassCapture(self.layers, n_q=n_q, topk=max(columns), kernels=self.kernels,
                                             abi=self.abi, **common)
            self.cap.install_dispatcher(self.ops)
        self.cap.wrap_layers()
        self.model = CUDAGraphWrapper(self.forward)
        self.requests = {}
        self.python_forwards = 0
        self.runner = NS(model=self.model, requests={}, input_batch=None, query_start_loc=None,
                         _model_forward=lambda n: self.model(n))
        self.hooked = self.cap.wrap_runner(self.runner)
        self.gen = gen

    def forward_plain(self, q, k, v, idx, table, t2r, out):
        return self.ops.qsa_sparse_paged_attention(q, k, v, idx, table, t2r, out)

    def forward_packed(self, q, k, v, idx, table, t2r, out):
        return self.ops.qsa_sparse_paged_attention(q, k, v, idx, table, t2r, False, out, 0.5, 2.0, output_gate=q)

    def forward(self, n):
        self.python_forwards += 1
        x = self.x[:n]
        md = NS(num_actual_tokens=n, max_query_len=1, max_seq_len=MAX_LEN, block_table=self.table[:n], seq_lens=self.seq[:n])
        for i, layer in enumerate(self.layers):
            out = torch.zeros_like(x)
            if self.kind == "dense":
                layer.module.impl.forward(NS(), x.view(n, self.n_q, HEAD), None, None, self.kv[i], md,
                                          out.view(n, self.n_q, HEAD))
            else:
                k, v = self.kv[i].transpose(1, 2).split(HEAD, dim=-1)
                layer.module.impl.forward_qsa(x.view(n, self.n_q, HEAD), k, v, self.select[i][:n], self.table[:n],
                                              torch.arange(n, dtype=torch.int32), out.view(n, self.n_q, HEAD))
            x = x + out
        return x

    @contextlib.contextmanager
    def mode(self, mode, size):
        CTX.batch_descriptor, CTX.cudagraph_runtime_mode = f"n{size}", mode
        try:
            yield
        finally:
            CTX.batch_descriptor, CTX.cudagraph_runtime_mode = None, Mode.NONE

    def warm_up(self):
        for size in self.sizes:
            with self.mode(Mode.FULL, size):
                self.model(size)

    def add(self, rid, length):
        first = 1 + 32 * len(self.requests)
        self.requests[rid] = [length, torch.arange(first, first + MAX_LEN // BLOCK, dtype=torch.int32) % 96]

    def step(self, rids, *, graph=True, forward=None, seed=0, prompt=()):
        """One step with one token per request. The requests in ``prompt`` run their last prompt token, the
        others decode. Returns the reference page mass of every decode row."""
        n = len(rids)
        g = torch.Generator().manual_seed(seed)
        self.x[:n].copy_(torch.randn((n, self.x.shape[1]), generator=g).to(torch.bfloat16))
        self.seq.zero_()
        for select in self.select:
            select.fill_(-1)
        for i, rid in enumerate(rids):
            length, blocks = self.requests[rid]
            self.table[i].copy_(blocks)
            self.seq[i] = length + 1
            for layer in range(LAYERS):
                k = min(length + 1, self.columns[layer] - 5 - i)
                pick = torch.randperm(length + 1, generator=g)[:k].sort().values
                self.select[layer][i, :k] = pick.int()
                if self.abi.count_column:
                    self.select[layer][i, -1] = k
        want = self.reference(n)
        lengths = [self.requests[r][0] for r in rids]
        self.runner.requests = {f"{r}-0123abcd": NS(num_prompt_tokens=l + 1 if r in prompt else 1)
                                for r, l in zip(rids, lengths)}
        self.runner.input_batch = NS(num_reqs=n, req_ids=list(self.runner.requests),
                                     num_computed_tokens_cpu=np.array(lengths))
        self.runner.query_start_loc = NS(np=np.arange(n + 1))
        size = min((s for s in self.sizes if s >= n), default=None)
        run = self.runner._model_forward if forward is None else forward
        if graph and size is not None:
            with self.mode(Mode.FULL, size):
                run(size)
        else:
            run(n)
        for r in rids:
            self.requests[r][0] += 1
        return {(r, l): want[i] for i, (r, l) in enumerate(zip(rids, lengths)) if r not in prompt}

    def reference(self, n):
        total = np.zeros((n, MAX_LEN // 16))
        x = self.x[:n]
        for i in range(LAYERS):
            keys = self.kv[i].transpose(1, 2)[..., :HEAD]
            q = x.view(n, self.n_q, HEAD)
            for r in range(n):
                length = int(self.seq[r])
                pos = self.select[i][r, :self.columns[i]].numpy()
                pos = np.arange(length) if self.kind == "dense" else pos[pos >= 0]
                k = keys[self.table[r][torch.from_numpy(pos // BLOCK)].long(), torch.from_numpy(pos % BLOCK)].float()
                k = k.repeat_interleave(self.n_q // N_KV, dim=1)
                s = torch.einsum("hd,nhd->hn", q[r].float(), k) * (HEAD ** -0.5 if self.kind == "dense" else 1.0)
                np.add.at(total[r], pos // 16, torch.softmax(s, -1).mean(0).numpy())
            x = x + (x.view(n, self.n_q, HEAD) * 0.5).view(n, -1)
        return total / LAYERS


def check(h, want):
    h.cap.flush()
    for key, row in want.items():
        got = h.sink.rows.pop(key)
        np.testing.assert_allclose(got, row[:len(got)], atol=2e-5, err_msg=str(key))
        assert row[len(got):].sum() == 0 and got.sum() == pytest.approx(1.0, abs=1e-4)
    assert not h.sink.rows


both = pytest.mark.parametrize("kind", ["dense", "qsa", "packed"])


# ------------------------------------------------------------------ capture and replay
@both
def test_dummy_capture_exports_nothing_and_never_syncs(kind):
    h = Harness(kind)
    assert h.hooked == 1
    h.warm_up()         # the tape raises on any host read inside the graph
    h.cap.flush()
    assert h.cap.stats["graphs_captured"] == 3 and not h.sink.rows and h.cap.ring.meta == [None] * 8
    assert all(c.committed and c.rows == int(d[1:]) for d, c in h.cap.graphs.items())
    # Triton loads kernels lazily, so the QSA graph body runs once eagerly before it is recorded.
    assert h.python_forwards == (3 if kind == "dense" else 6)


@both
def test_replayed_graphs_export_the_live_rows(kind):
    h = Harness(kind)
    h.warm_up()
    for i, length in enumerate((40, 200, 17)):
        h.add(f"r{i}", length)
    before, calls = h.python_forwards, h.kernels.calls
    for t, rids in enumerate([["r0", "r1", "r2"], ["r2", "r0"], ["r1"], ["r0", "r1", "r2"]]):
        check(h, h.step(rids, seed=t))
    # No Python ran in the forward: the rows came from the recorded kernels and the graph's coverage.
    assert h.python_forwards == before and h.kernels.calls == calls
    assert h.cap.stats["graph_replays"] == h.cap.stats["captured_steps"] == 4
    assert h.cap.stats["incomplete_steps"] == h.cap.stats["uncovered_replays"] == 0


@both
def test_eager_and_graph_steps_interleave(kind):
    """A batch without a graph runs eagerly and changes the QSA tile width; the next replay needs its own."""
    h = Harness(kind, sizes=(2, 1), max_rows=4)
    h.warm_up()
    for i in range(4):
        h.add(f"r{i}", 30 + 50 * i)
    for t, (rids, graph) in enumerate([(["r0", "r1", "r2", "r3"], True), (["r0", "r1"], True), (["r1", "r2", "r3"], False),
                                       (["r3"], True), (["r0", "r1"], False), (["r2", "r3"], True)]):
        check(h, h.step(rids, graph=graph, seed=t))
    assert h.cap.stats["graph_replays"] == 3 and h.cap.stats["captured_steps"] == 6


@both
def test_a_step_that_also_ran_python_attention_exports_nothing(kind):
    """An eager forward next to a replayed graph leaves two sets of rows in one workspace."""
    h = Harness(kind, sizes=(2, 1))
    h.warm_up()
    h.add("r0", 40)
    h.add("r1", 90)

    once = h.runner._model_forward
    h.runner._model_forward = lambda n: (h.forward(n), h.model(n))[1]
    h.cap.wrap_runner(h.runner)
    h.step(["r0", "r1"])
    h.cap.flush()
    assert not h.sink.rows and h.cap.stats["captured_steps"] == 0 and h.cap.stats["incomplete_steps"] == 1
    check(h, h.step(["r0", "r1"], forward=once, seed=1))


@both
def test_piecewise_and_uncaptured_modes_keep_the_python_path(kind):
    h = Harness(kind)
    h.add("r0", 50)
    with h.mode(Mode.PIECEWISE, 1):
        want = h.step(["r0"], graph=False)
    check(h, want)
    assert h.cap.stats["graph_replays"] == 0 and h.cap.stats["graphs_captured"] == 0


# ------------------------------------------------------------------ no evidence means no rows
@both
def test_graph_beyond_the_buffers_is_reported_uncovered(kind):
    h = Harness(kind, sizes=(8, 4), max_rows=8, lim=4)
    h.warm_up()
    assert h.cap.stats["graphs_uncovered"] == 1 and h.cap.stats["graphs_captured"] == 1
    for i in range(6):
        h.add(f"r{i}", 20 + i)
    h.step(["r0", "r1", "r2"])
    h.cap.flush()
    assert len(h.sink.rows) == 3
    h.step([f"r{i}" for i in range(6)])
    h.cap.flush()
    assert len(h.sink.rows) == 3 and h.cap.stats["skipped_steps"] == 1


def test_layer_that_cannot_be_observed_uncovers_the_whole_graph():
    h = Harness("dense")
    h.layers[1].module.impl.sliding_window = 64
    h.warm_up()
    h.add("r0", 50)
    h.step(["r0"])
    h.cap.flush()
    assert h.cap.stats["graphs_uncovered"] == 3 and h.cap.stats["uncovered_replays"] == 1
    assert h.cap.stats["incomplete_steps"] == 1 and not h.sink.rows


def test_short_key_length_is_never_baked_into_a_graph():
    h = Harness("dense")
    inner = h.forward

    def short(n):
        global MAX_LEN
        keep, MAX_LEN = MAX_LEN, 64
        try:
            return inner(n)
        finally:
            MAX_LEN = keep

    h.model.runnable = short
    h.warm_up()
    assert h.cap.stats["graphs_captured"] == 0 and h.cap.stats["graphs_uncovered"] == 3


@both
def test_failed_and_repeated_captures(kind):
    h = Harness(kind, sizes=(2,), max_rows=2)
    good = h.model.runnable

    def broken(n):
        good(n)
        raise MemoryError("pool")

    h.warm_up()
    h.add("r0", 50)
    check(h, h.step(["r0"]))
    # vLLM drops its graphs (sleep mode, new weights) and the next capture fails half way.
    h.model.concrete_cudagraph_entries.clear()
    h.model.runnable = broken
    with pytest.raises(MemoryError):
        h.warm_up()
    assert h.cap.graphs == {} and not h.cap.capturing_graph
    h.model.runnable = good
    h.warm_up()
    check(h, h.step(["r0"], seed=3))


@both
def test_capture_in_the_middle_of_serving_exports_nothing_for_that_step(kind):
    h = Harness(kind, sizes=(2,), max_rows=2)
    h.add("r0", 50)
    h.step(["r0"])              # first use of the descriptor: this live step is recorded
    h.cap.flush()
    assert not h.sink.rows and h.cap.stats["graphs_captured"] == 1
    check(h, h.step(["r0"], seed=1))


@both
def test_failed_forward_leaves_no_rows(kind):
    h = Harness(kind, sizes=(2,), max_rows=2)
    h.warm_up()
    h.add("r0", 50)

    def boom(n):
        raise RuntimeError("device lost")

    entry = h.model.concrete_cudagraph_entries["n2"]
    tape, entry.cudagraph = entry.cudagraph, NS(replay=lambda: boom(0))
    with pytest.raises(RuntimeError):
        h.step(["r0"])
    entry.cudagraph = tape
    h.cap.end_step()
    h.cap.flush()
    assert not h.sink.rows
    check(h, h.step(["r0"], seed=1))


# ------------------------------------------------------------------ asynchronous delivery
@both
def test_rows_that_land_late_keep_their_position(kind):
    Event.lag = 5
    h = Harness(kind)
    h.warm_up()
    h.add("a", 40)
    h.add("b", 90)
    want = {}
    for t in range(4):
        want.update(h.step(["a", "b"] if t % 2 else ["b", "a"], seed=t))
    assert len(h.sink.rows) < len(want)        # the engine is ahead of delivery
    check(h, want)
    assert {k for k in want} == {(r, p + t) for r, p in (("a", 40), ("b", 90)) for t in range(4)}


def test_full_ring_waits_instead_of_dropping():
    Event.lag = 10 ** 6
    h = Harness("dense", ring_slots=2)
    h.warm_up()
    h.add("a", 40)
    want = {}
    for t in range(6):
        want.update(h.step(["a"], seed=t))
    assert h.cap.ring.waits > 0 and h.cap.ring.dropped == 0
    check(h, want)


def test_rows_in_flight_when_a_request_ends_are_discarded():
    Event.lag = 10 ** 6
    h = Harness("dense")
    h.warm_up()
    h.add("a", 40)
    h.step(["a"])
    h.cap.retire("a")
    h.cap.flush()
    assert not h.sink.rows and h.sink.retired == ["a"]
    h.cap.admit("a")            # the same external ID starts again
    check(h, h.step(["a"], seed=1))


# ------------------------------------------------------------------ tensor parallelism
def _pair(kind, **kw):
    """Two ranks. Rank 1 runs its step first, so rank 0 can add what rank 1 contributed."""
    box = []
    ranks = [Harness(kind, tp=(2, 0), n_q=2 * N_Q, all_reduce=lambda t: t.add_(box.pop(0)), **kw),
             Harness(kind, tp=(2, 1), n_q=2 * N_Q, all_reduce=lambda t: box.append(t.clone()), sink=False, **kw)]
    for r in ranks:
        r.warm_up()
        r.add("a", 60)
        r.add("b", 33)
    return ranks


@both
def test_ranks_merge_in_one_reduce_without_reading_back(kind):
    main, other = _pair(kind)
    for t in range(3):
        w1 = other.step(["a", "b"], seed=t + 100)
        w0 = main.step(["a", "b"], seed=t)
        check(main, {k: (w0[k] + w1[k]) / 2 for k in w0})


@both
def test_one_uncovered_rank_suppresses_the_row(kind):
    main, other = _pair(kind)
    other.cap.graphs["n2"].committed = False
    for r in (other, main):
        r.step(["a", "b"])
    main.cap.flush()
    assert not main.sink.rows and main.cap.stats["partial_coverage_rows"] == 2
    assert other.cap.stats["incomplete_steps"] == 1


# ------------------------------------------------------------------ attach
def _runner(mode, **kw):
    split = kw.pop("split", lambda: True)
    return NS(compilation_config=NS(cudagraph_mode=mode, splitting_ops_contain_attention=split,
                                    cudagraph_capture_sizes=[1, 2, 4, 8], max_cudagraph_capture_size=8, **kw),
              scheduler_config=NS(max_num_seqs=6, async_scheduling=True))


def test_plain_full_mode_becomes_a_separate_decode_mode():
    for split, want in ((lambda: True, "FULL_AND_PIECEWISE"), (lambda: False, "FULL_DECODE_ONLY"), (None, "FULL_DECODE_ONLY")):
        r = _runner(Mode.FULL, split=split)
        assert P.graph_safe_mode(r) == want and r.compilation_config.cudagraph_mode.name == want
    for mode in (Mode.NONE, Mode.PIECEWISE, Mode.FULL_AND_PIECEWISE, Mode.FULL_DECODE_ONLY):
        r = _runner(mode)
        assert P.graph_safe_mode(r) == mode.name and r.compilation_config.cudagraph_mode is mode
    assert P.graph_safe_mode(NS()) == ""


def test_static_rows_cover_the_largest_graph(monkeypatch):
    monkeypatch.delenv("SAFESERVE_PAGEMASS_MAX_ROWS", raising=False)
    r = _runner(Mode.FULL_AND_PIECEWISE)
    assert P.capture_rows(r, "FULL_AND_PIECEWISE") == 8 and P.capture_rows(r, "PIECEWISE") == 6
    monkeypatch.setenv("SAFESERVE_PAGEMASS_MAX_ROWS", "7")
    assert P.capture_rows(r, "FULL_AND_PIECEWISE") == 7
    monkeypatch.setenv("SAFESERVE_PAGEMASS_MAX_ROWS", "2")      # never below the live batch bound
    assert P.capture_rows(r, "FULL_AND_PIECEWISE") == 6


@pytest.mark.parametrize("mode", [Mode.PIECEWISE, Mode.FULL_AND_PIECEWISE, Mode.FULL])
@pytest.mark.parametrize("wrapped", [True, False])
def test_attach_accepts_full_graphs_only_with_a_hooked_wrapper(monkeypatch, tmp_path, mode, wrapped):
    Attention = type("Attention", (), {})
    layer = Attention()
    layer.impl, layer.kv_cache = FlashAttentionImpl(N_Q), None
    model = NS(named_modules=lambda: [("l0", layer)])
    r = _runner(mode)
    r.model = CUDAGraphWrapper(model) if wrapped else model
    r.model_config = NS(hf_text_config=NS(num_attention_heads=N_Q, num_key_value_heads=N_KV), max_model_len=MAX_LEN,
                        get_head_size=lambda: HEAD)
    r.parallel_config, r.device, r._model_forward = NS(tensor_parallel_size=1), "cpu", lambda: None
    monkeypatch.setattr(P, "load_extension", lambda path: DenseExt())
    monkeypatch.setenv("SAFESERVE_PAGEMASS_EXT", "x.so")
    monkeypatch.setenv("SAFESERVE_SHM_ROOT", str(tmp_path / "shm"))
    for name in ("SAFESERVE_PAGEMASS_BACKEND", "SAFESERVE_PAGEMASS_HEAD_DIM", "SAFESERVE_PAGEMASS_LAYERS",
                 "SAFESERVE_PAGEMASS_MAX_ROWS"):
        monkeypatch.delenv(name, raising=False)
    if mode is not Mode.PIECEWISE and not wrapped:
        with pytest.raises(RuntimeError, match="FULL graph"):
            P.attach(r)
        return
    cap = P.attach(r)
    assert cap.max_rows == (6 if mode is Mode.PIECEWISE else 8) and r.compilation_config.cudagraph_mode is not Mode.FULL


# ------------------------------------------------------------------ the real vLLM wrapper
@pytest.fixture
def real_vllm():
    """vLLM's modules. Requested before ``cuda``, so its import sees an unpatched torch."""
    try:
        import vllm.compilation.cuda_graph as cg
        import vllm.forward_context as fc
        from vllm.config import CUDAGraphMode
    except Exception as exc:  # noqa: BLE001 - any broken or missing install skips this test
        pytest.skip(f"vllm is not importable: {type(exc).__name__}: {exc}")
    return cg, fc, CUDAGraphMode, sys.modules["vllm"]


def test_with_the_installed_vllm_wrapper(real_vllm, cuda, monkeypatch):
    """Same capture and replay through vLLM's own ``CUDAGraphWrapper``, with a tape as its CUDA graph."""
    cg, fc, CUDAGraphMode, package = real_vllm
    monkeypatch.setitem(sys.modules, "vllm", package)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", fc)
    ctx = NS(batch_descriptor=None, cudagraph_runtime_mode=CUDAGraphMode.NONE)
    monkeypatch.setattr(fc, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(cg, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(cg, "is_forward_context_available", lambda: True)
    for name, value in {"validate_cudagraph_capturing_enabled": lambda: None, "set_graph_pool_id": lambda p: None,
                        "current_stream": lambda: None, "weak_ref_tensors": lambda t: t,
                        "get_offloader": lambda: NS(sync_prev_onload=lambda: None, join_after_forward=lambda: None),
                        "current_platform": NS(get_global_graph_pool=lambda: 1)}.items():
        monkeypatch.setattr(cg, name, value)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Tape)
    monkeypatch.setattr(torch.cuda, "graph", lambda g, pool=None, stream=None: g)
    h = Harness("dense")
    wrapper = cg.CUDAGraphWrapper(h.forward, NS(compilation_config=NS()), CUDAGraphMode.FULL)
    h.model, h.runner.model = wrapper, wrapper
    h.runner._model_forward = lambda n: wrapper(n)
    assert h.cap.wrap_runner(h.runner) == 1

    @contextlib.contextmanager
    def mode(_, size):
        ctx.batch_descriptor, ctx.cudagraph_runtime_mode = f"n{size}", CUDAGraphMode.FULL
        try:
            yield
        finally:
            ctx.batch_descriptor, ctx.cudagraph_runtime_mode = None, CUDAGraphMode.NONE

    h.mode = mode
    h.warm_up()
    h.add("a", 40)
    h.add("b", 90)
    before = h.python_forwards
    for t in range(3):
        check(h, h.step(["a", "b"], seed=t))
    assert h.python_forwards == before and h.cap.stats["graph_replays"] == 3
    check(h, h.step(["a"], graph=False, seed=9))
