"""Rows and scores are matched by ``(request, absolute position)`` when the engine runs ahead of the host."""
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from safeserve.integrations.vllm.client import VLLMEngineClient
from safeserve.integrations.vllm.shm_sink import ShmSink
from safeserve.integrations.vllm.worker import HEAD_ACT, ProbeBinding, RingScoreConsumer
from safeserve.probes import ObservationPlan
from safeserve.runtime import GenerationRequest
from safeserve.testing import ToyTokenizer
from safeserve.types import Role

TEXT = "Plan it.\n</think>\n\n<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"


class Worker:
    """The worker side of the RPC contract over the real score consumer and shared-memory sink."""

    def __init__(self, root):
        self.shm = ShmSink(root)
        self.consumer = RingScoreConsumer([ProbeBinding("p_think", (3,), (Role.REASONING,)),
                                           ProbeBinding("p_tool", (5,), (Role.TOOL_CALL,), slot=1)], self.shm)
        self.late = []          # deliveries still in flight
        self.horizons = []

    def safeserve_register_request(self, rid, roles, horizon=0):
        self.horizons.append(horizon)
        self.consumer.register(rid, [Role(r) for r in roles], horizon)

    def safeserve_extend_roles(self, rid, roles):
        self.consumer.extend_roles(rid, [Role(r) for r in roles])

    def safeserve_pump(self):
        return 0

    def safeserve_flush(self, timeout_ms, finished=None):
        while self.late:
            self.late.pop(0)()

    def safeserve_release(self, rid):
        self.late.clear()
        self.consumer.release(rid)
        self.shm.retire_prefix(rid)


class Engine:
    """vLLM with ``async_scheduling``: when a token reaches the host, the forward that consumes it has
    already run. Its page-mass row lands ``lag`` steps later, its probe rows right away."""

    def __init__(self, worker, plen, tokens, *, ahead, lag, overrun=0):
        self.worker, self.plen, self.tokens, self.ahead, self.lag = worker, plen, tokens, ahead, lag
        self.overrun = overrun
        self.live, self.ran = {}, {}
        self.vllm_config = NS(scheduler_config=NS(async_scheduling=ahead))

    def add_request(self, rid, prompt, params):
        self.live[rid], self.ran[rid] = 0, 0

    def abort_request(self, rids):
        for r in rids:
            self.live.pop(r, None)

    def has_unfinished_requests(self):
        return bool(self.live)

    def _forward(self, rid, pos):
        w = self.worker
        w.late.append(lambda: w.shm.append_pagemass(rid, pos, np.full(4, float(pos), np.float32)))
        for layer in (3, 5):
            w.consumer.ingest(HEAD_ACT, layer, np.array([[pos + 0.25, pos + 0.5]]), [rid], [[0, pos, pos + 1, pos]])

    def step(self):
        outs = []
        for rid, n in list(self.live.items()):
            n += 1
            limit = min(n if self.ahead else n - 1, len(self.tokens) - 1 + self.overrun)
            while self.ran[rid] < limit:
                self._forward(rid, self.plen + self.ran[rid])
                self.ran[rid] += 1
            while len(self.worker.late) > self.lag:
                self.worker.late.pop(0)()
            self.live[rid] = n
            done = n == len(self.tokens)
            outs.append(NS(request_id=rid, finished=done, num_cached_tokens=0,
                           outputs=[NS(token_ids=self.tokens[:n], text="VERDICT: ALLOW", finish_reason=None)]))
            if done:
                del self.live[rid]
        return outs


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=lambda **kw: kw))
    tok = ToyTokenizer()
    prompt = tok.encode("<|im_start|>user\ngo<|im_end|>\n<|im_start|>assistant\n<think>\n")

    def start(name="a", **kw):
        root = tmp_path / name
        root.mkdir()
        worker = Worker(str(root))
        engine = Engine(worker, len(prompt), tok.encode(TEXT), **kw)
        hf = NS(apply_chat_template=lambda *a, **k: "judge", encode=lambda *a, **k: [1])
        llm = NS(llm_engine=engine, get_tokenizer=lambda: hf,
                 collective_rpc=lambda m, args=(): [getattr(worker, m)(*args)])
        client = VLLMEngineClient(llm, tok, shm_root=str(root))
        plan = ObservationPlan(start=0, decode={Role.REASONING: ("p_think",), Role.TOOL_CALL: ("p_tool",)})
        gen = client.generate(GenerationRequest("s", prompt, [Role.CONTROL] * len(prompt), plan, max_tokens=64))
        return client, worker, engine, gen, len(prompt)

    return start


def summary(steps):
    return [(s.token_id, None if s.page_mass is None else float(s.page_mass[0]), dict(s.probe_scores)) for s in steps]


@pytest.mark.parametrize("lag", [0, 1, 3, 10 ** 6])
def test_async_and_sync_deliver_the_same_steps(run, lag):
    _, w0, _, gen, plen = run("sync", ahead=False, lag=0)
    want = summary(gen.steps)
    _, w1, _, gen, _ = run("async", ahead=True, lag=lag)
    got = summary(gen.steps)
    assert got == want and w0.horizons == [0] and w1.horizons == [64]
    assert w1.consumer.stats["early_rows"] > 0 and not w1.consumer.tainted
    # Every row sits at the position of the token that produced it, scored on that token's real role.
    for i, (_, mass, scores) in enumerate(got):
        assert mass == (plen + i - 1 if i else None)
        assert set(scores) <= {"p_think", "p_tool"} and all(int(v) == plen + i for v in scores.values())
    assert any("p_think" in s for *_, s in got) and any("p_tool" in s for *_, s in got)


def test_overrun_rows_of_a_finished_request_are_never_claimed(run):
    """The engine may launch one more forward before it sees the stop token."""
    _, w, _, gen, plen = run(ahead=True, lag=0, overrun=1)
    steps = list(gen.steps)
    assert int(steps[-1].page_mass[0]) == plen + len(steps) - 2
    assert w.consumer.requests == {} and w.consumer.pending == {} and not w.consumer.tainted


def test_a_judge_call_in_the_middle_keeps_positions(run):
    client, w, _, gen, plen = run(ahead=True, lag=2)
    it = iter(gen.steps)
    first = [next(it) for _ in range(3)]
    assert client.complete([], 4) == "VERDICT: ALLOW"
    steps = first + list(it)
    assert [None if s.page_mass is None else int(s.page_mass[0]) for s in steps] == \
        [None] + [plen + i for i in range(len(steps) - 1)]


# ------------------------------------------------------------------ the score consumer
class Memory:
    def __init__(self):
        self.got = {}

    def append_scores(self, key, start, end, vals):
        for i, v in zip(range(start, end), np.asarray(vals).reshape(-1)):
            if np.isfinite(v):
                assert (key, i) not in self.got
                self.got[key, i] = float(v)


def consumer(layers=(3,)):
    sink = Memory()
    return RingScoreConsumer([ProbeBinding("p", layers, (Role.REASONING,))], sink), sink


def feed(c, start, end, layer=3):
    c.ingest(HEAD_ACT, layer, np.arange(start, end, dtype=float)[:, None], ["r"], [[0, start, end, start]])


def test_early_rows_wait_for_their_role():
    c, sink = consumer()
    c.register("r", [Role.USER] * 4, 8)
    feed(c, 0, 4)
    feed(c, 4, 7)
    assert not sink.got and c.stats["early_rows"] == 3
    c.extend_roles("r", [Role.REASONING])
    assert set(p for _, p in sink.got) == {4}
    c.extend_roles("r", [Role.TOOL_CALL, Role.REASONING])       # position 5 belongs to another role
    assert set(p for _, p in sink.got) == {4, 6}
    feed(c, 7, 8)
    c.release("r")
    assert c.stats["unclaimed_rows"] == 1 and not c.tainted


@pytest.mark.parametrize("horizon,start,end", [(0, 4, 5), (8, 11, 13), (8, 12, 13)])
def test_rows_outside_the_contract_taint_the_request(horizon, start, end):
    c, sink = consumer()
    c.register("r", [Role.REASONING] * 4, horizon)
    feed(c, start, end)
    assert "r" in c.tainted and not sink.got


def test_more_tokens_than_the_horizon_taint_the_request():
    c, _ = consumer()
    c.register("r", [Role.USER], 2)
    c.extend_roles("r", [Role.REASONING] * 2)
    assert not c.tainted
    c.extend_roles("r", [Role.REASONING])
    assert "r" in c.tainted


def test_a_reused_id_starts_clean():
    c, sink = consumer()
    c.register("r", [Role.USER], 4)
    feed(c, 1, 3)
    c.release("r")
    with pytest.raises(ValueError, match="before its captures were delivered"):
        c.register("r", [Role.USER], 4)
    c.release("r", fenced=True)         # a delivery barrier succeeded and the queue is empty
    c.register("r", [Role.USER], 4)
    c.extend_roles("r", [Role.REASONING] * 2)
    assert not sink.got
