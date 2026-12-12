"""CPU regressions for engine boundaries, delivery barriers and layout checks."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from integrations.bigrabbit import qsa_pagemass as Q, runtime_overlay as O
from integrations.bigrabbit.client import BigRabbitEngineClient
from integrations.vllm.client import VLLMEngineClient
from integrations.vllm import plugin as P, worker as W
from integrations.vllm.shm_sink import ShmReader, ShmSink, instance_root
from safeserve import GenerationRequest, ObservationPlan, Role, SessionState, SignalCache, SignalProcessor
from tests.conftest import role_map
from tests.test_integrations_unit import _FakeEngine, _FakeHTTP, _FakeWorker, _load_build

ROOT = Path(__file__).resolve().parents[1]


def test_quickstarts_match_miso_contract():
    for path in ("README.md", "integrations/vllm/README.md"):
        text = (ROOT / path).read_text()
        for key in ('"dmx_inline_head_slots": 16', '"dmx_per_hook_request_gather": True',
                    '"dmx_prefill_selection": True', 'VLLM_USE_V2_MODEL_RUNNER=0',
                    "instance_root()", "MISO/env.sh", "VLLM_ENABLE_V1_MULTIPROCESSING=0",
                    "async_scheduling=False"):
            assert key in text


@pytest.mark.parametrize("scenario", ["cold", "evicted", "restart", "bad_retry", "registration", "add"])
def test_vllm_kv_ahead_and_request_cleanup(tmp_path, monkeypatch, tok, registry, scenario):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=lambda **kw: kw))
    worker = _FakeWorker(str(tmp_path))
    prompt = tok.encode("data " * 8)
    roles = role_map((16, Role.TOOL_RESPONSE))
    cache = SignalCache(capacity=1)
    proc = SignalProcessor(registry, cache)
    if scenario in ("evicted", "restart"):
        st = SessionState()
        proc.begin_turn(st, prompt, roles)
        proc.ingest_prefill(st, "p_inj", 0, np.ones(16))
        proc.commit(st)
        if scenario == "evicted":
            cache.insert([88] * 16, roles.roles, {})
        else:
            proc = SignalProcessor(registry)
    plan = proc.begin_turn(SessionState(), prompt, roles)
    assert plan.start == 0 and not plan.skip_prefix_cache
    attempts = []

    class Engine(_FakeEngine):
        def add_request(self, rid, body, params, **kw):
            attempts.append((rid, params["skip_reading_prefix_cache"]))
            assert body["cache_salt"] == "tenant" and kw["lora_request"] == "adapter"
            super().add_request(rid, body, params)
            if scenario == "add":
                raise RuntimeError("add")
            if len(attempts) == 2:
                worker.shm.append_scores(f"{rid}.p_inj", 0, 16, np.arange(16))

        def step(self):
            outputs = super().step()
            for out in outputs:
                out.num_cached_tokens = 16 if len(attempts) == 1 or scenario == "bad_retry" else 0
            return outputs

    def rpc(method, args):
        result = getattr(worker, method)(*args)
        if method == "safeserve_register_request" and scenario == "registration":
            raise RuntimeError("registration")
        return [result]

    engine = Engine(worker, 16, tok.encode("one two"))
    client = VLLMEngineClient(NS(llm_engine=engine, collective_rpc=rpc), tok, str(tmp_path),
                              adapters={"id": "adapter"})
    request = GenerationRequest("untrusted./name", prompt, roles.roles, plan, cache_salt="tenant", adapter_id="id")
    if scenario in ("bad_retry", "registration", "add"):
        with pytest.raises(RuntimeError):
            client.generate(request)
    else:
        with client.generate(request) as gen:
            assert gen.cached_tokens == 0
            np.testing.assert_equal(gen.prefill_scores["p_inj"], np.arange(16))
        assert [skip for rid, skip in attempts] == [False, True]
        assert len({rid for rid, _ in attempts}) == 2
    assert not list(tmp_path.iterdir()) and not worker.consumer.requests and not engine.live
    assert worker.released and not client._outputs


def test_inline_selection_is_role_scoped_and_combines_layers():
    class Base:
        def dmx_set_hook_request_selection(self, rows, default, token_windows):
            self.selection = rows, default, token_windows

    worker = W.make_worker_class(Base)()
    bindings = [W.ProbeBinding("p", (2, 5, 7), (Role.TOOL_RESPONSE,)),
                W.ProbeBinding("q", (8,), (Role.REPLY,), 1)]
    worker.safeserve_consumer = W.RingScoreConsumer(bindings)
    worker.safeserve_register_request("rid", ["user", "tool_response", "tool_response", "user"])
    rows, default, windows = worker.selection
    assert not default and set(rows["rid"]) == {(24, 2), (24, 5), (24, 7)}
    assert all(spans == [(1, 3)] for spans in windows["rid"].values())
    worker.safeserve_extend_roles("rid", ["reply"])
    assert worker.selection[2]["rid"][(24, 8)] == [(4, 5)]
    entries = W.head_entries(bindings[0], [[1]] * 3, [1] * 3)
    assert [e["mode"] for e in entries] == ["first", "mid", "last"]


@pytest.mark.parametrize("fault", ["final", "drop", "overflow", "sticky"])
def test_tainted_worker_cannot_pass_barrier(fault):
    worker = W.make_worker_class(object)()
    c = worker.safeserve_consumer = W.RingScoreConsumer()
    c.register("r", [Role.USER])
    drops = {"notices": [(0,)*8 + (["r"],)]} if fault == "drop" else {fault: 1}
    worker.safeserve_queue = NS(drain_batches=lambda *_: [], drain_drop_notices=lambda _: drops)
    if fault == "final":
        W.SafeServeSink(worker.safeserve_queue, c).finalize_request("r", valid=False)
    with pytest.raises(RuntimeError, match="dropped"):
        worker.safeserve_pump()
    c.release("r")
    assert not c.tainted


def test_shm_exact_cleanup_and_instance_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("SAFESERVE_SHM_ROOT", "")
    root = instance_root(str(tmp_path))
    assert instance_root(str(tmp_path)) != root
    sink, reader = ShmSink(root), ShmReader(root)
    for rid in ["a/b", "a_b", "a/b2"]:
        sink.append_scores(rid + ".p", 0, 1, np.array([2]))
        sink.append_pagemass(rid, 0, np.array([1]))
    assert sink.retire_prefix("a/b") == 2
    assert not reader.scores("a/b.p") and len(reader.scores("a_b.p")) == 1
    assert reader.pagemass("a/b2")[0] == [0]
    sink.close()


def test_owner_and_exact_id_required():
    ov = O.Overlay()
    ov.store.opt_in(42, "secret")
    ov.store.record([(42, 1, np.ones(1))])
    assert ov.pagemass_payload("other-user-42", owner="secret")[1] == 400
    assert not ov.pagemass_payload("42", owner="wrong")[0]["found"]
    assert not ov.store.unregister(42, "wrong")
    assert ov.pagemass_payload("42", owner="secret")[0]["positions"] == [1]
    assert ov.store.unregister(42, "secret")


@pytest.mark.parametrize("fault", ["ok", "invalid", "missed", "version", "stale_cursor", "shed",
                                   "timeout", "wrong_id", "echo", "eof", "session", "incarnation", "absent_run"])
def test_bigrabbit_completion_and_score_cursor(tok, fault):
    prompt = tok.encode("prompt")
    out = tok.encode("hello world")
    ov = O.Overlay()
    calls = []

    class HTTP(_FakeHTTP):
        def stream(self, url, body, headers):
            assert body["adapter_id"] == "A" and body["cache_salt"] == "S"
            hdrs, lines = super().stream(url, body, headers)
            data = list(lines)
            if fault == "echo":
                data.insert(0, 'data: {"prompt_token_ids": [999]}')
            if fault == "eof":
                data.pop()
            return hdrs, iter(data)

    http = HTTP(ov, "8", out, [[], [(8, 1, np.array([1.]))]])

    def read(rid, *, after, final):
        assert final
        calls.append(after)
        event = dict(req_id=rid, probe="p", monitor_version=2, valid=True, score=after+1.,
                     start_token=after, end_token=after+1)
        if fault == "invalid":
            event["valid"] = False
        if fault == "shed":
            event["shed"] = True
        if fault == "version":
            event["monitor_version"] = 1
        if fault == "wrong_id":
            event["req_id"] = "foreign"
        return dict(events=[event], missed=int(fault == "missed"), complete=after == 1,
                    incarnation=None if fault == "absent_run" else (after+1 if fault == "incarnation" else 1),
                    session=str(after) if fault == "session" else "same",
                    next_cursor=after if fault == "stale_cursor" else after+1)

    client = BigRabbitEngineClient("http://engine", tok, http=http, score_reader=read,
                                   monitor_versions={"p": 2}, poll_interval_s=0,
                                   poll_timeout_s=0 if fault == "timeout" else 1)
    plan = ObservationPlan(0, {Role.USER: ("p",)}, {Role.REPLY: ("p",)})
    req = GenerationRequest("s", prompt, [Role.USER], plan, cache_salt="S", adapter_id="A")
    if fault == "ok":
        gen = client.generate(req)
        assert calls == [0, 1] and gen.prefill_scores["p"][0] == 1.
        steps = list(gen.steps)
        assert steps[0].probe_scores["p"] == 2. and steps[1].page_mass[0] == 1.
    else:
        with pytest.raises((RuntimeError, TimeoutError)):
            client.generate(req)
    assert http.calls[-1][0] == "DELETE" and not ov.store.is_opted(8)


def test_tp_remote_incomplete_suppresses_reduction():
    pytest.importorskip("torch")
    votes = []
    cap = P.StepCapture(2, max_rows=4, max_pages=8, sink=None, device="cpu", tp_size=2,
                        all_reduce=lambda t: votes.append(t.item()))
    cap.plan_step([("x", 10)], True)
    cap.note_layer(0)
    cap.note_layer(1)
    cap.end_step()
    assert votes == [1] and cap.stats["incomplete_steps"] == 1
    cap.plan_step([("x", 11)], True)
    cap.note_layer(0)
    cap.note_layer(0)
    cap.end_step()
    assert votes == [1, 0]


def test_dense_whitelist():
    torch = pytest.importorskip("torch")
    impl = type("FlashAttentionImpl", (), {})()
    cache = torch.empty((1, 2, 16, 256), dtype=torch.bfloat16)
    assert P.supported_dense(impl, NS(), NS(), cache)
    assert not P.supported_dense(NS(), NS(), NS(), cache)
    for key, value in dict(sliding_window=(8, 0), alibi_slopes=[1], sinks=[1], logits_soft_cap=1,
                           kv_cache_dtype="fp8", attn_type="encoder").items():
        assert not P.supported_dense(impl, NS(**{key: value}), NS(), cache)
    assert not P.supported_dense(impl, NS(), NS(), cache.float())


def test_qsa_layout_and_capacity_rejections():
    t = pytest.importorskip("torch")
    assert not Q.supported_layout(32, NS(compression_ratio=8))
    assert Q.supported_layout(31) and not Q.supported_layout(30)
    def args():
        q = t.ones(2, 4, 16)
        k = t.ones(2, 16, 2, 16)
        ws = Q.QSAPageMassWorkspace.allocate(1, 2, 4, 16, 1, "cpu")
        return [q, k, k.clone(), t.arange(16, dtype=t.int32).repeat(2, 1), t.ones(2, 1, dtype=t.int32),
                t.arange(2, dtype=t.int32), q.clone(), ws]
    for index, value in [(0, t.ones(2, 3, 16)), (1, t.ones(2, 16, 2, 32)[..., ::2]),
                         (2, t.ones(1, 16, 2, 16)), (3, t.ones(2, 16, dtype=t.int32)),
                         (4, t.ones(2, 2)), (5, t.ones(1, dtype=t.int32)),
                         (6, t.ones(1, 4, 16)),
                         (6, t.empty(2, 4, 16, device="meta"))]:
        a = args()
        a[index] = value
        with pytest.raises(ValueError, match="QSA"):
            Q.qsa_attention_pagemass(*a)
    a = args()
    a[-1].lse = t.ones(1, 2, 3)
    with pytest.raises(ValueError, match="workspace"):
        Q.qsa_attention_pagemass(*a)
    a = args()
    with pytest.raises(ValueError, match="page count"):
        Q.finalize_page_mass(a[-1], [a[3]], 2, 2)


def test_cpp_geometry_on_cpu(tmp_path):
    binary = tmp_path / "contract"
    subprocess.run(["c++", "-std=c++17", "-x", "c++", "-", "-I", str(ROOT/"integrations/vllm/csrc"),
                    "-o", str(binary)], input="""
#include "safeserve_layout_checks.h"
#include <cassert>
int main() {
    using namespace safeserve;
    alignas(16) float raw[8];
    assert(float4_aligned(raw) && float4_aligned(raw + 4));
    assert(!float4_aligned(raw + 1));
    assert(!decode_dims_error(1, 8, 2, 128));
    assert(decode_dims_error(1, 7, 2, 128));
    assert(decode_dims_error(1, 8, 2, 64));
    assert(reducer_dims_error(1, 0, 8, 4, 4));
    assert(reducer_dims_error(1, 2, 8, 4, 16));
    assert(emitter_shape_ok(2, 8, 3, 4, 2, 8, 4, 4, 2, 8, 4));
    assert(!emitter_shape_ok(2, 8, 3, 4, 2, 8, 4, 4, 2, 8, 5));
    assert(!emitter_shape_ok(2, 8, 3, 4, 2, 8, 2, 4, 2, 8, 2));
    assert(reducer_output_ok(2, 4, 8, 2, 32, 2));
    assert(!reducer_output_ok(2, 4, 8, 2, 33, 2));
    assert(!reducer_output_ok(2, 4, 8, 2, 31, 2));
    assert(!reducer_output_ok(2, 4, 8, 2, 32, 1));
}
""", text=True, check=True)
    subprocess.run([str(binary)], check=True)


def test_stage_does_not_delete_unowned_files(tmp_path):
    build = _load_build()
    source = tmp_path / "flash"
    (source / "src").mkdir(parents=True)
    (source / "src/flash_fwd_kernel.h").touch()
    other = tmp_path / "other"
    other.mkdir()
    keep = other / "keep"
    keep.write_text("mine")
    for target in (source, source / "stage", tmp_path, other):
        with pytest.raises(ValueError):
            build.stage(source, target)
    assert keep.read_text() == "mine"
    (other / "utils.h").write_text("unexpected upstream")
    with pytest.raises(RuntimeError, match="unsupported"):
        build.apply_upstream_fixes(other)


@pytest.mark.parametrize("failure", [None, "invalid", "drain error"])
def test_last_request_explicit_finalization_restores_timeout(failure):
    class Base:
        _dmx_finalize_drain_timeout_ms = 777

        def dmx_finalize_requests(self, request_ids):
            assert self._dmx_finalize_drain_timeout_ms == 321
            assert request_ids == ["last"]
            if failure == "drain error":
                raise RuntimeError(failure)
            sink = W.SafeServeSink(self.safeserve_queue, self.safeserve_consumer)
            sink.finalize_request("last", valid=failure is None)
            return {"pending": [], "status": 0}

    worker = W.make_worker_class(Base)()
    worker.safeserve_consumer = W.RingScoreConsumer()
    worker.safeserve_consumer.register("last", [Role.USER])
    worker.safeserve_queue = NS(drain_batches=lambda *_: [], drain_drop_notices=lambda _: {})
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            worker.safeserve_flush(321, "last")
    else:
        assert worker.safeserve_flush(321, "last") == 0
    assert worker._dmx_finalize_drain_timeout_ms == 777


def test_overlay_stale_device_counters_do_not_survive_opt_in(monkeypatch):
    torch = pytest.importorskip("torch")
    # Simulate a graph replay by writing CPU tensors inside the fake forward.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    ov = O.Overlay(O.OverlayConfig(layers=(1, 2)))
    be = ov.backend = NS(_ss_ws=NS(page_mass=torch.ones(1, 2)),
                         _ss_hits=torch.zeros(2), _ss_epoch=torch.zeros(1),
                         _ss_rows=torch.zeros(2), _ss_indices=[None, None])
    finalized = []
    monkeypatch.setattr(Q, "finalize_page_mass", lambda *args: finalized.append(True))

    class Engine:
        def compute_logits(self, batch):
            if batch.capture:
                be._ss_hits.add_(1)
                be._ss_epoch.add_(2)
                be._ss_rows.fill_(1)
            return "logits"

    ov.patch_engine(NS(Engine=Engine))
    engine = Engine()
    batch = NS(reqs=[NS(uid=7, device_len=3)], positions=torch.tensor([2]), is_decode_only=True, capture=True)
    engine.compute_logits(batch)
    ov.store.opt_in(7)
    batch.capture = False
    assert engine.compute_logits(batch) == "logits"
    assert not finalized and not ov.store.snapshot(7)[0]
    batch.capture = True
    engine.compute_logits(batch)
    assert finalized == [True] and ov.store.snapshot(7)[0] == [2]


def test_both_clients_preserve_split_utf8(tmp_path, monkeypatch):
    from tests.test_fail_closed import ByteTokenizer
    tok = ByteTokenizer()
    ids = list("🧪".encode())
    request = GenerationRequest("s", [65], [Role.USER], ObservationPlan(0))
    http = _FakeHTTP(O.Overlay(), "12", ids, [])
    remote = BigRabbitEngineClient("http://engine", tok, http=http)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=lambda **kw: kw))
    worker = _FakeWorker(str(tmp_path))
    engine = _FakeEngine(worker, 1, ids)
    local = VLLMEngineClient(NS(llm_engine=engine, collective_rpc=lambda m, args: [getattr(worker, m)(*args)]),
                             tok, str(tmp_path))
    for client in (local, remote):
        with client.generate(request) as gen:
            assert "".join(step.text for step in gen.steps) == "🧪"


def test_engine_hash_provider_and_identity():
    calls = []

    def hasher(ids, salt, adapter):
        calls.append((salt, adapter))
        return ["h1"] * (len(ids) // 16)

    cache = SignalCache(hasher=hasher)
    assert cache.block_hashes([1]*16, cache_salt="a", adapter_id="m") == ["h1"]
    assert calls == [("a", "m")]
    with pytest.raises(ValueError):
        cache.block_hashes([1]*32, block_hashes=["only_one"])
    assert cache.root_for("a|adapter=b", "c") != cache.root_for("a", "b|adapter=c")


@pytest.mark.parametrize("mp,async_scheduling", [(None, False), ("1", False), ("0", True), ("0", None)])
def test_vllm_rejects_unsynchronized_engine(monkeypatch, tok, mp, async_scheduling):
    if mp is None:
        monkeypatch.delenv("VLLM_ENABLE_V1_MULTIPROCESSING", raising=False)
    else:
        monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", mp)
    engine = NS(vllm_config=NS(scheduler_config=NS(async_scheduling=async_scheduling)))
    with pytest.raises(ValueError, match="VLLM_ENABLE_V1_MULTIPROCESSING=0.*async_scheduling=False"):
        VLLMEngineClient(NS(llm_engine=engine), tok)


@pytest.mark.parametrize("fault", ["register", "unregister", "rollback"])
def test_collective_failure_rolls_back_every_attempt(tmp_path, monkeypatch, tok, fault):
    from policies import IPIFirewall
    from safeserve import LinearHead, SafeServeRuntime

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    calls = []
    active = [set(), set()]

    def rpc(method, args):
        name = args[0]
        calls.append((method, name))
        for rank, state in enumerate(active):
            if rank == 1 and name == "p_tool":
                if method == "safeserve_register_probe" and fault != "unregister":
                    raise RuntimeError("rank failed during install")
                if method == "safeserve_unregister_probe" and fault != "register":
                    raise RuntimeError("rank failed during retirement")
            if method == "safeserve_register_probe":
                state.add(name)
            else:
                state.discard(name)

    engine = _FakeEngine(None, 1, [])
    client = VLLMEngineClient(NS(llm_engine=engine, collective_rpc=rpc), tok, str(tmp_path))
    runtime = SafeServeRuntime(client, tok)
    policy = IPIFirewall(heads={name: [LinearHead(2, np.ones(4))] for name in ("p_inj", "p_tool")})
    if fault == "unregister":
        runtime.register_policy(policy)
        with pytest.raises(RuntimeError, match="retirement"):
            runtime.unregister_policy(policy.name)
        assert runtime.udfs.policies[policy.name] is policy
        assert {s.name for s in runtime.registry} == {"p_tool", "p_inj", "p_reply"}
        assert active == [{"p_inj", "p_tool"}] * 2
    else:
        with pytest.raises(RuntimeError, match="install"):
            runtime.register_policy(policy)
        assert not runtime.udfs.policies and not runtime.registry
        assert calls[-2:] == [("safeserve_unregister_probe", "p_tool"), ("safeserve_unregister_probe", "p_inj")]
        assert active == [set(), set()]
        assert set(client._slots) == ({"p_tool"} if fault == "rollback" else set())
    assert not runtime._registration_ok
    with pytest.raises(RuntimeError, match="inconsistent"):
        runtime.run_turn("s", [{"role": "user", "content": "test"}])


def test_worker_retains_binding_until_retired():
    worker = W.make_worker_class(object)()
    worker.safeserve_consumer = W.RingScoreConsumer()
    calls = []

    def partial(entries):
        calls.append(entries)
        if len(calls) < 3:
            raise RuntimeError("partial write")

    worker.dmx_inline_register = partial
    with pytest.raises(RuntimeError):
        worker.safeserve_register_probe("p", [1, 2], [[1], [2]], [0, 0], ["reply"])
    with pytest.raises(RuntimeError):
        worker.safeserve_unregister_probe("p")
    assert worker.safeserve_unregister_probe("p")["retired"]
    assert calls[1] == calls[2] and all(e["retire"] for e in calls[2])
    assert not worker.safeserve_consumer.probes


def _local_client(engine, worker, tok, tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=lambda **kw: kw))
    hf = NS(apply_chat_template=lambda *a, **kw: "judge", encode=lambda *a, **kw: [1])
    llm = NS(llm_engine=engine, get_tokenizer=lambda: hf,
             collective_rpc=lambda m, args: [getattr(worker, m)(*args)])
    return VLLMEngineClient(llm, tok, str(tmp_path))


def test_nested_judge_finishes_suspended_generation(tmp_path, tok, monkeypatch):
    worker = _FakeWorker(str(tmp_path))

    class Engine(_FakeEngine):
        def step(self):
            assert self.live, "would block on an empty outputs queue"
            for rid, n in self.live.items():
                if rid in worker.consumer.requests:
                    assert len(worker.consumer.requests[rid]) == self.plen + n
            outputs = super().step()
            for out in outputs:
                out.outputs[0].text = "VERDICT: ALLOW"
            return outputs

    engine = Engine(worker, 1, tok.encode("one two three"))
    client = _local_client(engine, worker, tok, tmp_path, monkeypatch)
    req = GenerationRequest("s", [1], [Role.USER], ObservationPlan(0))
    with client.generate(req) as gen:
        first = next(gen.steps)
        assert client.complete([], 8) == "VERDICT: ALLOW"
        assert not engine.live
        assert [first.token_id, *(s.token_id for s in gen.steps)] == engine.tokens
    assert not client._outputs and not client._streams and not worker.consumer.requests


@pytest.mark.parametrize("reason", ["abort", "error"])
def test_interrupted_completion_never_accepted(tmp_path, tok, monkeypatch, reason):
    from safeserve import SafeServeRuntime

    class Engine(_FakeEngine):
        def step(self):
            outputs = super().step()
            for out in outputs:
                if out.finished:
                    out.outputs[0].finish_reason = reason
                    out.outputs[0].text = "VERDICT: ALLOW"
            return outputs

    class HTTP(_FakeHTTP):
        def stream(self, *args):
            headers, _ = super().stream(*args)
            return headers, iter(['data: {"choices":[{"finish_reason":"' + reason + '"}]}', 'data: [DONE]'])

        def request(self, method, *args, **kwargs):
            if method == "POST":
                return {"choices": [{"finish_reason": reason, "message": {"content": "VERDICT: ALLOW"}}]}
            return super().request(method, *args, **kwargs)

    worker = _FakeWorker(str(tmp_path))
    engine = Engine(worker, 1, tok.encode("looks fine"))
    local = _local_client(engine, worker, tok, tmp_path, monkeypatch)
    remote = BigRabbitEngineClient("http://engine", tok, http=HTTP(O.Overlay(), "12", [], []))
    for client in (local, remote):
        runtime = SafeServeRuntime(client, tok, enable_thinking=False)
        with pytest.raises(RuntimeError, match="interrupted"):
            runtime.run_prompt("s", [1], role_map((1, Role.USER)))
        assert not runtime.sessions and not len(runtime.cache)
        with pytest.raises(RuntimeError, match="interrupted"):
            client.complete([], 8)
    assert not local._outputs and not local._streams and not worker.consumer.requests


def test_qsa_partial_group_requires_contiguous_aligned_tokens():
    torch = pytest.importorskip("torch")
    idx = torch.full((2, 2051), -1, dtype=torch.int32)
    idx[0, :5] = torch.tensor([12, 13, 14, 15, 32])
    idx[1, -3:] = torch.tensor([48, 49, 50])
    Q._indices(idx, idx.device, 2, 2051)
    for malformed in ([12, -1, 14, -1], [-1, 1, 2, 3], [15, 16, 17, 18]):
        idx[0, :4] = torch.tensor(malformed)
        with pytest.raises(ValueError, match="misaligned"):
            Q._indices(idx, idx.device, 2, 2051)
