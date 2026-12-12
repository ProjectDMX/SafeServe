import numpy as np

from safeserve import Role, SessionState, SignalCache
from safeserve.signal_cache import chain_hash, root_hash

from tests.conftest import onehot, role_map


def _tokens(n, base=0):
    return list(range(base, base + n))


def test_chained_hashes_are_prefix_aligned():
    cache = SignalCache(16)
    a = cache.block_hashes(_tokens(40))
    b = cache.block_hashes(_tokens(32) + [999] * 16)
    assert len(a) == 2 and a == b[:2]             # partial trailing block is never hashed
    assert b[2] != cache.block_hashes(_tokens(48))[2]
    assert a[0] == chain_hash(root_hash("default"), _tokens(16))
    assert SignalCache(16, namespace="other").block_hashes(_tokens(16)) != a[:1]


def test_lookup_returns_longest_cached_prefix():
    cache = SignalCache(16)
    ids = _tokens(64)
    roles = [Role.TOOL_RESPONSE] * 64
    scores = {"p_inj": np.arange(64, dtype=float)}
    cache.insert(ids, roles, scores)
    assert len(cache.lookup(ids)) == 4
    diverged = ids[:40] + [7] * 24
    hits = cache.lookup(diverged)
    assert len(hits) == 2
    np.testing.assert_array_equal(hits[1].token_scores["p_inj"], np.arange(16, 32))
    assert cache.summary()["blocks_hit"] == 6


def test_unscored_blocks_store_no_scores():
    cache = SignalCache(16)
    s = np.full(32, np.nan)
    s[20] = 1.0
    entries = cache.insert(_tokens(32), [Role.USER] * 32, {"p_inj": s})
    assert "p_inj" not in entries[0].token_scores and "p_inj" not in entries[1].token_scores


def test_sticky_tags_survive_reinsert_and_explicit_tag():
    cache = SignalCache(16)
    ids = _tokens(32)
    cache.insert(ids, [Role.TOOL_RESPONSE] * 32, {}, tags={1: {"injection"}})
    cache.insert(ids, [Role.TOOL_RESPONSE] * 32, {})           # re-insert without tags
    h0, h1 = cache.block_hashes(ids)
    assert cache.get(h1).tags == {"injection"}
    assert cache.tag(h0, "pii") and cache.get(h0).tags == {"pii"}
    assert not cache.tag("missing", "x")


def test_lru_eviction():
    cache = SignalCache(16, capacity=3)
    cache.insert(_tokens(32), [Role.USER] * 32, {})
    cache.insert(_tokens(32, 100), [Role.USER] * 32, {})
    assert len(cache) == 3 and cache.stats.evictions == 1
    assert len(cache.lookup(_tokens(32, 100))) == 2


def test_processor_restores_scores_and_skips_cached_prefix(processor):
    ids = list(range(64))
    rm = role_map((16, Role.USER), (48, Role.TOOL_RESPONSE))
    s1 = SessionState("a")
    plan = processor.begin_turn(s1, ids, rm)
    assert plan.start == 0 and Role.TOOL_RESPONSE in plan.prefill
    processor.ingest_prefill(s1, "p_inj", 0, np.linspace(-1, 1, 64))
    processor.commit(s1)

    s2 = SessionState("b")                                      # another session, same prefix
    plan2 = processor.begin_turn(s2, ids + [500] * 8, role_map((16, Role.USER), (56, Role.TOOL_RESPONSE)))
    assert plan2.start == 64 and s2.cached_blocks == 4
    np.testing.assert_allclose(s2.score_array("p_inj")[16:64], np.linspace(-1, 1, 64)[16:64])
    assert np.isnan(s2.score_array("p_inj")[:16]).all()       # role-scoped: USER tokens unscored


def test_truncation_drops_divergent_state(processor):
    s = SessionState("a")
    processor.begin_turn(s, list(range(48)), role_map((16, Role.USER), (32, Role.TOOL_RESPONSE)))
    processor.ingest_prefill(s, "p_inj", 0, np.ones(48))
    for _ in range(16):
        processor.ingest_decode(s, 1, Role.REASONING, onehot(3, {1: 1.0}))
    s.tags[3] = {"drift"}
    processor.begin_turn(s, list(range(40)) + [9] * 30, role_map((16, Role.USER), (54, Role.TOOL_RESPONSE)))
    assert not s.rows and not s.eff and 3 not in s.tags
    assert np.isnan(s.score_array("p_inj")[40:]).all()


def test_provenance_restored_across_sessions(processor):
    """Multi-hop provenance v_q of generated pages comes back from the cache in a new session."""
    s = SessionState("a")
    prompt = list(range(32))
    processor.begin_turn(s, prompt, role_map((16, Role.USER), (16, Role.TOOL_RESPONSE)))
    processor.ingest_prefill(s, "p_inj", 0, np.zeros(32))
    for _ in range(16):                                         # one reasoning page attending to page 1
        processor.ingest_decode(s, 7, Role.REASONING, onehot(3, {1: 0.8, 0: 0.2}))
    processor.commit(s)
    v = s.provenance(2)
    s2 = SessionState("b")
    rm = s.roles.copy()
    rm.append(16, Role.USER, "user")
    processor.begin_turn(s2, list(s.token_ids) + [3] * 16, rm)
    np.testing.assert_allclose(s2.provenance(2), v)


def test_probe_registered_later_rescores_cached_blocks(processor):
    ids = list(range(48))
    rm = role_map((16, Role.USER), (32, Role.TOOL_RESPONSE))
    s1 = SessionState("a")
    processor.begin_turn(s1, ids, rm)
    processor.ingest_prefill(s1, "p_inj", 0, np.zeros(48))
    processor.commit(s1)
    assert processor.begin_turn(SessionState("b"), ids, rm).start == 48
    from safeserve import ProbeSignal
    processor.registry.register(ProbeSignal("p_new", Role.TOOL_RESPONSE, [], threshold=0.0))
    plan = processor.begin_turn(SessionState("c"), ids, rm)
    assert plan.start == 16 and plan.prefill[Role.TOOL_RESPONSE] == ("p_inj", "p_new")
