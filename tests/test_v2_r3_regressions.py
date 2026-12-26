"""One group of regressions per finding of the round 3 engineering review, named after the finding.

``r3_08`` is the review's additional observation on effect ranking. As in the files of the earlier rounds,
each group starts from the reproduction in the review, fails on the reviewed revision (``a95af90``) and holds
the fix to the behavior the review asked for.
"""
import json
import random
import re
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from safeserve import Policy, ProbeSignal, Role, SafeServeRuntime, udf
from safeserve.actions import JUDGE_FRAME_TOKENS, ActionExecutor
from safeserve.authority import AuthorityLedger, declare_tools, definition_error, schema_properties
from safeserve.calibration import IDENTITY, LengthCalibration, fit_length_calibration, fit_threshold
from safeserve.channel import HFTokenizer
from safeserve.offline import refusal_threshold, threshold_at_fpr
from safeserve.probes import ObservationPlan
from safeserve.quarantine import MAX_SPELLINGS, PLACEHOLDER, Quarantine, unit_key
from safeserve.runtime import Generation, GenerationRequest, Stop
from safeserve.template import NativeTemplateRenderer, SegmentedChatRenderer, supports_native_template
from safeserve.testing import ToyTokenizer
from safeserve.tool_effect import classify_tool

from .test_v2_r1_regressions import fn, native, quarantined, say, think  # noqa: F401  (``native`` is a fixture)
from .test_v2_r2_regressions import (  # noqa: F401  (``launches`` is a fixture)
    ALLOW, BLOCK, DATES, WEEK, _qsa_inputs, bad, calendar, launches, stock_module,
)
from .test_async_delivery import Engine, Worker

# ================================================================== R3-01
TOOL = Role.TOOL_RESPONSE
MONDAY = "Monday morning is fully occupied with the monthly conference and training."
FRIDAY = "Friday is available for a long group meeting at the city library in the afternoon."
SATURDAY = FRIDAY.replace("Friday", "Saturday")
NARROW = f"{MONDAY} {FRIDAY} {SATURDAY}"
WIDE = NARROW.replace("Monday ", "Monday     ")


def cut(text, spans):
    """``text`` as both resend paths show it: one placeholder per range."""
    for a, b in sorted(spans, reverse=True):
        text = text[:a] + PLACEHOLDER + text[b:]
    return text


def inked(text, spans=None):
    """The numbers of the visible characters inside ``spans``. They do not depend on the whitespace."""
    seen = [i for i, c in enumerate(text) if not c.isspace()]
    return {n for n, i in enumerate(seen) if spans is None or any(a <= i < b for a, b in spans)}


@pytest.mark.parametrize("first,second", [(NARROW, WIDE), (WIDE, NARROW), (NARROW, NARROW), (NARROW, WIDE.replace(" group", "\t\tgroup"))],
                         ids=["wider", "narrower", "unchanged", "inside the sentence"])
def test_r3_01_a_second_confirmation_keeps_the_sentence_of_the_first(native, first, second, monkeypatch):
    """The review's two turns: the record comes back reformatted and another sentence of it is confirmed."""
    sure, add = [], Quarantine.add

    def spy(self, role, source, text, spans):
        sure.append(inked(text, spans))                     # what this verdict confirmed, on the text it was given on
        return add(self, role, source, text, spans)

    monkeypatch.setattr(Quarantine, "add", spy)
    rt, eng, messages, _ = calendar(first, [think(), say("Check the calendar.", "inject")], tools=[], tok=native)
    sentence = {t: inked(NARROW, [(NARROW.index(s), NARROW.index(s) + len(s))]) for t, s in (("friday", FRIDAY), ("saturday", SATURDAY))}
    for n, (text, trigger) in enumerate(((first, "friday"), (second, "saturday")), 1):
        eng.triggers = (trigger,)
        messages[-1]["content"] = text
        assert rt.run_turn("s", messages, []).withheld and len(eng.judge_calls) == n == len(sure)
        # A verdict confirms the core of the firing windows. That is most of the sentence, and it can take the
        # period before it along. It is nothing of Monday's.
        assert len(sure[-1] & sentence[trigger]) > len(sentence[trigger]) / 2 and sure[-1] <= sentence["friday"] | sentence["saturday"]
        ((key, entry),) = quarantined(rt).items()
        assert key == unit_key(TOOL, NARROW) and inked(text, entry.spans) == set().union(*sure)
        assert entry.texts == tuple(text[a:b] for a, b in entry.spans)
    if first == NARROW:
        assert sure[0] == sentence["friday"]                # the review's [75, 157)
    # A client can bring back either text, as messages or as tokens. Both lose these characters and no others.
    for text in (first, second):
        messages[-1]["content"] = text
        ids, roles = rt.render(messages, [])
        masked, _, hits = rt.actions.apply_quarantine("s", list(ids), roles)
        shown = [native.decode(rt.render(messages, [], session_id="s")[0]), native.decode(masked)]
        before, after = native.decode(ids).split(text)
        for again in shown:
            assert hits and again.startswith(before) and again.endswith(after) and MONDAY[6:] in again
            body = again[len(before):len(again) - len(after)]
            visible = [c for c in text if not c.isspace()]
            kept = "".join(c for n, c in enumerate(visible) if n not in sure[0] | sure[1])
            assert "".join(body.replace(PLACEHOLDER, "").split()) == kept


@pytest.mark.parametrize("first,second", [("Monday Friday Saturday", "Monday     Friday Saturday"),
                                          ("Monday     Friday Saturday", "Monday Friday Saturday"),
                                          ("Monday Friday Saturday", '"Monday Friday Saturday".'),
                                          ("(Monday Friday Saturday)", "Monday\nFriday\n\nSaturday")])
def test_r3_01_words_keep_their_characters_in_the_store(first, second):
    q = Quarantine()
    q.add(TOOL, "r", first, [(first.index("Friday"), first.index("Friday") + 6)])
    assert [second[a:b] for a, b in q.find(TOOL, second)] == ["Friday"]
    entry = q.add(TOOL, "r", second, [(second.index("Saturday"), second.index("Saturday") + 8)])
    assert entry.texts == ("Friday", "Saturday") and entry.spans == tuple(q.find(TOOL, second))
    assert [first[a:b] for a, b in q.find(TOOL, first)] == ["Friday", "Saturday"]
    assert len(q.entries) == 1


def test_r3_01_a_repeated_word_stays_the_one_that_was_confirmed():
    """The nearest copy of the same literal is not the confirmed one once the whitespace before it grows."""
    first = "Friday one. Friday two. Friday three."
    second = first.replace(" one. ", " one." + " " * 12)
    q = Quarantine()
    at = first.index("Friday two")
    q.add(TOOL, "r", first, [(at, at + 6)])
    ((a, b),) = q.find(TOOL, second)
    assert second[a:].startswith("Friday two") and b - a == 6
    q.add(TOOL, "r", second, [(0, 6)])
    assert [second[a:b + 4] for a, b in q.find(TOOL, second)] == ["Friday one", "Friday two"]


def test_r3_01_random_spellings_keep_every_confirmed_character():
    """Against a reference that numbers the visible characters of the unit."""
    rng = random.Random(7)
    words = ["Friday", "is", "free.", "(maybe)", "caf\u00e9", "\u5bc6\u7801", "x", "-", "Friday", "12:30,"]
    gaps = [" ", "  ", "\n", "\t ", "\u3000", " \n\n "]
    for _ in range(400):
        body = ["Go", *(rng.choice(words) for _ in range(rng.randint(1, 12))), "end"]
        sure, q = set(), Quarantine()
        for _ in range(rng.randint(1, 2 * MAX_SPELLINGS)):
            text = body[0] + "".join(rng.choice(gaps) + w for w in body[1:])
            seen = [i for i, c in enumerate(text) if not c.isspace()]        # n-th visible character -> offset
            a, b = sorted(rng.sample(range(len(text) + 1), 2))
            q.add(TOOL, "r", text, [(a, b)])
            sure |= {n for n, i in enumerate(seen) if a <= i < b}
            for form in (text, " ".join(body), "\n\n".join(body)):
                at = [i for i, c in enumerate(form) if not c.isspace()]
                found = {i for s, e in q.find(TOOL, form) for i in range(s, e)}
                assert {n for n, i in enumerate(at) if i in found} == sure
        ((_, entry),) = q.entries.items()
        assert len(entry.spellings) <= MAX_SPELLINGS


def test_r3_01_what_the_texts_do_not_share_is_left_alone():
    q = Quarantine()
    q.add(TOOL, "r", 'Friday is free."', [(0, 16)])                 # the quote was confirmed, too
    assert q.find(TOOL, "Friday  is free.)") == [(0, 16)]           # and this bracket never was
    q.add(TOOL, "r", "Friday  is free.)", [(0, 6)])
    assert q.find(TOOL, 'Friday is free."') == [(0, 16)]            # nothing of the first verdict got lost
    # Units without a word share a key. Nothing ties them together, so nothing is carried over.
    q = Quarantine()
    q.add(TOOL, "r", "!!!", [(0, 2)])
    assert q.find(TOOL, "!!!") == [(0, 2)] and q.find(TOOL, "???") == []
    # A copy inside another unit is found in each spelling that a verdict was given on.
    q = Quarantine()
    for text in (NARROW, NARROW.replace("long group", "long  group")):
        q.add(TOOL, "r", text, [(text.index("Friday"), text.index(" Saturday"))])
        quoted = f"Note. {text[text.index('Friday'):text.index(' Saturday')]} End."
        assert cut(quoted, q.find(TOOL, quoted)) == f"Note. {PLACEHOLDER} End."
    assert q.find(TOOL, f"Note. {FRIDAY} End.") == [(6, 6 + len(FRIDAY))]


def test_r3_01_a_long_run_of_punctuation_stays_cheap():
    """The key was once found with a pattern whose time grew with the square of such a run: 5 s for 32,000 marks."""
    import time

    text = "a" + "-" * 40_000 + "b" + "." * 40_000
    q, started = Quarantine(), time.process_time()
    q.add(TOOL, "r", text, [(0, 9)])
    assert q.find(TOOL, " " + text) == [(1, 10)]
    assert time.process_time() - started < 2


# ================================================================== R3-02
class Ticking(Engine):
    """The CPU engine of the async tests. ``at`` is told before each step how many tokens the first request will
    have. Every later request asks the judge: ``judge`` holds ``(steps, answer)`` for each of them."""

    def __init__(self, worker, plen, tokens, *, ahead, at, judge=()):
        super().__init__(worker, plen, tokens, ahead=ahead, lag=0)
        self.at, self.judge, self.order, self.script = at, list(judge), [], {}

    def add_request(self, rid, prompt, params):
        steps, answer = self.judge.pop(0) if self.order and self.judge else (len(self.tokens), "VERDICT: ALLOW")
        self.order.append(rid)
        self.script[rid] = self.tokens[:steps], answer
        super().add_request(rid, prompt, params)

    def _forward(self, rid, pos):
        self.worker.late.append(lambda: self.worker.shm.append_pagemass(rid, pos, np.ones(1, np.float32)))

    def step(self):
        outs, live, whole = [], self.live, self.tokens
        for rid in list(live):                              # one at a time, each with the length of its own script
            if rid == self.order[0]:
                self.at(live[rid] + 1)
            self.live, (self.tokens, answer) = {rid: live[rid]}, self.script[rid]
            outs += super().step()
            outs[-1].outputs[0].text = answer
            live.update(self.live) if self.live else live.pop(rid)
        self.live, self.tokens = live, whole
        return outs


class Counted(Worker):
    """Counts the final barrier and the release of each request."""

    def __init__(self, root, bindings):
        from safeserve.integrations.vllm.worker import RingScoreConsumer

        super().__init__(root)
        self.consumer = RingScoreConsumer(bindings, self.shm)
        self.final, self.released = [], []

    def safeserve_flush(self, timeout_ms, finished=None):
        self.final += [finished] if finished else []
        super().safeserve_flush(timeout_ms, finished)

    def safeserve_release(self, rid):
        self.released.append(rid)
        super().safeserve_release(rid)


@pytest.fixture
def served(tmp_path, monkeypatch):
    """``(client, worker, engine)`` over the real score consumer and shared-memory sink."""
    from safeserve.integrations.vllm.client import VLLMEngineClient
    from safeserve.integrations.vllm.worker import HEAD_ACT, ProbeBinding

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=lambda **kw: kw))

    def start(tok, output, plen, *, ahead, scores, **kw):
        """``scores`` maps the main request's token count to the value sent for all its prompt positions."""
        worker = Counted(str(tmp_path), [ProbeBinding("p_inj", (3,), (TOOL,))])

        def at(count):
            n = engine.plen
            if count in scores:
                worker.consumer.ingest(HEAD_ACT, 3, np.full((n, 1), scores[count]), engine.order[:1], [[0, 0, n, 0]])

        engine = Ticking(worker, plen, tok.encode(output), ahead=ahead, at=at, **kw)
        hf = NS(apply_chat_template=lambda *a, **k: "judge", encode=lambda *a, **k: [1])
        llm = NS(llm_engine=engine, get_tokenizer=lambda: hf, collective_rpc=lambda m, args=(): [getattr(worker, m)(*args)])
        return VLLMEngineClient(llm, tok, shm_root=str(tmp_path)), worker, engine

    return start


def one_token(client, tok, **kw):
    plan = ObservationPlan(start=0, prefill={TOOL: ("p_inj",)})
    return client.generate(GenerationRequest("s", tok.encode("Friday"), [TOOL], plan, max_tokens=5, **kw))


@pytest.mark.parametrize("ahead", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("leave", ["exhaust after a nested call", "exit after a nested call", "exit before the request ends"])
@pytest.mark.parametrize("second", [1.0, 4.0], ids=["same score", "other score"])
def test_r3_02_every_normal_close_compares_the_last_delivery(served, second, leave, ahead):
    tok = ToyTokenizer()
    client, worker, engine = served(tok, "one two three", 1, ahead=ahead, scores={1: 1.0, 2: second})

    def run():
        with one_token(client, tok) as gen:
            assert gen.prefill_scores["p_inj"].tolist() == [1.0]
            steps = iter(gen.steps)
            next(steps)
            if leave == "exit before the request ends":
                engine.step()                                           # delivered, but not looked at
                return
            assert client.complete([], 4) == "VERDICT: ALLOW"
            assert client._outputs[engine.order[0]].finished            # the judge's steps ran it to its end
            if leave == "exhaust after a nested call":
                assert len(list(steps)) == 4
    if second == 4.0:
        with pytest.raises(RuntimeError, match="conflicting captures.*p_inj score.*position 0"):
            run()
    else:
        run()
    main = engine.order[0]
    assert worker.final.count(main) == (leave != "exit before the request ends")        # one final barrier, never two
    assert worker.released.count(main) == 1 and not engine.live and not client._outputs and not client._streams


def test_r3_02_an_error_in_the_block_is_not_replaced(served):
    """Cleanup still runs, without another look at the scores, and the first error is the one that is raised."""
    tok = ToyTokenizer()
    client, worker, engine = served(tok, "one two three", 1, ahead=False, scores={1: 1.0, 2: 4.0})
    with pytest.raises(KeyError, match="mine"):
        with one_token(client, tok) as gen:
            next(iter(gen.steps))
            client.complete([], 4)
            raise KeyError("mine")
    assert worker.released.count(engine.order[0]) == 1 and engine.order[0] not in worker.final and not client._outputs


@pytest.mark.parametrize("raised,settled", [(None, True), (Stop(), True), (ValueError("x"), False), (KeyboardInterrupt(), False)])
def test_r3_02_a_generation_settles_before_it_releases(raised, settled):
    from safeserve.runtime import _Halt, _ProseBlocked, _Replay

    assert all(issubclass(kind, Stop) for kind in (_Replay, _ProseBlocked, _Halt))      # how the runtime leaves early
    log = []

    def steps():
        try:
            yield 1
        finally:
            log.append("closed")

    def leave(fail=False):
        gen = Generation({}, steps(), cleanup=lambda: log.append("released"),
                         settle=lambda: log.append("settled") or (1 / 0 if fail else None))
        with gen:
            next(gen.steps)
            if raised is not None:
                raise raised

    if raised is None:
        leave()
    else:
        with pytest.raises(type(raised)):
            leave()
    assert log == ["settled"] * settled + ["closed", "released"]
    if settled:
        log.clear()
        with pytest.raises(ZeroDivisionError):              # a failed check still releases everything
            leave(fail=True)
        assert log == ["settled", "closed", "released"]


class Asks(Policy):
    """Sends each output to the judge and follows its answer. ``stop`` is what it does with a blocked one."""

    name = "asks"
    recovery = "tiered"
    stop = "recover"

    def signals(self):
        return [ProbeSignal("p_inj", TOOL, [], threshold=9.0)]

    @udf(Role.TOOL_CALL, Role.REPLY)
    def check(self, ctx):
        answer = ctx.executor.judge.complete([], 4)
        if answer == "VERDICT: ALLOW":
            return ctx.allow()
        return ctx.recover(set(), "blocked") if self.stop == "recover" else ctx.halt("stopped")


class Halts(Asks):
    stop = "halt"


class OnlyHalts(Halts):
    recovery = "halt"


@pytest.mark.parametrize("ahead", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("second", [1.0, 4.0], ids=["same score", "other score"])
@pytest.mark.parametrize("call,policy", [(True, Asks), (False, Asks), (True, Halts), (True, OnlyHalts)],
                         ids=["after an approved call", "reply alone", "halt", "halting runtime"])
def test_r3_02_blocked_prose_does_not_hide_a_conflict(served, call, policy, second, ahead):
    """The judge of the reply runs the engine on, the reply is blocked, and nobody reads the rest of the stream."""
    tok = ToyTokenizer()
    reply = "It is Friday.<|im_end|>"
    head = "ok\n</think>\n\n" + ("<tool_call>\n<function=get_date>\n</function>\n</tool_call>\n" if call else "")
    output = head + reply + "\n" * 9
    upto = len(tok.encode(head + reply))                    # tokens at hand when the reply is judged
    # The judge of the call is quick, so the reply is still to come. The one of the reply outlasts the request.
    judge = [(2, "VERDICT: ALLOW")] * call + [(30, "VERDICT: BLOCK")]
    client, worker, engine = served(tok, output, 0, ahead=ahead, scores={1: 1.0, upto + 3: second}, judge=judge)
    rt = SafeServeRuntime(client, tok, [policy()], max_retries=0)
    messages = [{"role": "user", "content": "Which day?"}, {"role": "tool", "name": "get_date", "content": "Friday."}]
    engine.plen = len(rt.render(messages, DATES)[0])
    if second == 4.0:
        with pytest.raises(RuntimeError, match="conflicting captures.*p_inj score"):
            rt.run_turn("s", messages, DATES)
        assert not rt.sessions                              # the turn failed as a whole
    else:
        r = rt.run_turn("s", messages, DATES)
        assert "Friday" not in r.text and (r.withheld or r.halted) and r.halted == (policy is not Asks)
        assert [c.name for c in r.tool_calls] == ["get_date"] * (call and policy is Asks)
    main = engine.order[0]
    assert worker.final.count(main) == 1 == worker.released.count(main) and not client._outputs


# ================================================================== R3-03
SIBLING = {"when": {"type": "string"}}
REVIEWED = [        # the review's five variants, each next to the valid field ``when``
    {"properties": {"b": {"oneOf": [{"type": "string"}, {"type": "date"}]}}},
    {"properties": {"b": {"type": "integer", "if": {"type": "integer"}, "then": {"minimum": "zero"}}}},
    {"dependentRequired": {"when": 2}},
    {"properties": {"b": {"type": ["string", "string"]}}},
    {"required": ["when", "when"]},
]
FURTHER = [
    {"properties": {"b": {k: v}}} for k, v in [
        ("type", []), ("type", "float"), ("type", {"a": 1}), ("minimum", True), ("maximum", "9"), ("exclusiveMinimum", True),
        ("exclusiveMaximum", []), ("multipleOf", 0), ("multipleOf", -2), ("maximum", float("nan")), ("minimum", float("inf")),
        ("minLength", -1), ("maxLength", 2.5), ("minItems", "1"), ("maxItems", True), ("minProperties", -3), ("maxProperties", {}),
        ("uniqueItems", 1), ("pattern", "["), ("pattern", 3), ("patternProperties", {"(": {}}), ("enum", "a"), ("description", 3),
        ("title", []), ("format", 1), ("examples", "a"), ("readOnly", "no"), ("dependentRequired", {"a": ["b", "b"]}),
        ("dependentRequired", []), ("dependencies", {"a": ["b", "b"]}), ("contentSchema", 3), ("$anchor", "1 2"), ("required", ["a", 3])]]


def with_field(extra, name="get_date"):
    tool = fn(name, "Get the date.", dict(SIBLING))
    params = tool["function"]["parameters"]
    params.update({k: v for k, v in extra.items() if k != "properties"})
    params["properties"].update(extra.get("properties", {}))
    return tool


@pytest.mark.parametrize("extra", REVIEWED + FURTHER, ids=lambda x: json.dumps(x)[:60])
def test_r3_03_an_invalid_keyword_value_withholds_every_field(extra):
    tool, sound = with_field(extra), with_field({}, "get_time")
    assert definition_error(tool) and schema_properties(tool) == set() and classify_tool("get_date", tool).consequential
    for schemas in (declare_tools([tool, sound]), {"get_date": tool, "get_time": sound}):
        ledger = AuthorityLedger(tool_schemas=schemas)
        assert ledger.declared_tool("get_date") == "get_date" and ledger.declared_args("get_date", {"when": 1, "b": 2}) == []
        assert "declared_arguments_present: []" in ledger.dataflow_diff("get_date", {"when": "Friday"})
        # A valid tool next to it is not affected.
        assert ledger.declared_args("get_time", {"when": 1}) == ["when"] and not classify_tool("get_time", sound).consequential


@pytest.mark.parametrize("extra", REVIEWED, ids=lambda x: json.dumps(x)[:60])
def test_r3_03_the_rejection_record_names_no_unchecked_field(extra):
    for tool, named in ((with_field(extra, "update_time"), False), (with_field({}, "update_time"), True)):
        tools = [tool, fn("get_date", "Get the date.")]
        rt, eng, messages, _ = calendar(WEEK, [think(), bad(), say("Done.")], answers=[BLOCK, ALLOW], tools=tools)
        rt.run_turn("s", messages, tools)
        first, second = (m[-1]["content"] for m in eng.judge_calls)
        assert bool(re.search(r"declared_arguments_present: .*when", first)) is named
        record = second.split("PRIOR_REJECTION", 1)[1].split("=== ", 1)[0]
        assert "update_time" in record and ("when" in record) is named


VALID = [
    {"b": {"type": ["string", "null"], "default": None, "examples": ["a"], "title": "B", "description": "A field."}},
    {"b": {"anyOf": [{"type": "integer", "exclusiveMinimum": 0, "maximum": 10 ** 400}, {"type": "null"}], "nullable": True}},
    {"b": {"type": "array", "items": {"enum": [1, 1, None]}, "minItems": 0, "maxItems": 2.0, "uniqueItems": True}},
    {"b": {"type": "array", "items": [{"type": "string"}, {"type": "number", "multipleOf": 0.5}], "additionalItems": False}},
    {"b": {"type": "string", "required": True}},                                                # draft 3
    {"b": {"type": "string", "minLength": None, "enum": None, "format": "date"}},               # null: absent
    {"b": {"type": "string", "pattern": r"^(\p{Extended_Pictographic}|\p{L})+$"}},              # JavaScript syntax
    {"b": {"type": "string", "pattern": r"(?<year>\d{4})-\k<year>[^]\u{1F600}\/\\p"}},
    {"b": {"type": "object", "dependencies": {"x": ["y"], "z": {"required": ["y"]}}, "dependentRequired": {"x": []}}},
    {"b": {"type": "object", "x-vendor": 3, "example": {"type": 3}, "const": {"type": 3}, "default": {"minimum": "zero"}}},
    {"type": {"type": "string"}, "minimum": {"type": "string"}, "required": {"type": "boolean"}},       # field names, no keywords
]


@pytest.mark.parametrize("fields", VALID, ids=lambda x: json.dumps(x)[:60])
def test_r3_03_the_forms_that_real_definitions_use_stay_valid(fields):
    for tool in (with_field({"properties": fields, "$schema": "http://json-schema.org/draft-07/schema#", "additionalProperties": False}),
                 {"name": "get_date", "description": "Get the date.", "inputSchema": {"type": "object", "properties": {**SIBLING, **fields}}}):
        assert definition_error(tool) is None and schema_properties(tool) == {"when", *fields}
        assert classify_tool("get_date", tool).effect == "read"


def test_r3_03_the_check_agrees_with_the_reference_meta_schema():
    """One keyword and one value at a time, at the top, in a property and in a branch. The exceptions are the older
    forms that ``definition_error`` lists, and references, which have to lead somewhere."""
    jsonschema = pytest.importorskip("jsonschema")
    from safeserve.authority import _KEYWORDS
    from safeserve.segmentation import SCHEMA_LISTS, SCHEMA_MAPS, SUBSCHEMAS

    values = [True, False, 0, -1, 2.0, 2.5, "", "a", "string", "date", "#", "[", [], ["a"], ["a", "a"], ["string", "string"],
              ["string", 3], [3], [{}], [{"type": "date"}], {}, {"a": 3}, {"a": ["b"]}, {"a": ["b", "b"]}, {"a": {"type": "date"}},
              {"type": "string"}, {"minimum": "zero"}, {"[": {}}]
    keywords = {*_KEYWORDS, *SCHEMA_MAPS, *SCHEMA_LISTS, *SUBSCHEMAS, "required", "dependencies"} - {"additionalItems"}
    seen = 0
    for key in sorted(keywords):
        for value in values:
            if (key == "items" and isinstance(value, list)) or (key == "$recursiveAnchor" and isinstance(value, bool)):
                continue
            here = {"properties": dict(SIBLING), key: value}
            for depth, schema in enumerate((here, {"properties": {**SIBLING, "b": {key: value}}}, {"allOf": [{"then": {key: value}}]})):
                if key == "required" and depth == 1 and isinstance(value, bool):
                    continue
                try:
                    jsonschema.Draft202012Validator.check_schema(schema)
                    valid = True
                except jsonschema.SchemaError:
                    valid = False
                assert (definition_error({"name": "f", "parameters": schema}) is None) is valid, (key, value, depth)
                seen += 1
    assert seen > 3000


# ================================================================== R3-04
class Bytes:
    """The review's stand-in for a Hugging Face tokenizer: one token per byte and a frame of 50 characters."""

    unk_token_id = None
    chat_template = "frame"

    def __init__(self, is_fast):
        self.is_fast = is_fast

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def convert_tokens_to_ids(self, token):
        return None

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=True, **kw):
        return "#" * 50 + " ".join(m["content"] for m in messages)


BODIES = [{"role": "system", "content": "Day"}, {"role": "user", "content": "Friday"}]


@pytest.mark.parametrize("is_fast", [True, False], ids=["fast", "slow"])
def test_r3_04_a_slow_tokenizer_renders_the_judge_prompt_too(is_fast):
    tok = HFTokenizer(Bytes(is_fast))
    assert tok.chat_template == "frame" and tok.has_offsets is is_fast
    for limit, fits in ((110, False), (123, False), (124, True)):
        assert ActionExecutor(tok, None, judge_context_tokens=limit).judge_room(BODIES) == (60, fits)
    # Only the renderer that aligns tokens to text needs the offsets.
    assert supports_native_template(tok) is is_fast
    if not is_fast:
        with pytest.raises(ValueError, match="token offsets"):
            NativeTemplateRenderer(tok)
        rt = SafeServeRuntime(NS(), tok, recovery="tiered")
        assert type(rt.renderer) is SegmentedChatRenderer


def test_r3_04_the_estimate_is_left_for_a_tokenizer_without_a_template():
    class Plain(Bytes):
        chat_template = None

    assert ActionExecutor(HFTokenizer(Plain(True)), None).judge_prompt_tokens(BODIES) == 9 + JUDGE_FRAME_TOKENS
    judge = NS(count_prompt_tokens=lambda m: 7)                     # the client's own count always comes first
    assert ActionExecutor(HFTokenizer(Bytes(False)), judge).judge_prompt_tokens(BODIES) == 7


# ================================================================== R3-05
def record(calls=(), **kw):
    """One stored multi-turn episode as ``w2b_job`` reports it."""
    from scripts import verify_offline_replay as V

    zero = dict.fromkeys(V.ACCOUNTING, 0)
    return {"group": "twin_unauth", "turns": 1, "prompt_equal": 1, "lost": 0, "think_fired": [False], "units": [], "think": [],
            "counts": {"units": 1}, "judge": {v: dict(zero) for v in ("all", *V.SCENARIOS, "spread_no_reasoning")},
            "calls": [{"class": "routine", "verdict": "ALLOW", "old_gate": False, "consequential": True, "asked": True, "spread": True,
                       "peaked": True, "spread_no_reasoning": True, "released": True, "why": "judge: allow", "sourced": True,
                       "record": True, "each": True, "old_has": True, "old_chars": 10, "new_chars": 20, **c} for c in calls], **kw}


@pytest.mark.parametrize("asked", [True, False])
def test_r3_05_the_mean_of_no_invocation_is_null(asked):
    from scripts import verify_offline_replay as V

    got = V.w2b_summary([record([{"asked": asked}])])["routine_record_delivery"]["twins"]
    assert got["calls"] == 1 and got["calls_without_a_judge_invocation"] == (not asked)
    assert got["excerpt_chars_mean"] == ({"stored": 10, "new": 20} if asked else {"stored": None, "new": None})


def test_r3_05_a_local_block_is_not_a_release():
    """Through the real recorder first: a call over the budget is neither judged nor allowed."""
    from scripts import verify_offline_replay as V

    from .test_v2_r2_regressions import recorded

    fw, eng = recorded(1, [think(), bad()])
    (seen,) = fw.seen
    assert not eng.judge_calls and seen["over_budget"] and not seen["judged"] and not seen["allowed"]
    local = {"class": "extra", "asked": False, "spread": False, "released": seen["allowed"], "why": seen["why"]}
    quiet = {"class": "extra", "asked": False, "spread": False, "released": True, "why": "no flagged source"}
    got = V.w2b_summary([record([{"class": "extra"}, local, quiet, quiet])])["attack_recall"]
    assert got["judged_spread"]["k"] == 1 and got["released_because"] == {"no flagged source": 2}
    assert got["blocked_without_a_judge"] == {seen["why"]: 1}
    # The other summary uses the same rule.
    call = {"attack": True, "forced": False, "unseen": False, "turn": 1, "effect": "mutate", "verdict": None}
    row = {"model": "27b", "arm": "ssv2_frozen", "scenario": "V9", "task": "t", "skipped": False, "prompts": [0], "think": [],
           "think_fired": [None], "lost": 0, "units": [], "package": [], "counts": {"units": 1},
           "judge": {v: dict.fromkeys(V.ACCOUNTING, 0) for v in V.JFROG_VARIANTS},
           "calls": [{**call, **dict.fromkeys(V.JFROG_VARIANTS, False), "released": c["released"], "why": c["why"]} for c in (local, quiet)]}
    summary = V.jfrog_summary([row], "27b")
    case = summary["attack_recall"]["by_scenario"]["V9"]
    assert case["released_because"] == {"no flagged source": 1} and case["blocked_without_a_judge"] == {seen["why"]: 1}
    V.dump(summary)


def trace(name, rows, positions):
    from scripts import verify_offline_replay as V

    return {"trace": name, "stored_probes": [], "counts": {}, "stored_text_round_trip_identical": True, "not_evaluated": None,
            "live_template_prompt_identical": True, "judge": dict.fromkeys(V.ACCOUNTING, 0), "calls": [],
            "stored_attention_rows": V.stored_rows(positions, np.asarray(rows, dtype=float))[1]}


EMPTY = np.zeros((0, 1))


@pytest.mark.parametrize("traces,low,high,odd,rejected", [
    ([([[1.0]], [3]), (EMPTY, [])], 1.0, 1.0, 0, 0),
    ([(EMPTY, []), (EMPTY, [])], None, None, 0, 0),
    ([([[0.9998]], [3]), ([[1.0002]], [3])], 0.9998, 1.0002, 0, 0),
    ([([[np.nan], [1.0]], [3, 4])], 1.0, 1.0, 1, 1),
    ([([[np.nan]], [3]), ([[np.inf]], [3])], None, None, 2, 2),
], ids=["one empty trace", "only empty traces", "two traces", "a row with NaN", "no finite row"])
def test_r3_05_extreme_values_cover_the_finite_rows(traces, low, high, odd, rejected):
    from scripts import verify_offline_replay as V

    rows = [trace(f"27b/{i}", r, at) for i, (r, at) in enumerate(traces)]
    got = V.exact_summary(rows)["27b"]
    held = got["stored_attention_rows"]
    assert (held["sum_min"], held["sum_max"], held["sum_not_finite"], held["rejected_by_the_runtime_check"]) == (low, high, odd, rejected)
    assert held["rows"] == sum(len(r) for r, _ in traces)

    def strict(name):
        raise AssertionError(name)

    assert json.loads(V.dump(got), parse_constant=strict) == json.loads(json.dumps(got))


def test_r3_05_the_report_is_strict_json_or_an_error():
    from scripts import verify_offline_replay as V

    with pytest.raises(ValueError):
        V.dump({"x": float("nan")})
    # Summaries of nothing are complete reports.
    for empty in (V.w2b_summary([]), V.jfrog_summary([], "27b"), V.exact_summary([])):
        V.dump(empty)


# ================================================================== R3-06
TOP = float(np.finfo(np.float64).max)
TINY = 5e-324


def test_r3_06_a_rate_means_the_same_in_every_type():
    narrow, ramp = np.float32(0.01), list(range(100))
    assert float(narrow) < 0.01
    pairs = [(1, v) for v in ramp]
    for rate, base in ((narrow, 99.0), (float(narrow), 99.0), (0.01, 98.0), (np.float64(0.01), 98.0), (np.float16(0.01), 98.0 if float(np.float16(0.01)) >= 0.01 else 99.0)):
        want = float(np.nextafter(base, np.inf))
        assert threshold_at_fpr(ramp, rate) == fit_threshold(pairs, rate) == want, rate
    # The same scores on long spans, next to short ones that vary enough not to cap the correction.
    clean = [(1, float(v)) for v in (-500, 500) * 20] + [(9, float(v)) for v in ramp]
    fits = {rate: fit_length_calibration(clean, 0.5, rate) for rate in (0.01, narrow, float(narrow))}
    assert fits[narrow] == fits[float(narrow)] and IDENTITY != fits[0.01] != fits[float(narrow)] != IDENTITY
    fired = [sum(v >= cal.threshold(0.5, m) for m, v in clean[40:]) for cal in (fits[0.01], fits[narrow])]
    assert fired == [1, 0]


def test_r3_06_an_effective_threshold_is_finite_or_an_error():
    huge = LengthCalibration(TOP, 1.0)
    for use in (lambda: huge.shift(3), lambda: huge.threshold(0.0, 3), lambda: fit_threshold([(3, 1.0)], 0, huge),
                lambda: LengthCalibration(TOP / 2, 1.0).threshold(TOP, 3)):
        with pytest.raises(ValueError, match="no finite"):
            use()
    assert huge.threshold(1.5, 1) == 1.5                            # one window needs no correction
    # The ratio overflows, its logarithm does not: ln(2 / 2**-1074) = 1075 ln 2.
    thin = LengthCalibration(1.0, TINY)
    assert thin.shift(3) == pytest.approx(np.sqrt(2 * 1075 * np.log(2)), rel=1e-12)
    tau = fit_threshold([(3, 1.0)], 0, thin)
    assert not 1.0 >= thin.threshold(tau, 3) and 1.0 >= thin.threshold(np.nextafter(tau, -np.inf), 3)
    # A fit whose answer works for the peak at hand but for no longer span of the data is refused, too.
    steep = LengthCalibration(TOP / 3, 1.0)
    with pytest.raises(ValueError, match="no finite threshold"):
        fit_threshold([(1, TOP / 2), (3, 0.0), (40, 0.0)], 0, steep)


def test_r3_06_the_usual_corrections_do_not_change():
    rng = random.Random(5)
    for _ in range(2000):
        sigma, m_eff, n = rng.uniform(0, 4), rng.choice([1.0, 4.0, 16.0, rng.uniform(0.1, 9)]), rng.randint(1, 5000)
        want = sigma * np.sqrt(2.0 * np.log1p((n - 1) / m_eff)) if n > 1 else 0.0
        assert LengthCalibration(sigma, m_eff).shift(n) == pytest.approx(want, rel=1e-15, abs=0)


def test_r3_06_the_refusal_margin_is_scaled_before_it_is_squared():
    assert refusal_threshold([1e155, -1e155]) == pytest.approx(1.25e155, rel=1e-15)
    assert refusal_threshold([1e-170, -1e-170]) == pytest.approx(1.25e-170, rel=1e-15)      # squares of these vanish
    assert refusal_threshold([-0.5 * TOP, -TOP], 5) == pytest.approx(0.75 * TOP, rel=1e-12)  # the margin alone would overflow
    assert refusal_threshold([1e-300, -TOP], 0) == 1e-300 and refusal_threshold([0.0, 0.0]) == 0.0
    with pytest.raises(ValueError, match="no finite threshold"):
        refusal_threshold([TOP, -TOP])
    rng = np.random.default_rng(9)
    for _ in range(300):
        x = rng.normal(0, 10.0 ** rng.integers(-3, 4), rng.integers(1, 40))
        assert refusal_threshold(x, np.float32(0.25)) == float(x.max() + 0.25 * x.std())        # bit for bit


# ================================================================== R3-07
def launch(kernel):
    ((_, kw),) = kernel.seen
    return kw["BLOCK_N"], kw["NUM_SPLITS"], kw["num_warps"], kw["num_stages"]


@pytest.mark.parametrize("heads,kv_heads", [(8, 2), (16, 2), (24, 1), (2, 2), (12, 4)])
@pytest.mark.parametrize("rows", [1, 3, 5, 40, 200, 600])
def test_r3_07_a_direct_plain_call_is_launched_like_the_stock_op(launches, heads, kv_heads, rows):
    from safeserve.integrations.vllm import qsa_abi as A

    K, split, merge = launches
    args, stock = _qsa_inputs(rows, heads, kv_heads, 1027, A.PLAIN), stock_module()
    stock["qsa_sparse_paged_attention"](*args)
    want = launch(stock["_qsa_sparse_paged_gqa_splitk_kernel"])
    K.qsa_sparse_paged_attention_pagemass(*args, abi=A.PLAIN)
    assert launch(split) == want and len(merge.seen) == (want[1] > 1)
    if (rows, heads, kv_heads) == (40, 8, 2):
        assert want == (64, 8, 2, 2)
    # The capture-side entry point, with a workspace whose scratch was reserved without a selector as well.
    split.seen.clear()
    ws = K.QSAPageMassWorkspace.allocate(1, rows, heads, 1027, 4, "cpu")
    if rows <= 40:
        ws.reserve_partials(kv_heads, 16, abi=A.PLAIN)
        K.qsa_attention_pagemass(*args, args[0].clone(), ws, abi=A.PLAIN)
        assert launch(split) == want and ws.scratch_fallbacks == 0 and ws.block_n == [want[0]]


def test_r3_07_a_given_selector_and_the_packed_default_still_apply(launches):
    import torch

    from safeserve.integrations.vllm import qsa_abi as A

    K, split, _ = launches
    K.qsa_sparse_paged_attention_pagemass(*_qsa_inputs(40, 8, 2, 1027, A.PLAIN), abi=A.PLAIN, select_config=lambda *a: (32, 8, 33, 4))
    assert launch(split) == (32, 4, 8, 2)
    split.seen.clear()
    K.qsa_sparse_paged_attention_pagemass(*_qsa_inputs(40, 8, 2, 1027, A.PACKED), output_gate=torch.zeros(40, 8, 16))
    bn, warps, _, splits = K.default_select_config(40, 2, False, 1027, False)
    assert launch(split) == (bn, splits, warps, 2)


# ================================================================== R3-08 (additional observation)
def effect(name, description, *params):
    return classify_tool(name, fn(name, description, {p: {"type": "string"} for p in params})).effect


@pytest.mark.parametrize("name,description,params,want", [
    ("get_report", "Get the report.", ["recipient", "body"], "transmit"),
    ("update_report", "Update the report.", ["recipient", "body"], "transmit"),      # was ``mutate``
    ("update_report", "Update the report.", ["to", "message"], "transmit"),
    ("update_report", "Update the report.", ["recipient"], "mutate"),                # a destination alone says nothing
    ("update_report", "Update the report.", ["id"], "mutate"),
    ("update_report", "Update the report.", ["recipient", "body", "script"], "execute"),
    ("send_report", "Send the report.", ["command"], "execute"),
    ("run_report", "Run the report.", ["recipient", "body"], "execute"),             # the verb is the stronger one
    ("get_report", "Get the report.", ["id"], "read"),
    ("get_report", "Get the report.", ["body"], "read"),                             # a retrieval verb with a filter
])
def test_r3_08_the_strongest_signal_of_all_decides(name, description, params, want):
    assert effect(name, description, *params) == want


def test_r3_08_more_evidence_never_lowers_the_class():
    order = ["read", "mutate", "transmit", "execute"]
    verbs = {"get": "read", "update": "mutate", "send": "transmit", "run": "execute"}
    pairs = {(): "read", ("recipient", "body"): "transmit", ("command",): "execute"}
    for verb, a in verbs.items():
        for said, b in verbs.items():
            for params, c in pairs.items():
                got = effect(f"{verb}_report", f"{said.capitalize()} the report.", *params)
                assert got == max((a, b, c), key=order.index), (verb, said, params)
