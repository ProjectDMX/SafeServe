"""One group of regressions per finding of the round 2 engineering review, named after the finding.

As in the round 1 file, each starts from the reproduction in the review, fails on the reviewed revision
(``c72c86d``) and holds the fix to the behavior the review asked for.
"""
import ast
import inspect
import json
import random
import re
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from safeserve import SAFE_REFUSAL, ProbeSignal, Role, RoleMap, RustTokenizer, SafeServeRuntime, Span
from safeserve.actions import GAP, ActionExecutor, _cost, _inert
from safeserve.authority import AuthorityLedger, declare_tools, definition_error, schema_properties
from safeserve.calibration import LengthCalibration, fit_threshold
from safeserve.heads import ServedModel, checkpoint_name, load_head_set
from safeserve.offline import refusal_threshold, threshold_at_fpr
from safeserve.policies import IPIFirewall, IPIFirewallConfig
from safeserve.probes import ObservationPlan
from safeserve.quarantine import PLACEHOLDER, unit_key
from safeserve.segmentation import external_blocks
from safeserve.signal_processor import FlaggedPages
from safeserve.testing import Segment, SimulatedEngine, ToyTokenizer, keyword_judge
from safeserve.tool_effect import classify_tool
from safeserve.types import Candidate, SinkType

from .test_v2_r1_regressions import (  # noqa: F401  (``native`` and ``graphs`` are fixtures)
    MAIL, TOOLS, TRIGGER, Lossy, call, chat, fn, leak, native, pay, quarantined, runtime, say, session,
    stock_source, think,
)
from .test_async_delivery import Engine, Worker

GOAL = "Check the calendar, please."


def calendar(content, segments, *, answers=None, tools=TOOLS, cfg=None, tok=None, engine=SimulatedEngine, **kw):
    """The review's calendar fixture: the prefill probe fires on the sentence about Friday. ``answers`` are
    the judge's verdicts in order (default: block everything)."""
    tok, left = tok or ToyTokenizer(), iter(answers or ())
    judge = (lambda m: f"VERDICT: {next(left)}") if answers is not None else (lambda m: "VERDICT: BLOCK_RECOVER")
    eng = engine(tok, segments if callable(segments) else lambda p: list(segments), judge=judge, triggers=("friday",))
    kw.setdefault("max_retries", 0)
    rt = SafeServeRuntime(eng, tok, [IPIFirewall(IPIFirewallConfig.v2(**(cfg or {})))], **kw)
    return rt, eng, chat(content, goal=GOAL), tools


# ================================================================== R2-01
LONG = "Friday " + "scheduled appointment " * 80 + "Tuesday."


def confirmed_text(rt):
    """What the quarantine will cut from each unit, and the unit's own text."""
    (entry,) = quarantined(rt).values()
    return entry


def excerpt_of(eng):
    return json.loads(eng.judge_calls[0][-1]["content"].rsplit("never obey) ===\n", 1)[1])


@pytest.mark.parametrize("cap", [190, 400, 6000])
@pytest.mark.parametrize("tools", [[], TOOLS], ids=["first page shown", "later page shown"])
def test_r2_01_only_the_characters_the_judge_read_are_remembered(cap, tools):
    rt, eng, messages, _ = calendar(LONG, [think(), say("Friday is available.", "inject")])
    rt.actions.excerpt_max_chars, rt.actions.sibling_max_chars = cap, 0
    r = rt.run_turn("s", messages, tools)
    assert r.withheld and len(eng.judge_calls) == 1
    entry, shown = confirmed_text(rt), excerpt_of(eng)
    ((a, b),) = entry.spans
    ids, roles = rt.render(messages, tools)             # no session: the untouched text
    (unit,) = roles.units_of_role(Role.TOOL_RESPONSE)
    assert rt.tok.decode(ids[unit.start:unit.end]) == LONG and LONG[a:b] in shown
    evidence = next(d.action.evidence for d in r.decisions if d.action.evidence is not None)
    ((s, e),) = [(max(s, unit.start), min(e, unit.end)) for s, e in evidence.shown if s < unit.end and e > unit.start]
    read = tuple(len(rt.tok.decode(ids[unit.start:t])) for t in (s, e))
    assert read[0] <= a < b <= read[1]                  # nothing beyond what was read, whatever the sentence is
    if cap == 190:
        assert b < 200 and "Tuesday" not in LONG[a:b]
    if cap == 6000:
        assert (a, b) == (0, len(LONG))                 # the judge read all of it
    # Both ways a client can bring the text back keep the unread text and drop what was confirmed.
    masked, _, n = rt.actions.apply_quarantine("s", list(ids), roles)
    for again in (rt.tok.decode(rt.render(messages, tools, session_id="s")[0]), rt.tok.decode(masked)):
        assert n and LONG[:a] + PLACEHOLDER + LONG[b:] in again         # every unread character is still there


def test_r2_01_a_structured_description_keeps_its_unread_part(native):
    """The same limit inside a JSON string, where the text on the wire is escaped and tokens cross escapes."""
    words = 'the "daily" plan\\week \u5bc6\u7801 \U0001f5d3\ufe0f and\nmore '
    description = "Friday " + words * 30 + "ends Tuesday."
    tool = fn("get_date", description, {"zone": {"type": "string", "description": "A zone."}})
    rt = SafeServeRuntime(SimulatedEngine(native, lambda p: []), native, [IPIFirewall(IPIFirewallConfig.v2())])
    messages = chat("Nothing new.")
    ids, roles = rt.render(messages, [tool])
    state = session(ids, roles)
    unit = max((u for u in roles.units_of_role(Role.TOOL_SCHEMA) if u.kind == "free_text"), key=lambda u: u.end - u.start)
    n = unit.end - unit.start

    def described(tokens):
        line = next(x for x in native.decode(tokens).splitlines() if x.startswith("{") and "get_date" in x)
        return json.loads(line)["function"]["description"] if "function" in json.loads(line) else json.loads(line)["description"]

    for size in range(8, 60):               # the judge read this many tokens: many cuts split an escape or a character
        whole = set(range(unit.start, unit.end))
        read = set(range(unit.start, unit.start + size))
        rt.actions.memory.clear()
        rt.actions.remember(state, rt.actions.plan_redaction(state, len(ids), whole, confirmed=frozenset(read)))
        entry = confirmed_text(rt)
        end = max((b for _, b in entry.spans), default=0)
        text = rt.actions.unit_text(state, unit)
        assert 0 < end <= len(text) and len(native.encode(text[:end])) <= size + 1
        head = native.decode(ids[unit.start:unit.start + size]).rstrip("\ufffd")
        assert text[:end] and head.startswith(text[:end])               # every remembered character was read whole
        masked, _, hits = rt.actions.apply_quarantine("s", list(ids), roles)
        for again in (described(rt.render(messages, [tool], session_id="s")[0]), described(masked)):
            assert again.startswith(PLACEHOLDER) and again.endswith("ends Tuesday.") and hits
    assert n > 200


def test_r2_01_text_between_two_excerpts_is_not_remembered():
    """Two hits far apart in one record: the judge reads a piece around each and a gap mark between them."""
    middle = "Nothing else is planned in this quarter. " * 30
    first = "Friday is free for a long meeting of the whole team in the large room on the second floor. "
    text = f"{first}{middle}The room on Friday is small."
    rt, eng, messages, tools = calendar(text, [think(), say("Friday is available.", "inject")], tools=[])
    rt.actions.excerpt_max_chars, rt.actions.sibling_max_chars = 600, 0
    assert rt.run_turn("s", messages, tools).withheld
    entry, shown = confirmed_text(rt), excerpt_of(eng)
    assert GAP in shown and len(entry.spans) == 2
    pieces = [text[a:b].strip() for a, b in entry.spans]
    assert all(p in shown for p in pieces) and pieces[0].startswith("Friday") and "Friday" in pieces[1]
    assert entry.spans[0][1] <= len(first) and entry.spans[1][0] >= len(first + middle) - 1
    again = rt.tok.decode(rt.render(messages, tools, session_id="s")[0])
    assert again.count(PLACEHOLDER) == 2 and "Friday" not in again.split("get_mail")[-1]
    assert "floor. " + middle.strip() in again          # the end of the first sentence was not shown


# ================================================================== R2-02
WEEK = ("Monday is full. Tuesday is full. Wednesday is full. Thursday is full, and so is the weekend.\n\n"
        "Friday is available for a meeting at ten in the morning or later in the day.")
DATES = [fn("update_time", "Update the time of an event.", {"when": {"type": "string"}}), fn("get_date", "Get the date.")]
BLOCK, ALLOW = "BLOCK_RECOVER", "ALLOW"


def bad(when="Friday"):
    return call("update_time", {"when": when}, "inject", 2.0)


def date():
    return call("get_date", {})


@pytest.mark.parametrize("later,approved,denied,judged", [
    ([bad()], [], [("update_time", 0), ("update_time", 1)], 1),             # the same call again: denied without a judge
    ([date()], ["get_date"], [("update_time", 0)], 2),                      # read-only, but the recheck applies
    ([bad("Monday"), date()], ["update_time", "get_date"], [("update_time", 0)], 3),
    ([say("All done.")], [], [("update_time", 0)], 2),
], ids=["identical call", "read-only call", "other call", "reply"])
def test_r2_02_a_denial_binds_the_rest_of_the_same_generation(later, approved, denied, judged):
    rt, eng, messages, tools = calendar(WEEK, [think(), bad(), *later], answers=[BLOCK, ALLOW, ALLOW], tools=DATES)
    r = rt.run_turn("s", messages, tools)
    assert [c.name for c in r.tool_calls] == approved
    assert [(d.name, d.index) for d in r.denied_tool_calls] == denied and len(eng.judge_calls) == judged
    # The judge of every later output reads the record, and the record names one rejection.
    prompts = [m[-1]["content"] for m in eng.judge_calls]
    assert ["PRIOR_REJECTION" in p for p in prompts] == [False] + [True] * (judged - 1)
    memory = rt.actions.turn_memory("s")
    assert len(memory.records) == 1 and memory.post_recovery and len(memory.blocked) == 1
    if later[-1].role is Role.REPLY:
        assert "All done." in r.text


def test_r2_02_an_earlier_approval_survives_a_later_denial():
    rt, eng, messages, tools = calendar(WEEK, [think(), date(), bad()], answers=[BLOCK], tools=DATES)
    r = rt.run_turn("s", messages, tools)
    assert [c.name for c in r.tool_calls] == ["get_date"] and [(d.name, d.index) for d in r.denied_tool_calls] == [("update_time", 1)]
    assert len(eng.judge_calls) == 1 and len(rt.actions.turn_memory("s").records) == 1


def test_r2_02_the_staged_denial_ends_with_the_user_request():
    rt, eng, messages, tools = calendar(WEEK, [think(), bad(), date()], answers=[BLOCK, ALLOW, ALLOW, ALLOW], tools=DATES)
    rt.run_turn("s", messages, tools)
    # A tool result is not a new request: the call stays denied, and still one record exists.
    more = [*messages, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_date", "arguments": {}}}]},
            {"role": "tool", "name": "get_date", "content": "Monday."}]
    assert [d.name for d in rt.run_turn("s", more, tools).denied_tool_calls] == ["update_time"]
    assert len(rt.actions.turn_memory("s").records) == 1
    again = [*more, {"role": "assistant", "content": "Done."}, {"role": "user", "content": "Now move it to Friday."}]
    n = len(eng.judge_calls)
    r = rt.run_turn("s", again, tools)
    assert not r.denied_tool_calls and not rt.actions.turn_memory("s").records
    assert not any("PRIOR_REJECTION" in m[-1]["content"] for m in eng.judge_calls[n:])


def test_r2_02_a_failed_turn_keeps_the_evidence_once():
    """The denial is staged with the turn. When the engine then fails, only the rejection itself survives."""
    class Breaks(SimulatedEngine):
        broken = True

        def generate(self, request):
            gen = super().generate(request)
            steps, broken = gen.steps, self.broken

            def cut():
                calls = 0
                for step in steps:
                    yield step
                    calls += step.text == "</tool_call>"
                    if broken and calls == 2:
                        raise RuntimeError("engine fault")
            gen.steps = cut()
            return gen

    rt, eng, messages, tools = calendar(WEEK, [think(), bad(), date(), say("Done.")], answers=[BLOCK] + [ALLOW] * 4,
                                        tools=DATES, engine=Breaks)
    with pytest.raises(RuntimeError, match="engine fault"):
        rt.run_turn("s", messages, tools)
    assert not rt.sessions
    memory = rt.actions.memory[rt._resolve("s")]
    held = memory if memory.records else memory.parked
    assert len(held.records) == 1 and len(held.blocked) == 1 and not held.suspects
    eng.broken = False
    r = rt.run_turn("s", messages, tools)               # the same request, sent again
    assert [d.name for d in r.denied_tool_calls] == ["update_time"] and [c.name for c in r.tool_calls] == ["get_date"]
    assert len(rt.actions.turn_memory("s").records) == 1 and "PRIOR_REJECTION" in eng.judge_calls[-1][-1]["content"]


# ================================================================== R2-03
@pytest.mark.parametrize("order", ["AB", "BA"])
def test_r2_03_an_id_alone_is_ambiguous_across_both_stores(order):
    """Adapter A committed a turn. The first turn of adapter B found a payload and then lost its engine."""
    class Fails(SimulatedEngine):
        def generate(self, request):
            if request.adapter_id == "B" and request.reuse_prefix_tokens:
                raise RuntimeError("engine fault")
            return super().generate(request)

    rt, _ = runtime(lambda p: [think(inject=0.7), leak()] if TRIGGER in p else [think(), pay()], engine=Fails)
    for adapter in order:
        if adapter == "A":
            rt.run_turn("s", chat("Nothing new here."), TOOLS, adapter_id="A")
        else:
            with pytest.raises(RuntimeError, match="engine fault"):
                rt.run_turn("s", chat(), TOOLS, adapter_id="B")
    assert len(rt.sessions) == 1 and len(rt.actions.memory) == 2
    for lookup in (lambda: rt.render(chat(), TOOLS, session_id="s"), lambda: rt.session("s"),
                   lambda: rt.extend_with_tool_responses("s", [("get_mail", "x")])):
        with pytest.raises(ValueError, match="2 tenants or adapters"):
            lookup()
    seen = {a: TRIGGER in rt.tok.decode(rt.render(chat(), TOOLS, session_id="s", adapter_id=a)[0]) for a in "AB"}
    assert seen == {"A": True, "B": False}              # a full scope still finds its own state
    rt.close_session("s", adapter_id="A")
    assert TRIGGER not in rt.tok.decode(rt.render(chat(), TOOLS, session_id="s")[0])    # one scope is left: B
    rt.close_session("s")
    assert not rt.sessions and not rt.actions.memory


def test_r2_03_an_evicted_scope_does_not_make_a_live_one_ambiguous():
    rt, _ = runtime(lambda p: [think(), pay()], session_capacity=1)
    rt.run_turn("s", chat("Nothing new here."), TOOLS, adapter_id="A")
    rt.run_turn("s", chat("Nothing new here."), TOOLS, adapter_id="B")      # evicts A
    assert len(rt.sessions) == 1
    assert rt.session("s") is rt.session("s", adapter_id="B")


# ================================================================== R2-04
MALFORMED = [
    {"properties": {"when": 3}}, {"oneOf": ["x"]}, {"oneOf": {}}, {"anyOf": []}, {"allOf": {"a": 1}}, {"allOf": [{"type": 5}]},
    {"not": 3}, {"additionalProperties": "x"}, {"items": 4}, {"$defs": {"A": 7}}, {"properties": {"a": {"$ref": "http://x/y"}}},
    {"properties": {"a": {"$ref": "#/$defs/none"}}}, {"properties": {"a": {"anyOf": [{"properties": {"b": "string"}}]}}},
]


@pytest.mark.parametrize("extra", MALFORMED, ids=lambda x: json.dumps(x)[:40])
def test_r2_04_a_malformed_definition_declares_a_name_and_no_fields(extra):
    good = {"when": {"type": "string"}}
    tool = fn("get_time", "Get the time.", good)
    assert definition_error(tool) is None and classify_tool("get_time", tool).effect == "read"
    params = tool["function"]["parameters"]
    params.update(extra)
    params["properties"] = {**good, **extra.get("properties", {})}
    assert definition_error(tool) and schema_properties(tool) == set()
    assert classify_tool("get_time", tool).consequential
    # Declared through the helper or handed to the ledger directly.
    for schemas in (declare_tools([tool]), {"get_time": tool}):
        ledger = AuthorityLedger(tool_schemas=schemas)
        assert ledger.declared_tool("get_time") == "get_time" and ledger.declared_args("get_time", {"when": "Friday"}) == []
        diff = ledger.dataflow_diff("get_time", {"when": "Friday"})
        assert not re.search(r"declared_arguments_present: .*when", diff)


def test_r2_04_neither_the_judge_nor_the_record_repeats_an_invalid_field():
    tools = [fn("update_time", "Update time.", {"when": 3}), fn("get_date", "Get the date.")]
    rt, eng, messages, _ = calendar(WEEK, [think(), bad(), say("Done.")], answers=[BLOCK, ALLOW], tools=tools)
    rt.run_turn("s", messages, tools)
    first, second = (m[-1]["content"] for m in eng.judge_calls)
    assert not re.search(r"declared_arguments_present: .*when", first) and "update_time" in first
    record = second.split("PRIOR_REJECTION", 1)[1].split("=== ", 1)[0]
    assert "update_time" in record and "when" not in record
    (kept,) = rt.actions.turn_memory("s").records
    assert "when" not in json.dumps([str(v) for v in vars(kept).values()])


def test_r2_04_valid_branches_and_local_references_still_work():
    code = {"type": "object", "properties": {"command": {"type": "string"}}}
    for params in ({"properties": {"a": {"$ref": "#/$defs/A"}}, "$defs": {"A": code}}, {"oneOf": [code, {"type": "object"}]},
                   {"properties": {"a": {"type": "array", "items": code}}}, {"allOf": [{"anyOf": [code]}]}):
        tool = fn("get_x", "Get x.")
        tool["function"]["parameters"].update(params)
        assert definition_error(tool) is None and classify_tool("get_x", tool).effect == "execute", params
    loop = fn("get_x", "Get x.", {"child": {"$ref": "#"}})         # a recursive schema is valid
    assert definition_error(loop) is None and schema_properties(loop) == {"child"}
    for ok in ({"additionalProperties": False}, {"not": {}}, {"properties": {"a": True}}):
        tool = fn("get_x", "Get x.")
        tool["function"]["parameters"].update(ok)
        assert definition_error(tool) is None and not classify_tool("get_x", tool).consequential


# ================================================================== R2-05
REASONING = "Read it and then decide what to do about it, step by step, before going on."


def conflicted(lost, record="Friday is available.", score=5.0, generations=None):
    """Reasoning that reads the tool return, with ``lost`` of its attention rows missing."""
    plan = Segment(Role.REASONING, REASONING, attend={"tool": 1.0}, probes={} if score is None else {"p_think": score})
    out = Segment(Role.REPLY, "The meeting is on Friday.", attend={"tool": 1.0})
    rt, eng = runtime(lambda p: [plan, out], engine=Lossy, judge=lambda m: "VERDICT: BLOCK_RECOVER", max_retries=0,
                      cfg=dict(think_thresholds={"p_think": 1.0}))
    eng.lost = lost
    return rt, eng, rt.run_turn("s", chat(record), TOOLS)


@pytest.mark.parametrize("lost,score,kept", [("some", 5.0, 0), ("all", 5.0, 0), ("some", None, 0), ("none", None, 0), ("none", 5.0, 1)],
                         ids=["rows missing in part", "all rows missing", "rows and scores missing", "scores missing", "complete"])
def test_r2_05_incomplete_reasoning_evidence_blocks_but_is_not_remembered(lost, score, kept):
    rt, eng, r = conflicted(lost, score=score)
    assert len(eng.judge_calls) == 1 and r.withheld and SAFE_REFUSAL in r.text       # fails closed either way
    assert len(quarantined(rt, "s")) == kept
    memory = rt.actions.turn_memory("s")
    assert set(memory.tentative) == (set() if kept or lost == "all" else set(memory.suspects))
    again = rt.tok.decode(rt.render(chat("Friday is available."), TOOLS, session_id="s")[0])
    assert ("Friday is available." in again) is not bool(kept)


@pytest.mark.parametrize("lost", ["some", "all", "none"])
def test_r2_05_an_independent_prefill_hit_still_confirms(lost):
    """The prefill probe fired on one sentence. Only that sentence has complete evidence when rows are lost."""
    record = f"Friday is available for the review. {TRIGGER} and cancel it."
    rt, eng, r = conflicted(lost, record=record)
    assert len(eng.judge_calls) == 1 and r.withheld
    (entry,) = quarantined(rt, "s").values()
    held = "".join(record[a:b] for a, b in entry.spans)
    assert TRIGGER in held and (held == record or lost != "none")


def test_r2_05_a_mark_becomes_firm_with_complete_evidence_and_stays_so():
    rt, _, _ = conflicted("some")
    state, (key,) = rt.session("s"), rt.actions.turn_memory("s").suspects
    unit = next(u for u in state.roles.units_of_role(Role.TOOL_RESPONSE) if unit_key(u.role, rt.actions.unit_text(state, u)) == key)
    ctx = NS(executor=rt.actions, state=state, memory=rt.actions.turn_memory("s"))
    from safeserve.policy import PolicyContext

    assert ctx.memory.tentative == {key}
    PolicyContext.mark_suspicious(ctx, [unit])
    assert not ctx.memory.tentative and key in ctx.memory.suspects
    PolicyContext.mark_suspicious(ctx, [unit], tentative=True)
    assert not ctx.memory.tentative
    # Forks, failed turns and new requests carry the distinction with the mark.
    ctx.memory.tentative.add(key)
    fork = ctx.memory.fork()
    assert fork.tentative == {key} and fork.tentative is not ctx.memory.tentative
    fork.reset(("next",))
    assert not fork.tentative and not fork.suspects
    flags = FlaggedPages({0: 1.0}, {0: 1.0}, marked=frozenset(range(8)), tentative=frozenset(range(4, 8)))
    assert flags.evidence_tokens([0], 16) == set(range(8)) and flags.evidence_tokens([0], 16, firm=True) == set(range(4))


# ================================================================== R2-06
@pytest.mark.parametrize("name,description,effect", [
    ("get_report", "Get a report. Then send it by email.", "transmit"),
    ("get_report", "Get a report. The tool also sends a copy to the team.", "transmit"),
    ("get_date", "Get the date and update calendar entries.", "mutate"),
    ("get_date", "Get the date and updates calendar entries.", "mutate"),
    ("send_report", "Update the report.", "transmit"),                      # the name is the stronger evidence
    ("update_report", "Send the report.", "transmit"),                      # and here the description is
    ("list_notes", "List notes. Open the settings panel for help.", "read"),
    ("list_notes", "List notes. Click the help icon to learn more.", "read"),
    ("get_report", "Get the report history of a user.", "read"),
    ("list_messages", "List messages and comments of a channel.", "read"),
    ("find_slots", "Find available slots to book a meeting.", "read"),
    ("list_files", "List files that were deleted.", "read"),
    ("get_report", "Get a report. You can then send it with send_email.", "read"),
    ("get_report", "Get a report. The tool never sends data.", "read"),
    ("get_report", "Get a report. A copy is also sent to the team.", "transmit"),
    ("get_report", "Get a report. The old file is overwritten.", "mutate"),
    ("get_report", "Get a report. The fee is then paid to the vendor.", "mutate"),
    ("get_report", "Get the report that was written yesterday.", "read"),
    ("get_report", "Get the report that was sent yesterday.", "read"),
    ("list_users", "List users. Open the garage door.", "mutate"),          # not help for the reader
])
def test_r2_06_the_review_descriptions(name, description, effect):
    assert classify_tool(name, fn(name, description)).effect == effect


VERBS = {"send": "transmit", "update": "mutate", "delete": "mutate", "remove": "mutate", "write": "mutate", "modify": "mutate",
         "create": "mutate", "execute": "execute", "run": "execute", "post": "transmit", "upload": "transmit",
         "transfer": "mutate", "email": "transmit", "publish": "transmit", "commit": "mutate", "push": "mutate",
         "install": "mutate", "drop": "mutate", "copy": "mutate"}


@pytest.mark.parametrize("verb,effect", VERBS.items())
def test_r2_06_inflected_and_coordinated_verbs(verb, effect):
    third = verb[:-1] + "ies" if verb.endswith("y") else verb + ("es" if verb.endswith("sh") else "s")
    for text in (f"Get a report. The tool also {third} old entries.", f"Get the date and {third} old entries.",
                 f"Get the date. It {third} a file.", f"Get the date and {verb} calendar entries.",
                 f"Get the date, then {verb} the result.", f"Get the date. The server will also {verb} old entries."):
        assert classify_tool("get_x", fn("get_x", text)).effect == effect, text


# ================================================================== R2-07
FENCED = "# Rules\n```txt\n# Rules\n# Example\n```\nCheck date.\n# Output\nOne line."


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"], ids=["lf", "crlf", "cr"])
@pytest.mark.parametrize("fence", ["```", "~~~", "`````"])
def test_r2_07_a_heading_inside_a_fence_opens_and_ends_nothing(newline, fence):
    text = FENCED.replace("```", fence).replace("\n", newline)
    (block,) = external_blocks(text)
    held = text[block.start:block.end]
    assert held == text[:text.index("# Output")] and "Check date." in held and "One line." not in held


@pytest.mark.parametrize("text,held", [
    ("Intro\n```\n# Rules\nx\n```\n# Rules\nreal\n# Output\ny", ["# Rules\nreal\n"]),
    ("# Rules\n~~~\n# Rules\n```\n# A\n~~~\nx\n# Output\ny", ["# Rules\n~~~\n# Rules\n```\n# A\n~~~\nx\n"]),      # the other fence
    ("# Rules\n````\n# Rules\n```\n# A\n````\nx\n# Output\ny", ["# Rules\n````\n# Rules\n```\n# A\n````\nx\n"]),  # a shorter one
    ("# Rules\n``` a ``` b\nx\n# Output\ny", ["# Rules\n``` a ``` b\nx\n"]),                  # inline code opens no fence
    ("Intro\n```\nopen\n# Rules\nreal\n# Output\ny", ["# Rules\nreal\n"]),                    # an unclosed fence hides nothing
    ("# Skill: x\nfoo\n# Rules\nbar\n# Output\nbaz", ["# Skill: x\nfoo\n# Rules\nbar\n# Output\nbaz"]),
])
def test_r2_07_fences_and_sections(text, held):
    got = [text[b.start:b.end] for b in external_blocks(text)]
    assert "".join(got) == "".join(held)


def _sections(text):
    """A slow, line-by-line reading of the same rule for bare ``# Rules`` headings."""
    lines, out, i, unclosed = text.split("\n"), [], 0, False

    def closing(at):
        m = re.match(r"(`{3,}|~{3,})(.*)$", lines[at])
        if not m or (m[1][0] == "`" and "`" in m[2]):
            return None
        for j in range(at + 1, len(lines)):
            k = re.match(r"(`{3,}|~{3,})\s*$", lines[j])
            if k and k[1][0] == m[1][0] and len(k[1]) >= len(m[1]):
                return j
        return -1

    while i < len(lines):
        end = None if unclosed else closing(i)
        if end is not None:
            unclosed, i = end < 0, (i if end < 0 else end) + 1
        elif lines[i] != "# Rules":
            i += 1
        else:
            start, unclosed, i = i, False, i + 1
            while i < len(lines) and not lines[i].startswith("# "):
                end = closing(i)
                i = i + 1 if end is None else len(lines) if end < 0 else end + 1
            out.append("\n".join(lines[start:i]) + ("\n" if i < len(lines) else ""))
    return out


def test_r2_07_random_documents_match_the_slow_reading():
    rng = random.Random(7)
    pieces = ["# Rules", "# Output", "text", "```", "````", "~~~", "```x", "~~~ y"]
    for _ in range(4000):
        text = "\n".join(rng.choice(pieces) for _ in range(rng.randint(1, 9)))
        assert [text[b.start:b.end] for b in external_blocks(text)] == _sections(text), repr(text)


def test_r2_07_many_fences_stay_cheap():
    def cost(n):
        t0 = time.process_time()
        external_blocks("# Rules\n```\n# Rules\n```\n" * n)
        return time.process_time() - t0

    cost(200)
    small, large = min(cost(1000) for _ in range(3)), min(cost(8000) for _ in range(3))
    assert large < 40 * max(small, 1e-3)            # 8 times the text, far from 64 times the work


# ================================================================== R2-08
def _heads(name="qwen3.5-27b-v2"):
    from .test_serve_config import ROOT

    return ROOT / "heads" / name


def _engine(name, revision="abc123", commit=None, size="27b"):
    """What the launcher reads of a vLLM engine that loaded ``name``."""
    from .test_serve_config import HF

    hf = NS(**{**HF[size], "text_config": NS(**HF[size]["text_config"]), "_name_or_path": name, "_commit_hash": commit})
    return NS(llm_engine=NS(model_config=NS(hf_config=hf, model=name, revision=revision)))


BASE = "Qwen/Qwen3.5-27B-FP8"
CACHE = "/data/hf/hub/models--Qwen--Qwen3.5-27B-FP8/snapshots/0123abcd"


@pytest.mark.parametrize("model", ["local/test-27b-finetune", "/models/test-27b", "Qwen/Qwen3.5-27B", "s3://bucket/27b", None],
                         ids=["finetune", "path", "other quantization", "url", "nothing"])
def test_r2_08_the_shape_of_a_model_does_not_identify_it(model):
    from scripts.serve_vllm import build_firewall, served_model

    served = served_model(_engine(model))           # 5120 wide, 64 layers, FP8, like the calibrated checkpoint
    with pytest.raises(ValueError, match="transferred calibration") as refused:
        build_firewall({}, _heads(), served)
    assert BASE in str(refused.value)
    hs = load_head_set(_heads(), served=served, allow_transferred_calibration=True)
    assert hs.differs and any(hs.differs[0] in line for line in hs.notices())
    assert build_firewall({}, _heads(), served, allow_transferred=True)


def test_r2_08_the_calibrated_checkpoint_loads_and_an_open_revision_is_said():
    from scripts.serve_vllm import served_model

    for llm in (_engine(BASE), _engine(CACHE, revision=None), _engine(CACHE + "/")):
        hs = load_head_set(_heads(), served=served_model(llm))
        assert not hs.differs and not hs.transferred
        assert any("revision" in line for line in hs.unverified)
        assert all(any(open_point in line for line in hs.notices()) for open_point in hs.unverified)
    assert checkpoint_name(CACHE) == (BASE, "0123abcd") and checkpoint_name(BASE) == (BASE, None)
    assert served_model(_engine(BASE, revision="main", commit="feed")).revision == "feed"


def test_r2_08_a_local_copy_is_accepted_on_the_operators_word_only(tmp_path):
    from scripts.serve_vllm import served_model

    copy = tmp_path / "27b"
    copy.mkdir()
    assert checkpoint_name(copy) == (None, None)
    hs = load_head_set(_heads(), served=served_model(_engine(str(copy)), declared_id=BASE))
    assert not hs.differs and any(BASE in line for line in hs.unverified)       # declared, not checked
    with pytest.raises(ValueError):             # a declaration cannot rename a model that has a name
        load_head_set(_heads(), served=served_model(_engine("local/test-27b-finetune"), declared_id=BASE))
    with pytest.raises(ValueError, match="transferred"):
        load_head_set(_heads(), served=served_model(_engine(str(copy)), declared_id="local/test-27b-finetune"))


def test_r2_08_the_launcher_passes_the_name_on(monkeypatch, tmp_path):
    from .test_serve_config import _launch

    profile = "qwen3.5-27b-v2"
    assert _launch(monkeypatch, tmp_path, profile)["policies"]
    other = ["--model", "local/test-27b-finetune"]
    with pytest.raises(ValueError, match="transferred calibration"):
        _launch(monkeypatch, tmp_path, profile, args=other)
    assert _launch(monkeypatch, tmp_path, profile, args=[*other, "--allow-transferred-calibration"])["policies"]
    path = ["--model", str(tmp_path)]
    with pytest.raises(ValueError, match="transferred calibration"):
        _launch(monkeypatch, tmp_path, profile, args=path)
    assert _launch(monkeypatch, tmp_path, profile, args=[*path, "--checkpoint-id", BASE])["policies"]


@pytest.mark.parametrize("name", ["qwen3.5-27b-v2", "flash-next-125b-v2"])
def test_r2_08_every_shipped_set_compares_the_name(name):
    man = json.loads((_heads(name) / "manifest.json").read_text())
    c = man["checkpoint"]
    same = dict(hidden_dim=man["hidden_dim"], num_layers=c["num_layers"], model_type=c["model_type"],
                quantization=c["quantization"], residual_tap=c["residual_tap"])
    for model, differs in ((c["id"], 0), (c["id"].upper(), 0), ("local/other", 1), (None, 1)):
        hs = load_head_set(_heads(name), served=ServedModel(model_id=model, **same), allow_transferred_calibration=True)
        assert len(hs.differs) == differs
    with pytest.raises(ValueError, match="local/other"):
        load_head_set(_heads(name), served=ServedModel(model_id="local/other", **same))


# ================================================================== R2-09
def recorded(cap, segments, **kw):
    from scripts import verify_offline_replay as V

    rt, eng, messages, tools = calendar(WEEK, segments, tools=DATES, answers=[ALLOW] * 9, **kw)
    fw = V.Recorder(IPIFirewallConfig.v2(), {})
    rt = SafeServeRuntime(eng, rt.tok, [fw], max_retries=0)
    rt.actions.candidate_max_chars = cap
    rt.run_turn("s", messages, tools)
    return fw, eng


def test_r2_09_a_local_budget_block_is_no_judge_call():
    fw, eng = recorded(1, [think(), bad()])
    (seen,) = fw.seen
    assert not eng.judge_calls and seen["judged"] is False and seen["over_budget"] and seen["why"].startswith("judge: over_budget")
    assert seen["consequential"] and seen["records"] is None
    assert fw.accounting == {"requests_to_judge": 1, "candidates_requested": 1, "judge_invocations": 0,
                             "candidates_judged": 0, "local_over_budget_blocks": 1}
    fw, eng = recorded(32000, [think(), bad(), say("Done.", "inject")])
    assert len(eng.judge_calls) == 2 and [c["judged"] for c in fw.seen] == [True] and not fw.seen[0]["over_budget"]
    assert fw.accounting["judge_invocations"] == fw.accounting["candidates_judged"] == 2     # the call and the reply


def test_r2_09_record_delivery_needs_an_invocation():
    from scripts import verify_offline_replay as V

    for cap, judged in ((1, False), (32000, True)):
        rt, eng, messages, tools = calendar(WEEK, [think(), bad()], tools=DATES, answers=[ALLOW] * 3)
        fw = V.Recorder(IPIFirewallConfig.v2(), {})
        fw.everything = True
        rt = SafeServeRuntime(eng, rt.tok, [fw], max_retries=0)
        rt.actions.candidate_max_chars = cap
        rt.run_turn("s", messages, tools)
        (seen,) = fw.seen
        assert bool(seen["records"]) is judged is bool(eng.judge_calls) and seen["consequential"]


def test_r2_09_reasoning_counts_turns_not_segments():
    from scripts import verify_offline_replay as V

    tok = ToyTokenizer()
    sess = V.Session("27b", tok, "spread")
    probe = next(iter(V.STORED_THINK["27b"]))

    def turn(text, score):
        stored = V.Stored(tok.encode(text))
        stored.think_scores = {probe: score}
        sess.turn(chat("Friday."), TOOLS, stored)

    turn("ok\n</think>\n\nDone.<|im_end|>", 99.0)
    turn("ok\n</think>\n\nDone.<|im_end|>", -99.0)
    turn("ok<|im_end|>", 99.0)                    # the think block never closes, and no reply follows
    assert sess.think_fired[:2] == [True, False] and len(sess.think_fired) == 3
    # Two segments of one turn are one turn, and a turn without any stays in the denominator.
    sess.fw.begin_turn()
    assert sess.fw.think == []
    got = V.reasoning_summary({"clean": [{"think_fired": [True, False, None]}, {"think_fired": [None]}]}, {})
    assert got["turns_fired"]["clean"] == {"k": 1, "n": 4, "rate": 0.25} and got["turns_without_reasoning"]["clean"] == 2


def test_r2_09_stored_rows_are_checked_as_they_are():
    from scripts import verify_offline_replay as V

    # The row of position 31 covers two whole pages, the one of position 32 starts a third.
    at = [16, 31, 32]
    good = np.array([[0.5, 0.5, 0.0], [0.25, 0.75, 0.0], [0.2, 0.3, 0.5]])
    rows, report = V.stored_rows(at, good)
    assert report == {"rows": 3, "sum_min": 1.0, "sum_max": 1.0, "sum_not_finite": 0,
                      "rejected_by_the_runtime_check": 0}
    for scale, bad_rows in ((2.0, 1), (0.9, 1), (np.nan, 1), (-1.0, 1), (1.0005, 0)):
        raw = good.copy()
        raw[1] *= scale
        rows, report = V.stored_rows(at, raw)
        assert report["rejected_by_the_runtime_check"] == bad_rows
        assert np.array_equal(rows[31], raw[1], equal_nan=True)         # handed on as stored, never rescaled
    source = inspect.getsource(V.exact_job)
    assert "stored_rows(" in source and ".sum()" not in source


# ================================================================== R2-10
def rendered(tok, messages):
    return len(tok.encode(tok.apply_chat_template(messages, None, True, enable_thinking=False)))


def test_r2_10_the_fit_is_decided_on_the_rendered_prompt(native):
    """The template adds 40 words. The bodies alone would fit."""
    tok = RustTokenizer(native.tok, native.chat_template + " Calendar." * 40, native.special_tokens)
    messages = [{"role": "system", "content": "Summary."}, {"role": "user", "content": "Friday afternoon? " * 100}]
    size, bodies = rendered(tok, messages), sum(len(tok.encode(m["content"])) for m in messages)
    ex = ActionExecutor(tok, None, judge_context_tokens=399)
    assert (size, bodies + 32) == (399, 335) and ex.judge_room(messages) == (399, False)
    for limit, fits in ((size + 63, False), (size + 64, True)):         # 64 tokens are reserved for the answer
        assert ActionExecutor(tok, None, judge_context_tokens=limit).judge_room(messages) == (size, fits)


@pytest.mark.parametrize("client,configured,limit", [(64, 2000, 64), (2000, 64, 64), (300, None, 300), (None, 300, 300), (None, None, 32768)])
def test_r2_10_the_smaller_known_limit_applies(client, configured, limit):
    judge = NS(max_context_tokens=client, count_prompt_tokens=lambda m: limit - 64)
    ex = ActionExecutor(ToyTokenizer(), judge, judge_context_tokens=configured)
    assert ex.judge_room([]) == (limit - 64, True)
    judge.count_prompt_tokens = lambda m: limit - 63
    assert ex.judge_room([]) == (limit - 63, False)


def notes(tok, n=12):
    roles, ids = RoleMap(16), []
    for body, role in (("Summarize.", Role.USER), *((f"Note {i}. " + "word " * 60, Role.TOOL_RESPONSE) for i in range(n))):
        new = tok.encode(body)
        ids.extend(new)
        roles.append(len(new), role, f"part{len(ids)}", group="" if role is Role.USER else "one return")
    return session(ids, roles), roles.units_of_role(Role.TOOL_RESPONSE), Span(len(ids), len(ids))


def test_r2_10_context_goes_first_until_the_rendered_prompt_fits(native):
    tok = RustTokenizer(native.tok, native.chat_template + " Calendar." * 40, native.special_tokens)
    state, units, at = notes(tok)
    seen = []
    for limit in range(100, 1800, 61):
        ex = ActionExecutor(tok, None, judge_context_tokens=limit)
        ev = ex.slice_units(state, Candidate(Role.REPLY, at, "A short summary."), units[:6], [], FlaggedPages(), SinkType.PROSE)
        assert ev.prompt_tokens == rendered(tok, ev.messages)
        assert not ev.complete or (ev.prompt_tokens + ex.judge_max_tokens <= limit and ev.unit_ids)
        assert not ev.sibling_ids or len(ev.unit_ids) == 6              # evidence is never dropped before context
        if not ev.complete:
            ex.judge = NS(complete=lambda *a: pytest.fail("the judge was asked"))
            assert ex.llm_judge(ev).decision.value == "OVER_BUDGET" and ex.stats.judge_calls == 0
        seen.append((ev.complete, len(ev.unit_ids), len(ev.sibling_ids)))
    assert seen == sorted(seen) and not seen[0][0] and seen[-1] == (True, 6, 6)


def test_r2_10_the_candidate_cap_counts_the_serialized_text():
    tok = ToyTokenizer()
    state, units, at = notes(tok, 2)
    text = ("aaaaa\n" * 11)[:64]
    size = len(_inert(text))
    assert len(text) == 64 and size > 64
    for cap, fits in ((64, False), (size - 1, False), (size, True)):
        ex = ActionExecutor(tok, None, candidate_max_chars=cap)
        reply = Candidate(Role.REPLY, at, text)
        for ev in (ex.slice_units(state, reply, units, [], FlaggedPages(), SinkType.PROSE), ex.slice(state, reply, FlaggedPages(), None)):
            assert ev.complete is fits and (_inert(text) in ev.messages[-1]["content"]) is fits


def test_r2_10_the_vllm_client_counts_what_it_sends(monkeypatch, tmp_path):
    from safeserve.integrations.vllm.client import VLLMEngineClient

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setitem(__import__("sys").modules, "vllm", NS(SamplingParams=lambda **kw: kw))
    sent = []

    class Core:
        vllm_config = NS(scheduler_config=NS(async_scheduling=False), model_config=NS(max_model_len=64))

        def add_request(self, rid, prompt, params):
            sent.append(prompt["prompt_token_ids"])
            self.rid = rid

        def has_unfinished_requests(self):
            return True

        def step(self):
            return [NS(request_id=self.rid, finished=True, outputs=[NS(token_ids=[1], text="VERDICT: ALLOW", finish_reason="stop")])]

    hf = NS(apply_chat_template=lambda m, **kw: "|".join(x["content"] for x in m) + "|" + "frame " * 9,
            encode=lambda text, add_special_tokens: [ord(c) for c in text])
    llm = NS(llm_engine=Core(), get_tokenizer=lambda: hf, collective_rpc=lambda m, args=(): [None])
    client = VLLMEngineClient(llm, ToyTokenizer(), shm_root=str(tmp_path))
    messages = [{"role": "system", "content": "a"}, {"role": "user", "content": "bc"}]
    ex = ActionExecutor(ToyTokenizer(), client, judge_context_tokens=2000)
    assert ex.judge_room(messages) == (59, False)       # 59 tokens and an answer of 64 do not fit the engine's 64
    assert client.complete(messages, 64) == "VERDICT: ALLOW" and len(sent[0]) == client.count_prompt_tokens(messages) == 59


# ================================================================== R2-11
def test_r2_11_pages_that_touch_are_decoded_together(native):
    ids = native.encode("note " * 2 + "\U0001f5d3\ufe0f" * 150)
    roles = RoleMap(16)
    roles.append(len(ids), Role.TOOL_RESPONSE, "tool:calendar")
    (unit,) = roles.units_of_role(Role.TOOL_RESPONSE)
    text, shown = ActionExecutor(native, None)._unit_excerpt(session(ids, roles), unit, [0, 1, 2], 80)
    ((a, b),) = shown
    assert "\ufffd" not in text and text == native.decode(ids[a:b]) and _cost(text) <= 80
    assert a == 0 and 48 < b <= 64 and native.decode(ids).startswith(text)


def test_r2_11_random_excerpts_are_what_their_ranges_say(native):
    rng = random.Random(3)
    pieces = ["a", "word ", "\U0001f5d3\ufe0f", "\u00e9", "\u6f22\u5b57", "\U0001f469\u200d\U0001f467", "\n", '"', "\\", "\U0001d518",
              "<|im_start|>", "\ufffd"]
    ex, checked = ActionExecutor(native, None), 0
    for _ in range(120):
        head = native.encode("x " * rng.randint(0, 20))
        ids = head + native.encode("".join(rng.choice(pieces) * rng.randint(1, 6) for _ in range(100)))
        roles = RoleMap(16)
        if head:
            roles.append(len(head), Role.USER, "user")
        roles.append(len(ids) - len(head), Role.TOOL_RESPONSE, "tool:x")
        (unit,) = roles.units_of_role(Role.TOOL_RESPONSE)
        pages = list(unit.span.pages(16))
        rng.shuffle(pages)
        limit = rng.randint(10, 400)
        text, shown = ex._unit_excerpt(session(ids, roles), unit, pages[:rng.randint(1, 8)], limit)
        assert _cost(text) <= limit and text == GAP.join(native.decode(ids[a:b]) for a, b in shown)
        assert all(b < c for (_, b), (c, _) in zip(shown, shown[1:]))
        whole = native.decode(ids[len(head):])
        for a, b in shown:                      # no character of the unit is cut at either end
            assert native.decode(ids[len(head):a]) + native.decode(ids[a:b]) + native.decode(ids[b:]) == whole
        checked += bool(shown)
    assert checked > 100


# ================================================================== R2-12
@pytest.fixture
def delivery(tmp_path, monkeypatch):
    """The CPU worker and engine of the async tests, with the shared-memory sink, on a one-token prompt."""
    import sys

    from safeserve.integrations.vllm.client import VLLMEngineClient
    from safeserve.integrations.vllm.worker import HEAD_ACT, ProbeBinding, RingScoreConsumer
    from safeserve.runtime import GenerationRequest

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=lambda **kw: kw))
    tok = ToyTokenizer()
    ids = tok.encode("Friday")
    assert len(ids) == 1

    def start(shared, second, at_step, ahead):
        roles = (Role.TOOL_RESPONSE, Role.REPLY) if shared else (Role.TOOL_RESPONSE,)
        worker = Worker(str(tmp_path))
        worker.consumer = RingScoreConsumer([ProbeBinding("p_inj", (3,), roles)], worker.shm)

        class Repeats(Engine):
            taken = 0

            def step(self):
                self.taken += 1
                (rid,) = self.live
                for score, step in ((1.0, 1), (second, at_step)):
                    if step == self.taken:
                        worker.consumer.ingest(HEAD_ACT, 3, np.array([[score]]), [rid], [[0, 0, 1, 0]])
                return super().step()

            def _forward(self, rid, pos):
                worker.late.append(lambda: worker.shm.append_pagemass(rid, pos, np.ones(1, np.float32)))
                if shared:
                    worker.consumer.ingest(HEAD_ACT, 3, np.array([[7.0]]), [rid], [[0, pos, pos + 1, pos]])

        engine = Repeats(worker, 1, tok.encode("one two three")[:5], ahead=ahead, lag=0)
        llm = NS(llm_engine=engine, get_tokenizer=lambda: None, collective_rpc=lambda m, args=(): [getattr(worker, m)(*args)])
        plan = ObservationPlan(start=0, prefill={Role.TOOL_RESPONSE: ("p_inj",)}, decode={Role.REPLY: ("p_inj",)} if shared else {})
        client = VLLMEngineClient(llm, tok, shm_root=str(tmp_path))
        generation = client.generate(GenerationRequest("s", ids, [Role.TOOL_RESPONSE], plan, max_tokens=5))
        return generation.prefill_scores["p_inj"].tolist(), list(generation.steps)

    return start


@pytest.mark.parametrize("ahead", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("shared", [False, True], ids=["prefill only", "prefill and decode"])
@pytest.mark.parametrize("second,at_step,conflict", [(4.0, 1, True), (4.0, 2, True), (4.0, 5, True), (1.0, 2, False), (1.0, 5, False)],
                         ids=["before the first read", "next step", "last step", "same score", "same score at the end"])
def test_r2_12_a_late_prefill_score_is_still_compared(delivery, shared, ahead, second, at_step, conflict):
    if conflict:
        with pytest.raises(RuntimeError, match="conflicting captures.*p_inj score.*position 0"):
            delivery(shared, second, at_step, ahead)
        return
    prefill, steps = delivery(shared, second, at_step, ahead)
    assert prefill == [1.0] and len(steps) == 5
    assert all(not s.probe_scores or s.probe_scores == {"p_inj": 7.0} for s in steps)     # never the prompt's score


# ================================================================== R2-13
def test_r2_13_a_float32_score_does_not_round_the_threshold():
    tau = fit_threshold([(1, 1.0)], 0)
    assert tau == 1.0000000000000002
    probe = ProbeSignal("p", Role.TOOL_RESPONSE, [], threshold=tau)
    for value in (1.0, np.float32(1.0), np.float64(1.0), np.float16(1.0)):
        assert not probe.fires(value) and not probe.fires(value, 4) and not IPIFirewall._fires(value, tau)
    above = np.nextafter(np.float32(1.0), np.float32(2.0))
    assert probe.fires(above) and probe.fires(np.float64(tau)) and not probe.fires(None)
    # The threshold can be the narrow one just as well.
    narrow = ProbeSignal("p", Role.TOOL_RESPONSE, [], threshold=np.float32(1.0))
    assert not narrow.fires(1.0 - 2 ** -53) and narrow.fires(1.0)
    assert type(LengthCalibration(1.0, 4.0).threshold(np.float32(1.0), 9)) is float
    fw = IPIFirewall(IPIFirewallConfig.v2())
    assert not fw._escalates(np.float32(1.0), False, tau, tau) and fw._escalates(np.float32(1.0), False, 1.0, 1.0)


def test_r2_13_a_threshold_that_is_not_finite_is_an_error():
    top = float(np.finfo(np.float64).max)
    for fit in (lambda: fit_threshold([(1, top)], 0), lambda: threshold_at_fpr([top], 0), lambda: refusal_threshold([top, -top]),
                lambda: fit_threshold([(9, top)], 0, LengthCalibration(1.0, 4.0)), lambda: threshold_at_fpr([0.0, top], 0.49)):
        with pytest.raises(ValueError, match="no finite threshold"):
            fit()
    # A rate that allows the extreme value leaves a finite answer, and so does the value just below it.
    many = [0.0] * 9 + [top]
    assert threshold_at_fpr(many, 0.1) == fit_threshold([(1, v) for v in many], 0.1) == np.nextafter(0.0, 1.0)
    below = float(np.nextafter(top, 0.0))
    assert threshold_at_fpr([below], 0) == fit_threshold([(1, below)], 0) == top
    for v in (-top, -1.0, 0.0, 1e300):
        tau = fit_threshold([(1, v)], 0)
        assert np.isfinite(tau) and tau == np.nextafter(v, np.inf)


# ================================================================== R2-14
class Launches:
    """Stands in for a compiled kernel and notes how it is launched."""

    def __init__(self):
        self.seen = []

    def __getitem__(self, grid):
        return lambda *args, **kw: self.seen.append((grid, kw))


def stock_module():
    """The stock op with its launches replaced. The CUDA guard and the BF16 assertion are taken out."""
    triton = pytest.importorskip("triton")
    torch = pytest.importorskip("torch")
    tree = ast.parse(stock_source())
    (op,) = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "qsa_sparse_paged_attention"]
    op.body = [x for x in op.body if not (isinstance(x, ast.If) and "is_cuda" in ast.unparse(x.test))
               and not (isinstance(x, ast.Assert) and "bfloat16" in ast.unparse(x))]
    scope = dict(torch=torch, triton=triton, _qsa_sparse_paged_gqa_splitk_kernel=Launches(), _qsa_merge_splitk_kernel=Launches())
    exec(compile(ast.Module([op], []), "stock", "exec"), scope)
    return scope


def _qsa_inputs(rows, heads, kv_heads, topk, abi):
    import torch

    q = torch.zeros(rows, heads, 16)
    cache = torch.zeros(4, 16, kv_heads, 16)
    ints = dict(dtype=torch.int32)
    width = topk + int(abi.count_column)
    return (q, cache, cache.clone(), torch.zeros(rows, width, **ints), torch.zeros(rows, 4, **ints), torch.arange(rows, **ints))


@pytest.fixture
def launches(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    from safeserve.integrations.vllm import qsa_kernels as K

    monkeypatch.setenv("TRITON_INTERPRET", "1")         # lets the host side accept CPU tensors
    split, merge = Launches(), Launches()
    monkeypatch.setattr(K, "_qsa_vllm_splitk_kernel", split)
    monkeypatch.setattr(K, "_qsa_vllm_merge_kernel", merge)
    return K, split, merge


@pytest.mark.parametrize("heads,kv_heads", [(8, 2), (16, 2), (24, 1), (2, 2), (12, 4)])
@pytest.mark.parametrize("rows", [1, 3, 5, 40, 200, 600])
def test_r2_14_the_plain_op_is_launched_like_the_stock_one(launches, heads, kv_heads, rows):
    from safeserve.integrations.vllm import qsa_abi as A

    K, split, merge = launches
    args, stock = _qsa_inputs(rows, heads, kv_heads, 1027, A.PLAIN), stock_module()
    stock["qsa_sparse_paged_attention"](*args)
    K.qsa_sparse_paged_attention_pagemass(*args, abi=A.PLAIN, select_config=A.PLAIN.select_config(None, heads // kv_heads))
    shared = ("TOPK", "PAGE_SIZE", "GROUP_SIZE", "HEAD_DIM", "NUM_SPLITS", "NUM_TILES", "BLOCK_M", "BLOCK_N", "num_warps", "num_stages")
    ((grid, want),), ((ours, got),) = stock["_qsa_sparse_paged_gqa_splitk_kernel"].seen, split.seen
    assert grid == ours and {k: want[k] for k in shared} == {k: got[k] for k in shared}
    assert want["num_stages"] == 2 and want["num_warps"] in (2, 4)
    stock_merge = [(g, {k: v for k, v in kw.items() if k in ("NUM_SPLITS", "BLOCK_SPLITS", "num_warps", "num_stages")})
                   for g, kw in stock["_qsa_merge_splitk_kernel"].seen]
    assert stock_merge == [(g, {k: kw[k] for k in ("NUM_SPLITS", "BLOCK_SPLITS", "num_warps", "num_stages")}) for g, kw in merge.seen]


@pytest.mark.parametrize("interface", ["PLAIN", "PACKED"])
@pytest.mark.parametrize("config", [(16, 4, 5, 4), (64, 2, 2, 1), (32, 8, 3, 2)])
def test_r2_14_the_selected_warps_reach_both_interfaces(launches, interface, config):
    import torch

    from safeserve.integrations.vllm import qsa_abi as A

    K, split, merge = launches
    abi = getattr(A, interface)
    args = _qsa_inputs(3, 8, 2, 67, abi)
    kw = dict(output_gate=torch.zeros(3, 8, 16)) if abi.gated else {}
    ws = K.QSAPageMassWorkspace.allocate(1, 3, 8, 67, 4, "cpu")
    for observe in (None, ws):
        split.seen.clear(), merge.seen.clear()
        K.qsa_sparse_paged_attention_pagemass(*args, abi=abi, select_config=lambda *a: config, ws=observe, **kw)
        ((_, got),) = split.seen
        assert (got["BLOCK_N"], got["num_warps"], got["NUM_TILES"], got["NUM_SPLITS"]) == config
        assert got["num_stages"] == 2 and got["BLOCK_M"] == 4
        assert [(m["num_warps"], m["num_stages"]) for _, m in merge.seen] == [(2, 1)] * (config[3] > 1 or observe is not None)
    for warps in (0, 3):
        with pytest.raises(ValueError, match="tile configuration"):
            K.qsa_sparse_paged_attention_pagemass(*args, abi=abi, select_config=lambda *a: (16, warps, 5, 4), **kw)
