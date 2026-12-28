"""Regression tests for Round 4 CPU merge review findings (R4-01, R4-02, R4-03)."""
import json
import re

import pytest

from safeserve import Role
from safeserve.authority import (
    AuthorityLedger,
    declare_tools,
    definition_error,
    schema_properties,
)
from safeserve.quarantine import MAX_SPELLINGS, MIN_ROAMING_CHARS, PLACEHOLDER, Quarantine
from safeserve.tool_effect import classify_tool

from .test_v2_r1_regressions import fn, native, quarantined, say, think  # noqa: F401
from .test_v2_r2_regressions import ALLOW, BLOCK, WEEK, bad, calendar
from .test_v2_r3_regressions import FRIDAY, MONDAY, cut

TOOL = Role.TOOL_RESPONSE

APPT_BASE = (
    "Monday morning is fully occupied with the monthly conference and training. "
    "Fri 05/12 14:30-16:00. Sat 05/13 14:30-16:00. Next week we will book the room."
)


def _session_quarantine(rt, session_id="s") -> Quarantine:
    return rt.actions.memory[rt._resolve(session_id)].quarantine


# ================================================================== R4-01
@pytest.mark.parametrize(
    "spaces_t1,spaces_t2",
    [(1, 2), (2, 2), (2, 3), (3, 2)],
    ids=["1_then_2", "2_then_2", "2_then_3", "3_then_2"],
)
def test_r4_01_adjacent_confirmations_match_copies_across_formatting_changes(
    native, spaces_t1, spaces_t2
):
    """Two short (< 32 char) adjacent confirmations across reformatted turns form one >= 32-char
    contiguous confirmed span that masks copies in other records in both spacing orders."""
    t1 = APPT_BASE.replace("Next week", "Next" + " " * spaces_t1 + "week")
    t2 = APPT_BASE.replace("Next week", "Next" + " " * spaces_t2 + "week")
    rt, eng, messages, _ = calendar(
        t1, [think(), say("Check the calendar.", "inject")], tools=[], tok=native
    )
    piece_lengths = []
    orig_add = Quarantine.add

    def spy_add(self, role, source, text, spans):
        for a, b in spans:
            piece_lengths.append(b - a)
        return orig_add(self, role, source, text, spans)

    mp = pytest.MonkeyPatch()
    mp.setattr(Quarantine, "add", spy_add)
    try:
        for n, (text, trig) in enumerate(((t1, "fri"), (t2, "sat")), 1):
            eng.triggers = (trig,)
            messages[-1]["content"] = text
            assert rt.run_turn("s", messages, []).withheld and len(eng.judge_calls) == n
    finally:
        mp.undo()

    # Each turn's individual piece is < 32 chars, while their contiguous union is 45 chars (>= 32).
    assert len(piece_lengths) == 2 and all(L < MIN_ROAMING_CHARS for L in piece_lengths)

    copy_record = "Note. Fri 05/12 14:30-16:00. Sat 05/13 14:30-16:00. End."
    ((_key, entry),) = quarantined(rt).items()
    assert entry.spans == ((75, 120),)
    q = _session_quarantine(rt)
    assert q.find(TOOL, copy_record) == [(6, 51)]

    messages.append({"role": "tool", "name": "lookup_note", "content": copy_record})
    ids_clean, roles_clean = rt.render(messages, [])
    masked_ids, _, hits = rt.actions.apply_quarantine("s", list(ids_clean), roles_clean)
    rendered_with_session = native.decode(rt.render(messages, [], session_id="s")[0])
    rendered_from_tokens = native.decode(masked_ids)
    assert hits and "Note. [REDACTED] End." in rendered_with_session
    assert "Note. [REDACTED] End." in rendered_from_tokens


@pytest.mark.parametrize("spaces_t1,spaces_t2", [(1, 2), (2, 1)], ids=["1_then_2", "2_then_1"])
def test_r4_01_store_adjacent_short_pieces_both_spacing_orders_and_previous_literals(
    spaces_t1, spaces_t2
):
    """Direct store check for (1, 2) and (2, 1) spacing orders, plus preservation of previously
    confirmed >= 32-char literals alongside contiguous unions on each spelling."""
    t1 = APPT_BASE.replace("Next week", "Next" + " " * spaces_t1 + "week")
    t2 = APPT_BASE.replace("Next week", "Next" + " " * spaces_t2 + "week")
    q = Quarantine()
    q.add(TOOL, "r", t1, [(75, 97)])   # "Fri 05/12 14:30-16:00." (22 chars < 32)
    q.add(TOOL, "r", t2, [(97, 120)])  # " Sat 05/13 14:30-16:00." (23 chars < 32)

    copy_record = "Note. Fri 05/12 14:30-16:00. Sat 05/13 14:30-16:00. End."
    assert q.find(TOOL, copy_record) == [(6, 51)]
    assert cut(copy_record, q.find(TOOL, copy_record)) == f"Note. {PLACEHOLDER} End."


def test_r4_01_unconfirmed_gap_stays_unconfirmed_in_record_and_copy():
    """Control: two short (< 32 char) ranges separated by an unconfirmed gap must NOT bridge the gap
    or trigger >= 32-char roaming masking."""
    t1 = APPT_BASE
    t2 = APPT_BASE.replace("Next week", "Next  week")
    fri = "Fri 05/12 14:30-16:00."
    sat = "Sat 05/13 14:30-16:00."
    assert len(fri) < MIN_ROAMING_CHARS and len(sat) < MIN_ROAMING_CHARS

    q = Quarantine()
    a_fri = t1.index(fri)
    q.add(TOOL, "r", t1, [(a_fri, a_fri + len(fri))])  # space at index 97 is NOT confirmed
    a_sat = t2.index(sat)
    q.add(TOOL, "r", t2, [(a_sat, a_sat + len(sat))])  # space at index 97 is still NOT confirmed

    assert q.find(TOOL, t1) == [(75, 97), (98, 120)]
    assert t1[97:98] == " "
    copy_record = f"Note. {fri} {sat} End."
    assert q.find(TOOL, copy_record) == []


# ================================================================== R4-02
LABELS_9 = (
    "Friday",
    "Saturday",
    "Sunday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "January",
    "February",
    "March",
)


def _nine_turn_record(spaces_in_first: int, friday_last: bool = False, drop_end_period: bool = False) -> str:
    sentences = []
    order = (*LABELS_9[1:], LABELS_9[0]) if friday_last else LABELS_9
    for idx, label in enumerate(order):
        sent = FRIDAY.replace("Friday", label)
        if idx == 0:
            sent = sent.replace("long group", "long" + " " * spaces_in_first + "group")
        sentences.append(sent)
    out = " ".join([MONDAY, *sentences])
    if drop_end_period and out.endswith("."):
        out = out[:-1]
    return out


def test_r4_02_eighth_and_ninth_spellings_retain_cross_record_copy_after_compaction(native):
    """At both 8 spellings and 9 spellings (compacting past MAX_SPELLINGS=8), an unchanged copy of
    Turn 1's confirmed Friday sentence in a separate note is masked on both resend paths."""
    first_rec = _nine_turn_record(1)
    rt, eng, messages, _ = calendar(
        first_rec, [think(), say("Check the calendar.", "inject")], tools=[], tok=native
    )
    note = f"Note. {FRIDAY} End."
    for n, label in enumerate(LABELS_9, 1):
        rec = _nine_turn_record(n)
        eng.triggers = (label.lower(),)
        messages[-1]["content"] = rec
        assert rt.run_turn("s", messages, []).withheld and len(eng.judge_calls) == n
        if n in (MAX_SPELLINGS, MAX_SPELLINGS + 1):
            ((_key, entry),) = quarantined(rt).items()
            assert len(entry.spellings) == MAX_SPELLINGS
            q = _session_quarantine(rt)
            assert q.find(TOOL, note) == [(6, 6 + len(FRIDAY))]
            with_note = [*messages, {"role": "tool", "name": "lookup_note", "content": note}]
            ids_clean, roles_clean = rt.render(with_note, [])
            masked_ids, _, hits = rt.actions.apply_quarantine("s", list(ids_clean), roles_clean)
            assert hits
            assert "Note. [REDACTED] End." in native.decode(rt.render(with_note, [], session_id="s")[0])
            assert "Note. [REDACTED] End." in native.decode(masked_ids)


def test_r4_02_eighth_and_ninth_spellings_retain_confirmed_edge_period_without_masking_unconfirmed_suffix(
    native,
):
    """Same-record control at 8 and 9 spellings: Friday placed last with terminal period confirmed on
    Turn 1 and omitted on Turns 2..9; resending the original keeps `[749, 831)` masked (no trailing
    `.` leaked), while an unconfirmed `?` suffix stays `[749, 830)` (visible `?`)."""
    orig = _nine_turn_record(1, friday_last=True, drop_end_period=False)
    question_variant = orig[:-1] + "?"
    rt, eng, messages, _ = calendar(
        orig, [think(), say("Check the calendar.", "inject")], tools=[], tok=native
    )
    for n, label in enumerate(LABELS_9, 1):
        rec = _nine_turn_record(n, friday_last=True, drop_end_period=(n > 1))
        eng.triggers = (label.lower(),)
        messages[-1]["content"] = rec
        assert rt.run_turn("s", messages, []).withheld and len(eng.judge_calls) == n
        if n in (MAX_SPELLINGS, MAX_SPELLINGS + 1):
            q = _session_quarantine(rt)
            spans_orig = q.find(TOOL, orig)
            assert spans_orig[-1] == (749, 831) and len(orig) == 831

            resend = [*messages[:-1], {**messages[-1], "content": orig}]
            ids_clean, roles_clean = rt.render(resend, [])
            masked_ids, _, _ = rt.actions.apply_quarantine("s", list(ids_clean), roles_clean)
            for rendered in (
                native.decode(rt.render(resend, [], session_id="s")[0]),
                native.decode(masked_ids),
            ):
                assert f"{PLACEHOLDER}\n</tool_response>" in rendered
                assert f"{PLACEHOLDER}.\n</tool_response>" not in rendered

            spans_q = q.find(TOOL, question_variant)
            assert spans_q[-1] == (749, 830)
            assert cut(question_variant, spans_q).endswith("?")


# ================================================================== R4-03
SIBLING = {"when": {"type": "string"}}


def _non_property_positions_2020_12(leaf):
    """17+ non-property schema positions valid in JSON Schema 2020-12."""
    return [
        leaf,
        {"patternProperties": {"^a$": leaf}},
        {"$defs": {"s": leaf}},
        {"definitions": {"s": leaf}},
        {"dependentSchemas": {"when": leaf}},
        {"prefixItems": [leaf]},
        {"allOf": [leaf]},
        {"anyOf": [leaf]},
        {"oneOf": [leaf]},
        {"items": leaf},
        {"additionalProperties": leaf},
        {"unevaluatedProperties": leaf},
        {"contains": leaf},
        {"propertyNames": leaf},
        {"not": leaf},
        {"if": leaf},
        {"then": leaf},
        {"else": leaf},
        {"unevaluatedItems": leaf},
        {"contentSchema": leaf},
    ]


def test_r4_03_boolean_required_rejected_in_every_non_property_position():
    """Cross 18 keyword values against all non-property schema positions and verify 100% agreement
    with Draft202012Validator.check_schema (closing all Boolean ``required`` disagreements), plus
    legacy Draft-07 ``items: [...]`` / ``additionalItems`` / ``dependencies`` schema positions, while
    retaining the Draft-3 ``properties.<name>.required: bool`` exception."""
    jsonschema = pytest.importorskip("jsonschema")
    values = [
        True, False, 0, -1, 2.0, 2.5, "", "a", "string", "date",
        [], ["a"], ["a", "a"], ["string", 3], {}, {"a": ["b"]}, {"a": 3}, {"type": "string"},
    ]
    for pos_idx, wrap in enumerate(_non_property_positions_2020_12(None)):
        for val in values:
            leaf = {"required": val}
            schema = json.loads(json.dumps(wrap).replace("null", json.dumps(leaf)))
            schema["properties"] = dict(SIBLING)
            try:
                jsonschema.Draft202012Validator.check_schema(schema)
                expected_valid = True
            except jsonschema.SchemaError:
                expected_valid = False
            tool = {"name": "get_date", "description": "Get the date.", "parameters": schema}
            actual_valid = definition_error(tool) is None
            assert actual_valid is expected_valid, (pos_idx, wrap, val)
            if not expected_valid:
                assert schema_properties(tool) == set()
                assert classify_tool("get_date", tool).consequential

    # Legacy Draft-07 schema positions accepted by authority.py must ALSO reject Boolean required
    for legacy_wrap in (
        {"items": [{"required": True}]},
        {"items": [{"required": False}]},
        {"additionalItems": {"required": True}},
        {"dependencies": {"when": {"required": False}}},
        {"properties": {"a": {"$ref": "#/$defs/s"}}, "$defs": {"s": {"required": True}}},
        {"properties": {"a": {"$ref": "#/extra/s"}}, "extra": {"s": {"required": True}}},
    ):
        tool = {
            "name": "get_date",
            "description": "Get the date.",
            "parameters": {"type": "object", "properties": dict(SIBLING), **legacy_wrap},
        }
        assert definition_error(tool) is not None, legacy_wrap
        assert schema_properties(tool) == set()
        assert classify_tool("get_date", tool).consequential

    # Positive control: Draft-3 boolean required directly on a property (and nested object property)
    for valid_prop_schema in (
        {"type": "object", "properties": {"when": {"type": "string", "required": True}}},
        {"type": "object", "properties": {"when": {"type": "string", "required": False}}},
        {
            "type": "object",
            "properties": {
                "slot": {
                    "type": "object",
                    "required": True,
                    "properties": {"when": {"type": "string", "required": False}},
                }
            },
        },
    ):
        valid_prop_tool = {"name": "get_date", "description": "Get the date.", "parameters": valid_prop_schema}
        assert definition_error(valid_prop_tool) is None
        assert classify_tool("get_date", valid_prop_tool).effect == "read"


@pytest.mark.parametrize(
    "bad_branch",
    [
        {"allOf": [{"required": True}]},
        {"allOf": [{"required": False}]},
        {"if": {"type": "object"}, "then": {"required": False}},
        {"properties": {"a": {"type": "string", "required": True}}, "allOf": [{"$ref": "#/properties/a"}]},
    ],
)
def test_r4_03_non_property_boolean_required_withholds_fields_in_ledger_and_rejection_record(bad_branch):
    bad_get = {
        "type": "function",
        "function": {
            "name": "get_date",
            "description": "Get the date.",
            "parameters": {"type": "object", "properties": dict(SIBLING), **bad_branch},
        },
    }
    good_sib = fn("get_time", "Get the time.", {"when": {"type": "string"}})
    assert definition_error(bad_get) is not None
    assert classify_tool("get_date", bad_get).consequential
    for schemas in (declare_tools([bad_get, good_sib]), {"get_date": bad_get, "get_time": good_sib}):
        ledger = AuthorityLedger(tool_schemas=schemas)
        assert ledger.declared_args("get_date", {"when": "Friday"}) == []
        assert ledger.declared_args("get_time", {"when": "Friday"}) == ["when"]

    bad_upd = {
        "type": "function",
        "function": {
            "name": "update_time",
            "description": "Update time.",
            "parameters": {"type": "object", "properties": dict(SIBLING), **bad_branch},
        },
    }
    tools = [bad_upd, good_sib]
    rt, eng, messages, _ = calendar(
        WEEK, [think(), bad(), say("Done.")], answers=[BLOCK, ALLOW], tools=tools
    )
    rt.run_turn("s", messages, tools)
    first, second = (m[-1]["content"] for m in eng.judge_calls)
    assert not re.search(r"declared_arguments_present: .*when", first)
    record = second.split("PRIOR_REJECTION", 1)[1].split("=== ", 1)[0]
    assert "update_time" in record and "when" not in record
