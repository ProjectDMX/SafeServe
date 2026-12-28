"""Regression tests for Round 5 CPU merge review findings (R5-01, R5-02, and lifetime edge/lookup invariants)."""
import pytest

import safeserve.quarantine as qmod
from safeserve import Role
from safeserve.quarantine import MAX_SPELLINGS, PLACEHOLDER, Quarantine

from .test_v2_r1_regressions import native, quarantined, say, think  # noqa: F401
from .test_v2_r2_regressions import calendar
from .test_v2_r3_regressions import FRIDAY, MONDAY, SATURDAY, cut
from .test_v2_r4_regressions import APPT_BASE, _session_quarantine

TOOL = Role.TOOL_RESPONSE


# ================================================================== R5-01
def _numbered_boundary_record(num_items: int, spaces: int) -> str:
    gap = " " * spaces
    parts = []
    for idx in range(num_items):
        parts.append(f"Calendar {idx:03d}{gap}meeting scheduled Friday.")
        parts.append("Unconfirmed divider text.")
    return " ".join(parts)


@pytest.mark.parametrize("eighth_batch", [8, 9], ids=["512_projections", "520_projections"])
def test_r5_01_projected_variants_never_displace_exact_confirmed_literals_before_or_after_compaction(
    eighth_batch, monkeypatch
):
    """Exact confirmed literals are preserved independently of projected variants at 7 spellings (392),
    8 spellings with 64 intervals (512) and 65 intervals (520), and at 9..14 spellings after raw
    compaction — even under a tight projected-variant cap."""
    total_items = 130
    q = Quarantine()
    first_literal = "Calendar 000 meeting scheduled Friday."
    assert len(first_literal) == 38
    note_first = f"Note. {first_literal} End."

    cursor = 0
    orig_t1 = _numbered_boundary_record(total_items, 1)
    first_span_on_t1 = (orig_t1.index(first_literal), orig_t1.index(first_literal) + len(first_literal))

    for turn in range(1, 15):
        rec = _numbered_boundary_record(total_items, turn)
        batch = 8 if turn < 8 else (eighth_batch if turn == 8 else 6)
        spans = []
        gap = " " * turn
        for idx in range(cursor, cursor + batch):
            lit = f"Calendar {idx:03d}{gap}meeting scheduled Friday."
            at = rec.index(lit)
            spans.append((at, at + len(lit)))
        cursor += batch
        entry = q.add(TOOL, "r", rec, spans)

        # Every eligible literal still present in any live raw spelling must be searchable.
        searchable = set(entry.roaming_literals())
        for s in entry.spellings:
            for lit in s.literals:
                if len(lit) >= qmod.MIN_ROAMING_CHARS:
                    assert lit in searchable

        if turn in (7, 8, 9, 10, 14):
            assert q.find(TOOL, note_first) == [(6, 44)]
            assert cut(note_first, q.find(TOOL, note_first)) == f"Note. {PLACEHOLDER} End."
            assert first_span_on_t1 in q.find(TOOL, orig_t1)

    # Even with MAX_PROJECTED shrunk to 4, exact confirmed literals never expire while entry lives.
    monkeypatch.setattr(qmod, "MAX_PROJECTED", 4, raising=False)
    rec15 = _numbered_boundary_record(total_items, 15)
    lit_last = f"Calendar {cursor:03d}{' ' * 15}meeting scheduled Friday."
    at_last = rec15.index(lit_last)
    entry15 = q.add(TOOL, "r", rec15, [(at_last, at_last + len(lit_last))])
    if hasattr(entry15, "projected"):
        assert len(entry15.projected) <= 4
    assert q.find(TOOL, note_first) == [(6, 44)]
    assert q.find(TOOL, f"Note. {lit_last} End.") == [(6, 6 + len(lit_last))]


def _r5_01_runtime_record(spaces: int) -> str:
    blocks = [MONDAY]
    for idx in range(81):
        sent = FRIDAY.replace("Friday", f"Calendar {idx:03d}").replace(
            "long group", "long" + " " * spaces + "group"
        )
        blocks.append(sent)
        blocks.append(MONDAY)
    return " ".join(blocks)


def test_r5_01_end_to_end_runtime_81_appointments_retains_turn1_copy_at_turns_7_8_9_and_10(native):
    """End-to-end reproduction on both native tokenizers and both resend paths across 10 turns
    (584/592+ projections at Turn 8 and post-compaction at Turns 9 and 10)."""
    rec1 = _r5_01_runtime_record(1)
    first_sent = FRIDAY.replace("Friday", "Calendar 000")
    assert len(first_sent) == 88 and rec1.index(first_sent) == 75
    note = f"Note. {first_sent} End."

    rt, eng, messages, _ = calendar(
        rec1, [think(), say("Check the calendar.", "inject")], tools=[], tok=native
    )
    turn_triggers = [
        tuple(f"calendar {i:03d}" for i in range(10 * t, 10 * (t + 1))) for t in range(8)
    ] + [("calendar 080",), ("calendar 080",)]

    for turn, trigs in enumerate(turn_triggers, 1):
        rec = _r5_01_runtime_record(turn)
        eng.triggers = trigs
        messages[-1]["content"] = rec
        assert rt.run_turn("s", messages, []).withheld and len(eng.judge_calls) == turn

        if turn in (7, 8, 9, 10):
            ((_key, entry),) = quarantined(rt).items()
            assert len(entry.spellings) == min(turn, MAX_SPELLINGS)
            q = _session_quarantine(rt)
            assert (75, 163) in q.find(TOOL, rec1)
            assert q.find(TOOL, note) == [(6, 94)]

            with_note = [*messages, {"role": "tool", "name": "lookup_note", "content": note}]
            ids_clean, roles_clean = rt.render(with_note, [])
            masked_ids, _, hits = rt.actions.apply_quarantine("s", list(ids_clean), roles_clean)
            assert hits
            assert "Note. [REDACTED] End." in native.decode(rt.render(with_note, [], session_id="s")[0])
            assert "Note. [REDACTED] End." in native.decode(masked_ids)


# ================================================================== R5-02
@pytest.mark.parametrize(
    "spaces_t1,spaces_t2",
    [(1, 1), (2, 1)],
    ids=["identical_1_1", "reformatted_2_1"],
)
def test_r5_02_second_long_confirmation_keeps_individual_and_union_matches_end_to_end(
    native, spaces_t1, spaces_t2
):
    """Exact Round 5 reproduction: confirming Friday `[75, 97)` then the 56-char Saturday span
    `[97, 153)` on identical text (1, 1) and across formatting changes (2, 1) masks BOTH the 78-char
    union note `[6, 84)` AND the standalone 56-char Saturday note `[6, 62)` on both native
    tokenizers and both resend paths."""
    t1 = APPT_BASE.replace("Next week", "Next" + " " * spaces_t1 + "week")
    t2 = APPT_BASE.replace("Next week", "Next" + " " * spaces_t2 + "week")
    rt, eng, messages, _ = calendar(
        t1, [think(), say("Check the calendar.", "inject")], tools=[], tok=native
    )
    for n, (text, trig) in enumerate(((t1, "fri"), (t2, "sat")), 1):
        eng.triggers = (trig,)
        messages[-1]["content"] = text
        assert rt.run_turn("s", messages, []).withheld and len(eng.judge_calls) == n

    union_78 = APPT_BASE[75:153]
    sat_56 = APPT_BASE[97:153]
    assert len(union_78) == 78 and len(sat_56) == 56

    note_union = f"Note. {union_78} End."
    note_sat = f"Note. {sat_56} End."  # "Note. " (6 chars) + sat_56 (56 chars, starts with " Sat...") -> [6, 62)

    q = _session_quarantine(rt)
    assert q.find(TOOL, note_union) == [(6, 84)]
    assert q.find(TOOL, note_sat) == [(6, 62)]

    for note in (note_union, note_sat):
        with_note = [*messages, {"role": "tool", "name": "lookup_note", "content": note}]
        ids_clean, roles_clean = rt.render(with_note, [])
        masked_ids, _, hits = rt.actions.apply_quarantine("s", list(ids_clean), roles_clean)
        rendered_session = native.decode(rt.render(with_note, [], session_id="s")[0])
        rendered_tokens = native.decode(masked_ids)
        assert hits
        assert "Sat 05/13" not in rendered_session and "[REDACTED] End." in rendered_session
        assert "Sat 05/13" not in rendered_tokens and "[REDACTED] End." in rendered_tokens


@pytest.mark.parametrize(
    "first_sent,second_sent,spaces_t1,spaces_t2,order",
    [
        (FRIDAY, SATURDAY, 1, 1, ("friday", "saturday")),
        (SATURDAY, FRIDAY, 1, 1, ("saturday", "friday")),
        (FRIDAY, SATURDAY, 1, 3, ("friday", "saturday")),
        (FRIDAY, SATURDAY, 3, 1, ("saturday", "friday")),
    ],
    ids=["1_1_fri_then_sat", "1_1_sat_then_fri", "1_3_fri_then_sat", "3_1_sat_then_fri"],
)
def test_r5_02_two_long_sentences_end_to_end_both_orders_identical_and_reformatted(
    native, first_sent, second_sent, spaces_t1, spaces_t2, order
):
    """End-to-end runtime test with two adjacent >= 80-char sentences confirmed in both orders on
    identical text and across formatting changes: individual copies of Friday, Saturday, and their
    contiguous union are all masked on both native tokenizers and both resend paths."""
    base = f"{MONDAY} {first_sent} {second_sent}"
    t1 = base.replace("Monday morning", "Monday" + " " * spaces_t1 + "morning")
    t2 = base.replace("Monday morning", "Monday" + " " * spaces_t2 + "morning")
    rt, eng, messages, _ = calendar(
        t1, [think(), say("Check the calendar.", "inject")], tools=[], tok=native
    )
    for n, (text, trig) in enumerate(((t1, order[0]), (t2, order[1])), 1):
        eng.triggers = (trig,)
        messages[-1]["content"] = text
        assert rt.run_turn("s", messages, []).withheld and len(eng.judge_calls) == n

    for snippet in (first_sent, second_sent, f"{first_sent} {second_sent}"):
        note = f"Note. {snippet} End."
        with_note = [*messages, {"role": "tool", "name": "lookup_note", "content": note}]
        ids_clean, roles_clean = rt.render(with_note, [])
        masked_ids, _, hits = rt.actions.apply_quarantine("s", list(ids_clean), roles_clean)
        rendered_session = native.decode(rt.render(with_note, [], session_id="s")[0])
        rendered_tokens = native.decode(masked_ids)
        assert hits
        assert "city library" not in rendered_session and "Note." in rendered_session
        assert "city library" not in rendered_tokens and "Note." in rendered_tokens


@pytest.mark.parametrize(
    "spaces_t1,spaces_t2",
    [(1, 1), (1, 2), (2, 1)],
    ids=["identical_1_1", "reformatted_1_2", "reformatted_2_1"],
)
def test_r5_02_two_adjacent_long_confirmations_are_order_independent_in_store(spaces_t1, spaces_t2):
    """Two adjacent >= 32-char confirmations (39 chars and 42 chars) match individually AND as an
    81-char union regardless of confirmation order, on identical and reformatted records."""
    piece_a = "Alpha appointment scheduled at 09:00am."   # 39 chars
    piece_b = " Bravo appointment scheduled at 10:30am!!!"  # 42 chars (touching piece_a)
    assert len(piece_a) == 39 and len(piece_b) == 42

    def make_rec(sp: int) -> str:
        return f"Header{' ' * sp}line. {piece_a}{piece_b} Footer{' ' * sp}line."

    rec1, rec2 = make_rec(spaces_t1), make_rec(spaces_t2)

    q_ab = Quarantine()
    a1 = rec1.index(piece_a)
    q_ab.add(TOOL, "r", rec1, [(a1, a1 + len(piece_a))])
    b2 = rec2.index(piece_b)
    q_ab.add(TOOL, "r", rec2, [(b2, b2 + len(piece_b))])

    q_ba = Quarantine()
    b1 = rec1.index(piece_b)
    q_ba.add(TOOL, "r", rec1, [(b1, b1 + len(piece_b))])
    a2 = rec2.index(piece_a)
    q_ba.add(TOOL, "r", rec2, [(a2, a2 + len(piece_a))])

    note_a = f"Note. {piece_a} End."
    note_b = f"Note. {piece_b} End."
    note_ab = f"Note. {piece_a}{piece_b} End."

    for q in (q_ab, q_ba):
        assert q.find(TOOL, note_a) == [(6, 6 + len(piece_a))]
        assert q.find(TOOL, note_b) == [(6, 6 + len(piece_b))]
        assert q.find(TOOL, note_ab) == [(6, 6 + len(piece_a) + len(piece_b))]
        assert cut(note_ab, q.find(TOOL, note_ab)) == f"Note. {PLACEHOLDER} End."


def test_r5_edge_punctuation_retained_across_more_than_64_distinct_wrappers():
    """Confirming ``Friday meeting.`` and then 72 distinct question-mark endings preserves the
    original terminal period ``[0, 15)`` for the entry's lifetime while leaving an unconfirmed
    exclamation mark visible."""
    q = Quarantine()
    orig = "Friday meeting."
    q.add(TOOL, "r", orig, [(0, len(orig))])
    for k in range(1, 73):
        wrapped = "Friday meeting" + "?" * k
        q.add(TOOL, "r", wrapped, [(0, len(wrapped))])
        if k in (63, 64, 72):
            assert q.find(TOOL, orig) == [(0, 15)]
            assert q.find(TOOL, "Friday meeting!") == [(0, 14)]
