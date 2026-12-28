"""Regression for R6-01: an entry built directly from spellings keeps their ranges after later confirmations."""
import pytest

from safeserve import Role
from safeserve.quarantine import Quarantine, QuarantineEntry, Spelling

A = "Friday meeting confirmed for the reading room."
B = "Monday meeting confirmed for the training room."
OLD = A + " " + B
NEW = OLD.replace("Friday meeting", "Friday   meeting")
LATER = [(NEW.index("Monday"), len(NEW))]


def test_direct_entry_keeps_seeded_ranges_after_a_later_confirmation():
    seeded = Spelling(OLD, ((0, len(A)),))
    entry = QuarantineEntry(Role.TOOL_RESPONSE, "calendar", (seeded,))
    first = (0, NEW.index(" Monday"))
    assert entry.find(NEW) == [first]

    after = entry.confirm("calendar", NEW, LATER)
    assert after.find(NEW) == [first, LATER[0]]
    assert after.find(OLD) == [(0, len(A)), (OLD.index("Monday"), len(OLD))]

    store = Quarantine()
    store.add(Role.TOOL_RESPONSE, "calendar", OLD, seeded.spans)
    stored = store.add(Role.TOOL_RESPONSE, "calendar", NEW, LATER)
    assert after == stored


@pytest.mark.parametrize("order", [1, -1])
def test_direct_entry_seeds_marks_from_every_spelling(order):
    both = (Spelling(OLD, ((0, len(A)),)), Spelling(NEW, tuple(LATER)))[::order]
    entry = QuarantineEntry(Role.TOOL_RESPONSE, "calendar", both)
    third = OLD.replace("reading room", "reading  room")
    cut = third.index(" Monday")
    want = [(0, cut), (cut + 1, len(third))]
    assert entry.find(third) == want
    # A confirmation that adds nothing new must not lose either range.
    assert entry.confirm("calendar", third, [(0, 6)]).find(third) == want


def test_empty_entry_and_explicit_marks_are_left_alone():
    assert QuarantineEntry(Role.TOOL_RESPONSE, "calendar", ()).marks == ()
    entry = QuarantineEntry(Role.TOOL_RESPONSE, "calendar", (Spelling(OLD, ((0, len(A)),)),))
    copy = QuarantineEntry(entry.role, entry.source, entry.spellings, entry.marks)
    assert copy.marks is entry.marks
