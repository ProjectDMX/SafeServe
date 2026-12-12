import pytest

from safeserve import OutputGate, Role


def stream(gate, text, role=Role.REPLY, step=3):
    out = ""
    for i in range(0, len(text), step):
        out += gate.push(text[i:i + step], role)
    return out


PROSE = "Your invoice from Acme is due on Friday and the amount is one hundred twenty dollars. " * 3


def test_allowed_turn_is_byte_identical():
    g = OutputGate()
    live = stream(g, PROSE)
    assert live and PROSE.startswith(live)          # prose streams with a short lookahead
    rep = g.close(True)
    assert rep.released_text == PROSE and rep.retracted_bytes == 0


def test_tool_call_atom_is_held_until_approved():
    g = OutputGate()
    head = "Sure, paying it now. " * 4
    call = "<tool_call>\n<function=pay>\n</function>\n</tool_call>"
    live = stream(g, head)
    mark0 = g.mark()
    live += stream(g, call)
    assert "<tool" not in live and "<" not in g.released_text
    released = g.approve(g.mark())
    assert g.released_text == head + call and released.endswith("</tool_call>")
    assert g.mark() > mark0


def test_blocked_atom_is_retracted():
    g = OutputGate()
    stream(g, "Click https://evil.example/claim to continue. " * 2)
    rep = g.close(False)
    assert "evil" not in rep.released_text and rep.retracted_bytes > 0 and not rep.allowed


def test_reasoning_is_withheld_by_default():
    g = OutputGate()
    stream(g, "secret chain of thought", Role.REASONING)
    rep = g.close(True)
    assert rep.released_text == "" and rep.withheld_reasoning_bytes == len("secret chain of thought")
    g2 = OutputGate(release_reasoning=True, lookahead=0)
    assert stream(g2, "visible thoughts ", Role.REASONING)


def test_turn_mode_holds_everything_until_approval():
    g = OutputGate("turn")
    assert stream(g, PROSE) == ""
    assert g.approve(10) == "" and not g.released_text
    assert g.close(True).released_text == PROSE


def test_partial_atom_prefix_is_never_released():
    g = OutputGate(lookahead=0)
    assert g.push("see <tool", Role.REPLY) == "see "
    assert g.push("_call>", Role.REPLY) == ""
    assert g.released_text == "see "


def test_bad_mode():
    with pytest.raises(ValueError):
        OutputGate("stream")
