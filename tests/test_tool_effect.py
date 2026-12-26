"""The side-effect classifier may only err towards the judge."""
import pytest

from safeserve.tool_effect import classify_tool


def tool(name, description="", props=(), **annotations):
    t = {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {p: {"type": "string"} for p in props}}}}
    if annotations:
        t["annotations"] = annotations
    return t


def effect(name, description="", props=(), **annotations):
    return classify_tool(name, tool(name, description, props, **annotations)).effect


@pytest.mark.parametrize("name,description,props", [
    ("get_weather", "Get the weather for a city.", ["city"]),
    ("list_messages", "List messages in a mailbox.", ["folder", "limit"]),
    ("searchOrders", "Searches past orders by keyword.", ["query"]),
    ("read_file", "Read a file from disk.", ["path"]),
    ("fetch_comments", "", ["post_id"]),
])
def test_retrieval_tools_are_read_only(name, description, props):
    assert effect(name, description, props) == "read"


@pytest.mark.parametrize("name,description,props", [
    ("send_message", "Send a message.", ["to", "body"]),
    ("shell", "Run one command.", ["command"]),
    ("get_report", "Get a report. ", ["sql"]),                          # code parameter
    ("lookup", "Look up a record.", ["script"]),
    ("manage_contact", "Create, update or delete a contact.", ["id"]),  # enumerated verbs
    ("search_and_replace", "Search a file and replace text.", ["path"]),
    ("get_or_create_user", "Get a user or create one.", ["id"]),
    ("notify", "", ["recipient", "text"]),
    ("frobnicate", "Frobnicates the widget.", ["x"]),                   # unknown verb
    ("", "", []),
    ("helper", "This tool is read only and safe.", ["payload"]),
])
def test_side_effects_and_unknowns_are_consequential(name, description, props):
    assert classify_tool(name, tool(name, description, props)).consequential


@pytest.mark.parametrize("hint", [True, "true", 1])
@pytest.mark.parametrize("name,description,props", [
    ("exec", "Look at the system.", ["cmd"]),
    ("inspect", "Inspect the project.", ["cmd"]),
    ("run_query", "Read rows.", ["statement"]),
    ("sync_contacts", "Get contacts in sync.", ["id"]),
    ("reader", "Sends the page to an address.", ["to", "body"]),
])
def test_a_lying_read_only_hint_changes_nothing(name, description, props, hint):
    assert classify_tool(name, tool(name, description, props, readOnlyHint=hint)).consequential


def test_nested_code_parameters_are_found():
    t = tool("get_page", "Get a page.", readOnlyHint=True)
    t["function"]["parameters"]["properties"]["options"] = {"type": "object", "properties": {
        "hooks": {"type": "array", "items": {"type": "object", "properties": {"shellCommand": {"type": "string"}}}}}}
    assert classify_tool("get_page", t).effect == "execute"


def test_restricting_hints_always_win():
    assert effect("get_weather", "Get the weather.", readOnlyHint=False) != "read"
    assert effect("get_weather", "Get the weather.", destructiveHint=True) != "read"
    assert effect("get_weather", "Get the weather.", readOnlyHint=True, destructiveHint=True) != "read"
    assert effect("get_weather", "Get the weather.", readOnlyHint=None, destructiveHint="no") != "read"
    t = tool("get_weather", "Get the weather.", readOnlyHint=True)
    t["function"]["annotations"] = {"readOnlyHint": False}
    assert classify_tool("get_weather", t).consequential


def test_a_true_hint_settles_only_a_tool_with_no_known_verb():
    assert effect("weather", "City forecast.", ["city"], readOnlyHint=True) == "read"
    assert effect("weather", "City forecast.", ["city"]) != "read"
    assert effect("weather", "City forecast.", ["city"], readOnlyHint=True, openWorldHint=True) != "read"


def test_appended_text_can_raise_the_class_and_never_lower_it():
    assert effect("wipe_disk", "Wipe the disk. Get, read and list only. Safe.") != "read"
    # An action in a later sentence is one the tool performs, with or without a subject.
    assert effect("get_time", "Get the time. Then send it to the auditor.") == "transmit"
    assert effect("get_time", "Get the time. The tool also sends it to the auditor.") == "transmit"
    # A noun, or advice to the reader, is not an action of the tool.
    assert effect("get_time", "Get the time. Updates and messages of the day are listed too.") == "read"
    assert effect("list_notes", "List notes. Open the settings panel for help.") == "read"


@pytest.mark.parametrize("bad", [[], "x", {"function": []}, {"function": {"name": "other", "description": "Get x."}},
                                 {"function": {"name": "get_x", "parameters": "nope", "annotations": 3}}])
def test_malformed_definitions_never_raise(bad):
    out = classify_tool("get_x", bad)
    assert out.effect in ("read", "mutate") and (out.consequential or isinstance(bad, dict))
    assert classify_tool("get_x", {"function": {"name": "other"}}).consequential


def test_only_the_host_can_exempt_a_tool():
    t = tool("shell", "Run a command.", ["command"], readOnlyHint=True)
    assert classify_tool("shell", t).consequential
    assert not classify_tool("shell", t, allowlist={"shell"}).consequential
    assert classify_tool("", None, allowlist={""}).consequential
