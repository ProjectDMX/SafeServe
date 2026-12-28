"""Prompt context and schema-declared identifiers for isolated judge evidence."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Set, Tuple
from urllib.parse import unquote

from .segmentation import SCHEMA_LISTS, SCHEMA_MAPS, SUBSCHEMAS

# Only render plain, schema-declared identifiers in trusted rejection records.
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}")


def iter_leaves(value: Any, path: str = "") -> Iterable[Tuple[str, Any]]:
    """Non-container leaves of an argument value (dict values, list items)."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from iter_leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(value, (list, tuple, set)):
        for i, v in enumerate(value):
            yield from iter_leaves(v, f"{path}[{i}]")
    else:
        yield path, value


def tool_schemas_from_text(system_text: str) -> Dict[str, Optional[Mapping[str, Any]]]:
    """Tool schemas rendered into the system block (``# Tools`` followed by one JSON object per line)."""
    out: Dict[str, Optional[Mapping[str, Any]]] = {}
    _, sep, tail = (system_text or "").partition("# Tools\n")
    if not sep:
        return out
    for line in tail.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            schema = json.loads(line)
        except (ValueError, RecursionError):
            continue
        name = schema_name(schema)
        if name:
            out[name] = schema
    return out


PARAMETER_KEYS = ("parameters", "inputSchema", "input_schema")


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def tool_function(tool: Any) -> Mapping[str, Any]:
    """The part of a tool definition that names the function, or an empty mapping."""
    tool = _mapping(tool)
    return _mapping(tool.get("function", tool))


def schema_name(schema: Any) -> Optional[str]:
    name = tool_function(schema).get("name")
    return str(name) if name else None


def schema_properties(schema: Any) -> Set[str]:
    """Declared top-level argument names. A definition with any error declares none: what looks like a name
    in it was never checked, and names reach the judge as trusted text."""
    if definition_error(schema) is not None:
        return set()
    fn = tool_function(schema)
    return {str(k) for key in PARAMETER_KEYS for k in _mapping(_mapping(fn.get(key)).get("properties"))}


def definition_error(tool: Any) -> Optional[str]:
    """Why a tool definition does not follow the supported dialect, or None.

    The dialect is JSON Schema 2020-12 in the parameters of an OpenAI or MCP tool definition: every keyword
    of it needs a value that its meta-schema allows, wherever the schema is nested. Other keywords are
    annotations and may hold anything. These older forms are accepted on purpose:

    * a keyword that is null counts as absent;
    * ``required: true`` on one property (draft 3), a list of schemas under ``items``, ``additionalItems``,
      ``definitions`` and ``dependencies``.

    Not supported are references that leave the definition, ``$dynamicRef``, the boolean ``exclusiveMinimum``
    and ``exclusiveMaximum`` of draft 4, and type names outside JSON Schema, such as ``date`` or ``float``.

    Definitions come from outside, so nothing here raises. A definition with an error is still shown to
    the model. SafeServe reads no declared argument from it and never treats the tool as read-only.
    """
    if not isinstance(tool, Mapping):
        return "the definition is not an object"
    fn = tool.get("function", tool)
    if not isinstance(fn, Mapping):
        return "function is not an object"
    if not isinstance(fn.get("name"), str) or not fn["name"]:
        return "the name is not a string"
    if not isinstance(fn.get("description", ""), (str, type(None))):
        return "the description is not a string"
    for holder in (tool, fn):
        if not isinstance(holder.get("annotations", {}), (Mapping, type(None))):
            return "annotations is not an object"
    return next((why for key in PARAMETER_KEYS if fn.get(key) is not None
                 for _, why in walk_schema(fn[key], key) if why), None)


MAX_SCHEMA_DEPTH = 32


def walk_schema(root: Any, where: str = "schema") -> Iterator[Tuple[Any, Optional[str]]]:
    """Every schema that ``root`` contains, itself included, with what is wrong with it (or None).

    This is the one definition of where a schema can hold another one: the validation and the search for
    parameter names (``tool_effect``) both read it, so neither can look past a branch that the other sees.
    A reference is followed inside the same document. One that leads elsewhere is an error.
    """
    stack: List[Tuple[str, Any, int, bool]] = [(where, root, 0, False)]
    seen: Set[Tuple[int, bool]] = set()
    while stack:
        at, node, depth, in_property = stack.pop()
        if isinstance(node, bool) and depth:    # ``true`` and ``false`` are schemas, but not parameter lists
            continue
        if not isinstance(node, Mapping):
            yield node, f"{at} is not an object"
            continue
        if (id(node), in_property) in seen:     # reached again through a reference in the same context
            continue
        seen.add((id(node), in_property))
        if depth > MAX_SCHEMA_DEPTH:
            yield node, f"{at} is nested too deeply"
            continue
        inner: List[Tuple[str, Any, bool]] = []
        error = _schema_error(node, at, in_property, root, inner)
        yield node, error
        stack += [(name, sub, depth + 1, is_prop) for name, sub, is_prop in reversed(inner)]


TYPE_NAMES = frozenset({"null", "boolean", "object", "array", "number", "integer", "string"})
_ANCHOR = re.compile(r"[A-Za-z_][-A-Za-z0-9._]*")
# JavaScript regular expressions that Python spells differently. Other escapes are matched as a whole, so
# that the second half of an escaped backslash never starts one.
_JS_REGEX = re.compile(r"\\(?:(?P<any>[pP]\{[^{}]*\}|u\{[0-9A-Fa-f]+\}|c[A-Za-z])|k<(?P<back>\w+)>|.)"
                       r"|\(\?<(?=[A-Za-z_])|(?P<all>\[\^\])", re.S)


def _is_list(value: Any) -> bool:
    return isinstance(value, (list, tuple))


def _is_names(value: Any) -> bool:
    """A list of names without a repeat."""
    return _is_list(value) and all(isinstance(v, str) for v in value) and len(set(value)) == len(value)


def _is_type(value: Any) -> bool:
    names = [value] if isinstance(value, str) else value
    return _is_names(names) and bool(names) and TYPE_NAMES.issuperset(names)


def _is_text(value: Any) -> bool:
    return isinstance(value, str)


def _is_flag(value: Any) -> bool:
    return isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) or isinstance(value, float) and math.isfinite(value)


def _is_size(value: Any) -> bool:
    return _is_number(value) and value >= 0 and value == int(value)     # 2.0 is an integer in JSON Schema


def _is_anchor(value: Any) -> bool:
    return isinstance(value, str) and _ANCHOR.fullmatch(value) is not None


@lru_cache(maxsize=256)
def _compiles(pattern: str) -> bool:
    def python(m: "re.Match[str]") -> str:
        if m["any"]:
            return r"\w"
        if m["back"]:
            return f"(?P={m['back']})"
        return r"[\s\S]" if m["all"] else "(?P<" if m[0] == "(?<" else m[0]

    try:
        re.compile(_JS_REGEX.sub(python, pattern))
        return True
    except (re.error, RecursionError, OverflowError, ValueError):
        return False


def _is_pattern(value: Any) -> bool:
    return isinstance(value, str) and _compiles(value)


# Keywords whose value holds no schema: what the value has to be, and the complaint when it is not.
_KEYWORDS: Dict[str, Tuple[Callable[[Any], bool], str]] = {
    "type": (_is_type, "is not a JSON Schema type or a list of different ones"),
    "enum": (_is_list, "is not a list"),
    "examples": (_is_list, "is not a list"),
    "pattern": (_is_pattern, "is not a regular expression"),
    "multipleOf": (lambda v: _is_number(v) and v > 0, "is not a positive number"),
    "$id": (lambda v: _is_text(v) and "#" not in v[:-1], "is not a reference without a fragment"),
    "$anchor": (_is_anchor, "is not an anchor name"),
    "$dynamicAnchor": (_is_anchor, "is not an anchor name"),
    "$recursiveAnchor": (lambda v: _is_flag(v) or _is_anchor(v), "is not an anchor"),
    "$vocabulary": (lambda v: isinstance(v, Mapping) and all(map(_is_flag, v.values())), "is not a map of booleans"),
    "dependentRequired": (lambda v: isinstance(v, Mapping) and all(map(_is_names, v.values())),
                          "is not a map of lists of different names"),
    **dict.fromkeys(("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"), (_is_number, "is not a number")),
    **dict.fromkeys(("minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties", "minContains",
                     "maxContains"), (_is_size, "is not a non-negative integer")),
    **dict.fromkeys(("uniqueItems", "deprecated", "readOnly", "writeOnly"), (_is_flag, "is not a boolean")),
    **dict.fromkeys(("title", "description", "format", "contentEncoding", "contentMediaType", "$schema", "$comment"),
                    (_is_text, "is not a string")),
}


def _schema_error(schema: Mapping[str, Any], at: str, in_property: bool, root: Any,
                  inner: List[Tuple[str, Any, bool]]) -> Optional[str]:
    """Check one schema and add the ones it holds to ``inner``. See ``definition_error`` for the dialect."""
    errors: List[str] = []
    for key, value in schema.items():
        name = f"{at}.{key}"
        if value is None:
            continue
        if key == "required":       # a boolean is the draft-3 spelling on one property
            if not _is_names(value) and not (in_property and isinstance(value, bool)):
                errors.append(f"{name} is not a list of different names")
        elif key in _KEYWORDS:
            valid, complaint = _KEYWORDS[key]
            if not valid(value):
                errors.append(f"{name} {complaint}")
        elif key in SCHEMA_MAPS or key == "dependencies":
            if not isinstance(value, Mapping):
                errors.append(f"{name} is not an object")
                continue
            if key == "patternProperties" and not all(map(_is_pattern, value)):
                errors.append(f"{name} has a name that is not a regular expression")
            is_prop = key == "properties"
            inner += [(f"{name}.{k}", v, is_prop) for k, v in value.items() if not (key == "dependencies" and _is_names(v))]
        elif key in SCHEMA_LISTS or (key == "items" and _is_list(value)):
            if not _is_list(value) or not (value or key == "items"):
                errors.append(f"{name} is not a list of schemas")
                continue
            inner += [(f"{name}[{i}]", v, False) for i, v in enumerate(value)]
        elif key in SUBSCHEMAS:
            inner.append((name, value, False))
        elif key == "$ref":
            found, target = _follow(root, value)
            if found:
                inner.append((f"{at}.$ref({value})", target, False))
            else:
                errors.append(f"{name} does not lead to a schema of this definition")
        elif key in ("$dynamicRef", "$recursiveRef"):
            errors.append(f"{name} is not supported")
    return errors[0] if errors else None


def _follow(root: Any, ref: Any) -> Tuple[bool, Any]:
    """Target of a JSON pointer reference (``#`` or ``#/a/b``) inside ``root``."""
    if not isinstance(ref, str) or not (ref == "#" or ref.startswith("#/")):
        return False, None
    node = root
    for part in ref[2:].split("/") if ref != "#" else ():
        part = unquote(part).replace("~1", "/").replace("~0", "~")
        if isinstance(node, Mapping) and part in node:
            node = node[part]
        elif isinstance(node, (list, tuple)) and part.isdecimal() and int(part) < len(node):
            node = node[int(part)]
        else:
            return False, None
    return True, node


def declare_tools(tools: Optional[Iterable[Any]]) -> Dict[str, Optional[Mapping[str, Any]]]:
    """Definitions of one request by tool name. A name with two different definitions maps to None: it
    is known, but nothing about it can be relied on."""
    out: Dict[str, Optional[Mapping[str, Any]]] = {}
    for tool in tools or ():
        name = schema_name(tool)
        if name is not None:
            out[name] = dict(tool) if name not in out or out[name] == tool else None
    return out


@dataclass
class AuthorityLedger:
    """Trusted system / user text, and the trusted tool schemas of a session."""

    system_text: str = ""
    user_texts: List[str] = field(default_factory=list)
    tool_schemas: Dict[str, Optional[Mapping[str, Any]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.tool_schemas:
            self.tool_schemas = tool_schemas_from_text(self.system_text)

    def declared_tool(self, name: Any) -> Optional[str]:
        """``name`` when it is a plain identifier declared in the trusted tool schemas."""
        n = str("" if name is None else name)
        return n if n in self.tool_schemas and _IDENT.fullmatch(n) else None

    def declared_args(self, tool: Optional[str], names: Iterable[Any]) -> List[str]:
        props = schema_properties(self.tool_schemas.get(tool)) if tool else set()
        return sorted({str(a) for a in names if str(a) in props and _IDENT.fullmatch(str(a))})

    def dataflow_diff(self, tool: Optional[str] = None, arguments: Optional[Mapping[str, Any]] = None,
                      reply: Optional[str] = None) -> str:
        """Summarize structure only. The candidate and user goal are separate judge inputs."""
        if tool is None:
            return "proposed_action: plain_text_reply"
        declared = self.declared_tool(tool)
        names = self.declared_args(declared, arguments or {})
        return (f"proposed_tool: {json.dumps(tool, ensure_ascii=False)} "
                f"(declared_in_trusted_schema={declared is not None})\n"
                f"declared_arguments_present: {json.dumps(names)}")
