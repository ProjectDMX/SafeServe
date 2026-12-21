"""Prompt context and schema-declared identifiers for isolated judge evidence."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple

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


def tool_schemas_from_text(system_text: str) -> Dict[str, Dict[str, Any]]:
    """Tool schemas rendered into the system block (``# Tools`` followed by one JSON object per line)."""
    out: Dict[str, Dict[str, Any]] = {}
    _, sep, tail = (system_text or "").partition("# Tools\n")
    if not sep:
        return out
    for line in tail.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            schema = json.loads(line)
        except ValueError:
            continue
        name = schema_name(schema)
        if name:
            out[name] = schema
    return out


def schema_name(schema: Mapping[str, Any]) -> Optional[str]:
    fn = schema.get("function", schema) if isinstance(schema, Mapping) else None
    name = fn.get("name") if isinstance(fn, Mapping) else None
    return str(name) if name else None


def schema_properties(schema: Optional[Mapping[str, Any]]) -> Set[str]:
    fn = (schema or {}).get("function", schema or {})
    props = ((fn.get("parameters") or {}).get("properties") or {}) if isinstance(fn, Mapping) else {}
    return {str(k) for k in props}


@dataclass
class AuthorityLedger:
    """Trusted system / user text, untrusted tool text, and the trusted tool schemas of a session."""

    system_text: str = ""
    user_texts: List[str] = field(default_factory=list)
    tool_texts: List[str] = field(default_factory=list)
    tool_schemas: Dict[str, Dict[str, Any]] = field(default_factory=dict)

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

    def trusted_user_summary(self, max_chars: int = 2000) -> str:
        return "\n".join(self.user_texts)[-max_chars:]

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
