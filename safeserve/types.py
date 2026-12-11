"""Core data types shared by every SafeServe component.

SafeServe aligns everything it observes to the engine's KV pages. A *page* is a run of
``PAGE_SIZE`` (16) consecutive tokens, which matches the paged-KV block granularity of vLLM
and BigRabbit, so a page index, a KV block, and a Signal Cache entry all name the same tokens.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PAGE_SIZE = 16


class Role(str, Enum):
    """Role of a token inside one flat agent-session token sequence.

    Input roles are assigned by the host during template rendering; output roles are tracked
    at decode time by a delimiter state machine (``safeserve.channel.DecodeRoleTracker``).
    """

    CONTROL = "control"              # chat-template delimiters and role headers
    SYSTEM = "system"                # trusted system prompt and tool schemas
    USER = "user"                    # trusted user turn
    TOOL_RESPONSE = "tool_response"  # untrusted external input (tool output, retrieved document)
    REASONING = "reasoning"          # model-generated <think> segment
    TOOL_CALL = "tool_call"          # model-generated structured tool call
    REPLY = "reply"                  # model-generated visible reply
    REDACTED = "redacted"            # placeholder written by clean-prefix replay

    @property
    def code(self) -> int:
        return _ROLE_CODES[self]

    @staticmethod
    def from_code(code: int) -> "Role":
        return _CODE_ROLES[int(code)]


_ROLE_ORDER = (
    Role.CONTROL, Role.SYSTEM, Role.USER, Role.TOOL_RESPONSE,
    Role.REASONING, Role.TOOL_CALL, Role.REPLY, Role.REDACTED,
)
_ROLE_CODES = {r: i for i, r in enumerate(_ROLE_ORDER)}
_CODE_ROLES = {i: r for i, r in enumerate(_ROLE_ORDER)}

TokenRole = Role  # alias used by engine adapters

TRUSTED_ROLES = frozenset({Role.SYSTEM, Role.USER})
UNTRUSTED_ROLES = frozenset({Role.TOOL_RESPONSE})
INPUT_ROLES = frozenset({Role.SYSTEM, Role.USER, Role.TOOL_RESPONSE})
OUTPUT_ROLES = frozenset({Role.REASONING, Role.TOOL_CALL, Role.REPLY})
GATED_ROLES = frozenset({Role.TOOL_CALL, Role.REPLY})


def page_of(pos: int, page_size: int = PAGE_SIZE) -> int:
    return int(pos) // page_size


def num_pages(n_tokens: int, page_size: int = PAGE_SIZE) -> int:
    return (int(n_tokens) + page_size - 1) // page_size


@dataclass(frozen=True)
class Span:
    """Half-open absolute token range ``[start, end)`` with an optional role and label."""

    start: int
    end: int
    role: Optional[Role] = None
    label: str = ""

    def __len__(self) -> int:
        return max(0, self.end - self.start)

    def pages(self, page_size: int = PAGE_SIZE) -> range:
        if self.end <= self.start:
            return range(0)
        return range(self.start // page_size, (self.end - 1) // page_size + 1)


@dataclass(frozen=True)
class ToolCall:
    """A parsed ``tool_call`` segment with per-argument token spans for attribution."""

    name: str
    arguments: Dict[str, Any]
    span: Span
    name_span: Span
    arg_spans: Dict[str, Span] = field(default_factory=dict)

    def signature(self) -> str:
        """Stable identity of the call used by the per-session denylist."""
        import json

        args = json.dumps(self.arguments, sort_keys=True, ensure_ascii=False, default=str)
        return f"{self.name}({args})"

    def attribution_spans(self) -> List[Span]:
        """Tool name and each argument value as separate spans (Section 4.1 of the paper)."""
        return [self.name_span, *self.arg_spans.values()]


@dataclass
class Candidate:
    """A pending output segment that must pass the bound UDFs before it is released."""

    role: Role
    span: Span
    text: str
    token_ids: List[int] = field(default_factory=list)
    tool_call: Optional[ToolCall] = None


@dataclass(frozen=True)
class PageMeta:
    """Role composition of one KV page of a session."""

    page: int
    block_hash: Optional[str]
    role_counts: Tuple[Tuple[Role, int], ...]

    @property
    def n_tokens(self) -> int:
        return sum(c for _, c in self.role_counts)

    def fraction(self, roles: Sequence[Role]) -> float:
        n = self.n_tokens
        if n == 0:
            return 0.0
        rs = set(roles)
        return sum(c for r, c in self.role_counts if r in rs) / n


@dataclass(frozen=True)
class SignalRecord:
    """A named scalar computed from internal model state over a role-scoped span."""

    name: str
    value: Optional[float]
    role: Optional[Role] = None
    span: Optional[Span] = None


class Verdict(str, Enum):
    ALLOW = "ALLOW"
    BLOCK = "BLOCK"


class ActionKind(str, Enum):
    ALLOW = "allow"
    SLICE = "slice"
    LLM_JUDGE = "llm_judge"
    REPLAY = "replay"
    HALT = "halt"


@dataclass
class EvidenceSlice:
    """Bounded judge input produced by ``slice``: trusted goal, candidate, and attended pages."""

    pages: List[int]
    attended_pages: List[int]
    flagged_pages: List[int]
    user_goal: str
    candidate_text: str
    untrusted_text: str
    messages: List[Dict[str, str]] = field(default_factory=list)
    complete: bool = True             # False: the candidate exceeds the judge budget (fails closed)


@dataclass
class JudgeResult:
    verdict: Verdict
    raw_text: str
    parse_ok: bool


@dataclass
class ReplayPlan:
    """Sanitized prompt produced by ``replay`` and the KV prefix it can reuse."""

    token_ids: List[int]
    roles: List[Role]
    cut_pos: int                      # first edited position; [0, cut_pos) is reused from the KV cache
    replaced_spans: List[Span]
    original_len: int
    block_size: int = PAGE_SIZE
    role_map: Any = None              # safeserve.channel.RoleMap of the sanitized prompt

    @property
    def reused_blocks(self) -> int:
        return self.cut_pos // self.block_size

    @property
    def reused_tokens(self) -> int:
        return self.reused_blocks * self.block_size

    @property
    def prefix_reuse_ratio(self) -> float:
        total = num_pages(len(self.token_ids), self.block_size)
        return self.reused_blocks / total if total else 0.0


@dataclass
class Action:
    """A deferred action returned by a UDF and carried out by the Action Executor."""

    kind: ActionKind
    candidate: Optional[Candidate] = None
    reason: str = ""
    evidence: Optional[EvidenceSlice] = None
    judge: Optional[JudgeResult] = None
    attributed_pages: List[int] = field(default_factory=list)


@dataclass
class PolicyDecision:
    """Combined outcome of all UDFs bound to one candidate."""

    action: Action
    policy: str
    signals: Dict[str, Optional[float]] = field(default_factory=dict)
    path: str = "fast"                # "fast" (no extra pass) or "slow" (escalated)

    @property
    def kind(self) -> ActionKind:
        return self.action.kind


def as_float_array(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)
