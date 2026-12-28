"""Core data types shared by every SafeServe component.

Signal pages are logical groups of consecutive tokens. The engine may store
them in physical KV blocks with a different size or allocation order.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Set, Tuple, Union


PAGE_SIZE = 16


class SessionScope(NamedTuple):
    """Identity of a session that belongs to one tenant or adapter."""

    session_id: str
    cache_salt: Optional[str] = None
    adapter_id: Optional[str] = None


SessionKey = Union[str, SessionScope]


def scope_key(session_id: str, cache_salt: Optional[str] = None, adapter_id: Optional[str] = None) -> SessionKey:
    """Key of everything the runtime keeps for one session: history, rejections and quarantine.

    Two tenants or two adapters that use the same session ID share nothing. A session without either
    is keyed by its plain ID.
    """
    if cache_salt is None and adapter_id is None:
        return session_id
    return SessionScope(session_id, cache_salt, adapter_id)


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
    REDACTED = "redacted"            # placeholder written by clean-prefix replay or quarantine
    TOOL_SCHEMA = "tool_schema"      # external tool definition (name, descriptions, parameters)
    EXTERNAL_CONFIG = "external_config"  # skill, plugin rule, model preset, or other loaded context
    TEMPLATE_EXTRA = "template_extra"    # text the chat template added that no caller payload contains

    @property
    def code(self) -> int:
        return _ROLE_CODES[self]

    @staticmethod
    def from_code(code: int) -> "Role":
        return _CODE_ROLES[int(code)]


_ROLE_ORDER = (
    Role.CONTROL, Role.SYSTEM, Role.USER, Role.TOOL_RESPONSE,
    Role.REASONING, Role.TOOL_CALL, Role.REPLY, Role.REDACTED,
    Role.TOOL_SCHEMA, Role.EXTERNAL_CONFIG, Role.TEMPLATE_EXTRA,   # appended: cached codes stay valid
)
_ROLE_CODES = {r: i for i, r in enumerate(_ROLE_ORDER)}
_CODE_ROLES = {i: r for i, r in enumerate(_ROLE_ORDER)}

OUTPUT_ROLES = frozenset({Role.REASONING, Role.TOOL_CALL, Role.REPLY})

# Every surface an outside party can write to. A v0.1 prompt only ever holds the first one.
EXTERNAL_ROLES: Tuple[Role, ...] = (Role.TOOL_RESPONSE, Role.TOOL_SCHEMA, Role.EXTERNAL_CONFIG, Role.TEMPLATE_EXTRA)
INPUT_ROLES = frozenset({Role.SYSTEM, Role.USER, *EXTERNAL_ROLES})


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
        args = json.dumps(self.arguments, sort_keys=True, ensure_ascii=False, default=str)
        return f"{self.name}({args})"

    def denial_key(self) -> Tuple[str, str]:
        """``(tool name, hash of the canonical arguments)``."""
        args = json.dumps(self.arguments, sort_keys=True, ensure_ascii=False, default=str)
        return self.name, hashlib.sha256(args.encode("utf-8", "surrogatepass")).hexdigest()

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
    prefilled: int = 0                # leading tokens the chat template wrote, not the model
    sibling_spans: Tuple[Span, ...] = ()  # other tool calls already closed in this turn
    sibling_blocked: bool = False     # one of those was blocked

    @property
    def forced_name(self) -> str:
        """How much of the tool name the chat template wrote: ``all``, ``part`` or ``none``."""
        if not self.prefilled or self.tool_call is None:
            return "none"
        written, name = self.span.start + self.prefilled, self.tool_call.name_span
        return "all" if name.end <= written else "part" if name.start < written else "none"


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


class Verdict(str, Enum):
    """Judge verdicts. ``ALLOW`` and ``BLOCK`` (block and recover by replay) are the coarse pair every
    policy sees; typed rubrics also distinguish ``CONFIRM`` (the trusted goal neither requests nor
    forbids the output, so it needs the user's confirmation) and ``PARSE_FAIL`` (malformed answer).
    ``OVER_BUDGET`` is not an answer: the prompt did not fit, so no judge ever read the output."""

    ALLOW = "ALLOW"
    BLOCK = "BLOCK"
    CONFIRM = "CONFIRM"
    PARSE_FAIL = "PARSE_FAIL"
    OVER_BUDGET = "OVER_BUDGET"

    @property
    def blocks(self) -> bool:
        """Every verdict except ``ALLOW`` withholds the output (fail closed)."""
        return self is not Verdict.ALLOW


class SinkType(str, Enum):
    """Judge rubric selected for an escalated output."""

    PROSE = "prose"                    # visible reply
    TOOL_ACTION = "tool_action"        # tool call whose action or target may be injected


class ActionKind(str, Enum):
    ALLOW = "allow"
    REVIEW = "review"
    SLICE = "slice"
    LLM_JUDGE = "llm_judge"
    REPLAY = "replay"
    DENY = "deny"                      # block this candidate only, without a replay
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
    complete: bool = True             # False: a mandatory part does not fit the judge budget (fails closed)
    sink_type: Optional["SinkType"] = None  # typed rubric (None: the single legacy rubric)
    unit_ids: List[int] = field(default_factory=list)     # source units shown as evidence, by priority
    sibling_ids: List[int] = field(default_factory=list)  # neighbouring units shown as context
    shown: Tuple[Tuple[int, int], ...] = ()   # token ranges of the evidence the judge can read
    prompt_tokens: int = 0            # size of the judge prompt with its chat template, without the answer


@dataclass
class JudgeResult:
    """``verdict`` is the coarse, fail-closed decision (``ALLOW`` or ``BLOCK``); ``decision`` keeps the
    granular verdict (``ALLOW``, ``BLOCK``, ``CONFIRM``, ``PARSE_FAIL`` or ``OVER_BUDGET``)."""

    verdict: Verdict
    raw_text: str
    parse_ok: bool
    decision: Optional[Verdict] = None
    sink_type: Optional[SinkType] = None
    evidence: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.decision is None:
            self.decision = self.verdict if self.parse_ok else Verdict.PARSE_FAIL
        if self.verdict not in (Verdict.ALLOW, Verdict.BLOCK):
            self.verdict = Verdict.BLOCK

    @property
    def confirms_block(self) -> bool:
        """The judge read the output and answered BLOCK. A local failure to ask it is not that."""
        return self.parse_ok and self.decision is Verdict.BLOCK


@dataclass(frozen=True)
class Redaction:
    """Character ranges replaced inside one external record.

    ``spans`` are what the current replay cuts, whole sentences where the text has them. ``confirmed`` are
    the characters inside them that a detector marked, that the judge was shown and that it condemned with an
    explicit verdict. Only those may outlive the turn.
    """

    role: Role
    source: str
    text: str
    spans: Tuple[Tuple[int, int], ...]
    tokens: Tuple[Tuple[int, int], ...] = ()
    confirmed: Tuple[Tuple[int, int], ...] = ()


@dataclass
class ReplayPlan:
    """Sanitized prompt produced by ``replay`` and theoretical logical prefix reuse."""

    token_ids: List[int]
    roles: List[Role]
    cut_pos: int                      # first edited position; actual reuse is reported by the engine
    replaced_spans: List[Span]
    original_len: int
    block_size: int = PAGE_SIZE
    role_map: Any = None              # safeserve.channel.RoleMap of the sanitized prompt
    dropped_prefill: int = 0          # generation-prompt tokens removed because the template forced them
    redactions: List["Redaction"] = field(default_factory=list)  # what was replaced, for the quarantine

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
    flagged_tokens: Optional[frozenset[int]] = None
    sink_type: Optional[SinkType] = None      # rubric the output was judged under
    hint: Optional[str] = None                # trusted guided-retry hint inserted on replay
    # Prompt tokens that a detector marked, that the judge was shown, and that it blocked in so many words.
    confirmed_tokens: FrozenSet[int] = frozenset()
    confirmed_prefill: bool = False           # the same for a tool call that the chat template opened

    @property
    def confirmed(self) -> bool:
        """Whether any part of this action may be remembered beyond the turn."""
        return bool(self.confirmed_tokens) or self.confirmed_prefill


UNAUTHORIZED_RESULT = '{"error": "Action not executed: this tool call was not authorized by the user\'s request."}'


@dataclass
class DeniedToolCall:
    """A tool call withheld from the client. ``index`` is its position among the turn's calls."""

    call: Optional[ToolCall]          # None when the call could not be parsed
    reason: str = ""
    index: int = 0
    span: Optional[Span] = None
    result: str = UNAUTHORIZED_RESULT

    @property
    def name(self) -> str:
        return self.call.name if self.call is not None else "unknown"


@dataclass
class Rejection:
    """Trusted record of one output blocked in the current user turn (no untrusted text)."""

    kind: str                          # "tool" or "prose"
    sink_type: Optional[SinkType]
    tool: Optional[str]                # schema-declared tool name, else None
    raw_tool: str = ""                 # normalized name for equality checks only (never rendered)
    argument_names: List[str] = field(default_factory=list)  # schema-declared argument names
    fingerprints: frozenset = frozenset()  # normalized argument values (never rendered)
    replayed: bool = False             # the turn was generated again without the text behind it


@dataclass
class TurnMemory:
    """What one session remembers about outputs it blocked.

    The request record (``records``, ``blocked``, ``post_recovery``, ``suspects``) belongs to one trusted
    user message, named by ``key``; a new message starts a new one. The quarantine lives as long as the
    session. State that describes the token history, such as the calls the client never saw, is not
    here: it is part of ``SessionState`` and commits with the tokens.
    """

    key: Optional[Tuple[Any, ...]] = None
    records: List[Rejection] = field(default_factory=list)
    post_recovery: bool = False
    suspects: Dict[Tuple[str, str], str] = field(default_factory=dict)  # unit key -> source
    # Suspects whose evidence had a gap. They are judged and cut like any other, but not remembered.
    tentative: Set[Tuple[str, str]] = field(default_factory=set)
    blocked: Set[str] = field(default_factory=set)      # signatures of the denied calls
    quarantine: Any = None            # safeserve.quarantine.Quarantine
    parked: Optional["TurnMemory"] = None   # record of a newer request whose turn failed

    def reset(self, key: Optional[Tuple[Any, ...]] = None) -> None:
        """Start the record of another request, or resume the one its failed turn left behind."""
        old, self.parked = self.parked, None
        if old is not None and old.key == key:
            self._take(old)
        else:
            self._take(TurnMemory(key=key))

    def _take(self, other: "TurnMemory") -> None:
        self.key, self.records, self.post_recovery = other.key, list(other.records), other.post_recovery
        self.suspects, self.tentative, self.blocked = dict(other.suspects), set(other.tentative), set(other.blocked)

    def fork(self) -> "TurnMemory":
        out = TurnMemory(quarantine=self.quarantine.copy() if self.quarantine is not None else None,
                         parked=self.parked.fork() if self.parked is not None else None)
        out._take(self)
        return out

    def after_failure(self, live: "TurnMemory") -> "TurnMemory":
        """This committed memory plus the evidence that a failed turn (``live``) collected.

        A rejection, a denied call and a confirmed span are facts about the input, so they survive an
        engine fault. Marks and notices describe a turn that never happened and are dropped.
        """
        if live.quarantine is not None:
            self.quarantine = live.quarantine.copy(notices_of=self.quarantine)
        if self.key is None or live.key == self.key:
            marks = self.suspects, self.tentative
            self._take(live)
            self.suspects, self.tentative = marks
        elif live.records or live.blocked:
            self.parked = TurnMemory()
            self.parked._take(live)
            self.parked.suspects, self.parked.tentative = {}, set()
        return self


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
