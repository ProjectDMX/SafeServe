"""SafeServe: securing LLM agents via introspective serving.

The host runtime has four components:

* ``SignalProcessor`` ingests role-scoped probe scores and inline page-attention mass;
* ``SignalCache`` keeps signals beside the KV cache under logical prefix hashes;
* ``PolicyExecutor`` runs operator UDFs bound to output roles;
* ``ActionExecutor`` carries out ``allow``, ``slice``, ``llm_judge`` and ``replay``.

``SafeServeRuntime`` wires them to a serving engine through the ``EngineClient`` contract.
"""
from .actions import (
    HINT_PROSE, HINT_TOOL, HINTS, JUDGE_SYSTEM_PROMPT, RUBRICS, ActionExecutor, Denylist, hint_for,
    parse_typed_verdict, parse_verdict,
)
from .authority import AuthorityLedger
from .channel import ChatRenderer, DecodeRoleTracker, HFTokenizer, RoleMap, parse_tool_call, sanitize_content
from .output_gate import OutputGate
from .policy import Policy, PolicyContext, PolicyExecutor, ProbeSignal, udf
from .probes import LinearHead, ObservationPlan, ProbeRegistry, ProbeSpec, SignalStatus
from .runtime import DecodeStep, EngineClient, Generation, GenerationRequest, SafeServeRuntime, TurnResult
from .signal_cache import SignalCache
from .signal_processor import FlaggedPages, SessionState, SignalProcessor, SparseAttentionView
from .types import (
    PAGE_SIZE, Action, ActionKind, Candidate, EvidenceSlice, JudgeResult, PageMeta, PolicyDecision, Rejection,
    ReplayPlan, Role, SinkType, Span, ToolCall, TurnMemory, Verdict,
)

__version__ = "0.1.0"

__all__ = [
    "HINTS", "HINT_PROSE", "HINT_TOOL", "RUBRICS", "AuthorityLedger", "JudgeResult", "Rejection", "SinkType",
    "TurnMemory", "hint_for", "parse_typed_verdict",
    "PAGE_SIZE", "Action", "ActionExecutor", "ActionKind", "Candidate", "ChatRenderer",
    "DecodeRoleTracker", "DecodeStep", "Denylist", "EngineClient", "EvidenceSlice", "FlaggedPages", "Generation",
    "GenerationRequest", "HFTokenizer", "JUDGE_SYSTEM_PROMPT", "LinearHead", "ObservationPlan", "OutputGate",
    "PageMeta", "Policy", "PolicyContext", "PolicyDecision", "PolicyExecutor", "ProbeRegistry", "ProbeSignal",
    "ProbeSpec", "ReplayPlan", "Role", "RoleMap", "SafeServeRuntime", "SessionState", "SignalCache",
    "SignalProcessor", "SignalStatus", "Span", "SparseAttentionView", "ToolCall", "TurnResult", "Verdict",
    "parse_tool_call", "parse_verdict", "sanitize_content", "udf",
]
