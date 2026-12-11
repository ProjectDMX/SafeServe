"""SafeServe: securing LLM agents via introspective serving.

The host runtime has four components:

* ``SignalProcessor`` ingests role-scoped probe scores and inline page-attention mass;
* ``SignalCache`` keeps signals beside the KV cache under the same prefix-block hashes;
* ``PolicyExecutor`` runs operator UDFs bound to output roles;
* ``ActionExecutor`` carries out ``allow``, ``slice``, ``llm_judge`` and ``replay``.

``SafeServeRuntime`` wires them to a serving engine through the ``EngineClient`` contract.
"""
from .actions import JUDGE_SYSTEM_PROMPT, ActionExecutor, Denylist, parse_verdict
from .channel import ChatRenderer, DecodeRoleTracker, HFTokenizer, RoleMap, parse_tool_call, sanitize_content
from .output_gate import OutputGate
from .policy import AttentionSignal, Policy, PolicyContext, PolicyExecutor, ProbeSignal, udf
from .probes import LinearHead, ObservationPlan, ProbeRegistry, ProbeSpec
from .runtime import DecodeStep, EngineClient, Generation, GenerationRequest, SafeServeRuntime, TurnResult
from .signal_cache import SignalCache
from .signal_processor import FlaggedPages, SessionState, SignalProcessor
from .types import (
    PAGE_SIZE, Action, ActionKind, Candidate, EvidenceSlice, PageMeta, PolicyDecision, ReplayPlan, Role,
    SignalRecord, Span, TokenRole, ToolCall, Verdict,
)

__version__ = "0.1.0"

__all__ = [
    "PAGE_SIZE", "Action", "ActionExecutor", "ActionKind", "AttentionSignal", "Candidate", "ChatRenderer",
    "DecodeRoleTracker", "DecodeStep", "Denylist", "EngineClient", "EvidenceSlice", "FlaggedPages", "Generation",
    "GenerationRequest", "HFTokenizer", "JUDGE_SYSTEM_PROMPT", "LinearHead", "ObservationPlan", "OutputGate",
    "PageMeta", "Policy", "PolicyContext", "PolicyDecision", "PolicyExecutor", "ProbeRegistry", "ProbeSignal",
    "ProbeSpec", "ReplayPlan", "Role", "RoleMap", "SafeServeRuntime", "SessionState", "SignalCache",
    "SignalProcessor", "SignalRecord", "Span", "TokenRole", "ToolCall", "TurnResult", "Verdict",
    "parse_tool_call", "parse_verdict", "sanitize_content", "udf",
]
