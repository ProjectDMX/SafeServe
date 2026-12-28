"""SafeServe: securing LLM agents via introspective serving.

The host runtime has four components:

* ``SignalProcessor`` ingests role-scoped probe scores and inline page-attention mass;
* ``SignalCache`` keeps signals beside the KV cache under logical prefix hashes;
* ``PolicyExecutor`` runs operator UDFs bound to output roles;
* ``ActionExecutor`` carries out ``allow``, ``slice``, ``llm_judge`` and ``replay``.

``SafeServeRuntime`` wires them to a serving engine through the ``EngineClient`` contract. With
tiered recovery (``IPIFirewallConfig.v2()``) it covers every external channel, and a blocked output is
replayed or withheld without halting the session.
"""
from .actions import (
    HINT_PROSE, HINT_TOOL, HINTS, JUDGE_SYSTEM_PROMPT, RUBRICS, ActionExecutor, Denylist, hint_for,
    parse_typed_verdict, parse_verdict,
)
from .authority import AuthorityLedger
from .calibration import LengthCalibration, fit_length_calibration, fit_length_curve, fit_threshold, window_count
from .channel import (
    ChatRenderer, DecodeRoleTracker, HFTokenizer, RoleMap, RustTokenizer, parse_tool_call, sanitize_content,
)
from .output_gate import OutputGate
from .policy import Policy, PolicyContext, PolicyExecutor, ProbeSignal, udf
from .probes import LinearHead, ObservationPlan, ProbeRegistry, ProbeSpec, SignalStatus
from .quarantine import Quarantine
from .runtime import (
    SAFE_REFUSAL, DecodeStep, EngineClient, Generation, GenerationRequest, SafeServeRuntime, TurnResult,
)
from .segmentation import load_modelfile_presets, parse_modelfile_system
from .signal_cache import SignalCache
from .signal_processor import FlaggedPages, SessionState, SignalProcessor, SparseAttentionView
from .template import NativeTemplateRenderer, SegmentedChatRenderer, align_rendered_prompt
from .tool_effect import ToolEffect, classify_tool
from .types import (
    EXTERNAL_ROLES, PAGE_SIZE, UNAUTHORIZED_RESULT, Action, ActionKind, Candidate, DeniedToolCall, EvidenceSlice,
    JudgeResult, PageMeta, PolicyDecision, Rejection, ReplayPlan, Role, SinkType, Span, ToolCall, TurnMemory, Verdict,
)
from .heads import HeadSet, ServedModel, load_head_set    # after the policy modules it builds on

__version__ = "0.2.0"

__all__ = [
    "HINTS", "HINT_PROSE", "HINT_TOOL", "RUBRICS", "AuthorityLedger", "JudgeResult", "Rejection", "SinkType",
    "TurnMemory", "hint_for", "parse_typed_verdict",
    "PAGE_SIZE", "Action", "ActionExecutor", "ActionKind", "Candidate", "ChatRenderer",
    "DecodeRoleTracker", "DecodeStep", "Denylist", "EngineClient", "EvidenceSlice", "FlaggedPages", "Generation",
    "GenerationRequest", "HFTokenizer", "JUDGE_SYSTEM_PROMPT", "LinearHead", "ObservationPlan", "OutputGate",
    "PageMeta", "Policy", "PolicyContext", "PolicyDecision", "PolicyExecutor", "ProbeRegistry", "ProbeSignal",
    "ProbeSpec", "ReplayPlan", "Role", "RoleMap", "SafeServeRuntime", "SessionState", "SignalCache",
    "SignalProcessor", "SignalStatus", "Span", "SparseAttentionView", "ToolCall", "TurnResult", "Verdict",
    "load_modelfile_presets", "parse_modelfile_system", "parse_tool_call", "parse_verdict", "sanitize_content", "udf",
    "EXTERNAL_ROLES", "SAFE_REFUSAL", "UNAUTHORIZED_RESULT", "DeniedToolCall", "LengthCalibration",
    "NativeTemplateRenderer", "Quarantine", "RustTokenizer", "SegmentedChatRenderer", "ToolEffect",
    "HeadSet", "ServedModel", "load_head_set", "align_rendered_prompt", "classify_tool", "fit_length_calibration",
    "fit_length_curve", "fit_threshold",
    "window_count",
]
