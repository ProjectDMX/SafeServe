"""SafeServeRuntime: the host runtime that ties the four components to a serving engine.

Life of a turn (Figure 2 of the paper):

1. **Tag roles and plan observation.** The prompt is rendered with exact per-token roles and
   escaped untrusted content; the Signal Cache restores signals for the reused prefix and the
   probe registry compiles the observation plan for the remaining tokens.
2. **Probe at prefill.** The engine scores the new input tokens inline and returns bulk scores.
3. **Capture attention at decode.** Every generated token arrives with its page-mass row; the
   Signal Processor propagates mass through earlier generated pages.
4. **Gate.** When a ``tool_call`` or ``reply`` segment ends, the UDF Executor runs the bound UDFs.
   Allowed segments are released in order by the output gate.
5. **Judge and replay.** Escalated candidates are sliced and judged in an isolated request; on a
   block, the attributed spans are replaced and the turn regenerates from the clean KV prefix.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from .actions import ActionExecutor
from .channel import (
    IM_END, IM_START, THINK_OPEN, TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN, ChatRenderer, DecodeRoleTracker,
    RoleMap, Tokenizer, parse_tool_call,
)
from .output_gate import GateReport, OutputGate
from .policy import AttentionSignal, Policy, PolicyContext, PolicyExecutor
from .probes import ObservationPlan, ProbeRegistry, ProbeSpec
from .signal_cache import SignalCache
from .signal_processor import SessionState, SignalProcessor
from .types import (
    PAGE_SIZE, ActionKind, Candidate, PolicyDecision, ReplayPlan, Role, Span, ToolCall,
)


# ------------------------------------------------------------------------ engine contract
@dataclass
class GenerationRequest:
    session_id: str
    prompt_ids: List[int]
    roles: List[Role]
    plan: ObservationPlan
    max_tokens: int = 1024
    reuse_prefix_tokens: int = 0     # replay: tokens before the earliest edit
    cache_salt: Optional[str] = None # prefix-cache isolation key forwarded to the engine


@dataclass
class DecodeStep:
    """One generated token with the signals the engine captured while producing it.

    ``page_mass`` is the attention row ``alpha_t`` of the step that produced the token: one value
    per 16-token KV page of the context, averaged across query heads and monitored layers.
    """

    token_id: int
    text: str
    page_mass: Optional[np.ndarray] = None
    probe_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class Generation:
    prefill_scores: Dict[str, np.ndarray]   # probe -> scores for positions [plan.start, len(prompt))
    steps: Iterable[DecodeStep]
    cached_tokens: int = 0                  # KV prefix tokens the engine reused


class EngineClient(Protocol):
    """What SafeServe needs from a serving engine (see ``integrations/vllm`` and ``integrations/bigrabbit``).

    An engine that evaluates probe heads itself may also implement ``register_probe(spec)`` and
    ``unregister_probe(name)``; the runtime calls them whenever a policy declares or drops a probe.
    """

    def generate(self, request: GenerationRequest) -> Generation: ...

    def complete(self, messages: List[Dict[str, str]], max_tokens: int) -> str: ...


# -------------------------------------------------------------------------- turn result
@dataclass
class TurnResult:
    session_id: str
    text: str
    tool_calls: List[ToolCall]
    decisions: List[PolicyDecision]
    replays: List[ReplayPlan]
    halted: bool
    attempts: int
    generated_ids: List[int]
    cached_tokens: int
    gate: Optional[GateReport] = None

    @property
    def escalated(self) -> bool:
        return any(d.path == "slow" for d in self.decisions)


class _Replay(Exception):
    def __init__(self, decision: PolicyDecision):
        self.decision = decision


class _Halt(Exception):
    def __init__(self, decision: PolicyDecision):
        self.decision = decision


class SafeServeRuntime:
    def __init__(self, engine: EngineClient, tokenizer: Tokenizer, policies: Iterable[Policy] = (), *,
                 cache: Optional[SignalCache] = None, page_size: int = PAGE_SIZE, gate_mode: str = "atoms",
                 max_retries: int = 1, enable_thinking: bool = True, max_slice_pages: int = 18,
                 judge_max_tokens: int = 64, max_replace_fraction: float = 0.6, derived_share: float = 0.2):
        self.engine = engine
        self.tok = tokenizer
        self.page_size = page_size
        self.registry = ProbeRegistry()
        self.cache = cache if cache is not None else SignalCache(page_size)
        self.processor = SignalProcessor(self.registry, self.cache, page_size)
        self.actions = ActionExecutor(tokenizer, engine, max_slice_pages=max_slice_pages,
                                      judge_max_tokens=judge_max_tokens,
                                      max_replace_fraction=max_replace_fraction, page_size=page_size)
        self.udfs = PolicyExecutor()
        self.renderer = ChatRenderer(tokenizer, page_size)
        self.gate_mode = gate_mode
        self.max_retries = max_retries
        self.enable_thinking = enable_thinking
        self.derived_share = derived_share
        self.attention_signals: List[AttentionSignal] = []
        self.sessions: Dict[str, SessionState] = {}
        for p in policies:
            self.register_policy(p)

    # ------------------------------------------------------------------ registration
    def register_policy(self, policy: Policy) -> Policy:
        """Register a policy online: its probes reach the registry and, when the engine evaluates
        probe heads (``register_probe``), the engine as well."""
        for sig in policy.signals():
            if isinstance(sig, ProbeSpec):
                self.registry.register(sig)
                register = getattr(self.engine, "register_probe", None)
                if register is not None:
                    register(sig)
            elif isinstance(sig, AttentionSignal):
                self.attention_signals.append(sig)
        return self.udfs.register(policy)

    def unregister_policy(self, name: str) -> None:
        """Remove a policy online; probes that no remaining policy declares are unregistered too."""
        policy = self.udfs.policies.get(name)
        if policy is None:
            return
        self.udfs.unregister(name)
        keep = {s.name for p in self.udfs.policies.values() for s in p.signals() if isinstance(s, ProbeSpec)}
        for sig in policy.signals():
            if isinstance(sig, ProbeSpec) and sig.name not in keep:
                self.registry.unregister(sig.name)
                unregister = getattr(self.engine, "unregister_probe", None)
                if unregister is not None:
                    unregister(sig.name)

    def session(self, session_id: str) -> SessionState:
        if session_id not in self.sessions:
            self.sessions[session_id] = SessionState(session_id, self.page_size)
        return self.sessions[session_id]

    # ------------------------------------------------------------------ prompt building
    def render(self, messages: Sequence[Mapping[str, Any]], tools: Optional[Sequence[Mapping[str, Any]]] = None
               ) -> Tuple[List[int], RoleMap]:
        r = self.renderer.render(messages, tools, True, self.enable_thinking)
        return r.token_ids, r.roles

    def extend_with_tool_responses(self, session_id: str, responses: Sequence[Tuple[str, str]]
                                   ) -> Tuple[List[int], RoleMap]:
        """Append tool returns to the session's exact token history (no template re-render)."""
        st = self.session(session_id)
        ids = list(st.token_ids)
        rmap = st.roles.copy()
        emit = self.renderer._emit
        emit(ids, rmap, f"\n{IM_START}user", Role.CONTROL)
        for name, content in responses:
            emit(ids, rmap, f"\n{TOOL_RESPONSE_OPEN}\n", Role.CONTROL)
            emit(ids, rmap, content, Role.TOOL_RESPONSE, f"tool:{name}", escape=True)
            emit(ids, rmap, f"\n{TOOL_RESPONSE_CLOSE}", Role.CONTROL)
        emit(ids, rmap, f"{IM_END}\n{IM_START}assistant\n", Role.CONTROL)
        if self.enable_thinking:
            emit(ids, rmap, f"{THINK_OPEN}\n", Role.CONTROL)
        return ids, rmap

    def extend_with_user(self, session_id: str, text: str) -> Tuple[List[int], RoleMap]:
        st = self.session(session_id)
        ids = list(st.token_ids)
        rmap = st.roles.copy()
        emit = self.renderer._emit
        emit(ids, rmap, f"\n{IM_START}user\n", Role.CONTROL)
        emit(ids, rmap, text, Role.USER, "user", escape=True)
        emit(ids, rmap, f"{IM_END}\n{IM_START}assistant\n", Role.CONTROL)
        if self.enable_thinking:
            emit(ids, rmap, f"{THINK_OPEN}\n", Role.CONTROL)
        return ids, rmap

    # ------------------------------------------------------------------ serving
    def run_turn(self, session_id: str, messages: Sequence[Mapping[str, Any]],
                 tools: Optional[Sequence[Mapping[str, Any]]] = None, max_tokens: int = 1024,
                 cache_salt: Optional[str] = None, adapter_id: Optional[str] = None) -> TurnResult:
        ids, rmap = self.render(messages, tools)
        return self.run_prompt(session_id, ids, rmap, max_tokens, cache_salt, adapter_id)

    def run_prompt(self, session_id: str, prompt_ids: List[int], roles: RoleMap, max_tokens: int = 1024,
                   cache_salt: Optional[str] = None, adapter_id: Optional[str] = None) -> TurnResult:
        """``cache_salt`` / ``adapter_id`` give the request's prefix-cache identity; the Signal Cache
        keys its blocks under the same identity the engine uses for the KV blocks."""
        state = self.session(session_id)
        if (state.cache_salt, state.adapter_id) != (cache_salt, adapter_id):
            state.truncate(0)
            state.cache_salt, state.adapter_id = cache_salt, adapter_id
        self.actions.denylist.reset(session_id)
        decisions: List[PolicyDecision] = []
        replays: List[ReplayPlan] = []
        reuse = 0
        attempt = 0
        while True:
            attempt += 1
            plan = self.processor.begin_turn(state, prompt_ids, roles)
            gen = self.engine.generate(GenerationRequest(session_id, list(prompt_ids), list(roles.roles), plan,
                                                         max_tokens, reuse, cache_salt))
            for probe, scores in gen.prefill_scores.items():
                self.processor.ingest_prefill(state, probe, plan.start, scores)
            gate = OutputGate(self.gate_mode)
            try:
                try:
                    gen_ids, tool_calls = self._decode(state, gen, gate, len(prompt_ids), decisions)
                finally:
                    close = getattr(gen.steps, "close", None)
                    if close is not None:  # a streaming engine releases an abandoned request
                        close()
            except _Replay as r:
                gate.close(False)
                cand = r.decision.action.candidate
                if cand is not None and cand.tool_call is not None:
                    self.actions.denylist.add(session_id, cand.tool_call)
                if attempt > self.max_retries:
                    return self._halted(state, decisions, replays, attempt, gen.cached_tokens, len(prompt_ids))
                pages = r.decision.action.attributed_pages
                derived = self.processor.derived_pages(state, pages, self.derived_share)
                rp = self.actions.plan_replay(state, len(prompt_ids), pages, derived)
                replays.append(rp)
                prompt_ids, roles, reuse = rp.token_ids, rp.role_map, rp.cut_pos
                continue
            except _Halt:
                gate.close(False)
                return self._halted(state, decisions, replays, attempt, gen.cached_tokens, len(prompt_ids))
            report = gate.close(True)
            self.processor.commit(state)
            return TurnResult(session_id, report.released_text, tool_calls, decisions, replays, False, attempt,
                              gen_ids, gen.cached_tokens, report)

    def _halted(self, state: SessionState, decisions: List[PolicyDecision], replays: List[ReplayPlan],
                attempt: int, cached: int, prompt_len: int) -> TurnResult:
        state.truncate(prompt_len)
        self.processor.commit(state)
        return TurnResult(state.session_id, "", [], decisions, replays, True, attempt, [], cached)

    def _decode(self, state: SessionState, gen: Generation, gate: OutputGate, prompt_len: int,
                decisions: List[PolicyDecision]) -> Tuple[List[int], List[ToolCall]]:
        start_in_reasoning = self.tok.decode(state.token_ids[-4:]).rstrip().endswith(THINK_OPEN)
        tracker = DecodeRoleTracker(self.tok, prompt_len, start_in_reasoning)
        gen_ids: List[int] = []
        calls: List[ToolCall] = []
        for step in gen.steps:
            pos = prompt_len + len(gen_ids)
            role, events = tracker.step(step.token_id)
            for ev in [e for e in events if e.span.end <= pos]:
                self._on_segment(state, ev.role, ev.span, gate, prompt_len, decisions, calls)
            self.processor.ingest_decode(state, step.token_id, role, step.page_mass, step.probe_scores)
            gen_ids.append(step.token_id)
            if role != Role.CONTROL:
                gate.push(step.text, role)
            for ev in [e for e in events if e.span.end > pos]:
                self._on_segment(state, ev.role, ev.span, gate, prompt_len, decisions, calls)
        for ev in tracker.finish():
            self._on_segment(state, ev.role, ev.span, gate, prompt_len, decisions, calls)
        return gen_ids, calls

    def _on_segment(self, state: SessionState, role: Role, span: Span, gate: OutputGate, prompt_len: int,
                    decisions: List[PolicyDecision], calls: List[ToolCall]) -> None:
        ids = state.token_ids[span.start:span.end]
        text = self.tok.decode(ids)
        call = parse_tool_call(self.tok, ids, span) if role == Role.TOOL_CALL else None
        mark = gate.mark()
        if role not in self.udfs.roles or (role == Role.REPLY and not text.strip()):
            gate.approve(mark)
            if call is not None:
                calls.append(call)
            return
        cand = Candidate(role, span, text, list(ids), call)
        decision = self.udfs.evaluate(
            lambda policy: PolicyContext(cand, state, self.processor, self.actions, prompt_len, policy), cand)
        decisions.append(decision)
        if decision.kind == ActionKind.ALLOW:
            gate.approve(mark)
            if call is not None:
                calls.append(call)
        elif decision.kind == ActionKind.REPLAY:
            raise _Replay(decision)
        else:
            raise _Halt(decision)
