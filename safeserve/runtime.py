"""SafeServeRuntime: the host runtime that ties the four components to a serving engine.

Life of a turn (Figure 2 of the paper):

1. **Tag roles and plan observation.** The prompt is rendered with exact per-token roles and
   escaped untrusted content; the Signal Cache restores signals for the reused prefix and the
   probe registry compiles the observation plan for the remaining tokens.
2. **Probe at prefill.** The engine scores the new input tokens inline and returns bulk scores.
3. **Capture attention at decode.** After the prefill sample, decode steps export page mass and the
   Signal Processor propagates mass through earlier generated pages.
4. **Gate.** When a ``tool_call`` or ``reply`` segment ends, the UDF Executor runs the bound UDFs.
   Allowed segments are released in order by the output gate.
5. **Judge and replay.** Escalated candidates are sliced and judged in an isolated request; on a
   block, the attributed spans are replaced and the turn regenerates from the clean KV prefix.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from threading import RLock
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from .actions import HINT_SOURCE, ActionExecutor
from .channel import (
    IM_END, IM_START, THINK_OPEN, TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN, ChatRenderer, DecodeRoleTracker,
    IncrementalDecoder, RoleMap, SegmentEnd, Tokenizer, parse_tool_call,
)
from .output_gate import GateReport, OutputGate
from .policy import Policy, PolicyContext, PolicyExecutor
from .probes import ObservationPlan, ProbeRegistry, ProbeSpec
from .signal_cache import SignalCache
from .signal_processor import SessionState, SignalProcessor
from .types import (
    PAGE_SIZE, Action, ActionKind, Candidate, PolicyDecision, ReplayPlan, Role, Span, ToolCall,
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
    adapter_id: Optional[str] = None


@dataclass
class DecodeStep:
    """One generated token with the signals the engine captured while producing it.

    ``page_mass`` is the attention row ``alpha_t`` of the step that produced the token: one value
    per 16-token logical page of the context, averaged across query heads and monitored layers.
    """

    token_id: int
    text: str
    page_mass: Optional[np.ndarray] = None
    probe_scores: Dict[str, float] = field(default_factory=dict)
    role: Optional[Role] = None
    events: List[SegmentEnd] = field(default_factory=list)
    previous_tail: str = ""


class DecodeStream:
    """One role tracker per generation, shared by transport and runtime."""

    def __init__(self, tok: Tokenizer, prompt: Sequence[int]):
        thinking = tok.decode(prompt[-4:]).rstrip().endswith(THINK_OPEN)
        self.tracker = DecodeRoleTracker(tok, len(prompt), thinking)
        self.decoder = IncrementalDecoder(tok)

    def token(self, tid: int) -> DecodeStep:
        role, events = self.tracker.step(tid)
        # Flush a literal replacement character before a delimiter can
        # absorb it into a control token or the next segment.
        tail = self.decoder.finish() if any(e.span.end < self.tracker.pos for e in events) else ""
        return DecodeStep(tid, self.decoder.push(tid), role=role, events=events, previous_tail=tail)

    @staticmethod
    def attach(step: DecodeStep, pos: int, request: GenerationRequest, rows, scores) -> DecodeStep:
        if pos > len(request.prompt_ids):
            step.page_mass = rows.pop(pos - 1, None)
        for name in request.plan.decode.get(step.role, ()):
            value = scores.get(name, {}).pop(pos, None)
            if value is not None:
                step.probe_scores[name] = value
        return step


def prefill_arrays(request: GenerationRequest, scores) -> Dict[str, np.ndarray]:
    start = request.plan.start
    out = {name: np.full(len(request.prompt_ids) - start, np.nan)
           for names in request.plan.prefill.values() for name in names}
    for pos in range(start, len(request.prompt_ids)):
        for name in request.plan.prefill.get(request.roles[pos], ()):
            out[name][pos - start] = scores.get(name, {}).get(pos, np.nan)
    return out


@dataclass
class Generation:
    prefill_scores: Dict[str, np.ndarray]   # probe -> scores for positions [plan.start, len(prompt))
    steps: Iterable[DecodeStep]
    cached_tokens: int = 0                  # observed physical KV reuse
    stream: Optional[DecodeStream] = None
    cleanup: Optional[Any] = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            close = getattr(self.steps, "close", None)
            if close:
                close()
        finally:
            if self.cleanup:
                self.cleanup()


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
                 judge_max_tokens: int = 64, max_replace_fraction: float = 0.6, derived_share: float = 0.2,
                 session_capacity: int = 128, max_session_tokens: int = 65536,
                 evicted_capacity: Optional[int] = None):
        self.engine = engine
        self.tok = tokenizer
        self.page_size = page_size
        self.registry = ProbeRegistry()
        self.cache = cache if cache is not None else SignalCache(page_size)
        self.processor = SignalProcessor(self.registry, self.cache, page_size)
        self.processor.score_identity = getattr(engine, "score_identity", None)
        self.actions = ActionExecutor(tokenizer, engine, max_slice_pages=max_slice_pages,
                                      judge_max_tokens=judge_max_tokens,
                                      max_replace_fraction=max_replace_fraction, page_size=page_size)
        self.udfs = PolicyExecutor()
        self.renderer = ChatRenderer(tokenizer, page_size)
        self.gate_mode = gate_mode
        self.max_retries = max_retries
        self.enable_thinking = enable_thinking
        self.derived_share = derived_share
        if evicted_capacity is None:
            evicted_capacity = 8 * session_capacity
        if session_capacity < 1 or max_session_tokens < 1 or evicted_capacity < 1:
            raise ValueError("session limits must be positive")
        self.session_capacity = session_capacity
        self.max_session_tokens = max_session_tokens
        self.evicted_capacity = evicted_capacity
        self.sessions = OrderedDict()
        # Recently evicted session IDs (oldest first). A forgotten ID restarts with fresh state,
        # which rescores its whole prompt, so bounding this set only drops the restart warning.
        self._evicted: "OrderedDict[str, None]" = OrderedDict()
        self._policy_probes: Dict[str, Tuple[str, ...]] = {}
        self._lock = RLock()
        self._registration_ok = True
        for p in policies:
            self.register_policy(p)

    # ------------------------------------------------------------------ registration
    def register_policy(self, policy: Policy) -> Policy:
        """Register a policy online: its probes reach the registry and, when the engine evaluates
        probe heads (``register_probe``), the engine as well."""
        with self._lock:
            self._check_registration()
            if policy.name in self.udfs.policies:
                raise ValueError(f"duplicate policy name {policy.name!r}")
            # Freeze declarations before any RPC. Never re-read mutable policy
            # inputs to decide which worker slots to retire.
            specs = deepcopy(list(policy.signals()))
            names = set()
            for spec in specs:
                if spec.name in names or spec.name in self.registry:
                    raise ValueError(f"duplicate probe name {spec.name!r}")
                names.add(spec.name)
            self._update_engine(specs, installing=True)
            for spec in specs:
                self.registry.register(spec)
            self._policy_probes[policy.name] = tuple(s.name for s in specs)
            return self.udfs.register(policy)

    def _check_registration(self):
        if not self._registration_ok:
            raise RuntimeError("engine probe registration is inconsistent, recreate the runtime and engine")

    def _update_engine(self, specs: Sequence[ProbeSpec], *, installing: bool) -> None:
        if not specs:
            return
        register = getattr(self.engine, "register_probe", None)
        unregister = getattr(self.engine, "unregister_probe", None)
        if register is None and unregister is None:
            return
        if register is None or unregister is None:
            raise TypeError("engine must implement both register_probe and unregister_probe")
        attempted = []
        try:
            for spec in specs:
                attempted.append(spec)
                if installing:
                    register(spec)
                else:
                    unregister(spec.name)
        except BaseException:
            # A collective can fail after a subset of ranks changed state.
            # Even a successful compensating RPC cannot prove rank agreement.
            self._registration_ok = False
            for spec in reversed(attempted):
                try:
                    if installing:
                        unregister(spec.name)
                    else:
                        register(spec)
                except BaseException:
                    # Continue retiring/restoring the remaining slots. Preserve
                    # the original failure and keep the runtime disabled.
                    continue
            raise

    def unregister_policy(self, name: str) -> None:
        with self._lock:
            self._check_registration()
            if name not in self.udfs.policies:
                return
            specs = [self.registry.get(probe) for probe in self._policy_probes[name]]
            self._update_engine(specs, installing=False)
            for spec in specs:
                self.registry.unregister(spec.name)
            del self._policy_probes[name]
            self.udfs.unregister(name)

    def _check_session(self, session_id):
        if session_id in self._evicted:
            raise KeyError(f"session {session_id!r} was evicted, call close_session before restarting it")

    def session(self, session_id: str) -> SessionState:
        with self._lock:
            self._check_session(session_id)
            if session_id not in self.sessions:
                if len(self.sessions) >= self.session_capacity:
                    evicted, _ = self.sessions.popitem(last=False)
                    self.actions.denylist.reset(evicted)
                    self.actions.memory.pop(evicted, None)
                    self._evicted[evicted] = None
                    self._evicted.move_to_end(evicted)
                    while len(self._evicted) > self.evicted_capacity:
                        self._evicted.popitem(last=False)
                self.sessions[session_id] = SessionState(session_id, self.page_size)
            self.sessions.move_to_end(session_id)
            return self.sessions[session_id]

    def close_session(self, session_id: str) -> None:
        with self._lock:
            self._evicted.pop(session_id, None)
            self.sessions.pop(session_id, None)
            self.actions.denylist.reset(session_id)
            self.actions.memory.pop(session_id, None)

    @contextmanager
    def _turn(self, session_id, cache_salt, adapter_id):
        # The synchronous engine and registry share one execution boundary.
        with self._lock:
            self._check_registration()
            self._check_session(session_id)
            prior = self.sessions.get(session_id)
            if prior is None or (prior.cache_salt, prior.adapter_id) != (cache_salt, adapter_id):
                state = SessionState(session_id, self.page_size)
                state.cache_salt, state.adapter_id = cache_salt, adapter_id
            else:
                state = deepcopy(prior)
            try:
                yield state
            finally:
                self.actions.denylist.reset(session_id)
                self._trim_memory()

    def _trim_memory(self) -> None:
        """Bound rejection memory by ``session_capacity``.

        Held sessions keep their memory (eviction and ``close_session`` drop it). A turn that halts
        before its session is committed leaves a memory the runtime no longer holds a session for;
        the oldest such memories are dropped first.
        """
        mem = self.actions.memory
        excess = len(mem) - self.session_capacity
        if excess <= 0:
            return
        for sid in [s for s in mem if s not in self.sessions][:excess]:
            del mem[sid]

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
        with self._turn(session_id, cache_salt, adapter_id) as state:
            result = self._run(state, prompt_ids, roles, max_tokens)
            if not result.halted:
                if result.replays:
                    self._strip_retry_hint(state)
                self.processor.commit(state)
                state.compact()
                self.session(session_id).__dict__ = state.__dict__
            return result

    @staticmethod
    def _strip_retry_hint(state: SessionState) -> None:
        """Keep redactions and accepted output, invalidating signals computed with the hint."""
        roles = state.roles
        hint = next((u for u in roles.units_of_role(Role.SYSTEM) if u.source == HINT_SOURCE), None)
        if hint is None:
            return
        # The changed suffix has different cache keys and page boundaries. Never attach
        # the hinted generation's scores or attention rows to the shorter history.
        ps = state.page_size
        shift = hint.end - hint.start
        suffix = state.token_ids[hint.end:]
        tags = state.tags
        state.tags = {}
        state.roles = roles.copy()
        state.truncate(hint.start)
        state.cached_blocks = min(state.cached_blocks, hint.start // ps)
        state.decode_start -= shift
        state.token_ids.extend(suffix)
        i = hint.end
        while i < len(roles):
            unit = roles.units.get(roles.unit_ids[i])
            if unit is None:
                state.roles.append(1, Role.CONTROL)
                i += 1
            else:
                state.roles.append(unit.end - i, unit.role, unit.source, unit.n_escaped)
                i = unit.end
        # Preserve sticky tags on every page containing surviving tokens of a tagged page.
        for page, labels in tags.items():
            for pos in range(*roles.page_range(page)):
                if not hint.start <= pos < hint.end:
                    new_pos = pos if pos < hint.start else pos - shift
                    state.tags.setdefault(new_pos // ps, set()).update(labels)

    def _run(self, state: SessionState, prompt_ids, roles, max_tokens) -> TurnResult:
        session_id = state.session_id
        decisions: List[PolicyDecision] = []
        replays: List[ReplayPlan] = []
        reuse = 0
        attempt = 0
        # Rejections are remembered for the whole trusted user turn (across tool steps) and
        # forgotten when the prompt carries a new user message.
        self.actions.begin_user_turn(state, prompt_ids, roles)
        while True:
            attempt += 1
            if len(prompt_ids) > self.max_session_tokens:
                raise ValueError("session token limit exceeded")
            plan = self.processor.begin_turn(state, prompt_ids, roles)
            request = GenerationRequest(session_id, list(prompt_ids), list(roles.roles), plan,
                                        max_tokens, reuse, state.cache_salt, state.adapter_id)
            prior_tags = deepcopy(state.tags)
            gate = OutputGate(self.gate_mode)
            try:
                with self.engine.generate(request) as gen:
                    for names in plan.prefill.values():
                        for name in names:
                            state.score_array(name)[plan.start:] = np.nan
                    for probe, scores in gen.prefill_scores.items():
                        self.processor.ingest_prefill(state, probe, plan.start, scores)
                    if not self.processor.prefill_complete(state, 0, len(prompt_ids)):
                        self._reject(decisions, "missing required prefill scores")
                    gen_ids, tool_calls = self._decode(state, gen, gate, len(prompt_ids), decisions)
            except _Replay as r:
                gate.close(False)
                action = r.decision.action
                cand = action.candidate
                if cand is not None and cand.tool_call is not None:
                    self.actions.denylist.add(session_id, cand.tool_call)
                if cand is not None:
                    self.actions.record_rejection(state, cand, action.sink_type, len(prompt_ids))
                if attempt > self.max_retries:
                    return self._halted(state, decisions, replays, attempt, gen.cached_tokens)
                pages = action.attributed_pages
                derived = self.processor.derived_pages(state, pages, self.derived_share)
                rp = self.actions.plan_replay(
                    state, len(prompt_ids), pages, derived, action.flagged_tokens, hint=action.hint)
                if not rp.replaced_spans or rp.token_ids == prompt_ids:
                    decisions.append(PolicyDecision(Action(ActionKind.HALT, cand, "no effective replay edit"), "runtime"))
                    return self._halted(state, decisions, replays, attempt, gen.cached_tokens)
                # Discard UDF writes from the rejected generation, including
                # tags on pages before the edit that truncate() would retain.
                state.tags = prior_tags
                replays.append(rp)
                prompt_ids, roles, reuse = rp.token_ids, rp.role_map, rp.cut_pos
                continue
            except _Halt:
                gate.close(False)
                return self._halted(state, decisions, replays, attempt, gen.cached_tokens)
            report = gate.close(True)
            return TurnResult(session_id, report.released_text, tool_calls, decisions, replays, False, attempt,
                              gen_ids, gen.cached_tokens, report)

    def _halted(self, state: SessionState, decisions: List[PolicyDecision], replays: List[ReplayPlan],
                attempt: int, cached: int) -> TurnResult:
        return TurnResult(state.session_id, "", [], decisions, replays, True, attempt, [], cached)

    def _decode(self, state: SessionState, gen: Generation, gate: OutputGate, prompt_len: int,
                decisions: List[PolicyDecision]) -> Tuple[List[int], List[ToolCall]]:
        stream = gen.stream or DecodeStream(self.tok, state.token_ids)

        pieces: List[str] = []

        def close(ev):
            if not ev.closed:
                self._reject(decisions, "truncated tool call")
            text = self.tok.decode(state.token_ids[ev.span.start:ev.span.end])
            if "".join(pieces) != text:
                self._reject(decisions, "incremental token stream differs from candidate")
            pieces.clear()
            self._on_segment(state, ev.role, ev.span, text, gate, prompt_len, decisions, calls)

        gen_ids: List[int] = []
        calls: List[ToolCall] = []
        for step in gen.steps:
            pos = prompt_len + len(gen_ids)
            if pos >= self.max_session_tokens:
                self._reject(decisions, "session token limit exceeded")
            tracked = step if gen.stream else stream.token(step.token_id)
            for ev in tracked.events:
                if ev.span.end <= pos:
                    if tracked.previous_tail:
                        pieces.append(tracked.previous_tail)
                        gate.push(tracked.previous_tail, ev.role)
                    close(ev)
            self.processor.ingest_decode(state, step.token_id, tracked.role, step.page_mass, step.probe_scores)
            gen_ids.append(step.token_id)
            if tracked.role != Role.CONTROL:
                pieces.append(tracked.text)
                gate.push(tracked.text, tracked.role)
            for ev in tracked.events:
                if ev.span.end > pos:
                    close(ev)
        for ev in stream.tracker.finish():
            tail = stream.decoder.finish()
            pieces.append(tail)
            gate.push(tail, ev.role)
            close(ev)
        return gen_ids, calls

    @staticmethod
    def _reject(decisions, reason):
        decision = PolicyDecision(Action(ActionKind.HALT, reason=reason), "runtime")
        decisions.append(decision)
        raise _Halt(decision)

    def _on_segment(self, state: SessionState, role: Role, span: Span, text: str, gate: OutputGate, prompt_len: int,
                    decisions: List[PolicyDecision], calls: List[ToolCall]) -> None:
        ids = state.token_ids[span.start:span.end]
        call = parse_tool_call(self.tok, ids, span) if role == Role.TOOL_CALL else None
        if role == Role.TOOL_CALL and call is None:
            self._reject(decisions, "malformed tool call")
        mark = gate.mark()
        if not self.udfs.handles(role, text):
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
