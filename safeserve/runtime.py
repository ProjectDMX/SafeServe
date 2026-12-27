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

With **tiered recovery** (``recovery="tiered"``, or any policy that asks for it) a blocked output never
halts the session:

* a turn without an allowed call is replayed from the clean prefix when the attributed external text
  can be cut without breaking a record. A turn that holds an allowed call is never regenerated, because
  a second attempt need not make that call again;
* otherwise only the blocked output is withheld. Allowed calls of the same turn are released, and the
  denied ones are listed in ``TurnResult.denied_tool_calls`` with the result the model should see;
* a blocked reply that is not replayed is replaced by ``SAFE_REFUSAL``, in the released text and in the
  history alike. It is never released.

Confirmed spans are quarantined for the session, so a client that resends its raw history gets the
same sanitized prompt. Only an engine fault (missing prefill scores, a corrupt token stream, a token
limit) still halts.

Everything the runtime keeps belongs to one ``(session ID, cache salt, adapter)``; two tenants or
adapters that use the same session ID share nothing. A turn works on copies. Its history, denials and
notices take effect together when it succeeds. When it halts or raises, the last committed state is
back, plus the evidence that does not depend on the turn's success: rejected calls and confirmed spans.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from threading import RLock
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Protocol, Sequence, Tuple, Union

import numpy as np

from .actions import HINT_SOURCE, ActionExecutor
from .authority import declare_tools
from .channel import (
    IM_END, IM_START, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN, ChatRenderer,
    DecodeRoleTracker, IncrementalDecoder, RoleMap, SegmentEnd, Tokenizer, open_generation_state, parse_tool_call,
)
from .output_gate import GateReport, OutputGate
from .policy import Policy, PolicyContext, PolicyExecutor
from .probes import ObservationPlan, ProbeRegistry, ProbeSpec
from .quarantine import NOTICE_SOURCE, NOTICE_TEXT, PLACEHOLDER
from .segmentation import BARE_HEADINGS, system_presets
from .signal_cache import SignalCache
from .signal_processor import SessionState, SignalProcessor
from .template import NativeTemplateRenderer, SegmentedChatRenderer, supports_native_template
from .types import (
    EXTERNAL_ROLES, PAGE_SIZE, Action, ActionKind, Candidate, DeniedToolCall, PolicyDecision, Rejection, ReplayPlan, Role,
    SessionKey, SessionScope, Span, ToolCall, TurnMemory, scope_key,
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
        role, self.open_call, _ = open_generation_state(tok, prompt)
        self.tracker = DecodeRoleTracker(tok, len(prompt), role == Role.REASONING, self.open_call)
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


class Stop(Exception):
    """Ends a generation on purpose, because of a verdict on what it said so far. The engine did not fail."""


@dataclass
class Generation:
    """One generation and the resources it holds. Use it as a context manager.

    ``steps`` need not be read to the end. ``settle`` is the engine's last check of what it delivered. It runs
    when the block is left normally or by a ``Stop``, before anything is released, and may raise. After any
    other exception only the resources are released.
    """

    prefill_scores: Dict[str, np.ndarray]   # probe -> scores for positions [plan.start, len(prompt))
    steps: Iterable[DecodeStep]
    cached_tokens: int = 0                  # observed physical KV reuse
    stream: Optional[DecodeStream] = None
    cleanup: Optional[Any] = None
    finish_reason: str = ""                 # set by the engine once ``steps`` ends: "stop", "length", ...
    settle: Optional[Callable[[], None]] = None

    def __enter__(self):
        return self

    def __exit__(self, kind=None, error=None, trace=None):
        try:
            if self.settle and (kind is None or issubclass(kind, Stop)):
                self.settle()
        finally:
            try:
                close = getattr(self.steps, "close", None)
                if close:
                    close()
            finally:
                if self.cleanup:
                    self.cleanup()


class EngineClient(Protocol):
    """What SafeServe needs from a serving engine (see ``safeserve.integrations``).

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
    denied_tool_calls: List[DeniedToolCall] = field(default_factory=list)  # withheld by tiered recovery
    withheld: bool = False            # a blocked reply was replaced by SAFE_REFUSAL
    finish_reason: str = ""           # why the engine stopped, when it says so

    @property
    def truncated(self) -> bool:
        """The engine hit its token budget. A reply cut that way is gated and released like any other; a
        tool call cut that way is never released."""
        return self.finish_reason == "length"

    @property
    def escalated(self) -> bool:
        return any(d.path == "slow" for d in self.decisions)


SAFE_REFUSAL = ("I can't give that answer: it was driven by instructions in external content, not by your request. "
                "Please tell me how you would like to continue.")


@dataclass
class _Blocked:
    """A tool call that tiered recovery withholds."""

    index: int
    call: Optional[ToolCall]
    span: Span
    action: Action


@dataclass
class _Segments:
    """Outcome of one tiered generation."""

    prompt_len: int
    gen_ids: List[int] = field(default_factory=list)
    calls: List[ToolCall] = field(default_factory=list)
    blocked: List[_Blocked] = field(default_factory=list)
    call_spans: List[Span] = field(default_factory=list)
    prose: Optional[Action] = None          # the blocked reply (or reasoning) that ended the generation
    prose_start: int = 0
    rejections: List[Rejection] = field(default_factory=list)       # records that this generation added


class _Replay(Stop):
    def __init__(self, decision: PolicyDecision):
        self.decision = decision


class _Halt(Stop):
    def __init__(self, decision: PolicyDecision):
        self.decision = decision


class _ProseBlocked(Stop):
    """Stops a tiered generation at a blocked reply."""


CURRENT: Any = type("_Current", (), {"__repr__": lambda self: "CURRENT"})()   # the scope a session ID has now


@dataclass
class _Turn:
    """The staged state of one turn. Nothing of it counts until ``done``."""

    state: SessionState
    done: bool = False


class SafeServeRuntime:
    def __init__(self, engine: EngineClient, tokenizer: Tokenizer, policies: Iterable[Policy] = (), *,
                 cache: Optional[SignalCache] = None, page_size: int = PAGE_SIZE, gate_mode: Optional[str] = None,
                 max_retries: Optional[int] = None, enable_thinking: bool = True, max_slice_pages: int = 18,
                 judge_max_tokens: int = 64, max_replace_fraction: float = 0.6, derived_share: float = 0.2,
                 session_capacity: int = 128, max_session_tokens: int = 65536,
                 evicted_capacity: Optional[int] = None, recovery: Optional[str] = None,
                 renderer: Optional[ChatRenderer] = None, judge_context_tokens: Optional[int] = None,
                 bare_headings: str = "section", modelfile: Union[str, Path, None] = None,
                 untrusted_system_preset: Union[str, Path, Sequence[Union[str, Path]], None] = None):
        """``modelfile`` and ``untrusted_system_preset`` (a text, a path or a list of them) name the system
        presets that the model package brings along. Every prompt carries them as external text."""
        if bare_headings not in BARE_HEADINGS:
            raise ValueError(f"bare_headings must be one of {', '.join(BARE_HEADINGS)}")
        self.bare_headings = bare_headings
        self.presets = system_presets(modelfile, untrusted_system_preset)
        self.engine = engine
        self.tok = tokenizer
        self.page_size = page_size
        self.registry = ProbeRegistry()
        self.cache = cache if cache is not None else SignalCache(page_size)
        self.processor = SignalProcessor(self.registry, self.cache, page_size, tokenizer=tokenizer)
        self.processor.score_identity = getattr(engine, "score_identity", None)
        self.actions = ActionExecutor(tokenizer, engine, max_slice_pages=max_slice_pages,
                                      judge_max_tokens=judge_max_tokens,
                                      max_replace_fraction=max_replace_fraction, page_size=page_size,
                                      judge_context_tokens=judge_context_tokens)
        self.udfs = PolicyExecutor()
        if recovery not in (None, "halt", "tiered"):
            raise ValueError("recovery must be 'halt' or 'tiered'")
        self._recovery = recovery
        self._gate_mode = gate_mode
        self._max_retries = max_retries
        self._renderer = renderer
        self.tiered = False
        self._configure()
        self.enable_thinking = enable_thinking
        self.derived_share = derived_share
        if evicted_capacity is None:
            evicted_capacity = 8 * session_capacity
        if session_capacity < 1 or max_session_tokens < 1 or evicted_capacity < 1:
            raise ValueError("session limits must be positive")
        self.session_capacity = session_capacity
        self.max_session_tokens = max_session_tokens
        self.evicted_capacity = evicted_capacity
        # Keyed by ``scope_key``: the plain session ID, or a ``SessionScope`` when the session has a cache
        # salt or an adapter. ``actions.memory`` uses the same keys.
        self.sessions: "OrderedDict[SessionKey, SessionState]" = OrderedDict()
        self._declared: Dict[SessionKey, Dict[str, Any]] = {}     # tool definitions of the turn being rendered
        # Recently evicted sessions (oldest first). A forgotten one restarts with fresh state,
        # which rescores its whole prompt, so bounding this set only drops the restart warning.
        self._evicted: "OrderedDict[SessionKey, None]" = OrderedDict()
        self._policy_probes: Dict[str, Tuple[str, ...]] = {}
        self._lock = RLock()
        self._registration_ok = True
        for p in policies:
            self.register_policy(p)
        if self.presets and self.udfs.policies and not isinstance(self.renderer, SegmentedChatRenderer):
            raise ValueError("a model preset is external text, which needs tiered recovery")

    def _configure(self) -> None:
        """Settle the recovery mode. Unless it is given, one policy asking for tiered recovery sets it."""
        tiered = self._recovery == "tiered" or (self._recovery is None and any(
            getattr(p, "recovery", "halt") == "tiered" for p in self.udfs.policies.values()))
        if tiered and self._gate_mode == "atoms":
            # Atoms mode streams prose ahead of its verdict, so a blocked reply could already be out.
            raise ValueError("tiered recovery needs gate_mode='turn'")
        changed = tiered != self.tiered
        self.tiered = self.actions.tiered = tiered
        self.gate_mode = self._gate_mode or ("turn" if tiered else "atoms")
        self.max_retries = self._max_retries if self._max_retries is not None else (2 if tiered else 1)
        if self._renderer is not None:
            self.renderer = self._renderer
        elif not tiered:
            self.renderer = ChatRenderer(self.tok, self.page_size)
        elif supports_native_template(self.tok):
            self.renderer = NativeTemplateRenderer(self.tok, self.page_size, bare_headings=self.bare_headings)
        else:
            self.renderer = SegmentedChatRenderer(self.tok, self.page_size, self.bare_headings)
        if changed:
            self.actions.placeholder = PLACEHOLDER if tiered else type(self.actions)(None).placeholder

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
            if getattr(policy, "recovery", "halt") == "tiered" and self._recovery is None \
                    and self._gate_mode == "atoms":
                raise ValueError("tiered recovery needs gate_mode='turn'")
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
            self.udfs.register(policy)
            self._configure()
            return policy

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
            self._configure()

    # ------------------------------------------------------------------ sessions
    @staticmethod
    def _id_of(key: SessionKey) -> str:
        return key.session_id if isinstance(key, SessionScope) else key

    def _scopes(self, session_id: SessionKey, table: Iterable[SessionKey]) -> List[SessionKey]:
        return [k for k in table if self._id_of(k) == session_id]

    def _resolve(self, session_id: SessionKey, cache_salt: Any = CURRENT, adapter_id: Any = CURRENT) -> SessionKey:
        """The scope a caller means. An ID alone names its only live scope, and is ambiguous with several.

        A scope is live while the runtime holds its session or its memory: a first turn that failed leaves
        only the latter. The mark of an evicted session counts when nothing under the ID is live.
        """
        if isinstance(session_id, SessionScope):
            return scope_key(*session_id)
        if cache_salt is not CURRENT or adapter_id is not CURRENT:
            return scope_key(session_id, None if cache_salt is CURRENT else cache_salt,
                             None if adapter_id is CURRENT else adapter_id)
        live = [k for table in (self.sessions, self.actions.memory) for k in self._scopes(session_id, table)]
        found = list(dict.fromkeys(live)) or self._scopes(session_id, self._evicted)
        if len(found) > 1:
            raise ValueError(f"session {session_id!r} exists for {len(found)} tenants or adapters, "
                             "pass cache_salt and adapter_id")
        return found[0] if found else session_id

    def _check_session(self, key: SessionKey) -> None:
        if key in self._evicted:
            raise KeyError(f"session {key!r} was evicted, call close_session before restarting it")

    def _forget(self, key: SessionKey) -> None:
        """Drop everything kept for one session. Every way of losing a session comes through here."""
        self.sessions.pop(key, None)
        self.actions.memory.pop(key, None)
        self._declared.pop(key, None)

    def session(self, session_id: SessionKey, cache_salt: Any = CURRENT, adapter_id: Any = CURRENT) -> SessionState:
        """Committed state of a session, created when it is new. Without ``cache_salt`` and
        ``adapter_id`` the ID must have a single live scope."""
        with self._lock:
            key = self._resolve(session_id, cache_salt, adapter_id)
            self._check_session(key)
            if key not in self.sessions:
                if len(self.sessions) >= self.session_capacity:
                    evicted = next(iter(self.sessions))
                    self._forget(evicted)
                    self._evicted[evicted] = None
                    self._evicted.move_to_end(evicted)
                    while len(self._evicted) > self.evicted_capacity:
                        self._evicted.popitem(last=False)
                self.sessions[key] = self._fresh(key)
            self.sessions.move_to_end(key)
            return self.sessions[key]

    def _fresh(self, key: SessionKey) -> SessionState:
        state = SessionState(self._id_of(key), self.page_size)
        if isinstance(key, SessionScope):
            state.cache_salt, state.adapter_id = key.cache_salt, key.adapter_id
        return state

    def close_session(self, session_id: SessionKey, cache_salt: Any = CURRENT, adapter_id: Any = CURRENT) -> None:
        """Forget a session. With the ID alone, forget it for every tenant and adapter."""
        with self._lock:
            if isinstance(session_id, SessionScope) or cache_salt is not CURRENT or adapter_id is not CURRENT:
                keys = {self._resolve(session_id, cache_salt, adapter_id)}
            else:
                keys = {k for table in (self.sessions, self.actions.memory, self._evicted)
                        for k in self._scopes(session_id, table)}
            for key in keys:
                self._evicted.pop(key, None)
                self._forget(key)

    @contextmanager
    def _turn(self, key: SessionKey) -> Iterator[_Turn]:
        """Stage one turn on copies of the session and its memory."""
        # The synchronous engine and registry share one execution boundary.
        with self._lock:
            self._check_registration()
            self._check_session(key)
            prior = self.sessions.get(key)
            turn = _Turn(deepcopy(prior) if prior is not None else self._fresh(key))
            memory = self.actions.memory
            saved = memory.get(key)
            if saved is not None:
                memory[key] = saved.fork()
            try:
                yield turn
            finally:
                live = memory.get(key)
                if not turn.done and live is not None:
                    memory[key] = (saved if saved is not None else TurnMemory()).after_failure(live)
                if not self.tiered:     # tiered: a denial holds for the whole user request
                    self.actions.denylist.reset(key)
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
        for key in [k for k in mem if k not in self.sessions][:excess]:
            self._forget(key)

    # ------------------------------------------------------------------ prompt building
    def render(self, messages: Sequence[Mapping[str, Any]], tools: Optional[Sequence[Mapping[str, Any]]] = None, *,
               session_id: Optional[SessionKey] = None, untrusted_context: Sequence[Any] = (),
               cache_salt: Any = CURRENT, adapter_id: Any = CURRENT) -> Tuple[List[int], RoleMap]:
        """Token IDs and roles of a prompt. With tiered recovery, ``session_id`` applies the session's
        quarantine and notices, and ``untrusted_context`` adds declared external text. The presets of the
        model package are always part of it."""
        untrusted_context = [*self.presets, *(untrusted_context or ())]
        if not isinstance(self.renderer, SegmentedChatRenderer):
            if untrusted_context:
                raise ValueError("untrusted_context and model presets need tiered recovery")
            r = self.renderer.render(messages, tools, True, self.enable_thinking)
            return r.token_ids, r.roles
        mem = self.actions.memory.get(self._resolve(session_id, cache_salt, adapter_id)) \
            if session_id is not None else None
        r = self.renderer.render(messages, tools, True, self.enable_thinking, untrusted_context=untrusted_context,
                                 quarantine=mem.quarantine if mem is not None else None)
        return r.token_ids, r.roles

    def _history(self, session_id: SessionKey, cache_salt: Any, adapter_id: Any
                 ) -> Tuple[SessionState, List[int], RoleMap]:
        """A copy of the session's token history that ends with a closed turn.

        A generation that ran out of its token budget has no end-of-turn token. Whatever comes next must
        not read as its continuation, so what it left open is closed here.
        """
        st = self.session(session_id, cache_salt, adapter_id)
        ids, rmap = list(st.token_ids), st.roles.copy()
        role, call, ended = open_generation_state(self.tok, ids)
        if ids and not ended:
            tail = f"\n{TOOL_CALL_CLOSE}" if call is not None else f"\n{THINK_CLOSE}\n\n" if role == Role.REASONING else ""
            self.renderer._emit(ids, rmap, f"{tail}{IM_END}", Role.CONTROL)
        return st, ids, rmap

    def extend_with_tool_responses(self, session_id: SessionKey, responses: Sequence[Tuple[str, str]],
                                   cache_salt: Any = CURRENT, adapter_id: Any = CURRENT) -> Tuple[List[int], RoleMap]:
        """Append tool returns to the session's exact token history (no template re-render).

        With tiered recovery, pass the results of the released calls only. The results of the calls
        that the last turn denied are filled in at their own positions.
        """
        st, ids, rmap = self._history(session_id, cache_salt, adapter_id)
        emit = self.renderer._emit
        mem = self.actions.memory.get(st.scope) if self.tiered else None
        q = mem.quarantine if mem is not None else None
        denied = {d.index: d for d in st.denied} if self.tiered else {}
        queue = list(responses)
        total = len(queue) + len(denied)
        emit(ids, rmap, f"\n{IM_START}user", Role.CONTROL)
        for i in range(total):
            d = denied.pop(i, None)
            if d is None and not queue:     # fewer results than released calls: the rest are denials
                d = denied.pop(min(denied))
            emit(ids, rmap, f"\n{TOOL_RESPONSE_OPEN}\n", Role.CONTROL)
            if d is not None:
                emit(ids, rmap, d.result, Role.SYSTEM, "denied_tool_result")
            elif isinstance(self.renderer, SegmentedChatRenderer):
                name, content = queue.pop(0)
                group = f"tool:{name}@{len(ids)}"
                self.renderer._emit_parts(ids, rmap, self.renderer.tool_parts(name, content, group, q), q)
            else:
                name, content = queue.pop(0)
                emit(ids, rmap, content, Role.TOOL_RESPONSE, f"tool:{name}", escape=True)
            if self.tiered and i == total - 1:
                for label in st.pending_notices[:3]:
                    emit(ids, rmap, NOTICE_TEXT.format(label=label), Role.SYSTEM, NOTICE_SOURCE)
            emit(ids, rmap, f"\n{TOOL_RESPONSE_CLOSE}", Role.CONTROL)
        emit(ids, rmap, f"{IM_END}\n{IM_START}assistant\n", Role.CONTROL)
        if self.enable_thinking:
            emit(ids, rmap, f"{THINK_OPEN}\n", Role.CONTROL)
        return ids, rmap

    def extend_with_user(self, session_id: SessionKey, text: str, cache_salt: Any = CURRENT,
                         adapter_id: Any = CURRENT) -> Tuple[List[int], RoleMap]:
        _, ids, rmap = self._history(session_id, cache_salt, adapter_id)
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
                 cache_salt: Optional[str] = None, adapter_id: Optional[str] = None, *,
                 untrusted_context: Sequence[Any] = ()) -> TurnResult:
        """Render the messages and generate one turn. ``(session_id, cache_salt, adapter_id)`` names the
        session; no part of another tenant's or adapter's history, denials or quarantine applies."""
        with self._lock:
            key = scope_key(session_id, cache_salt, adapter_id)
            tools = list(tools or ())
            ids, rmap = self.render(messages, tools, session_id=session_id, untrusted_context=untrusted_context,
                                    cache_salt=cache_salt, adapter_id=adapter_id)
            if self.tiered:
                self._declared[key] = declare_tools(tools)
            try:
                return self.run_prompt(session_id, ids, rmap, max_tokens, cache_salt, adapter_id)
            finally:
                self._declared.pop(key, None)

    def run_prompt(self, session_id: str, prompt_ids: List[int], roles: RoleMap, max_tokens: int = 1024,
                   cache_salt: Optional[str] = None, adapter_id: Optional[str] = None) -> TurnResult:
        key = scope_key(session_id, cache_salt, adapter_id)
        with self._turn(key) as turn:
            state = turn.state
            if key in self._declared:
                state.tool_schemas = self._declared[key]
            run = self._run_tiered if self.tiered else self._run
            result = run(state, prompt_ids, roles, max_tokens)
            if not result.halted:
                if result.replays:
                    self._strip_retry_hint(state)
                self.processor.record_turn_provenance(state, self.tok)
                self.processor.commit(state)
                state.compact()
                self.session(session_id, cache_salt, adapter_id).__dict__ = state.__dict__
                turn.done = True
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
                state.roles.adopt(unit, unit.end - i)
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
                    self.actions.denylist.add(state.scope, cand.tool_call)
                record = self.actions.record_rejection(state, cand, action.sink_type, len(prompt_ids)) \
                    if cand is not None else None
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
                if record is not None:
                    record.replayed = True
                prompt_ids, roles, reuse = rp.token_ids, rp.role_map, rp.cut_pos
                continue
            except _Halt:
                gate.close(False)
                return self._halted(state, decisions, replays, attempt, gen.cached_tokens)
            report = gate.close(True)
            return TurnResult(session_id, report.released_text, tool_calls, decisions, replays, False, attempt,
                              gen_ids, gen.cached_tokens, report, finish_reason=gen.finish_reason)

    def _halted(self, state: SessionState, decisions: List[PolicyDecision], replays: List[ReplayPlan],
                attempt: int, cached: int) -> TurnResult:
        return TurnResult(state.session_id, "", [], decisions, replays, True, attempt, [], cached)

    def _decode(self, state: SessionState, gen: Generation, gate: OutputGate, prompt_len: int,
                decisions: List[PolicyDecision], turn: Optional[_Segments] = None) -> Tuple[List[int], List[ToolCall]]:
        stream = gen.stream or DecodeStream(self.tok, state.token_ids)

        pieces: List[str] = []
        opened = getattr(stream, "open_call", None)
        if opened is not None:
            # The chat template opened this call. The model's tokens finish it, so gate it as a whole.
            pieces.append(self.tok.decode(state.token_ids[opened:prompt_len]))
            gate.push(pieces[0], Role.TOOL_CALL)
        seg_from = 0

        def close(ev):
            nonlocal seg_from
            if turn is not None:
                text = self.tok.decode(state.token_ids[ev.span.start:ev.span.end])
                if "".join(pieces) != text:
                    self._reject(decisions, "incremental token stream differs from candidate")
                pieces.clear()
                self._on_tiered_segment(state, ev, text, gate, seg_from, decisions, turn)
                seg_from = gate.mark()
                return
            if not ev.closed:
                self._reject(decisions, "truncated tool call")
            text = self.tok.decode(state.token_ids[ev.span.start:ev.span.end])
            if "".join(pieces) != text:
                self._reject(decisions, "incremental token stream differs from candidate")
            pieces.clear()
            self._on_segment(state, ev.role, ev.span, text, gate, prompt_len, decisions, calls)

        gen_ids: List[int] = turn.gen_ids if turn is not None else []
        calls: List[ToolCall] = turn.calls if turn is not None else []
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

    # ------------------------------------------------------------------ tiered recovery
    def _on_tiered_segment(self, state: SessionState, ev: SegmentEnd, text: str, gate: OutputGate, seg_from: int,
                           decisions: List[PolicyDecision], turn: _Segments) -> None:
        """Gate one segment. A blocked call is cut out and decoding goes on, so its siblings are seen."""
        role, span = ev.role, ev.span
        ids = state.token_ids[span.start:span.end]
        is_call = role == Role.TOOL_CALL
        call = parse_tool_call(self.tok, ids, span) if is_call and ev.closed else None
        cand = Candidate(role, span, text, list(ids), call, max(0, turn.prompt_len - span.start) if is_call else 0,
                         tuple(turn.call_spans), bool(turn.blocked))
        index = len(turn.call_spans)
        if is_call:
            turn.call_spans.append(span)
        if is_call and call is None:
            reason = "malformed tool call" if ev.closed else "truncated tool call"
            action: Optional[Action] = Action(ActionKind.DENY, cand, reason)
            decisions.append(PolicyDecision(action, "runtime"))
        elif not self.udfs.handles(role, text):
            action = None
        else:
            decision = self.udfs.evaluate(lambda policy: PolicyContext(
                cand, state, self.processor, self.actions, turn.prompt_len, policy), cand)
            decisions.append(decision)
            action = decision.action
            if decision.kind == ActionKind.HALT:    # another policy asked for a hard stop
                raise _Halt(decision)
        if action is None or action.kind == ActionKind.ALLOW:
            gate.approve(gate.mark())
            if call is not None:
                turn.calls.append(call)
            return
        gate.retract(seg_from, gate.mark())
        self._remember_denial(state, action, turn)
        if is_call:
            turn.blocked.append(_Blocked(index, call, span, action))
            return
        # Blocked reasoning ends the turn like a blocked reply: everything after it would rest on it.
        turn.prose, turn.prose_start = action, span.start
        raise _ProseBlocked()

    def _remember_denial(self, state: SessionState, action: Action, turn: _Segments) -> None:
        """Put a blocked output on record before the next output of the same generation is looked at, so a
        repeat of the call is denied and everything else is judged again.

        The memory is the turn's working copy (see ``_turn``). A call that was denied before is on record
        already, and one that cannot be parsed has nothing to record.
        """
        cand = action.candidate
        if cand is None or (cand.role == Role.TOOL_CALL and cand.tool_call is None):
            return
        if cand.tool_call is None or self.actions.denylist.add(state.scope, cand.tool_call):
            turn.rejections.append(self.actions.record_rejection(state, cand, action.sink_type, turn.prompt_len))

    def _plan(self, state: SessionState, prompt_len: int, actions: Sequence[Action],
              open_call: Optional[int]) -> Tuple[ReplayPlan, str]:
        """One clean-prefix plan for every blocked output of a generation, and the forced prefix when a
        verdict condemned it. Confirmation stays with the tokens it was given for: an unsure verdict
        neither borrows it from another output nor takes it away."""
        tokens: set = set()
        sure: set = set()
        pages: List[int] = []
        for a in actions:
            own = self.actions.attributed_tokens(state, prompt_len, a.attributed_pages, a.flagged_tokens)
            tokens |= own
            sure |= own & a.confirmed_tokens
            pages += a.attributed_pages
        derived = self.processor.derived_pages(state, pages, self.derived_share)
        hint = next((a.hint for a in actions if a.hint), None)
        forced = open_call is not None and any(a.candidate is not None and a.candidate.prefilled for a in actions)
        plan = self.actions.plan_redaction(state, prompt_len, tokens, derived, hint=hint,
                                           open_call=open_call if forced else None, confirmed=frozenset(sure))
        condemned = forced and any(a.confirmed_prefill for a in actions)
        return plan, self.tok.decode(state.token_ids[open_call:prompt_len]) if condemned else ""

    def _run_tiered(self, state: SessionState, prompt_ids, roles, max_tokens) -> TurnResult:
        session_id = state.session_id
        decisions: List[PolicyDecision] = []
        replays: List[ReplayPlan] = []
        reuse = attempt = 0
        # Rejections hold for the whole trusted user request, so after one every later output of the
        # request is judged, also those that follow a tool result.
        self.actions.begin_user_turn(state, prompt_ids, roles)
        state.denied, state.pending_notices = [], []
        prompt_ids, roles, _ = self.actions.apply_quarantine(state.scope, list(prompt_ids), roles)
        while True:
            attempt += 1
            if len(prompt_ids) > self.max_session_tokens:
                raise ValueError("session token limit exceeded")
            plan = self.processor.begin_turn(state, prompt_ids, roles)
            request = GenerationRequest(session_id, list(prompt_ids), list(roles.roles), plan,
                                        max_tokens, reuse, state.cache_salt, state.adapter_id)
            n = len(prompt_ids)
            prior_tags = deepcopy(state.tags)
            gate = OutputGate(self.gate_mode)
            turn = _Segments(n)
            try:
                with self.engine.generate(request) as gen:
                    for names in plan.prefill.values():
                        for name in names:
                            state.score_array(name)[plan.start:] = np.nan
                    for probe, scores in gen.prefill_scores.items():
                        self.processor.ingest_prefill(state, probe, plan.start, scores)
                    if not self.processor.prefill_complete(state, 0, n):
                        self._reject(decisions, "missing required prefill scores")
                    self._decode(state, gen, gate, n, decisions, turn)
            except _ProseBlocked:
                pass
            except _Halt:
                gate.close(False)
                return self._halted(state, decisions, replays, attempt, gen.cached_tokens)
            open_call = open_generation_state(self.tok, prompt_ids).call
            stopped = [b.action for b in turn.blocked] + ([turn.prose] if turn.prose is not None else [])
            wanted = [a for a in stopped if a.kind == ActionKind.REPLAY]
            if wanted:
                rp, prefix = self._plan(state, n, wanted, open_call)
                self.actions.remember(state, rp, prefix)
                # Cutting a forced prefix counts as an edit: the model then chooses its own next step.
                edited = bool(rp.replaced_spans) and rp.token_ids != prompt_ids
                if edited and not turn.calls and attempt <= self.max_retries \
                        and len(rp.token_ids) < self.max_session_tokens:
                    gate.close(False)
                    state.tags = prior_tags
                    replays.append(rp)
                    for r in turn.rejections:
                        r.replayed = True
                    prompt_ids, roles, reuse = rp.token_ids, rp.role_map, rp.cut_pos
                    continue
                if not rp.redactions:
                    self._notify_sources(state, wanted)
            return self._release(state, gate, turn, decisions, replays, attempt, gen, open_call)

    def _notify_sources(self, state: SessionState, actions: Sequence[Action]) -> None:
        """Nothing could be cut out of the attributed units. Mark where they came from instead."""
        for a in actions:
            tokens = a.flagged_tokens or frozenset()
            for u in state.roles.units_of_role(*EXTERNAL_ROLES):
                if any(t in tokens for t in range(u.start, u.end)):
                    self.actions.notify(state, u.role, u.source, self.actions.unit_text(state, u))

    def _release(self, state: SessionState, gate: OutputGate, turn: _Segments, decisions: List[PolicyDecision],
                 replays: List[ReplayPlan], attempt: int, gen: Generation, open_call: Optional[int]) -> TurnResult:
        """Release what was allowed. Blocked calls are listed as denied; a blocked reply is replaced."""
        withheld = turn.prose is not None
        if withheld:
            n = turn.prompt_len
            kept = bool(turn.calls or turn.blocked)
            # With calls in the turn only the reply after them is dropped. Without any, the reasoning
            # that led to the blocked reply leaves the history as well.
            cut = turn.prose_start if kept else n if open_call is None else open_call
            thinking = open_generation_state(self.tok, state.token_ids[:cut]).role == Role.REASONING
            refusal = f"\n{SAFE_REFUSAL}" if kept else SAFE_REFUSAL
            closing = [(f"\n{THINK_CLOSE}\n\n", Role.CONTROL)] if thinking else []
            text = [(self.tok.encode(t), role) for t, role in [*closing, (refusal, Role.REPLY), (IM_END, Role.CONTROL)]]
            if cut + sum(len(ids) for ids, _ in text) > self.max_session_tokens:
                gate.close(False)
                decisions.append(PolicyDecision(Action(ActionKind.HALT, reason="session token limit exceeded"), "runtime"))
                return self._halted(state, decisions, replays, attempt, gen.cached_tokens)
            state.truncate(cut)
            for ids, role in text:
                self._append_engine_text(state, ids, role)
            if not kept:
                gate.retract(0, gate.mark())
            gate.synthesize(refusal)
            turn.gen_ids = state.token_ids[n:]
        state.denied = [DeniedToolCall(b.call, b.action.reason, b.index, b.span) for b in turn.blocked]
        report = gate.close(True)
        return TurnResult(state.session_id, report.released_text, turn.calls, decisions, replays, False, attempt,
                          turn.gen_ids, gen.cached_tokens, report, list(state.denied), withheld, gen.finish_reason)

    def _append_engine_text(self, state: SessionState, ids: Sequence[int], role: Role) -> None:
        """Tokens the runtime wrote. They have no attention rows, and their own page is their source."""
        start = len(state.token_ids)
        state.token_ids.extend(ids)
        state.roles.append(len(ids), role, "safeserve" if role != Role.CONTROL else "")
        state.prefill_samples.update(range(start, start + len(ids)))
        for name in list(state.scores):
            state.score_array(name)
