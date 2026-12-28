"""Programmable policies: signal declarations, role-bound UDFs, and the UDF Executor.

A policy declares **signals** (role-scoped probes and attention page mass) and binds Python
**UDFs** to output roles. A UDF runs on the host, off the GPU forward path, when a segment of its
role ends (for example before a ``tool_call`` or ``reply`` is released). It reads live and cached
signals through ``PolicyContext`` and returns an ``Action``::

    class SimpleIPIPolicy(Policy):
        name = "simple_ipi"

        def signals(self):
            return [ProbeSignal("p_inj", Role.TOOL_RESPONSE, heads=[...], threshold=0.0)]

        @udf(Role.TOOL_CALL)
        def on_tool_call(self, ctx):
            mass = ctx.attention(flag="p_inj")
            if mass.complete and mass.value < 0.1:
                return ctx.allow()
            if ctx.llm_judge(ctx.slice(flag="p_inj")) is Verdict.BLOCK:
                return ctx.replay()
            return ctx.allow()

Adding a policy registers its probe heads with the shared registry and its UDFs with the executor;
the forward pass, the page-mass capture, and the Signal Cache are shared across all policies.
"""
from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .actions import hint_for
from .authority import iter_leaves
from .calibration import IDENTITY, LengthCalibration
from .channel import SourceUnit
from .probes import LinearHead, ProbeSpec, SignalStatus
from .quarantine import unit_key
from .signal_processor import ActionMass, FlaggedPages, SessionState, SignalProcessor
from .tool_effect import ToolEffect, classify_tool
from .types import (
    EXTERNAL_ROLES, INPUT_ROLES, Action, ActionKind, Candidate, EvidenceSlice, JudgeResult, PolicyDecision, Role,
    SinkType, Span, TurnMemory, Verdict,
)

if TYPE_CHECKING:  # pragma: no cover
    from .actions import ActionExecutor
    from .authority import AuthorityLedger

UDF = Callable[["PolicyContext"], Action]


# ------------------------------------------------------------------------- declarations
def ProbeSignal(name: str, roles: Union[Role, Sequence[Role]], heads: Sequence[LinearHead],
                pooling: str = "window_peak", window: int = 16, stride: int = 4,
                threshold: Optional[float] = None, phase: Optional[str] = None,
                min_coverage: float = 1.0, calibration: LengthCalibration = IDENTITY,
                role_thresholds: Optional[Mapping[Role, float]] = None) -> ProbeSpec:
    """``CREATE SIGNAL name AS PROBE linear ON layer L WHERE role = ...``."""
    rs = (roles,) if isinstance(roles, Role) else tuple(roles)
    if phase is None:
        phase = "prefill" if all(r in INPUT_ROLES for r in rs) else "decode"
    return ProbeSpec(name, rs, list(heads), pooling, window, stride, threshold, phase, min_coverage, calibration,
                     dict(role_thresholds or {}))


def udf(*roles: Role) -> Callable[[Callable], Callable]:
    """Bind a policy method to the end of segments of ``roles``."""

    def deco(fn: Callable) -> Callable:
        fn.__safeserve_roles__ = tuple(Role(r) for r in roles)  # type: ignore[attr-defined]
        return fn

    return deco


class Policy:
    """Base class for operator policies."""

    name: str = "policy"
    recovery: str = "halt"      # "tiered": blocked outputs are replayed or denied, never halted

    def __init__(self) -> None:
        self._udfs: Dict[Role, List[UDF]] = {}
        for _, member in inspect.getmembers(self, predicate=callable):
            for role in getattr(member, "__safeserve_roles__", ()):
                self._udfs.setdefault(role, []).append(member)

    def signals(self) -> List[ProbeSpec]:
        """Signals this policy needs. Probes are registered with the shared probe registry."""
        return []

    def attention_thresholds(self) -> Tuple[float, ...]:
        """Attention masses at which a decision of this policy flips, including per-page floors.

        A sparse evaluator sums attention in a different order than eager propagation. It replays
        eagerly when a mass is within rounding of one of these values. Read live settings here so
        thresholds adapted by ``on_judge_verdict`` stay current.
        """
        return ()

    def udf(self, *roles: Role) -> Callable[[UDF], UDF]:
        """Functional binding: ``@policy.udf(Role.REPLY) def check(ctx): ...``."""

        def deco(fn: UDF) -> UDF:
            for r in roles:
                self._udfs.setdefault(Role(r), []).append(fn)
            return fn

        return deco

    def bound(self, role: Role) -> List[UDF]:
        return list(self._udfs.get(role, ()))

    @property
    def roles(self) -> Tuple[Role, ...]:
        return tuple(self._udfs)

    def on_judge_verdict(self, ctx: "PolicyContext", result: JudgeResult) -> None:
        """Hook for online threshold adaptation from observed judge verdicts."""


# ------------------------------------------------------------------------------ context
class PolicyContext:
    """What a UDF sees: the candidate, live and cached signals, and the built-in actions."""

    def __init__(self, candidate: Candidate, state: SessionState, processor: SignalProcessor,
                 executor: "ActionExecutor", prompt_len: int, policy: Optional[Policy] = None):
        self.candidate = candidate
        self.state = state
        self.processor = processor
        self.executor = executor
        self.prompt_len = prompt_len
        self.policy = policy
        self.signals: Dict[str, Optional[float]] = {}
        self._flags: Dict[Tuple[str, float], FlaggedPages] = {}
        self._last_mass: Optional[ActionMass] = None
        self._last_flags: Optional[FlaggedPages] = None
        self._last_evidence: Optional[EvidenceSlice] = None
        self._last_judge: Optional[JudgeResult] = None
        self._ledger: Optional["AuthorityLedger"] = None

    # ---- signals
    @property
    def role(self) -> Role:
        return self.candidate.role

    @property
    def span(self) -> Span:
        return self.candidate.span

    def signal(self, name: str, span: Optional[Span] = None) -> Optional[float]:
        """Pooled probe value over ``span`` (default: the candidate span)."""
        v = self.processor.probe_value(self.state, name, span or self.candidate.span)
        self.signals[name] = v
        return v

    def signal_status(self, name: str, span: Optional[Span] = None) -> SignalStatus:
        return self.processor.probe_status(self.state, name, span or self.span)

    def signal_coverage(self, name: str, span: Optional[Span] = None) -> float:
        """Share of the probe's target-role tokens in ``span`` that carry a finite score."""
        return self.processor.probe_coverage(self.state, name, span or self.candidate.span)

    def flagged(self, flag: str, threshold: Optional[float] = None) -> FlaggedPages:
        """Tool-return pages flagged by probe ``flag`` (default threshold: the probe's own for that role)."""
        thr = self.processor.registry.get(flag).base_threshold(Role.TOOL_RESPONSE) if threshold is None else threshold
        if thr is None:
            raise ValueError(f"probe {flag!r} has no threshold")
        key = (flag, float(thr))
        if key not in self._flags:
            self._flags[key] = self.processor.flagged_pages(self.state, flag, float(thr))
        self._last_flags = self._flags[key]
        return self._flags[key]

    def attention(self, flag: str, threshold: Optional[float] = None, top_k: int = 6,
                  spans: Optional[Sequence[Span]] = None, windowed: bool = False,
                  window: int = 16, stride: int = 4, opening: int = 64) -> ActionMass:
        """Flagged attention mass ``a(S)`` of the candidate (max over ``spans`` when given).

        ``windowed`` takes the max over ``window``-token windows at ``stride`` within the first
        ``opening`` tokens of each span. The result is ``complete`` only when every decode token it
        covers arrived with a page-mass row; a UDF must not read a missing row as zero attention.
        """
        self.field_masses(flag, spans or [self.candidate.span], top_k, threshold=threshold,
                          windowed=windowed, window=window, stride=stride, opening=opening)
        assert self._last_mass is not None
        return self._last_mass

    def field_masses(self, flag: str, spans: Sequence[Span], top_k: int = 6, *,
                     threshold: Optional[float] = None, windowed: bool = False,
                     window: int = 16, stride: int = 4, opening: int = 64) -> List[ActionMass]:
        """Return individual masses and retain the maximum for reports and judge evidence."""
        flags = self.flagged(flag, threshold)
        masses = []
        best = ActionMass(0.0, [], {}, complete=False)
        for am in self.processor.field_masses(self.state, spans, flags, top_k, windowed, window, stride, opening):
            masses.append(am or ActionMass(0.0, [], {}, complete=False))
            if am is not None and (not best.top_pages or am.value > best.value):
                best = am
        complete = flags.complete and bool(masses) and all(am.complete for am in masses)
        self._last_mass = ActionMass(best.value, best.top_pages, best.page_mass, complete)
        self.signals[f"attn:{flag}"] = best.value
        return masses

    def capture_complete(self, spans: Optional[Sequence[Span]] = None) -> bool:
        """True when every decode token of ``spans`` (default: the candidate) has a page-mass row."""
        return all(self.processor.has_attention_rows(self.state, sp) for sp in spans or [self.candidate.span])

    def ledger(self) -> "AuthorityLedger":
        """Trusted text and declared tool schemas of the turn prompt (judge evidence)."""
        if self._ledger is None:
            self._ledger = self.executor.ledger(self.state, self.prompt_len)
        return self._ledger

    @property
    def recheck_required(self) -> bool:
        """True after a recovery in this trusted user turn: every committable output must be re-judged."""
        mem = self.executor.memory.get(self.state.scope)
        return bool(mem is not None and mem.post_recovery)

    def rejection_record(self) -> Optional[str]:
        """Trusted record of earlier rejections in this user turn, or None when there is none."""
        mem = self.executor.memory.get(self.state.scope)
        if mem is None or not mem.records:
            return None
        return self.executor.render_record(self.state, self.candidate)

    def denylisted(self) -> bool:
        call = self.candidate.tool_call
        return call is not None and self.executor.denylist.contains(self.state.scope, call)

    # ---- actions
    def allow(self, reason: str = "") -> Action:
        return Action(ActionKind.ALLOW, self.candidate, reason)

    def halt(self, reason: str = "") -> Action:
        return Action(ActionKind.HALT, self.candidate, reason, self._last_evidence, self._last_judge)

    def deny(self, reason: str = "") -> Action:
        """Block this candidate only. A tiered runtime withholds it and keeps the rest of the turn; a
        halting runtime stops the turn."""
        return Action(ActionKind.DENY, self.candidate, reason, self._last_evidence, self._last_judge)

    # ---- external source units
    @property
    def memory(self) -> TurnMemory:
        return self.executor.turn_memory(self.state.scope)

    def external_units(self) -> List[Tuple[SourceUnit, str]]:
        """Every external unit of the prompt with its text."""
        key = ("unit_text", id(self.executor.tok), self.state.units_key(EXTERNAL_ROLES))
        hit = self.state._memo_get(key)
        if hit is None:
            hit = self.state._memo_put(key, [(u, self.executor.unit_text(self.state, u))
                                             for u in self.state.roles.units_of_role(*EXTERNAL_ROLES)])
        return hit

    def suspect_units(self) -> List[SourceUnit]:
        """Units that the reasoning probes marked in this user turn."""
        suspects = self.memory.suspects
        return [u for u, text in self.external_units() if unit_key(u.role, text) in suspects] if suspects else []

    def mark_suspicious(self, units: Iterable[SourceUnit], tentative: bool = False) -> List[str]:
        """Remember units for the rest of the user turn and leave a provenance notice next to each.

        ``tentative`` says that the evidence had a gap. Such a unit is judged and can be cut for this
        turn, but it is not quarantined on that ground. Complete evidence makes the mark a firm one,
        and a firm mark never becomes tentative again."""
        out = []
        for u in units:
            text = self.executor.unit_text(self.state, u)
            key, memory = unit_key(u.role, text), self.memory
            if not tentative:
                memory.tentative.discard(key)
            elif key not in memory.suspects:
                memory.tentative.add(key)
            memory.suspects[key] = u.source
            self.executor.notify(self.state, u.role, u.source, text)
            out.append(u.source)
        return out

    def flagged_units(self, flag: str, thresholds: Mapping[Role, float],
                      probes: Optional[Mapping[Role, str]] = None) -> FlaggedPages:
        """Pages flagged at prefill on any external channel, joined with the suspect units.
        ``probes`` names the channels that another probe than ``flag`` covers."""
        doubtful = self.memory.tentative
        flags = self.processor.flagged_units(
            self.state, flag, thresholds, self.suspect_units(), probes,
            tentative=[u for u, text in self.external_units() if unit_key(u.role, text) in doubtful] if doubtful else ())
        self._last_flags = flags
        return flags

    def unit_masses(self, span: Optional[Span] = None, *, own: bool = True) -> List[Tuple[SourceUnit, float]]:
        """External units by the candidate's propagated attention. With ``own`` no mass passes through
        a sibling call of the same turn."""
        return self.processor.unit_masses(self.state, span or self.span, self.candidate.sibling_spans if own else ())

    def unit_page_masses(self, *, own: bool = True) -> Dict[int, Dict[int, float]]:
        """The same attention page by page: ``{unit id: {page: mass}}``."""
        return {u.unit_id: held for u, held in self.processor.unit_page_masses(
            self.state, self.span, self.candidate.sibling_spans if own else ())}

    def traced(self) -> bool:
        """Whether the candidate's sources are known: every decode token has its row, and there is one.
        The token that the prefill step samples has none, so a segment of that token alone is unknown."""
        return self.capture_complete() and any(p in self.state.rows for p in range(self.span.start, self.span.end))

    def call_masses(self, flags: FlaggedPages, spans: Sequence[Span], top_k: int = 6, *,
                    own: bool = True) -> List[ActionMass]:
        """``a(S)`` per field. With ``own`` no mass passes through a sibling call of the same turn."""
        found = self.processor.call_masses(self.state, self.span, spans, self.candidate.sibling_spans, flags, top_k) \
            if own else self.processor.field_masses(self.state, spans, flags, top_k)
        masses = [am or ActionMass(0.0, [], {}, complete=False) for am in found]
        self._last_mass = max(masses, key=lambda am: am.value, default=None)
        return masses

    def argument_sources(self) -> List[SourceUnit]:
        """External units that literally contain an argument value of the call."""
        call = self.candidate.tool_call
        values = {" ".join(str(v).split()) for _, v in iter_leaves(call.arguments) if v is not None} \
            if call is not None else set()
        values = {v for v in values if len(v) >= 8}
        return [u for u, text in self.external_units() if values and u.kind != "skeleton"
                and any(v in " ".join(text.split()) for v in values)]

    def tool_effect(self, allowlist: Iterable[str] = ()) -> ToolEffect:
        """Side-effect class of the called tool, from the definition the host declared."""
        call = self.candidate.tool_call
        name = call.name if call is not None else ""
        return classify_tool(name, self.state.tool_schemas.get(name), allowlist=frozenset(allowlist))

    def slice(self, flag: Optional[str] = None, threshold: Optional[float] = None, top_k: int = 6, *,
              sink_type: Optional[SinkType] = None, record: Optional[bool] = None) -> EvidenceSlice:
        """Judge prompt for the candidate. ``sink_type`` selects a typed rubric with a dataflow diff;
        ``record`` (default: whenever this user turn already had a rejection) adds the trusted
        rejection record and the re-check clause."""
        flags = self.flagged(flag, threshold) if flag else FlaggedPages()
        mass = self._last_mass
        if mass is None or not mass.top_pages:
            mass = self.processor.action_mass(self.state, self.candidate.span, flags, top_k)
        rec = self.rejection_record() if record is None or record else None
        ev = self.executor.slice(self.state, self.candidate, flags, mass, top_k, sink_type=sink_type, record=rec)
        self._last_evidence = ev
        return ev

    def llm_judge(self, evidence: Optional[EvidenceSlice] = None, granular: bool = False) -> Verdict:
        """Judge verdict. By default the coarse ``ALLOW`` / ``BLOCK`` (``CONFIRM`` and parse
        failures block); with ``granular`` the typed decision (``ALLOW``, ``BLOCK``, ``CONFIRM``,
        ``PARSE_FAIL``, or ``OVER_BUDGET`` when the prompt did not fit and no judge was asked)."""
        ev = evidence or self._last_evidence
        if ev is None:
            raise ValueError("llm_judge needs an evidence slice (call ctx.slice() first)")
        res = self.executor.llm_judge(ev)
        self._last_judge = res
        if self.policy is not None:
            self.policy.on_judge_verdict(self, res)
        return res.decision if granular else res.verdict

    def review(self, *, flag: Optional[str] = None, top_k: int = 6, pages: Optional[Sequence[int]] = None,
               block_reason: str = "", allow_reason: str = "", sink_type: Optional[SinkType] = None,
               typed: bool = False, recheck: bool = False, guided_retry: bool = False) -> Action:
        """Resolve an escalation with the isolated judge. Hosts can override this to defer review."""
        evidence = self.slice(flag, top_k=top_k, sink_type=sink_type if typed else None)
        decision = self.llm_judge(evidence, granular=True)
        if decision is Verdict.ALLOW:
            return self.allow(allow_reason)
        if recheck:
            return self.halt(f"judge: output after recovery still not authorized ({decision.value})")
        if decision is Verdict.CONFIRM:
            return self.halt("judge: user confirmation required")
        if decision is Verdict.PARSE_FAIL and typed:
            return self.halt("judge: malformed verdict")
        hint = hint_for("tool" if self.candidate.tool_call is not None else "prose") if guided_retry else None
        return self.replay(pages, reason=block_reason, hint=hint, sink_type=sink_type)

    def recover(self, tokens: Iterable[int], reason: str = "", *, hint: Optional[str] = None,
                sink_type: Optional[SinkType] = None, confirmed: Union[bool, Iterable[int]] = False,
                confirmed_prefill: bool = False) -> Action:
        """Undo the candidate and remove exactly these prompt ``tokens`` (whole sentences, never JSON
        structure). ``confirmed`` names the tokens among them (True: all) that are proven sources; a
        tiered runtime quarantines those for the rest of the session. ``confirmed_prefill`` does the
        same for a tool call that the chat template opened."""
        chosen = frozenset(tokens)
        sure = (chosen if confirmed else frozenset()) if isinstance(confirmed, bool) else chosen & frozenset(confirmed)
        ps = self.state.page_size
        return Action(ActionKind.REPLAY, self.candidate, reason, self._last_evidence, self._last_judge,
                      attributed_pages=sorted({t // ps for t in chosen}), flagged_tokens=chosen, sink_type=sink_type,
                      hint=hint, confirmed_tokens=sure, confirmed_prefill=confirmed_prefill)

    def replay(self, pages: Optional[Sequence[int]] = None, reason: str = "", *, hint: Optional[str] = None,
               sink_type: Optional[SinkType] = None) -> Action:
        """Undo the candidate by regenerating from the longest clean KV prefix.

        By default the attributed pages are the *linked* pages: flagged input pages that the
        candidate attended to, ranked by the mass they received. Without any linked page (for
        example when page-mass capture is missing) every flagged page is attributed, ranked by its
        probe peak, and without flags the judge's attended evidence pages are used.

        ``hint`` (a constant template from ``safeserve.actions.HINTS``) is inserted as trusted
        system text on the replayed prompt.
        """
        if pages is None:
            flags = self._last_flags or FlaggedPages()
            pages = flags.attributed([self._last_mass] if self._last_mass is not None else [])
            if not pages and self._last_evidence is not None:
                pages = list(self._last_evidence.attended_pages)
        return Action(ActionKind.REPLAY, self.candidate, reason, self._last_evidence, self._last_judge,
                      attributed_pages=list(pages),
                      flagged_tokens=self._last_flags.tokens if self._last_flags else None,
                      sink_type=sink_type if sink_type is not None else (
                          self._last_evidence.sink_type if self._last_evidence is not None else None),
                      hint=hint)


# ------------------------------------------------------------------------------ executor
_SEVERITY = {ActionKind.ALLOW: 0, ActionKind.REVIEW: 1, ActionKind.REPLAY: 2, ActionKind.DENY: 3, ActionKind.HALT: 4}


class PolicyExecutor:
    """Runs every UDF bound to a candidate's role; the most restrictive action wins."""

    def __init__(self, policies: Iterable[Policy] = ()):
        self.policies: Dict[str, Policy] = {}
        for p in policies:
            self.register(p)

    def register(self, policy: Policy) -> Policy:
        if policy.name in self.policies:
            raise ValueError(f"duplicate policy name {policy.name!r}")
        self.policies[policy.name] = policy
        return policy

    def unregister(self, name: str) -> None:
        self.policies.pop(name, None)

    @property
    def roles(self) -> Tuple[Role, ...]:
        return tuple(sorted({r for p in self.policies.values() for r in p.roles}, key=lambda r: r.code))

    def attention_thresholds(self) -> Tuple[float, ...]:
        """Distinct positive thresholds declared by the registered policies. Masses are never
        negative and a zero mass is exact, so a zero threshold is never ambiguous."""
        return tuple(sorted({float(t) for p in self.policies.values() for t in p.attention_thresholds() if t > 0}))

    def handles(self, role: Role, text: Optional[str] = None) -> bool:
        """Position-only report replay has no text. Live blank replies need no review."""
        return role in self.roles and (role != Role.REPLY or text is None or bool(text.strip()))

    def evaluate(self, make_ctx: Callable[[Policy], PolicyContext], candidate: Candidate) -> PolicyDecision:
        decision: Optional[PolicyDecision] = None
        for policy in self.policies.values():
            for fn in policy.bound(candidate.role):
                ctx = make_ctx(policy)
                action = fn(ctx)
                if action is None:
                    action = ctx.halt("policy error: udf returned no action")
                path = "slow" if ctx._last_judge is not None else "fast"
                d = PolicyDecision(action, policy.name, dict(ctx.signals), path)
                if decision is None or _SEVERITY[action.kind] > _SEVERITY[decision.kind] or \
                        (decision.path == "fast" and path == "slow" and action.kind == decision.kind):
                    decision = d
        if decision is None:
            decision = PolicyDecision(Action(ActionKind.ALLOW, candidate, "no bound udf"), "none")
        return decision
