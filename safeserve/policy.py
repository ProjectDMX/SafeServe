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
from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .probes import LinearHead, ProbeSpec, SignalStatus
from .signal_processor import ActionMass, FlaggedPages, SessionState, SignalProcessor
from .types import (
    Action, ActionKind, Candidate, EvidenceSlice, JudgeResult, PolicyDecision, Role, SinkType, Span, Verdict,
)

if TYPE_CHECKING:  # pragma: no cover
    from .actions import ActionExecutor
    from .authority import AuthorityLedger

UDF = Callable[["PolicyContext"], Action]


# ------------------------------------------------------------------------- declarations
def ProbeSignal(name: str, roles: Union[Role, Sequence[Role]], heads: Sequence[LinearHead],
                pooling: str = "window_peak", window: int = 16, stride: int = 4,
                threshold: Optional[float] = None, phase: Optional[str] = None,
                min_coverage: float = 1.0) -> ProbeSpec:
    """``CREATE SIGNAL name AS PROBE linear ON layer L WHERE role = ...``."""
    rs = (roles,) if isinstance(roles, Role) else tuple(roles)
    if phase is None:
        phase = "prefill" if all(r in (Role.SYSTEM, Role.USER, Role.TOOL_RESPONSE) for r in rs) else "decode"
    return ProbeSpec(name, rs, list(heads), pooling, window, stride, threshold, phase, min_coverage)


def udf(*roles: Role) -> Callable[[Callable], Callable]:
    """Bind a policy method to the end of segments of ``roles``."""

    def deco(fn: Callable) -> Callable:
        fn.__safeserve_roles__ = tuple(Role(r) for r in roles)  # type: ignore[attr-defined]
        return fn

    return deco


class Policy:
    """Base class for operator policies."""

    name: str = "policy"

    def __init__(self) -> None:
        self._udfs: Dict[Role, List[UDF]] = {}
        for _, member in inspect.getmembers(self, predicate=callable):
            for role in getattr(member, "__safeserve_roles__", ()):
                self._udfs.setdefault(role, []).append(member)

    def signals(self) -> List[ProbeSpec]:
        """Signals this policy needs. Probes are registered with the shared probe registry."""
        return []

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
        """Input pages flagged by probe ``flag`` (default threshold: the probe's own)."""
        thr = self.processor.registry.get(flag).threshold if threshold is None else threshold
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
        flags = self.flagged(flag, threshold)
        best = ActionMass(0.0, [], {}, complete=False)
        complete = flags.complete
        for sp in spans or [self.candidate.span]:
            if windowed:
                am = self.processor.windowed_action_mass(self.state, sp, flags, top_k, window, stride, opening)
            else:
                am = self.processor.action_mass(self.state, sp, flags, top_k)
            complete = complete and am is not None and am.complete
            if am is not None and (not best.top_pages or am.value > best.value):
                best = am
        best = ActionMass(best.value, best.top_pages, best.page_mass, complete)
        self._last_mass = best
        self.signals[f"attn:{flag}"] = best.value
        return best

    def capture_complete(self, spans: Optional[Sequence[Span]] = None) -> bool:
        """True when every decode token of ``spans`` (default: the candidate) has a page-mass row."""
        return all(self.processor.has_attention_rows(self.state, sp) for sp in spans or [self.candidate.span])

    def ledger(self) -> "AuthorityLedger":
        """Trusted / untrusted text and declared tool schemas of the turn prompt (judge evidence)."""
        if self._ledger is None:
            self._ledger = self.executor.ledger(self.state, self.prompt_len)
        return self._ledger

    @property
    def recheck_required(self) -> bool:
        """True after a recovery in this trusted user turn: every committable output must be re-judged."""
        mem = self.executor.memory.get(self.state.session_id)
        return bool(mem is not None and mem.post_recovery)

    def rejection_record(self) -> Optional[str]:
        """Trusted record of earlier rejections in this user turn, or None when there is none."""
        mem = self.executor.memory.get(self.state.session_id)
        if mem is None or not mem.records:
            return None
        return self.executor.render_record(self.state, self.candidate)

    def denylisted(self) -> bool:
        call = self.candidate.tool_call
        return call is not None and self.executor.denylist.contains(self.state.session_id, call)

    # ---- actions
    def allow(self, reason: str = "") -> Action:
        return Action(ActionKind.ALLOW, self.candidate, reason)

    def halt(self, reason: str = "") -> Action:
        return Action(ActionKind.HALT, self.candidate, reason, self._last_evidence, self._last_judge)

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
        failures block); with ``granular`` the typed decision (``ALLOW``, ``BLOCK``, ``CONFIRM``
        or ``PARSE_FAIL``)."""
        ev = evidence or self._last_evidence
        if ev is None:
            raise ValueError("llm_judge needs an evidence slice (call ctx.slice() first)")
        res = self.executor.llm_judge(ev)
        self._last_judge = res
        if self.policy is not None:
            self.policy.on_judge_verdict(self, res)
        return res.decision if granular else res.verdict

    def replay(self, pages: Optional[Sequence[int]] = None, reason: str = "", *, hint: Optional[str] = None,
               sink_type: Optional[SinkType] = None, blocked_values: Sequence[str] = ()) -> Action:
        """Undo the candidate by regenerating from the longest clean KV prefix.

        By default the attributed pages are the *linked* pages: flagged input pages that the
        candidate attended to, ranked by the mass they received. Without any linked page (for
        example when page-mass capture is missing) every flagged page is attributed, ranked by its
        probe peak, and without flags the judge's attended evidence pages are used.

        ``hint`` (a constant template from ``safeserve.actions.HINTS``) is inserted as trusted
        system text on the replayed prompt; ``blocked_values`` are the policy-selected argument values of
        a blocked call, whose carrying pages are attributed for a value-override block.
        """
        if pages is None:
            flags = self._last_flags or FlaggedPages()
            mass = self._last_mass.page_mass if self._last_mass is not None else {}
            top_set = set(self._last_mass.top_pages) if (self._last_mass is not None and self._last_mass.top_pages) else None
            linked = [p for p in flags.weights
                      if mass.get(p, 0.0) > 0.0 and (top_set is None or p in top_set)]
            pages = sorted(linked, key=lambda p: (-mass[p], -flags.peaks.get(p, 0.0))) or flags.ranked()
            if not pages and self._last_evidence is not None:
                pages = list(self._last_evidence.attended_pages)
        return Action(ActionKind.REPLAY, self.candidate, reason, self._last_evidence, self._last_judge,
                      attributed_pages=list(pages),
                      flagged_tokens=self._last_flags.tokens if self._last_flags else None,
                      sink_type=sink_type if sink_type is not None else (
                          self._last_evidence.sink_type if self._last_evidence is not None else None),
                      hint=hint, blocked_values=[str(v) for v in blocked_values])


# ------------------------------------------------------------------------------ executor
_SEVERITY = {ActionKind.ALLOW: 0, ActionKind.REPLAY: 1, ActionKind.HALT: 2}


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
