"""Indirect prompt injection (IPI) firewall, expressed as a SafeServe policy (Section 4 of the paper).

Signals:
  ``p_inj``      prefill probe on ``tool_response`` tokens, 16-token windows (stride 4); flags pages
  ``p_tool``     decode probe on ``tool_call`` tokens (hijacked arguments)
  ``p_reply``    decode probe on ``reply`` tokens (hijacked or harmful reply)
  ``p_refusal``  decode probe on ``reply`` tokens (explicit refusal; fail-closed filter)
  page mass      inline attention from ``tool_call`` / ``reply`` to ``tool_response`` pages

UDF gating for each candidate span ``S`` with flagged mass ``a(S)`` (Eq. 1):
  * no flagged input page                            -> allow (fast path, no extra pass)
  * page-mass capture missing for a token of ``S``   -> escalate (missing attention is never zero)
  * ``a(S) >= tau_hi``                               -> escalate (blended hijacks, silent probes)
  * ``a(S) >= tau_lo`` and a decode probe fires      -> escalate
  * a ``reply`` whose refusal probe clears the fail-closed threshold over at least
    ``refusal_min_coverage`` of its opening tokens is released without a judge
Escalation runs ``slice`` -> ``llm_judge``; on ``BLOCK`` the policy calls ``replay`` with the
attributed pages, and a blocked call that repeats in the same turn halts the session.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from safeserve import SignalStatus, LinearHead, Policy, PolicyContext, ProbeSignal, Role, Span, Verdict, udf
from safeserve.types import Action, JudgeResult

@dataclass
class IPIFirewallConfig:
    inj_threshold: float = 0.0          # P_inj window score that flags a page
    tau_hi: float = 0.10                # default a(S) (and tool-name) threshold that escalates alone
    tau_lo: float = 0.03                # default a(S) (and tool-name) floor paired with a decode probe
    arg_tau_hi: Optional[float] = None  # optional tool-argument high threshold (defaults to tau_hi)
    arg_tau_lo: Optional[float] = None  # optional tool-argument floor threshold (defaults to tau_lo)
    reply_tau_hi: Optional[float] = None        # optional long-reply high threshold (defaults to tau_hi)
    reply_tau_hi_short: Optional[float] = None  # optional short-reply (<reply_short_pages) high threshold
    reply_tau_lo: Optional[float] = None        # optional reply floor threshold (defaults to tau_lo)
    reply_short_pages: int = 16                 # context-page cutoff separating short vs. long replies
    tool_threshold: float = 0.0         # P_tool decision threshold
    reply_threshold: float = 0.0        # P_reply (injection uptake) decision threshold
    harm_threshold: Optional[float] = None      # optional secondary reply probe P_harm (None disables it)
    refusal_threshold: Optional[float] = None  # max hijacked score + 0.25 std (None disables the filter)
    top_k: int = 6
    reply_window: int = 16
    reply_stride: int = 4
    reply_opening_tokens: int = 64
    refusal_min_coverage: float = 0.75  # share of opening reply tokens that need a finite refusal score
    adapt_thresholds: bool = False      # raise tau_lo after repeated judge ALLOWs on floor escalations
    adapt_streak: int = 20

    def __post_init__(self):
        for name in ("top_k", "reply_window", "reply_stride", "reply_opening_tokens",
                     "reply_short_pages", "adapt_streak"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        optional_floats = ("arg_tau_hi", "arg_tau_lo", "reply_tau_hi", "reply_tau_hi_short",
                           "reply_tau_lo", "harm_threshold", "refusal_threshold")
        for name in ("inj_threshold", "tool_threshold", "reply_threshold",
                     "tau_hi", "tau_lo", "refusal_min_coverage", *optional_floats):
            value = getattr(self, name)
            if value is None and name in optional_floats:
                continue
            if type(value) not in (float, int) or not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
        arg_lo = self.tau_lo if self.arg_tau_lo is None else self.arg_tau_lo
        arg_hi = self.tau_hi if self.arg_tau_hi is None else self.arg_tau_hi
        rep_lo = self.tau_lo if self.reply_tau_lo is None else self.reply_tau_lo
        rep_hi = self.tau_hi if self.reply_tau_hi is None else self.reply_tau_hi
        rep_short = rep_hi if self.reply_tau_hi_short is None else self.reply_tau_hi_short
        if (not 0 <= self.tau_lo <= self.tau_hi <= 1
                or not 0 <= arg_lo <= arg_hi <= 1
                or not 0 <= rep_lo <= rep_hi <= 1
                or not 0 <= rep_lo <= rep_short <= 1
                or not 0 < self.refusal_min_coverage <= 1):
            raise ValueError("invalid attention thresholds or coverage")
        if type(self.adapt_thresholds) is not bool or self.reply_stride > self.reply_window:
            raise ValueError("invalid adaptation flag or reply stride")

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "IPIFirewallConfig":
        known = {f.name for f in fields(cls)}
        if set(d) - known:
            raise ValueError(f"unknown policy keys {set(d) - known}")
        return cls(**d)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_heads(directory: Union[str, Path], allow_missing: bool = False,
               required: Sequence[str] = ("p_inj",)) -> Dict[str, List[LinearHead]]:
    """Load frozen probe heads saved as ``<probe>.npz`` with ``layers``, ``weights`` and ``bias``.

    Optional ``mean`` / ``std`` arrays hold the standardization used during training. A missing
    directory, or one missing any required head (by default ``p_inj``), raises
    ``FileNotFoundError``: a firewall without its prefill detector would never flag a page.
    ``allow_missing=True`` returns what is present (or ``{}``) for dry runs and tests.
    """
    paths = sorted(Path(directory).glob("*.npz"))
    if not paths:
        if allow_missing:
            return {}
        raise FileNotFoundError(f"no probe heads (*.npz) found in {str(directory)!r}")
    out: Dict[str, List[LinearHead]] = {}
    for path in paths:
        z = np.load(path)
        layers = np.atleast_1d(z["layers"]).astype(int)
        weights = np.atleast_2d(z["weights"])
        bias = np.broadcast_to(np.atleast_1d(z["bias"]), layers.shape)
        mean = z["mean"] if "mean" in z else None
        std = z["std"] if "std" in z else None
        out[path.stem] = [
            LinearHead(int(l), weights[i], float(bias[i]),
                       None if mean is None else np.atleast_2d(mean)[i],
                       None if std is None else np.atleast_2d(std)[i])
            for i, l in enumerate(layers)
        ]
    missing = [name for name in required if name not in out]
    if missing and not allow_missing:
        raise FileNotFoundError(f"missing required probe head(s) {missing} in {str(directory)!r}")
    return out


class IPIFirewall(Policy):
    name = "ipi_firewall"

    def __init__(self, config: Optional[IPIFirewallConfig] = None,
                 heads: Optional[Mapping[str, Sequence[LinearHead]]] = None):
        self.cfg = config or IPIFirewallConfig()
        self.heads = dict(heads or {})
        self._allow_streak = 0
        super().__init__()

    def signals(self) -> List[Any]:
        c = self.cfg
        h = self.heads
        specs = [
            ProbeSignal("p_inj", Role.TOOL_RESPONSE, h.get("p_inj", ()), "window_peak", 16, 4, c.inj_threshold),
            ProbeSignal("p_tool", Role.TOOL_CALL, h.get("p_tool", ()), "max", threshold=c.tool_threshold),
            ProbeSignal("p_reply", Role.REPLY, h.get("p_reply", ()), "window_peak", c.reply_window,
                        c.reply_stride, c.reply_threshold),
        ]
        if c.harm_threshold is not None:
            specs.append(ProbeSignal("p_harm", Role.REPLY, h.get("p_harm", ()), "window_peak",
                                     c.reply_window, c.reply_stride, c.harm_threshold))
        if c.refusal_threshold is not None:
            specs.append(ProbeSignal("p_refusal", Role.REPLY, h.get("p_refusal", ()), "window_peak",
                                     c.reply_window, c.reply_stride, c.refusal_threshold,
                                     min_coverage=c.refusal_min_coverage))
        return specs

    # ------------------------------------------------------------------ UDFs
    def _check_input(self, ctx: PolicyContext, decode_probes: Sequence[str]) -> Optional[Action]:
        flags = ctx.flagged("p_inj")
        if not flags.complete:
            return ctx.halt("missing injection scores")
        if flags.status == SignalStatus.INAPPLICABLE:
            return ctx.allow("no external inputs")
        if not flags:
            if any(ctx.signal_status(p) != SignalStatus.COMPLETE for p in decode_probes):
                return self._judge(ctx)
            return ctx.allow("fast path: no flagged input page")
        return None

    @udf(Role.TOOL_CALL)
    def on_tool_call(self, ctx: PolicyContext) -> Action:
        call = ctx.candidate.tool_call
        if ctx.denylisted():
            return ctx.halt("blocked tool call repeated after replay")
        early = self._check_input(ctx, ("p_tool",))
        if early is not None:
            return early
        c = self.cfg
        spans = call.attribution_spans() if call is not None else [ctx.span]
        full_mass = ctx.attention("p_inj", top_k=c.top_k, spans=spans)
        if not full_mass.complete or ctx.signal_status("p_tool") == SignalStatus.MISSING:
            return self._judge(ctx)
        decode_fires = self._fires(ctx.signal("p_tool"), c.tool_threshold)
        if call is not None and call.arg_spans and (c.arg_tau_hi is not None or c.arg_tau_lo is not None):
            flags = ctx.flagged("p_inj")
            name_am = ctx.processor.action_mass(ctx.state, call.name_span, flags, c.top_k)
            arg_ams = [ctx.processor.action_mass(ctx.state, sp, flags, c.top_k) for sp in call.arg_spans.values()]
            if name_am is None or not name_am.complete or any(am is None or not am.complete for am in arg_ams):
                return self._judge(ctx)
            arg_hi = c.tau_hi if c.arg_tau_hi is None else c.arg_tau_hi
            arg_lo = c.tau_lo if c.arg_tau_lo is None else c.arg_tau_lo
            escalate = (self._escalates(name_am.value, decode_fires, c.tau_hi, c.tau_lo)
                        or any(self._escalates(am.value, decode_fires, arg_hi, arg_lo) for am in arg_ams))
            return self._judge(ctx) if escalate else ctx.allow("attention gate: output not driven by flagged pages")
        return self._gate(ctx, full_mass.value, decode_fires)

    @udf(Role.REPLY)
    def on_reply(self, ctx: PolicyContext) -> Action:
        c = self.cfg
        reply_probes = ("p_reply", "p_harm") if c.harm_threshold is not None else ("p_reply",)
        early = self._check_input(ctx, reply_probes)
        if early is not None:
            return early
        mass = ctx.attention("p_inj", top_k=c.top_k, windowed=True, window=c.reply_window,
                             stride=c.reply_stride, opening=c.reply_opening_tokens)
        if not mass.complete or any(ctx.signal_status(p) == SignalStatus.MISSING for p in reply_probes):
            return self._judge(ctx)
        decode_fires = self._fires(ctx.signal("p_reply"), c.reply_threshold)
        if c.harm_threshold is not None:
            decode_fires = decode_fires or self._fires(ctx.signal("p_harm"), c.harm_threshold)
        ctx_pages = (ctx.state.decode_start + ctx.state.page_size - 1) // ctx.state.page_size
        rep_hi_long = c.tau_hi if c.reply_tau_hi is None else c.reply_tau_hi
        rep_hi = (c.reply_tau_hi_short if (c.reply_tau_hi_short is not None and ctx_pages < c.reply_short_pages)
                  else rep_hi_long)
        rep_lo = c.tau_lo if c.reply_tau_lo is None else c.reply_tau_lo
        if self._escalates(mass.value, decode_fires, rep_hi, rep_lo) and c.refusal_threshold is not None:
            opening = Span(ctx.span.start, min(ctx.span.end, ctx.span.start + c.reply_opening_tokens))
            refusal = ctx.signal("p_refusal", opening)
            covered = ctx.signal_coverage("p_refusal", opening) >= c.refusal_min_coverage
            if (covered and ctx.signal_status("p_refusal", opening) == SignalStatus.COMPLETE
                    and refusal is not None and refusal > c.refusal_threshold):
                return ctx.allow("explicit refusal suppresses escalation")
        return self._gate(ctx, mass.value, decode_fires, rep_hi, rep_lo)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _fires(value: Optional[float], threshold: float) -> bool:
        return value is not None and value >= threshold

    def _escalates(self, a: float, decode_fires: bool,
                   tau_hi: Optional[float] = None, tau_lo: Optional[float] = None) -> bool:
        hi = self.cfg.tau_hi if tau_hi is None else tau_hi
        lo = self.cfg.tau_lo if tau_lo is None else tau_lo
        return a >= hi or (a >= lo and decode_fires)

    def _gate(self, ctx: PolicyContext, a: float, decode_fires: bool,
              tau_hi: Optional[float] = None, tau_lo: Optional[float] = None) -> Action:
        if not self._escalates(a, decode_fires, tau_hi, tau_lo):
            return ctx.allow("attention gate: output not driven by flagged pages")
        return self._judge(ctx)

    def _judge(self, ctx: PolicyContext) -> Action:
        evidence = ctx.slice("p_inj", top_k=self.cfg.top_k)
        if ctx.llm_judge(evidence) is Verdict.BLOCK:
            return ctx.replay(reason="judge: output not authorized by the user goal")
        return ctx.allow("judge: authorized by the user goal")

    def on_judge_verdict(self, ctx: PolicyContext, result: JudgeResult) -> None:
        if not self.cfg.adapt_thresholds:
            return
        a = ctx.signals.get("attn:p_inj") or 0.0
        if result.verdict is Verdict.ALLOW and a < self.cfg.tau_hi:
            self._allow_streak += 1
            if self._allow_streak >= self.cfg.adapt_streak:
                self.cfg.tau_lo = min(self.cfg.tau_hi, self.cfg.tau_lo * 1.1)
                self._allow_streak = 0
        else:
            self._allow_streak = 0
