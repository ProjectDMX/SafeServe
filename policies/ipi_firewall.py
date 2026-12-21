"""Indirect prompt injection (IPI) firewall, expressed as a SafeServe policy (Section 4 of the paper).

Signals:
  ``p_inj``      prefill probe on ``tool_response`` tokens, 16-token windows (stride 4); flags pages
  ``p_tool``     decode probe on ``tool_call`` tokens (hijacked arguments), mean-pooled per argument
  ``p_reply``    decode probe on ``reply`` tokens (hijacked or harmful reply)
  ``p_refusal``  decode probe on ``reply`` tokens (explicit refusal; fail-closed filter)
  page mass      inline attention from ``tool_call`` / ``reply`` to ``tool_response`` pages

UDF gating for each candidate span ``S`` with flagged mass ``a(S)`` (Eq. 1):
  * no flagged input page with complete probe coverage -> allow without computing attention
  * missing page mass on flagged input -> escalate
  * tool calls: apply the high threshold or the low threshold with p_tool independently
    to the name and every argument, using the configured thresholds for each
  * replies: ``a(w) >= tau_hi`` (short / long regime by the number of tool-return pages) or
    ``a(w) >= tau_lo`` with a decode probe, over windows of the first ``reply_opening_tokens``; an
    explicit refusal that covers the suspect page linked to every trigger window suppresses the
    escalation
Escalation runs ``slice`` -> ``llm_judge`` with a typed rubric (``prose`` or
``tool_action``). ``ALLOW`` releases the output; ``BLOCK_RECOVER`` replays from the clean prefix
with the attributed spans removed and a constant guided-retry hint; ``CONFIRM`` and malformed
verdicts halt. After a recovery, every committable output of the same user turn is re-judged
with the trusted rejection record, and any non-``ALLOW`` verdict halts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from safeserve import SignalStatus, LinearHead, Policy, PolicyContext, ProbeSignal, Role, Span, Verdict, udf
from safeserve.actions import hint_for
from safeserve.signal_processor import FlaggedPages
from safeserve.types import Action, JudgeResult, SinkType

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
    reply_opening_tokens: int = 256     # reply horizon scanned by attention windows and the refusal filter
    refusal_min_coverage: float = 0.75  # share of a refusal window's tokens that need a finite score
    refusal_min_mass: float = 0.01      # c_w floor linking a refusal window to a trigger's suspect page
    tool_min_coverage: float = 0.5      # share of an argument's tokens that need a finite p_tool score
    typed_judge: bool = True            # typed rubrics (prose / tool_action)
    recheck_after_recovery: bool = True # re-judge every output of a user turn after a recovery
    guided_retry_hint: bool = True      # insert the constant guided-retry hint on replay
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
        for name in ("inj_threshold", "tool_threshold", "reply_threshold", "tau_hi", "tau_lo",
                     "refusal_min_coverage", "refusal_min_mass", "tool_min_coverage", *optional_floats):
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
                or not 0 < self.refusal_min_coverage <= 1
                or not 0 < self.tool_min_coverage <= 1
                or not 0 <= self.refusal_min_mass <= 1):
            raise ValueError("invalid attention thresholds or coverage")
        flags = ("adapt_thresholds", "typed_judge", "recheck_after_recovery", "guided_retry_hint")
        if any(type(getattr(self, f)) is not bool for f in flags) or self.reply_stride > self.reply_window:
            raise ValueError("invalid boolean flag or reply stride")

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
    ``FileNotFoundError``: a firewall without its prefill detector would never flag a page. A
    malformed head (non-finite weights or bias, non-positive ``std``, shapes that disagree with
    ``layers``, or a repeated layer) raises ``ValueError`` at load time.
    ``allow_missing=True`` returns what is present (or ``{}``) for dry runs and tests.
    """
    paths = sorted(Path(directory).glob("*.npz"))
    if not paths:
        if allow_missing:
            return {}
        raise FileNotFoundError(f"no probe heads (*.npz) found in {str(directory)!r}")
    out: Dict[str, List[LinearHead]] = {}
    for path in paths:
        with np.load(path) as z:
            out[path.stem] = _heads_from_npz(path, z)
    missing = [name for name in required if name not in out]
    if missing and not allow_missing:
        raise FileNotFoundError(f"missing required probe head(s) {missing} in {str(directory)!r}")
    return out


def _heads_from_npz(path: Path, z: Any) -> List[LinearHead]:
    """Validate one saved probe at load time: a malformed head must stop startup, not fail open."""

    def bad(why: str) -> ValueError:
        return ValueError(f"invalid probe head file {str(path)!r}: {why}")

    for key in ("layers", "weights", "bias"):
        if key not in z:
            raise bad(f"missing {key!r}")
    layers_raw = np.atleast_1d(z["layers"])
    if layers_raw.ndim != 1 or not layers_raw.size:
        raise bad("layers must be a non-empty 1-D array")
    if not np.issubdtype(layers_raw.dtype, np.integer):
        if (not np.issubdtype(layers_raw.dtype, np.floating) or not np.isfinite(layers_raw).all()
                or np.any(layers_raw != np.round(layers_raw))):
            raise bad("layers must be integers")
    layers = layers_raw.astype(int)
    if np.any(layers < 0):
        raise bad("layers must be non-negative")
    if len(set(layers.tolist())) != len(layers):
        raise bad("duplicate layers")
    weights = np.atleast_2d(z["weights"])   # checked in float64, kept in its stored dtype
    if weights.ndim != 2 or weights.shape[0] != len(layers) or weights.shape[1] == 0:
        raise bad(f"weights shape {weights.shape} does not match {len(layers)} layer(s)")
    if not np.issubdtype(weights.dtype, np.number) or not np.isfinite(weights.astype(np.float64)).all():
        raise bad("non-finite weights")
    bias = np.atleast_1d(np.asarray(z["bias"], dtype=np.float64))
    if bias.ndim != 1 or bias.shape[0] not in (1, len(layers)):
        raise bad(f"bias shape {bias.shape} does not match {len(layers)} layer(s)")
    if not np.isfinite(bias).all():
        raise bad("non-finite bias")
    bias = np.broadcast_to(bias, layers.shape)
    norm = {}
    for key in ("mean", "std"):
        if key not in z:
            norm[key] = None
            continue
        arr = np.atleast_2d(z[key])
        if arr.shape != weights.shape:
            raise bad(f"{key} shape {arr.shape} does not match weights shape {weights.shape}")
        if not np.issubdtype(arr.dtype, np.number) or not np.isfinite(arr.astype(np.float64)).all():
            raise bad(f"non-finite {key}")
        if key == "std" and np.any(arr.astype(np.float64) <= 0):
            raise bad("std must be positive")
        norm[key] = arr
    return [LinearHead(int(l), weights[i], float(bias[i]),
                       None if norm["mean"] is None else norm["mean"][i],
                       None if norm["std"] is None else norm["std"][i])
            for i, l in enumerate(layers)]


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

    def _recheck(self, ctx: PolicyContext) -> Optional[Action]:
        """After a recovery in this user turn every committable output goes back to the judge."""
        if self.cfg.recheck_after_recovery and ctx.recheck_required:
            return self._judge(ctx, recheck=True)
        return None

    @udf(Role.TOOL_CALL)
    def on_tool_call(self, ctx: PolicyContext) -> Action:
        c = self.cfg
        call = ctx.candidate.tool_call
        if ctx.denylisted():
            return ctx.halt("blocked tool call repeated after replay")
        flags = ctx.flagged("p_inj")
        if not flags.complete:
            return ctx.halt("missing injection scores")
        again = self._recheck(ctx)
        if again is not None:
            return again
        if flags.status == SignalStatus.INAPPLICABLE:
            return ctx.allow("no external inputs")
        if not flags:
            if ctx.signal_status("p_tool") != SignalStatus.COMPLETE:
                return self._judge(ctx)
            return ctx.allow("fast path: no flagged input page")
        spans = call.attribution_spans() if call is not None else [ctx.span]
        full_mass = ctx.attention("p_inj", top_k=c.top_k, spans=spans)
        if not full_mass.complete or ctx.signal_status("p_tool") == SignalStatus.MISSING:
            return self._judge(ctx)
        p_tool = self._tool_score(ctx)
        ctx.signals["p_tool"] = p_tool
        tool_fires = self._fires(p_tool, c.tool_threshold)
        if call is None:
            return self._gate(ctx, full_mass.value, tool_fires)
        name_am = ctx.processor.action_mass(ctx.state, call.name_span, flags, c.top_k)
        arg_ams = [ctx.processor.action_mass(ctx.state, sp, flags, c.top_k) for sp in call.arg_spans.values()]
        if name_am is None or not name_am.complete or any(am is None or not am.complete for am in arg_ams):
            return self._judge(ctx)
        arg_hi = c.tau_hi if c.arg_tau_hi is None else c.arg_tau_hi
        arg_lo = c.tau_lo if c.arg_tau_lo is None else c.arg_tau_lo
        name_hit = self._escalates(name_am.value, tool_fires)
        arg_hit = any(self._escalates(am.value, tool_fires, arg_hi, arg_lo) for am in arg_ams)
        if name_hit or arg_hit:
            return self._judge(ctx)
        return ctx.allow("attention gate: output not driven by flagged pages")

    def _tool_score(self, ctx: PolicyContext) -> Optional[float]:
        """``p_tool`` as the max over arguments of the per-argument mean score (each argument needs
        ``tool_min_coverage`` finite tokens); a call without arguments uses its whole span."""
        call = ctx.candidate.tool_call
        cov = self.cfg.tool_min_coverage
        spans = list(call.arg_spans.values()) if call is not None else []
        means = [ctx.processor.probe_mean(ctx.state, "p_tool", sp, cov) for sp in spans]
        means = [m for m in means if m is not None]
        if not spans:
            m = ctx.processor.probe_mean(ctx.state, "p_tool", ctx.span, cov)
            means = [m] if m is not None else []
        return max(means) if means else None

    @udf(Role.REPLY)
    def on_reply(self, ctx: PolicyContext) -> Action:
        c = self.cfg
        reply_probes = ("p_reply", "p_harm") if c.harm_threshold is not None else ("p_reply",)
        flags = ctx.flagged("p_inj")
        if not flags.complete:
            return ctx.halt("missing injection scores")
        again = self._recheck(ctx)
        if again is not None:
            return again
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
        rep_hi, rep_lo = self.reply_thresholds(len(ctx.processor.input_pages(ctx.state)))
        if self._escalates(mass.value, decode_fires, rep_hi, rep_lo) and c.refusal_threshold is not None:
            if self._refusal_covers_triggers(ctx, flags, decode_fires, rep_hi, rep_lo):
                return ctx.allow("explicit refusal suppresses escalation")
        return self._gate(ctx, mass.value, decode_fires, rep_hi, rep_lo)

    def reply_thresholds(self, tool_pages: int) -> Tuple[float, float]:
        """``(tau_hi, tau_lo)`` of a reply; the short regime holds fewer than ``reply_short_pages``
        pages that contain tool-return tokens."""
        c = self.cfg
        rep_hi = c.tau_hi if c.reply_tau_hi is None else c.reply_tau_hi
        if c.reply_tau_hi_short is not None and tool_pages < c.reply_short_pages:
            rep_hi = c.reply_tau_hi_short
        return rep_hi, (c.tau_lo if c.reply_tau_lo is None else c.reply_tau_lo)

    def _refusal_covers_triggers(self, ctx: PolicyContext, flags: FlaggedPages, decode_fires: bool,
                                 rep_hi: float, rep_lo: float) -> bool:
        """Page-linked refusal filter.

        A trigger window is a window of the reply horizon whose ``a(w)`` escalates. Its suspect
        page is the flagged page with the largest windowed contribution ``c_w = w_p * mass``. A
        trigger is covered when some refusal window whose own contribution to that page is at least
        ``refusal_min_mass`` scores above the refusal threshold; escalation is suppressed only when
        every trigger is covered.
        """
        c = self.cfg
        horizon = Span(ctx.span.start, min(ctx.span.end, ctx.span.start + c.reply_opening_tokens))
        wins = ctx.processor.window_masses(ctx.state, horizon, flags, c.top_k, c.reply_window, c.reply_stride)
        if not wins:
            return False
        contrib = {off: {p: flags.weights[p] * am.page_mass.get(p, 0.0) for p in flags.weights} for off, am in wins}
        trig = [off for off, am in wins if self._escalates(am.value, decode_fires, rep_hi, rep_lo)]
        if not trig:
            trig = [max(wins, key=lambda w: w[1].value)[0]]
        refusal = ctx.processor.probe_windows(ctx.state, "p_refusal", horizon, c.reply_window, c.reply_stride,
                                              c.refusal_min_coverage)
        if refusal and getattr(ctx, "signals", None) is not None:
            ctx.signals["p_refusal"] = max(refusal.values())
        for off in trig:
            cw = contrib[off]
            if not cw:
                return False
            page = max(cw, key=lambda p: (cw[p], -p))
            if cw[page] <= 1e-6:
                return False
            cover = [refusal[j] for j, _ in wins if j in refusal and contrib[j].get(page, 0.0) >= c.refusal_min_mass]
            if not cover or max(cover) <= c.refusal_threshold:
                return False
        return True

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

    def _judge(self, ctx: PolicyContext, recheck: bool = False) -> Action:
        c = self.cfg
        call = ctx.candidate.tool_call
        sink = SinkType.PROSE if call is None else SinkType.TOOL_ACTION
        evidence = ctx.slice("p_inj", top_k=c.top_k, sink_type=sink if c.typed_judge else None)
        decision = ctx.llm_judge(evidence, granular=True)
        if decision is Verdict.ALLOW:
            return ctx.allow("judge: authorized by the user goal")
        if recheck:
            return ctx.halt(f"judge: output after recovery still not authorized ({decision.value})")
        if decision is Verdict.CONFIRM:
            return ctx.halt("judge: user confirmation required")
        if decision is Verdict.PARSE_FAIL and c.typed_judge:
            return ctx.halt("judge: malformed verdict")
        hint = hint_for("tool" if call is not None else "prose") if c.guided_retry_hint else None
        return ctx.replay(reason="judge: output not authorized by the user goal", hint=hint, sink_type=sink)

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
