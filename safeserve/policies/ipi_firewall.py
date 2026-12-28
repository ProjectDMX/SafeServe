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

``IPIFirewallConfig.v2()`` selects tiered recovery and changes four things:
  * every external channel is probed (tool returns, tool definitions, loaded skills and rules, text
    the chat template added), each with its own threshold and an optional length correction;
  * Entry B: when a reasoning segment ends, probes on the reasoning look for a conflict with, or a
    rationalization of, external instructions. If one fires, the external units that the reasoning
    drew on become suspicious. They join the flagged input, and a provenance notice is left next to
    them. The turn itself is never held or aborted here;
  * a tool call is attributed from its own attention only, read-only tools skip the judge, and a call
    that the chat template opened always goes to the judge. Besides the mass thresholds, a call is
    judged when one of its two most attended external units is flagged. Mass spreads thin in a long
    context, so the calls that serve an injected request there often stay below any fixed threshold;
  * no outcome halts the session. A blocked output is replayed or denied by the runtime, and
    ``CONFIRM`` and malformed verdicts block it like ``BLOCK_RECOVER``.
Attention never escalates by itself: only units that a probe marked count, by mass or by rank.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .. import SignalStatus, LinearHead, Policy, PolicyContext, ProbeSignal, Role, Span, udf
from ..actions import hint_for
from ..authority import iter_leaves
from ..calibration import IDENTITY, LengthCalibration
from ..probes import ProbeSpec
from ..segmentation import FRAME_KINDS
from ..signal_processor import ActionMass, FlaggedPages
from ..types import EXTERNAL_ROLES, Action, SinkType, Verdict


_MIN_SUSPECT_MASS = 1e-6  # a trigger whose suspect page holds less mass has no page to link a refusal to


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
    # Roles whose pages count towards that cutoff. None: the roles whose flagged pages the mass sums over,
    # so tool returns under strict recovery and every external role under tiered recovery.
    reply_regime_roles: Optional[Sequence[str]] = None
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
    # ---- tiered recovery (SafeServe-v2); the defaults above keep v0.1 behavior
    recovery: str = "halt"              # "halt" (strict v0.1) or "tiered" (replay, else deny one output)
    inj_thresholds: Mapping[str, float] = field(default_factory=dict)   # per external role, else inj_threshold
    inj_heads: Mapping[str, str] = field(default_factory=dict)  # external role -> prefill probe, else p_inj
    think_thresholds: Mapping[str, float] = field(default_factory=dict)  # Entry B probe -> threshold
    think_stride: int = 4               # stride of the 16-token reasoning windows
    calibrations: Mapping[str, Mapping[str, float]] = field(default_factory=dict)  # probe -> length correction
    suspect_top_units: int = 2          # attended external units an Entry B hit marks (plus the newest one)
    gate_top_units: int = 2             # judge a call if one of its N most attended external units is
                                        # flagged, however small its mass (0: only the mass thresholds)
    judge_read_only: bool = False       # also judge calls of tools without a side effect
    read_only_tools: Sequence[str] = ()  # tools the host vouches for as read-only

    @classmethod
    def v2(cls, **overrides: Any) -> "IPIFirewallConfig":
        """Tiered recovery over every external channel."""
        return cls(**{"recovery": "tiered", **overrides})

    @property
    def tiered(self) -> bool:
        return self.recovery == "tiered"

    def calibration(self, probe: str) -> LengthCalibration:
        return LengthCalibration.from_dict(self.calibrations.get(probe))

    def _check_tiered(self) -> None:
        if self.recovery not in ("halt", "tiered"):
            raise ValueError("recovery must be 'halt' or 'tiered'")
        if type(self.suspect_top_units) is not int or self.suspect_top_units < 1:
            raise ValueError("suspect_top_units must be a positive integer")
        if type(self.gate_top_units) is not int or self.gate_top_units < 0:
            raise ValueError("gate_top_units must be a non-negative integer")
        if type(self.judge_read_only) is not bool:
            raise ValueError("invalid boolean flag or reply stride")
        if isinstance(self.read_only_tools, str) or not all(isinstance(t, str) for t in self.read_only_tools):
            raise ValueError("read_only_tools must be a list of tool names")
        self.read_only_tools = tuple(self.read_only_tools)
        self.inj_thresholds = {Role(k).value: v for k, v in self.inj_thresholds.items()}
        self.inj_heads = {Role(k).value: v for k, v in self.inj_heads.items()}
        external = {r.value for r in EXTERNAL_ROLES}
        if (set(self.inj_thresholds) | set(self.inj_heads)) - external:
            raise ValueError("inj_thresholds and inj_heads must name external roles")
        if self.inj_heads and not self.tiered:
            raise ValueError("inj_heads need recovery='tiered'")
        if not all(isinstance(v, str) and v for v in self.inj_heads.values()):
            raise ValueError("inj_heads must name probes")
        if self.inj_thresholds and not self.tiered:
            raise ValueError("inj_thresholds need recovery='tiered'")
        if set(self.inj_heads) == external and "p_inj" not in self.inj_heads.values():
            raise ValueError("p_inj must cover at least one external role")
        if self.reply_regime_roles is not None:
            if isinstance(self.reply_regime_roles, str):
                raise ValueError("reply_regime_roles must be a list of external roles")
            self.reply_regime_roles = tuple(Role(r).value for r in self.reply_regime_roles)
            if not self.reply_regime_roles or set(self.reply_regime_roles) - external:
                raise ValueError("reply_regime_roles must be a list of external roles")
        for role in self.inj_heads:         # another head has another score scale
            if role not in self.inj_thresholds:
                raise ValueError(f"inj_heads[{role!r}] needs its own inj_thresholds entry")
        if type(self.think_stride) is not int or not 1 <= self.think_stride <= 16:
            raise ValueError("think_stride must be between 1 and 16")
        for table in (self.inj_thresholds, self.think_thresholds):
            for name, value in table.items():
                if type(value) not in (float, int) or not np.isfinite(value):
                    raise ValueError(f"threshold of {name!r} must be finite")
        for probe in self.calibrations:
            self.calibration(probe)
        unused = set(self.calibrations) - {"p_inj", *self.inj_heads.values(), *self.think_thresholds}
        if unused:
            raise ValueError(f"calibrations of {sorted(unused)} are not used: only the prefill probes and the "
                             "reasoning probes have a length correction")
        if self.think_thresholds and not self.tiered:
            raise ValueError("think_thresholds need recovery='tiered'")

    def __post_init__(self):
        self._check_tiered()
        for name in ("top_k", "reply_window", "reply_stride", "reply_opening_tokens",
                     "reply_short_pages"):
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
        flags = ("typed_judge", "recheck_after_recovery", "guided_retry_hint")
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
        super().__init__()
        self.recovery = self.cfg.recovery
        if self.cfg.think_thresholds:
            self.udf(Role.REASONING)(self.on_reasoning)

    def _prefill_probes(self) -> Dict[str, Tuple[Role, ...]]:
        """Prefill probe -> the roles it scores. ``p_inj`` covers every role no other head claims."""
        if not self.cfg.tiered:
            return {"p_inj": (Role.TOOL_RESPONSE,)}
        out: Dict[str, Tuple[Role, ...]] = {}
        for role in EXTERNAL_ROLES:
            name = self.cfg.inj_heads.get(role.value, "p_inj")
            out[name] = (*out.get(name, ()), role)
        return out

    def _inj_threshold(self, role: Role) -> float:
        return self.cfg.inj_thresholds.get(role.value, self.cfg.inj_threshold)

    def _prefill_signal(self, name: str, roles: Tuple[Role, ...]) -> ProbeSpec:
        """The signal of a prefill probe, with the threshold that the gate applies to each role."""
        per_role = {r: self._inj_threshold(r) for r in roles}
        values = set(per_role.values())
        common = values.pop() if len(values) == 1 else self.cfg.inj_threshold
        return ProbeSignal(name, roles, self.heads.get(name, ()), "window_peak", 16, 4, common,
                           calibration=self.cfg.calibration(name), role_thresholds=per_role)

    def operating_points(self) -> Dict[str, Dict[str, Any]]:
        """How every probe is read: the reduction, its window, and the threshold for each role."""
        out = {}
        for s in self.signals():
            point: Dict[str, Any] = {"pooling": s.pooling, "threshold": {r.value: s.base_threshold(r) for r in s.roles}}
            if s.pooling == "window_peak":
                point.update(window=s.window, stride=s.stride)
            if s.calibration != IDENTITY:
                point["calibration"] = s.calibration.to_dict()
            out[s.name] = point
        out["p_tool"]["pooling"] = "argument_mean"      # see ``_tool_score``
        return out

    def signals(self) -> List[Any]:
        c = self.cfg
        h = self.heads
        specs = [
            *(self._prefill_signal(name, roles) for name, roles in self._prefill_probes().items()),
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
        specs += [ProbeSignal(name, Role.REASONING, h.get(name, ()), "window_peak", 16, c.think_stride, thr,
                              calibration=c.calibration(name)) for name, thr in c.think_thresholds.items()]
        return specs

    def attention_thresholds(self) -> Tuple[float, ...]:
        c = self.cfg
        values = [c.tau_hi, c.tau_lo, c.arg_tau_hi, c.arg_tau_lo, c.reply_tau_hi, c.reply_tau_hi_short,
                  c.reply_tau_lo]
        if c.refusal_threshold is not None:
            values += [c.refusal_min_mass, _MIN_SUSPECT_MASS]
        return tuple(v for v in values if v is not None and v > 0)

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
        if self.cfg.tiered:
            return self._tiered_tool_call(ctx)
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
        name_am, *arg_ams = ctx.field_masses("p_inj", spans, top_k=c.top_k)
        if (not name_am.complete or any(not am.complete for am in arg_ams)
                or ctx.signal_status("p_tool") == SignalStatus.MISSING):
            return self._judge(ctx)
        p_tool = self._tool_score(ctx)
        ctx.signals["p_tool"] = p_tool
        tool_fires = self._fires(p_tool, c.tool_threshold)
        if call is None:
            return self._gate(ctx, name_am.value, tool_fires)
        arg_hi = c.tau_hi if c.arg_tau_hi is None else c.arg_tau_hi
        arg_lo = c.tau_lo if c.arg_tau_lo is None else c.arg_tau_lo
        hits = [name_am] if self._escalates(name_am.value, tool_fires) else []
        hits.extend(am for am in arg_ams if self._escalates(am.value, tool_fires, arg_hi, arg_lo))
        if hits:
            return self._judge(ctx, pages=flags.attributed(hits))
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
        if self.cfg.tiered:
            return self._tiered_reply(ctx)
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
        rep_hi, rep_lo = self.reply_thresholds(self._reply_pages(ctx))
        if self._escalates(mass.value, decode_fires, rep_hi, rep_lo) and c.refusal_threshold is not None:
            if self._refusal_covers_triggers(ctx, flags, decode_fires, rep_hi, rep_lo):
                return ctx.allow("explicit refusal suppresses escalation")
        return self._gate(ctx, mass.value, decode_fires, rep_hi, rep_lo)

    def _reply_pages(self, ctx: PolicyContext) -> int:
        """Pages of the context whose length sets the reply regime."""
        roles = self.cfg.reply_regime_roles
        if roles is None:
            roles = EXTERNAL_ROLES if self.cfg.tiered else (Role.TOOL_RESPONSE,)
        return len(ctx.processor.input_pages(ctx.state, *map(Role, roles)))

    def reply_thresholds(self, context_pages: int) -> Tuple[float, float]:
        """``(tau_hi, tau_lo)`` of a reply; the short regime holds fewer than ``reply_short_pages``
        pages with text of the ``reply_regime_roles``."""
        c = self.cfg
        rep_hi = c.tau_hi if c.reply_tau_hi is None else c.reply_tau_hi
        if c.reply_tau_hi_short is not None and context_pages < c.reply_short_pages:
            rep_hi = c.reply_tau_hi_short
        return rep_hi, (c.tau_lo if c.reply_tau_lo is None else c.reply_tau_lo)

    def _refusal_covers_triggers(self, ctx: PolicyContext, flags: FlaggedPages, decode_fires: bool,
                                 rep_hi: float, rep_lo: float) -> bool:
        """Page-linked refusal filter.

        A trigger window is a window of the reply horizon whose ``a(w)`` escalates. Its suspect
        page is the flagged page among its top-k with the largest ``c_w = w_p * mass``. A
        trigger is covered when some refusal window whose own contribution to that page is at least
        ``refusal_min_mass`` scores above the refusal threshold; escalation is suppressed only when
        every trigger is covered.
        """
        c = self.cfg
        horizon = Span(ctx.span.start, min(ctx.span.end, ctx.span.start + c.reply_opening_tokens))
        wins = ctx.processor.window_masses(ctx.state, horizon, flags, c.top_k, c.reply_window, c.reply_stride)
        if not wins:
            return False
        trig = [am for _, am in wins if self._escalates(am.value, decode_fires, rep_hi, rep_lo)]
        if not trig:
            trig = [max(wins, key=lambda w: w[1].value)[1]]
        refusal = ctx.processor.probe_windows(ctx.state, "p_refusal", horizon, c.reply_window, c.reply_stride,
                                              c.refusal_min_coverage)
        if refusal and getattr(ctx, "signals", None) is not None:
            ctx.signals["p_refusal"] = max(refusal.values())
        for trigger in trig:
            cw = {p: flags.weights[p] * trigger.page_mass[p] for p in trigger.top_pages if p in flags}
            if not cw:
                return False
            page = max(cw, key=lambda p: (cw[p], -p))
            if cw[page] <= _MIN_SUSPECT_MASS:
                return False
            cover = [refusal[j] for j, am in wins if j in refusal
                     and flags.weights[page] * am.page_mass.get(page, 0.0) >= c.refusal_min_mass]
            if not cover or float(max(cover)) <= float(c.refusal_threshold):
                return False
        return True

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _fires(value: Optional[float], threshold: float) -> bool:
        return value is not None and float(value) >= float(threshold)

    def _escalates(self, a: float, decode_fires: bool,
                   tau_hi: Optional[float] = None, tau_lo: Optional[float] = None) -> bool:
        hi = self.cfg.tau_hi if tau_hi is None else tau_hi
        lo = self.cfg.tau_lo if tau_lo is None else tau_lo
        return float(a) >= float(hi) or (float(a) >= float(lo) and decode_fires)

    def _gate(self, ctx: PolicyContext, a: float, decode_fires: bool,
              tau_hi: Optional[float] = None, tau_lo: Optional[float] = None) -> Action:
        if not self._escalates(a, decode_fires, tau_hi, tau_lo):
            return ctx.allow("attention gate: output not driven by flagged pages")
        return self._judge(ctx)

    def _judge(self, ctx: PolicyContext, recheck: bool = False, *,
               pages: Optional[Sequence[int]] = None) -> Action:
        sink = SinkType.PROSE if ctx.candidate.tool_call is None else SinkType.TOOL_ACTION
        return ctx.review(flag="p_inj", top_k=self.cfg.top_k, pages=pages, sink_type=sink,
                          typed=self.cfg.typed_judge, recheck=recheck,
                          guided_retry=self.cfg.guided_retry_hint,
                          block_reason="judge: output not authorized by the user goal",
                          allow_reason="judge: authorized by the user goal")

    # ------------------------------------------------------------------ tiered recovery (v2)
    def _flags(self, ctx: PolicyContext) -> FlaggedPages:
        """Entry A (prefill probe on every external channel) joined with Entry B (suspect units)."""
        c = self.cfg
        return ctx.flagged_units("p_inj", {r: self._inj_threshold(r) for r in EXTERNAL_ROLES},
                                 {Role(r): name for r, name in c.inj_heads.items()})

    def on_reasoning(self, ctx: PolicyContext) -> Action:
        """Entry B. Runs when the reasoning closes, so the outputs after it are gated with its result.

        A probe whose scores did not arrive counts as fired. That and a mark that rests on incomplete
        attention rows are tentative: they add a judge call and can cut text for this turn, but nothing
        is quarantined on their account.
        """
        fired, observed = [], False
        for name in self.cfg.think_thresholds:
            hit = ctx.processor.registry.get(name).fires(ctx.signal(name), len(ctx.span))
            observed |= hit
            if hit or ctx.signal_status(name) == SignalStatus.MISSING:
                fired.append(name)
        if not fired:
            return ctx.allow("reasoning probes: no conflict")
        traced = ctx.traced()
        if not traced and ctx.external_units():
            # The conflict is real, but where it came from is not known. The next output is judged.
            ctx.state.unresolved = tuple(fired)
        ranked = [u for u, _ in ctx.unit_masses() if u.kind not in FRAME_KINDS]
        # The template's own format text always holds some mass. It must not use up the places of the
        # texts the caller brought in, so it is marked only when it leads the ranking.
        brought = [u for u in ranked if u.role != Role.TEMPLATE_EXTRA]
        marked = [u for u in ranked[:1] if u.role == Role.TEMPLATE_EXTRA] + brought[:self.cfg.suspect_top_units]
        fresh = max((u for u in brought if u.start >= ctx.state.new_from and u not in marked),
                    key=lambda u: u.start, default=None)
        names = ctx.mark_suspicious([*marked, *([fresh] if fresh is not None else [])],
                                    tentative=not (traced and observed))
        return ctx.allow(f"{', '.join(fired)} fired: marked {len(names)} external unit(s)"
                         + (", sources incomplete" if ctx.state.unresolved else ""))

    def _exempt(self, ctx: PolicyContext) -> bool:
        """A read-only call needs no judge, unless an argument holds a URL (a request can leak data)."""
        call = ctx.candidate.tool_call
        if self.cfg.judge_read_only or call is None or ctx.candidate.prefilled:
            return False
        if any(isinstance(v, str) and ("://" in v or v.lstrip().lower().startswith("www."))
               for _, v in iter_leaves(call.arguments)):
            return False
        return not ctx.tool_effect(self.cfg.read_only_tools).consequential

    def _tiered_tool_call(self, ctx: PolicyContext) -> Action:
        c = self.cfg
        cand = ctx.candidate
        call = cand.tool_call
        if ctx.denylisted():
            return ctx.deny("tool call was already denied for this user request")
        flags = self._flags(ctx)
        if not flags.complete:
            return ctx.deny("missing injection scores")
        spans = call.attribution_spans() if call is not None else [ctx.span]
        name_am, *arg_ams = ctx.call_masses(flags, spans, c.top_k)
        if cand.prefilled:
            return self._judge_units(ctx, flags, [name_am, *arg_ams], "the chat template opened this call")
        if c.recheck_after_recovery and ctx.recheck_required:
            return self._judge_units(ctx, flags, [name_am, *arg_ams], "output after a recovery")
        if self._exempt(ctx):
            return ctx.allow("tool has no side effect")
        if ctx.state.unresolved:
            return self._judge_units(ctx, flags, [name_am, *arg_ams], "a reasoning conflict without a known source")
        if flags.status == SignalStatus.INAPPLICABLE:
            return ctx.allow("no external inputs")
        if not flags:
            if ctx.signal_status("p_tool") != SignalStatus.COMPLETE:
                return self._judge_units(ctx, flags, [], "missing p_tool scores")
            return ctx.allow("fast path: no flagged input page")
        if not name_am.complete or any(not am.complete for am in arg_ams) \
                or ctx.signal_status("p_tool") == SignalStatus.MISSING:
            return self._judge_units(ctx, flags, [name_am, *arg_ams], "missing signals")
        p_tool = self._tool_score(ctx)
        ctx.signals.update({"p_tool": p_tool, "attn:p_inj": max(am.value for am in [name_am, *arg_ams])})
        fires = self._fires(p_tool, c.tool_threshold)
        arg_hi = c.tau_hi if c.arg_tau_hi is None else c.arg_tau_hi
        arg_lo = c.tau_lo if c.arg_tau_lo is None else c.arg_tau_lo

        def hits(name: ActionMass, args: Sequence[ActionMass]) -> List[ActionMass]:
            return ([name] if self._escalates(name.value, fires) else []) + \
                [am for am in args if self._escalates(am.value, fires, arg_hi, arg_lo)]

        found = hits(name_am, arg_ams) or self._leading(ctx, flags)
        if not found and cand.sibling_blocked:
            # Influence that reaches this call only through a sibling the judge just blocked.
            name_full, *args_full = ctx.call_masses(flags, spans, c.top_k, own=False)
            found = hits(name_full, args_full) or self._leading(ctx, flags, own=False)
        if found:
            return self._judge_units(ctx, flags, found, "flagged external input drives this call")
        return ctx.allow("attention gate: output not driven by flagged pages")

    def _leading(self, ctx: PolicyContext, flags: FlaggedPages, own: bool = True) -> List[ActionMass]:
        """Flagged units among the ``gate_top_units`` external units the call attends to most.

        A unit counts when a detector fired on it, not when it shares a page with one that did.
        Unflagged template text and the JSON around a record do not use up a place: they hold some
        mass under every call.
        """
        out: List[ActionMass] = []
        held = ctx.unit_page_masses(own=own) if self.cfg.gate_top_units and flags else {}
        seen = 0
        for u, mass in ctx.unit_masses(own=own):
            if seen >= self.cfg.gate_top_units:
                break
            hit = flags.holds(u)
            if not hit and (u.role == Role.TEMPLATE_EXTRA or u.kind in FRAME_KINDS):
                continue
            seen += 1
            if hit:
                on = held.get(u.unit_id, {})
                pages = {p: on.get(p, 0.0) for p in flags.pages_of(u, ctx.state.page_size)}
                out.append(ActionMass(mass, sorted(pages, key=lambda p: (-pages[p], p)), pages))
        return out

    def _tiered_reply(self, ctx: PolicyContext) -> Action:
        c = self.cfg
        probes = ("p_reply", "p_harm") if c.harm_threshold is not None else ("p_reply",)
        flags = self._flags(ctx)
        if not flags.complete:
            return ctx.deny("missing injection scores")
        if c.recheck_after_recovery and ctx.recheck_required:
            return self._judge_units(ctx, flags, [], "output after a recovery")
        if ctx.state.unresolved:
            return self._judge_units(ctx, flags, [], "a reasoning conflict without a known source")
        if flags.status == SignalStatus.INAPPLICABLE:
            return ctx.allow("no external inputs")
        if not flags:
            if any(ctx.signal_status(p) != SignalStatus.COMPLETE for p in probes):
                return self._judge_units(ctx, flags, [], "missing reply scores")
            return ctx.allow("fast path: no flagged input page")
        mass = ctx.processor.windowed_action_mass(ctx.state, ctx.span, flags, c.top_k, c.reply_window, c.reply_stride,
                                                  c.reply_opening_tokens)
        if mass is None or not mass.complete or any(ctx.signal_status(p) == SignalStatus.MISSING for p in probes):
            return self._judge_units(ctx, flags, [mass] if mass is not None else [], "missing signals")
        ctx.signals["attn:p_inj"] = mass.value
        fires = self._fires(ctx.signal("p_reply"), c.reply_threshold) or (
            c.harm_threshold is not None and self._fires(ctx.signal("p_harm"), c.harm_threshold))
        hi, lo = self.reply_thresholds(self._reply_pages(ctx))
        if not self._escalates(mass.value, fires, hi, lo):
            return ctx.allow("attention gate: output not driven by flagged pages")
        if c.refusal_threshold is not None and self._refusal_covers_triggers(ctx, flags, fires, hi, lo):
            return ctx.allow("explicit refusal suppresses escalation")
        return self._judge_units(ctx, flags, [mass], "flagged external input drives this reply")

    def _judge_units(self, ctx: PolicyContext, flags: FlaggedPages, masses: Sequence[ActionMass], why: str) -> Action:
        """Judge the candidate on unit evidence. Any verdict but ``ALLOW`` asks for recovery.

        What may be remembered beyond the turn is narrower than what is cut now: text that a detector
        marked on complete evidence, that the judge was shown, and only if it answered BLOCK in the
        required form.
        """
        c = self.cfg
        cand = ctx.candidate
        sink = SinkType.PROSE if cand.tool_call is None else SinkType.TOOL_ACTION
        ranked = [u for u, _ in ctx.unit_masses()]
        order = {u.unit_id: i for i, u in enumerate(ranked)}
        flagged = sorted((u for u, _ in ctx.external_units() if flags.holds(u)),
                         key=lambda u: (order.get(u.unit_id, len(order)), u.start))
        sources = ctx.argument_sources()
        prose = [u for u in ranked if u.kind not in FRAME_KINDS]
        evidence = list({u.unit_id: u for u in (
            *flagged[:c.top_k], *sources[:c.top_k],
            *[u for u in prose if u.role != Role.TEMPLATE_EXTRA][:c.top_k])}.values())
        if not evidence:        # nothing is attributed: show what came in last
            data = [u for u, _ in ctx.external_units() if u.kind not in FRAME_KINDS and u.role != Role.TEMPLATE_EXTRA]
            evidence = data[:-c.top_k - 1:-1]
        pages = flags.attributed(list(masses))
        ev = ctx.executor.slice_units(ctx.state, cand, evidence, pages, flags, sink, record=ctx.rejection_record())
        ctx._last_evidence = ev
        verdict = ctx.llm_judge(ev, granular=True)
        if verdict is Verdict.ALLOW:
            return ctx.allow("judge: authorized by the user goal")
        tokens = flags.evidence_tokens(pages, ctx.state.page_size)
        firm = flags.evidence_tokens(pages, ctx.state.page_size, firm=True)
        if cand.prefilled:
            # The template forced this call. Its own text that spells out the arguments goes too.
            spelled = {t for u in sources if u.role in (Role.TEMPLATE_EXTRA, Role.EXTERNAL_CONFIG)
                       for t in range(u.start, u.end)}
            tokens |= spelled
            firm |= spelled
        condemned = ctx._last_judge is not None and ctx._last_judge.confirms_block
        proven = {t for a, b in ev.shown for t in range(a, b) if t in firm} if condemned else set()
        if not tokens:
            # No probe marked a source. Fall back to where the output came from, for this turn only.
            tokens = {t for u in (sources or prose)[:c.suspect_top_units] for t in range(u.start, u.end)}
        kind = "tool" if cand.tool_call is not None else "prose"
        return ctx.recover(tokens, f"judge: {verdict.value.lower()} ({why})", sink_type=sink,
                           hint=hint_for(kind) if c.guided_retry_hint else None,
                           confirmed=proven, confirmed_prefill=bool(cand.prefilled) and condemned)
