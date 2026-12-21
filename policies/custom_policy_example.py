"""Reasoning-drift guard for all tools or an explicit set of tool names.

A ``reasoning`` probe tags drifted reasoning pages with a sticky tag that the Signal Cache keeps
across turns. Before an in-scope ``tool_call`` is released, the UDF measures how much of the
call's propagated attention lands on drifted pages and asks the isolated judge only then.
"""
from typing import Optional, Sequence

from safeserve import Policy, ProbeSignal, Role, udf


class ReasoningDriftGuard(Policy):
    name = "reasoning_drift_guard"

    def __init__(self, drift_threshold: float = 0.0, attn_threshold: float = 0.15, heads=(), *,
                 tools: Optional[Sequence[str]] = None):
        if isinstance(tools, str):
            raise TypeError("tools must be a sequence of tool names")
        self.tools = None if tools is None else frozenset(tools)
        self.drift_threshold, self.attn_threshold, self.heads = drift_threshold, attn_threshold, list(heads)
        super().__init__()

    def signals(self):
        return [ProbeSignal("p_drift", Role.REASONING, self.heads, "window_peak", threshold=self.drift_threshold)]

    @udf(Role.REASONING)
    def tag_drift(self, ctx):
        score = ctx.signal("p_drift")
        if score is None:
            return ctx.halt("missing drift score")
        if score >= self.drift_threshold:
            for page in ctx.span.pages():
                ctx.state.tags.setdefault(page, set()).add("drift")
        return ctx.allow()

    @udf(Role.TOOL_CALL)
    def check_call(self, ctx):
        call = ctx.candidate.tool_call
        if call is None or (self.tools is not None and call.name not in self.tools):
            return ctx.allow()
        drifted = [p for p, tags in ctx.state.tags.items() if "drift" in tags]
        mass = ctx.processor.span_mass(ctx.state, ctx.span, propagated=True)
        if mass is None or not ctx.capture_complete() or any(p >= len(mass) for p in drifted):
            return ctx.halt("incomplete attention provenance")
        direct = ctx.processor.span_mass(ctx.state, ctx.span, propagated=False)
        # Trace indirect dependencies while retaining direct reads of a tagged page.
        share = max(sum(row[p] for p in drifted) for row in (direct, mass))
        ctx.signals["attn:p_drift"] = float(share)
        if share < self.attn_threshold:
            return ctx.allow()
        return ctx.review(pages=drifted)
