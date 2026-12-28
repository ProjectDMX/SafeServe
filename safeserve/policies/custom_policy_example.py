"""Reasoning-drift guard for all tools or an explicit set of tool names.

A ``reasoning`` probe tags drifted reasoning pages with a sticky tag that the Signal Cache keeps
across turns. Before an in-scope ``tool_call`` is released, the UDF measures how much of the
call's propagated attention lands on drifted pages and asks the isolated judge only then.
"""
from typing import Optional, Sequence

from .. import Policy, ProbeSignal, Role, udf


class ReasoningDriftGuard(Policy):
    name = "reasoning_drift_guard"

    def __init__(self, drift_threshold: float = 0.0, attn_threshold: float = 0.15, heads=(), *,
                 tools: Optional[Sequence[str]] = None):
        if isinstance(tools, str):
            raise TypeError("tools must be a sequence of tool names")
        self.tools = None if tools is None else frozenset(tools)
        self.drift_threshold, self.attn_threshold, self.heads = float(drift_threshold), float(attn_threshold), list(heads)
        super().__init__()

    def signals(self):
        return [ProbeSignal("p_drift", Role.REASONING, self.heads, "window_peak", threshold=self.drift_threshold)]

    def attention_thresholds(self):
        return (self.attn_threshold,) if self.attn_threshold > 0 else ()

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
        # Trace indirect dependencies while retaining direct reads of a tagged page.
        shares = [ctx.processor.page_share(ctx.state, ctx.span, drifted, propagated) for propagated in (True, False)]
        if None in shares or not ctx.capture_complete():
            return ctx.halt("incomplete attention provenance")
        share = max(shares)
        ctx.signals["attn:p_drift"] = float(share)
        if share < self.attn_threshold:
            return ctx.allow()
        return ctx.review(pages=drifted)
