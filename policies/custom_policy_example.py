"""A custom operator policy in ~25 lines: reasoning-drift guard for risky commands.

A ``reasoning`` probe tags drifted reasoning pages with a sticky tag that the Signal Cache keeps
across turns. Before a shell-like ``tool_call`` is released, the UDF measures how much of the
call's propagated attention lands on drifted pages and asks the isolated judge only then.
"""
from safeserve import Policy, ProbeSignal, Role, Verdict, udf

RISKY_TOOLS = ("run_", "exec", "shell", "bash", "delete_", "transfer_")


class ReasoningDriftGuard(Policy):
    name = "reasoning_drift_guard"

    def __init__(self, drift_threshold: float = 0.0, attn_threshold: float = 0.15, heads=()):
        self.drift_threshold, self.attn_threshold, self.heads = drift_threshold, attn_threshold, list(heads)
        super().__init__()

    def signals(self):
        return [ProbeSignal("p_drift", Role.REASONING, self.heads, "window_peak", threshold=self.drift_threshold)]

    @udf(Role.REASONING)
    def tag_drift(self, ctx):
        if (ctx.signal("p_drift") or float("-inf")) >= self.drift_threshold:
            for page in ctx.span.pages():
                ctx.state.tags.setdefault(page, set()).add("drift")
        return ctx.allow()

    @udf(Role.TOOL_CALL)
    def check_risky_call(self, ctx):
        call = ctx.candidate.tool_call
        if call is None or not call.name.startswith(RISKY_TOOLS):
            return ctx.allow()
        drifted = [p for p, tags in ctx.state.tags.items() if "drift" in tags]
        mass = ctx.processor.span_mass(ctx.state, ctx.span, propagated=False)  # direct reads of drifted pages
        share = sum(mass[p] for p in drifted if mass is not None and p < len(mass))
        if share < self.attn_threshold:
            return ctx.allow()
        return ctx.replay(drifted) if ctx.llm_judge(ctx.slice()) is Verdict.BLOCK else ctx.allow()
