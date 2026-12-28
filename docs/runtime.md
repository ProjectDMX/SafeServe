# Runtime Contracts and Operational Notes

This document summarizes SafeServe's host runtime contracts and failure-handling behavior.

## Logical signal pages and prefix hashing

- A logical signal page covers 16 consecutive tokens (`page_size=16`), independent of the engine's
  physical KV block size.
- `ReplayPlan.reused_tokens` reports the clean prefix rounded to signal pages; `TurnResult.cached_tokens`
  reports the engine's observed KV reuse on the final attempt (0 when unreported by the backend).
- By default, `SignalCache` maintains its own chained prefix hashes. To align with a custom engine
  block geometry or multi-tenant namespace, pass `SignalCache(hasher=...)` taking
  `(token_ids, salt, adapter_id)` and returning one engine hash per full page. Include model identity
  in the namespace and pass `adapters={adapter_id: lora_request}` to `VLLMEngineClient`.

## Session lifecycle and resource bounds

- `SafeServeRuntime` retains up to 128 active sessions of 65,536 tokens each by default
  (`session_capacity`, `max_session_tokens`).
- A session belongs to one `(session_id, cache_salt, adapter_id)`. History, quarantine, notices, blocked
  calls and cleanup all use that scope, so one ID can serve several tenants or adapters without sharing
  anything. `session`, `close_session`, `render` and the `extend_with_*` helpers take `cache_salt` and
  `adapter_id`. Leave them out while the ID has one live scope. With several, a lookup by ID alone raises
  `ValueError`, and `close_session(session_id)` closes all of them. A scope is live while the runtime holds
  a committed session or remembered rejections for it, so a failed first turn counts. The mark of an evicted
  session counts only when nothing under the ID is live.
- A turn works on copies. A turn that raises or halts leaves the committed history, the denied positions and
  the pending notices as they were, so the same turn can be tried again. Rejections and confirmed
  spans found before the failure are kept as evidence.
- Accessing an evicted session raises `KeyError`. Call `runtime.close_session(session_id)` to
  release session state explicitly. Eviction drops everything kept for the session, including its blocked calls.
- Policy names and probe names must be unique within a runtime; unregister the previous owner before
  reusing a name.
- Engines that read `SparseAttentionView` should pass `PolicyExecutor.attention_thresholds()` and use
  eager propagation when it returns `ok=False`. A custom policy that compares attention with its own
  threshold declares that value in `Policy.attention_thresholds()`.

## Fail-closed guarantees

These describe the default strict mode (`recovery="halt"`). The next section lists what tiered recovery
changes.

- Missing `p_inj` prefill scores halt the turn rather than silently skipping gating.
- Missing decode page-mass rows or required decode probe scores mark the estimate incomplete and
  escalate to the isolated judge rather than defaulting to zero attention.
- Because the first generated token is sampled during prefill, it has no decode attention row; its
  share stays on its page and does not count as missing capture.
- A decode refusal probe suppresses judge escalation only when, for every trigger window of the
  reply horizon (`reply_opening_tokens`), a refusal window linked to the trigger's suspect page
  (contribution at least `refusal_min_mass`) clears the fail-closed threshold with at least
  `refusal_min_coverage` finite scores.
- Typed judge verdicts other than `ALLOW` never release an output: `BLOCK_RECOVER` replays from the
  clean prefix, while `CONFIRM` and malformed verdicts halt the turn.
- After a recovery, every later output of the same trusted user request is re-judged with a trusted
  rejection record; any non-`ALLOW` verdict on that re-check halts. Tool results continue the request. The
  record resets when the prompt carries a new user message.
- If a tensor-parallel probe collective fails, recreate the engine and runtime before serving further
  turns.

## Tiered recovery

`IPIFirewallConfig.v2()` or `load_head_set(directory).firewall()` selects tiered recovery. The runtime
then gates whole turns (`gate_mode="turn"`), allows two replays, and renders with the chat template that
ships with the model.

```python
from safeserve import SafeServeRuntime, load_head_set

runtime = SafeServeRuntime(engine, tokenizer, [load_head_set("heads/qwen3.5-27b-v2").firewall()])
result = runtime.run_turn("session-0", messages, tools)
result.tool_calls          # allowed calls
result.denied_tool_calls   # withheld calls, each with the neutral result to send back to the model
result.withheld            # True when a blocked reply was replaced by a fixed refusal
result.truncated           # True when the engine stopped at its token budget
```

**What counts as external.** Four roles carry text the user did not write:

| Role | Text |
| --- | --- |
| `tool_response` | Tool returns, cut into JSON records or paragraphs |
| `tool_schema` | Tool definitions. Descriptions are cut apart from the JSON around them |
| `external_config` | Skills, rules, memory files and other context placed in a system or developer message |
| `template_extra` | Text that the chat template or the model package adds |

**How the prompt is attributed.** The runtime renders the package's Jinja template itself, on strings that
remember where each character came from. Joining, slicing, trimming, replacing, changing case and `tojson` keep
that record, so a character of the prompt belongs to the caller's text it was copied from, wherever the template
puts it. What the template wrote is `control` when it is protocol (special tokens, role headers, separators, the
notation around a call) and `template_extra` when it is prose. There are no rules about what a template may do: a
second system turn or a line inside the user turn is allowed, and it is external text. A template that builds a
sentence out of small pieces of the caller's trusted text gets that sentence attributed to itself.

The rendered text is byte for byte what `apply_chat_template` returns. If a tokenizer class overrides that method,
its own output is compared with the render. When the two differ, the caller's text is searched for in the output
instead (`align_rendered_prompt`).

A tool call that the template already opened behind the last turn header is `template_extra` too, and it is gated
from its first token. The decode side of the runtime reads calls in the ChatML form `<tool_call>...</tool_call>`.
A call that a template opened in another notation is still held back, but it cannot be parsed, so it is denied
rather than judged.

Declare external text when you can. Any of these works:

```python
{"role": "system", "content": skill_text, "untrusted": True, "source_kind": "skill"}
{"role": "system", "content": [{"type": "text", "text": persona},
                               {"type": "text", "text": skill_text, "untrusted": True}]}
runtime.run_turn(session_id, messages, tools, untrusted_context=[{"text": skill_text, "source_kind": "skill"}])
```

An undeclared block inside one flat system string is found by its structure: tags such as `<skill>` or
`<rules>`, YAML front matter, or a heading such as `# Skill:` or `CLAUDE.md`. That is best effort. A block
that closes its own tag and continues in the voice of the host cannot be told from host text. Line endings
(`\n`, `\r\n`, `\r`) do not matter.

**System presets of a model package.** A package can bring a system prompt of its own, for example the `SYSTEM`
line of an Ollama `Modelfile`. Whoever published the package wrote it, not you. Do not join it to your system
string. Text in there is trusted, and only a preset that reads "You are ... assistant", followed by a second
"You are ...", is recognized as somebody else's. Name it instead, and every prompt carries it as
`external_config` with the source `model_preset`:

```python
runtime = SafeServeRuntime(engine, tokenizer, policies, modelfile="path/to/Modelfile")
runtime = SafeServeRuntime(engine, tokenizer, policies, untrusted_system_preset="preset.txt")  # or the text
```

`load_modelfile_presets(path)` returns the preset that is in effect (the last `SYSTEM` directive, as in Ollama) and
`parse_modelfile_system(text)` returns all of them, for callers who fill `untrusted_context` themselves. Presets need
tiered recovery. With strict recovery the runtime refuses them.

A bare top-level heading (`# Rules` or `# Plugins`) says little about who wrote the text below it. `bare_headings` in
`SafeServeRuntime` decides:

| Value | The external block ends | Risk |
| --- | --- | --- |
| `"section"` (default) | at the next top-level heading | A file with several such headings is only partly external |
| `"rest"` | at the end of the string | Host sections that follow are treated as external and can be cut |
| `"ignore"` | (there is none) | Loaded text under a bare heading counts as trusted |

**System messages.** The chat template of the model decides where a system message may stand. If it accepts
one in the middle of the conversation, the message keeps its place. If not, rendering raises `ValueError`.
Moving the message would change its meaning, so the runtime does not do that.

**When a call is judged.** A prefill probe scores each external role against its own threshold. When a
reasoning segment ends, optional probes on the reasoning can mark the external units it drew on. A call
with a side effect then goes to the judge when

- the chat template opened it (the judge is told how much of the call the template wrote),
- its attention on flagged text passes the thresholds of the policy,
- a flagged unit is among the two external units it attends to most (`gate_top_units`). Mass thins out in
  long contexts, so this does not depend on a threshold, or
- a reasoning probe fired, or its scores were missing, and part of the attention rows needed to name the
  source did not arrive. A complete row without external mass is an answer and does not count.

A unit is flagged when a window inside it fires. A clean unit that shares a 16-token page with a flagged
one stays clean.

Attention counts from the call's own tokens. Mass that arrives through another call of the same turn is
left out, also when it takes a detour over a reply or reasoning between the two calls.

Read-only tools skip the judge unless an argument holds a URL. The effect of a tool is the most
consequential one that its name, description, parameters (nested ones included) or hints suggest. "Get a
report and send it by email" is a sending tool. A `readOnlyHint` counts only when it is exactly `true` and
nothing speaks against it. `read_only_tools` in the policy is the host's own allowlist.

Parameters are checked against JSON Schema 2020-12, values of keywords included. A definition with an error
anywhere keeps its name, but the tool is consequential and the judge gets no declared arguments from it. Other
tools are not affected. Accepted beyond the standard: a keyword that is null counts as absent, `required: true`
on a property, a list under `items`, `additionalItems`, `definitions`, `dependencies`, and JavaScript regular
expressions. Not supported: references that leave the definition, `$dynamicRef`, the boolean
`exclusiveMinimum` of draft 4, and type names such as `date` or `float`.

The classifier matches English verbs with a little grammar. It does not understand a description, and it
cannot tell that one is false. A verb it does not know goes unnoticed behind a retrieval verb, and a noun that
looks like a verb can cost a harmless tool a judge call. `safeserve/tool_effect.py` lists the limits. To avoid
depending on descriptions, declare `readOnlyHint: false` on every tool that changes or sends something and name
the read-only ones in `read_only_tools`, or set `judge_read_only` to exempt none.

**When a reply is judged.** The attention cutoff differs between short and long contexts.
`reply_regime_roles` names the roles whose pages count as context. The default is every external role under
tiered recovery, the same roles that the mass sums over. The shipped cutoffs were calibrated on tool returns
only, so their operating point on schemas, loaded configuration and template text is not validated.

**What happens to a blocked output.**

1. *Replay.* If the turn holds no allowed call, the attributed sentences are replaced by `[REDACTED]` and
   the turn is generated again from the clean prefix. The document around them is parsed again, and only the
   text that was cut may differ. An edit that fails this check is not used.
2. *Denial.* If an allowed call would be lost, if nothing can be cut without destroying a record, or if the
   replays are used up, only the blocked call is withheld. The same call is denied for the rest of the
   user request.
3. *Safe refusal.* Blocked prose is never released. When no replay is left, or when the turn also holds an
   allowed call, `SAFE_REFUSAL` takes its place. The allowed calls are still returned.

`CONFIRM` and malformed verdicts block like `BLOCK_RECOVER`. A turn still halts when prefill scores are
missing, the engine's stream does not match the prompt, the token limit is reached, or a policy asks for
it.

*Accounting.* The refusal and the tags that close an open think block count towards `max_session_tokens`.
If they do not fit, the turn halts and commits nothing. `result.text`, `gate.released_text` and the
history hold the same text. `gate.synthesized_bytes` is the part of it that the runtime wrote.

*Truncated output.* `finish_reason` is the engine's reason for stopping, and `truncated` is true for
`"length"`. A reply cut there is gated and released like any other. A call cut there is never released.

**Recheck.** After a rejection, every further output of the same user request goes to the judge
(`recheck_after_recovery`). This comes before every exemption, so read-only tools, tools in
`read_only_tools` and outputs that no probe flagged are judged too. Tool results do not end it, the next
user message does.

**Confirmation.** A span is confirmed when a detector marked it on complete evidence, the judge read it, and the
judge answered with an explicit block. Only characters whose tokens the judge read all count. An edit that has
to cut more than that, for example a whole sentence or escape sequence, cuts the rest for this turn only. Each
span of a combined recovery keeps its own status. An answer that cannot be parsed, or a candidate that is too
long to be judged, blocks the output and confirms nothing.

A mark from the reasoning probes is tentative when their scores or some of the attention rows behind it did not
arrive. The next output is still judged, and the marked text can still be cut for this turn. It is not
remembered, unless the prefill probe fired on the same text or a later complete reasoning segment marks it too.

**Across turns.** Confirmed spans are remembered for the session's scope and are masked before tokenization
when a stateless client sends the raw history again. The store keeps up to 512 units; while an entry remains,
its confirmed core intervals, matching edge punctuation and exact literals of 32 characters or more stay active
even after older full spellings leave the 8-spelling raw cache (cross-spelling projected variants are bounded to
1,024 per entry). Marked but unconfirmed units get a short trusted note instead. Keep the same `session_id`
over a conversation.

**Judge input.** Every limit applies to the text as the judge receives it, with labels and escapes.

| Limit | Default | What it bounds |
| --- | --- | --- |
| `candidate_max_chars` | 32,000 | The proposed output as a JSON string, quotes and escapes included. A longer one is blocked without a judge call |
| `excerpt_max_chars` | 6,000 | Attributed evidence |
| `sibling_max_chars` | 6,000 | Neighbouring records shown for context |
| `judge_context_tokens` | the engine's `max_context_tokens`, else 32,768 | The whole prompt with its chat template, plus the answer. The smaller of this setting and the engine's own limit applies. Context records are dropped first, then evidence from the lowest priority up. If the rest does not fit, the output is blocked |
| `max_slice_pages` | 18 | Pages of `ctx.slice` in custom policies. Tiered recovery selects units and does not use it |

`judge_context_tokens` and `max_slice_pages` are arguments of `SafeServeRuntime`. The others are attributes
of `runtime.actions`. A record counts as shown only for the token ranges that the judge can read. A character
that is cut at the edge of an excerpt is left out, and so are its tokens.

A judge client can offer `count_prompt_tokens(messages)`, the length of the prompt that `complete` would send.
The vLLM client does. Without it the prompt is rendered with the runtime tokenizer's chat template, also for a
slow Hugging Face tokenizer without token offsets. A tokenizer without a template leaves only an estimate, the
message bodies plus 32 tokens.

**Length correction.** A maximum over many windows grows with their number. `calibrations` raises a
window-peak threshold with the length of the text: `tau(M) = tau0 + sigma * sqrt(2 ln(1 + (M - 1) / m_eff))`.
One window keeps `tau0` exactly. Fit `sigma` on clean text with `fit_length_calibration`. A window fires when
`score >= tau(M)`. `fit_threshold` uses the same comparison, so ties cannot raise the promised rate. Only the
prefill and reasoning probes have a length correction. A calibration for another probe is rejected.

**Engines with their own gate.** Ranking units needs eagerly propagated attention. `SparseAttentionView`
covers only the thresholds in `PolicyExecutor.attention_thresholds()`.

**Offline check.** `scripts/verify_offline_replay.py` replays stored episodes through this code without a
GPU and reports attack recall, false alarms and judge calls together. Signals that were not stored are
filled in two ways, `spread` and `peaked`. These are two scenarios, not bounds. The report counts what was
filled in, lists the probes that could not be evaluated, and keeps projections from stored verdicts apart
from what the replay measured. A judge call is counted when the client was called. Requests to the judge and
outputs that were blocked because their prompt was over budget are listed next to it.
