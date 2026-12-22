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
- Accessing an evicted session ID raises `KeyError`. Call `runtime.close_session(session_id)` to
  release session state explicitly.
- Policy names and probe names must be unique within a runtime; unregister the previous owner before
  reusing a name.
- Engines that read `SparseAttentionView` should pass `PolicyExecutor.attention_thresholds()` and use
  eager propagation when it returns `ok=False`. A custom policy that compares attention with its own
  threshold declares that value in `Policy.attention_thresholds()`.

## Fail-closed guarantees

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
- After a recovery, every later output of the same trusted user turn is re-judged with a trusted
  rejection record; any non-`ALLOW` verdict on that re-check halts. The record resets when the
  prompt carries a new user message.
- If a tensor-parallel probe collective fails, recreate the engine and runtime before serving further
  turns.
