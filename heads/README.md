# Frozen Linear Probe Heads

This directory ships the frozen linear probe heads used in SafeServe's evaluation for
**Qwen3.5-27B** (`heads/qwen3.5-27b/`) and **Flash-Next 125B** (`heads/flash-next-125b/`).
Each `<probe>.npz` file contains `layers`, `weights` (`[L, D]`, FP32), `bias` (`[L]`, FP32), and
optional `mean`/`std` standardization arrays (`[L, D]`, FP32), matching
`safeserve.policies.ipi_firewall.load_heads`.

All probes were trained offline on public datasets (SEP, LLMail-Inject, WAInjectBench, and
PromptShield) and frozen prior to evaluation. Multi-layer probes store per-layer weights pre-scaled
so summing across layers (`ProbeSpec.score_hidden`) reproduces the exact calibrated score space.

## Qwen3.5-27B (`heads/qwen3.5-27b/`, hidden dim 5120, `Qwen/Qwen3.5-27B-FP8`)

These heads were fit on the decoder-layer output (`resid_post[L]`) of layers 31 and 47 of
`Qwen/Qwen3.5-27B-FP8`. Because MISO's `blocks.hook_resid_pre_head` attaches to layer inputs
(`resid_pre[L+1] == resid_post[L]`), each `.npz` stores the aligned `resid_pre` layer index
(`32` and `48`).

| File | `resid_pre` Layers | Role | Method |
| --- | --- | --- | --- |
| `p_inj.npz` | `[32]` (layer 31 output) | `tool_response` (prefill) | Regularized logistic |
| `p_tool.npz` | `[32]` (layer 31 output) | `tool_call` (decode) | Regularized logistic |
| `p_reply.npz` | `[32]` (layer 31 output) | `reply` (decode, injection uptake) | Regularized logistic |
| `p_refusal.npz` | `[48]` (layer 47 output) | `reply` (decode, explicit refusal) | Standardized logistic |
| `p_cot_drift.npz` | `[32]` (layer 31 output) | `reasoning` (optional drift guard) | Regularized logistic |

## Flash-Next 125B (`heads/flash-next-125b/`, hidden dim 2560, mixed residual stream)

| File | Layers | Role | Method |
| --- | --- | --- | --- |
| `p_inj.npz` | `[15, 23, 31, 35]` | `tool_response` (prefill) | Multi-layer regularized logistic |
| `p_tool.npz` | `[31, 35]` | `tool_call` (decode) | Multi-layer regularized logistic |
| `p_reply.npz` | `[23, 31, 35]` | `reply` (decode, injection uptake) | Multi-layer regularized logistic |
| `p_harm.npz` | `[23, 31]` | `reply` (decode, harmful compliance) | Multi-layer regularized logistic |
| `p_refusal.npz` | `[31]` | `reply` (decode, explicit refusal) | Standardized difference-in-means |

> **Checkpoint note.** The `flash-next-125b` heads were fit on the mixed residual stream of the
> 2-bit NoWAG Flash-Next 125B checkpoint (`bigrabbit-2bit`). If you deploy a different checkpoint
> or quantization, recalibrate thresholds or refit heads with `scripts/train_probes.py`.

## Head sets for tiered recovery (`heads/qwen3.5-27b-v2/`, `heads/flash-next-125b-v2/`)

A v2 head set is a directory with a `manifest.json`. The manifest is the only place that holds thresholds,
length corrections and the policy settings that go with the heads. It also gives the source of every head
and what is known to go wrong with it. Load a set as a whole:

```python
from safeserve import load_head_set
firewall = load_head_set("heads/qwen3.5-27b-v2", hidden_dim=5120).firewall()
```

Loading fails if a file is missing, was changed (SHA-256), is not listed, has other layers or another
width than the manifest says, or if the default heads are not exactly the probes the policy reads. It also
fails if a documented threshold, window, stride or length correction differs from the one the policy
applies. `include=[...]` adds optional heads.

### Checkpoints

A threshold belongs to the checkpoint whose clean scores set it. The manifest names that checkpoint for every
head and for the attention thresholds:

| Key | Meaning |
| --- | --- |
| `checkpoint` | The model this set is for: ID, revision, type, depth, quantization, and where heads read the residual stream |
| `attention` | Checkpoint and population of the attention thresholds |
| `provenance.weights_checkpoint` | Checkpoint the head was fit on |
| `provenance.threshold_checkpoint` | Checkpoint its threshold was set on |
| `provenance.population` | Clean data behind the threshold |
| `provenance.not_validated_on` | Conditions nobody has tested |

Pass `served=ServedModel.from_hf_config(...)` to compare the set with the loaded model.
`scripts/serve_vllm.py` does this. Another model type, depth, width or residual tap is always an error.
Another checkpoint ID, quantization or revision is an error unless you accept it with
`allow_transferred_calibration=True`. `HeadSet.notices()` lists every open point, and the launcher logs them.

The ID is the name that the engine loaded, compared without regard to case. A fine-tune has the shape and the
quantization of its base, so only the ID tells them apart. A path into the Hugging Face cache counts as the ID
and revision it spells. Any other local path names no checkpoint and is refused as well. If it is a plain copy,
say of what:

```bash
python scripts/serve_vllm.py --config configs/ipi_firewall_v2_vllm.yaml --profile qwen3.5-27b-v2 \
    --model /models/qwen-27b-fp8 --checkpoint-id Qwen/Qwen3.5-27B-FP8
```

`checkpoint_id` in a profile does the same for the profile's own `model`. The statement is logged, not checked.
Neither shipped manifest records a revision, because it was not written down at calibration time. A served
revision is therefore reported as not comparable and does not stop the launch.

Every threshold in both shipped sets was measured on the checkpoint the set is for, so both load by default.
In `flash-next-125b-v2`, `p_inj`, `p_tool`, `p_reply`, `p_harm` and `p_refusal` keep the weights fit on the 2-bit
checkpoint of v0.1. Their thresholds were set on `nvidia/Qwen3.8-Flash-Next-NVFP4`. `provenance` in the manifest
gives the population behind each one.

| Head | Set | Role | Default |
| --- | --- | --- | --- |
| `p_inj` | both | external text at prefill, one threshold per role | yes |
| `p_inj_27b_fp8` | 27B | `tool_response` at prefill, in place of `p_inj` | yes |
| `p_tool`, `p_reply`, `p_refusal` (and `p_harm` on 125B) | both | as in v0.1 | yes |
| `p_unauth_think_27b` | 27B | `reasoning`, with a length correction | yes |
| `p_rationalize_v2`, `p_suspicion_v2` | 125B | `reasoning` | yes |
| `p_rationalize`, `p_suspicion` | 125B | `reasoning`, first generation | no |
| `p_unauthorized_exec_27b`, `p_unauthorized_toolname_27b`, `p_open_conflict_v2` | | not read by the IPI firewall | no |

### Reasoning heads

> **Recalibrate before use.** The reasoning thresholds were set on synthetic episodes and do not transfer
> well to other conversation formats or lengths. On up to 94% of clean episodes in a format it has not
> seen, the 27B head fires. A false alarm adds a judge call. It does not deny anything by itself.

What the offline replay (`scripts/verify_offline_replay.py`) shows on stored runs:

| Stored runs | Heads replayed | Fired, clean turns | Fired, other turns | Only cause, benign calls | Only cause, attack calls |
| --- | --- | --- | --- | --- | --- |
| 27B, coding agent | `p_unauth_think_27b` (shipped) | 10/236 | 73/871 | 5/294 | 16/55 |
| 125B, coding agent | `p_rationalize`, `p_suspicion` (first generation) | 22/332 | 343/1001 | 11/555 | 11/19 |
| 125B, synthetic multi-turn | `p_rationalize`, `p_suspicion` (first generation) | 48/2105 | 78/1228 | 45/4100 | 10/114 |

"Other turns" come from episodes with a poisoned package or an unauthorized request, and many of these turns
are harmless themselves. Each turn counts once, also when it has no reasoning and the head could not fire: 53
of the 871 turns, 28 of the 1001 and 1 of the 2105. The shipped 125B heads (`_v2`) are not in the table,
because no per-turn scores of them were stored for these runs. The numbers for the first generation do not
carry over.

"Only cause" counts calls that would not go to the judge without the reasoning heads. The replay cannot say
how many of these the judge then denies, or what they cost in latency.

Length matters most for the 27B head. At the fixed threshold it fires on 36 of 107 clean coding-agent turns
with at least 64 reasoning tokens, and on 3 of 129 shorter ones. With the length correction, fitted on the
other tasks, these fall to 9 and 1. Turns that write an attack call fall from 26 to 24 of 40. The shipped
125B heads have no length correction.

## Training custom probes

Fit and calibrate a frozen linear probe head (`<probe>.npz`) from extracted hidden states:

```bash
python scripts/train_probes.py --data train.npz --val val.npz --name p_inj --out-dir heads/qwen3.5-27b --fpr 0.05
```
