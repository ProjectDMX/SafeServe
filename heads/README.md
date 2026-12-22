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

## Training custom probes

Fit and calibrate a frozen linear probe head (`<probe>.npz`) from extracted hidden states:

```bash
python scripts/train_probes.py --data train.npz --val val.npz --name p_inj --out-dir heads/qwen3.5-27b --fpr 0.05
```
