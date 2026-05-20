---
status: drafted
last_reviewed: 2026-05-20
tier: T2
id: P2
---

# Troubleshooting Guide

**Estimated reading time:** 8 minutes

## TL;DR

This chapter covers the most common failures in LLM fine-tuning, organized by symptom. When training fails, start here.

## Training failures

### OOM (Out of Memory)

**Symptom:** `CUDA out of memory` or process killed by OS.

**Diagnosis ladder:**

1. Check actual VRAM usage: `nvidia-smi` during training
2. If peak VRAM is near limit: reduce batch size or sequence length
3. If VRAM spikes during specific operations: likely the loss computation or optimizer step

**Fixes (in order of effectiveness):**

| Fix | Memory saved | Speed cost |
|-----|-------------|------------|
| Reduce `per_device_train_batch_size` to 1 | 30-50% | Compensate with gradient accumulation |
| Enable `gradient_checkpointing=True` | 40-60% | ~30% slower |
| Reduce `max_seq_length` | Proportional | Truncates long examples |
| Switch from LoRA to QLoRA (4-bit base) | 50-70% | Minimal |
| Reduce LoRA rank (r=16 → r=8) | ~5% | Possible quality reduction |
| Use `packing=True` in SFTConfig | 0% (uses same memory more efficiently) | None |

### Loss NaN or Inf

**Symptom:** Training loss becomes NaN or Inf, typically within first 100 steps.

**Common causes:**

| Cause | Diagnosis | Fix |
|-------|-----------|-----|
| Learning rate too high | Loss spikes then NaN | Reduce LR by 10x (e.g., 2e-4 → 2e-5) |
| Data issue | NaN appears at specific steps | Check for empty examples, extreme token IDs |
| bf16 overflow | Only happens with bf16 | Switch to fp32 for debugging; if confirmed, use gradient clipping |
| Corrupt model weights | NaN from step 0 | Re-download the model |

### Loss not decreasing

**Symptom:** Loss stays flat or oscillates without clear downward trend.

**Diagnosis:**
1. Is the learning rate too low? Try 10x higher.
2. Are the LoRA target modules correct? Run `model.print_trainable_parameters()` — should be >0.1% trainable.
3. Is the data formatted correctly? Log a few training examples and verify they match the expected chat template.
4. Is the model frozen by accident? Check that LoRA adapters are actually injected.

### Training is extremely slow

**Symptom:** Much slower than expected throughput.

| Cause | Diagnosis | Fix |
|-------|-----------|-----|
| Not using GPU | `nvidia-smi` shows 0% utilization | Check `device_map="auto"`, CUDA availability |
| Data loading bottleneck | GPU utilization fluctuates | Increase `dataloader_num_workers`, use `packing=True` |
| Excessive padding | Short sequences padded to max length | Use `packing=True` or dynamic padding |
| CPU offloading active | Very high CPU usage | Disable `offload_param` and `offload_optimizer` if VRAM allows |

## Quality failures

### Model outputs are gibberish after fine-tuning

**Cause:** Usually a tokenizer mismatch or chat template error.

1. Verify the tokenizer matches the model: `tokenizer.vocab_size` should match `model.config.vocab_size`
2. Check chat template: encode a sample, decode it, verify it looks right
3. Verify `pad_token` is set correctly and is different from `eos_token` in meaning

### Model only outputs short responses or refusals

**Cause:** Overfitting to a subset of training data, or safety fine-tuning conflicts.

1. Check training data for distribution of response lengths
2. Verify you're not training on a dataset full of refusals
3. Reduce epochs or dataset size if overfitting
4. Check if the base model's safety training is conflicting — may need more diverse positive examples

### Fine-tuned model is worse than base model

**Cause:** Poor data quality, too many epochs, or wrong task format.

**Debugging steps:**
1. Evaluate both base and fine-tuned on your target task AND on MMLU
2. If MMLU dropped >5%: catastrophic forgetting — reduce epochs, lower LR
3. If MMLU is fine but task performance is worse: data quality issue — inspect training examples
4. If everything is worse: check for bugs (wrong model loaded, wrong tokenizer, data pipeline error)

## Evaluation issues

### Benchmark scores are suspiciously high

**Cause:** Benchmark contamination — training data contains benchmark examples.

1. Run n-gram overlap check between training data and benchmark prompts
2. Check if the dataset is known to contain benchmark data
3. Report contamination check results alongside scores

### Different scores from different evaluation tools

**Cause:** Different prompt templates, few-shot formatting, or scoring methods.

1. Always report the exact evaluation tool and version
2. Compare using the same tool — do not mix lm-eval and custom evaluation scores
3. Check few-shot count: MMLU 5-shot ≠ MMLU 0-shot (scores differ by 5-10%)

## Environment issues

### `transformers` and `peft` version conflicts

**Fix:** Pin compatible versions. Known-good combinations:

```
torch>=2.4
transformers>=4.46
peft>=0.14
trl>=0.13
bitsandbytes>=0.44
accelerate>=1.0
```

### `bitsandbytes` not finding CUDA

**Fix:** Ensure CUDA toolkit matches your PyTorch CUDA version:

```bash
python3 -c "import torch; print(torch.version.cuda)"
# Then install matching bitsandbytes
pip install bitsandbytes --force-reinstall
```
