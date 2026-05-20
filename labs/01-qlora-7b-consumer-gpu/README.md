---
status: drafted
last_reviewed: 2026-05-20
minimum_hardware: T1
tier: T2
---

# Lab 01: QLoRA 7B on Consumer GPU

Fine-tune Llama-3.1-8B with QLoRA on a single consumer GPU (RTX 4090 or free Colab T4).

## What you'll learn

1. Load a 7B model in 4-bit with bitsandbytes NF4 quantization
2. Configure LoRA adapters targeting all attention + MLP layers
3. Train on UltraChat-200k (10k subset for speed)
4. Merge the adapter into the base model
5. Evaluate on MMLU, IFEval, and GSM8K

## Hardware requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU | Colab T4 (16GB free) | RTX 4090 (24GB) |
| RAM | 16GB | 32GB |
| Disk | 20GB free | 50GB free |
| Time | ~90 min (T4) | ~25 min (4090) |

## Quick start

```bash
# Install dependencies
pip install -r requirements.txt

# Run training
bash run.sh

# Smoke test only (no GPU needed)
bash run.sh --smoke
```

## Files

| File | Purpose |
|------|---------|
| `run.sh` | Main training + eval script |
| `config.yml` | axolotl-compatible training config |
| `requirements.txt` | Pinned dependencies |
| `expected-output.md` | What a successful run looks like |
| `runs/42/manifest.yml` | Run manifest for seed=42 |

## Expected results

On RTX 4090 with 10k examples, 1 epoch:

| Metric | Base model | After QLoRA | Change |
|--------|-----------|-------------|--------|
| MMLU (5-shot) | ~65% | ~64-66% | Flat (good) |
| IFEval | ~40% | ~55-65% | +15-25 pts |
| GSM8K (5-shot) | ~50% | ~48-52% | Slight drop |

<!-- UNVERIFIED: Exact numbers are estimates. Run the lab for verified results. -->

## Decontamination

8-gram overlap check between UltraChat-200k (10k subset) and benchmark prompts
is logged at `runs/42/decontam.log`. Expected overlap: <0.1% for all benchmarks.
