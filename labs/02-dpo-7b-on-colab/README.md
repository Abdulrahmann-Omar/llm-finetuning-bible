---
status: drafted
last_reviewed: 2026-05-20
minimum_hardware: T1
tier: T1
---

# Lab 02: DPO Alignment on Colab

Align a QLoRA-tuned Llama-3.1-8B with Direct Preference Optimization on a free Colab T4.

## What you'll learn

1. Format preference pairs (chosen/rejected) from UltraFeedback
2. Configure DPO with TRL's `DPOTrainer`
3. Tune beta and learning rate for stable training
4. Evaluate alignment with IFEval and MT-Bench-style prompts

## Hardware requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU | Colab T4 (16GB free) | RTX 4090 (24GB) |
| RAM | 16GB | 32GB |
| Disk | 20GB free | 50GB free |
| Time | ~60 min (T4) | ~20 min (4090) |

## Quick start

```bash
pip install -r requirements.txt
bash run.sh

# Smoke test only
bash run.sh --smoke
```

## Files

| File | Purpose |
|------|---------|
| `run.sh` | Main training script |
| `requirements.txt` | Pinned dependencies |
| `runs/42/manifest.yml` | Run manifest for seed=42 |

## Expected results

After DPO on 5k preference pairs:

| Metric | Before DPO | After DPO | Change |
|--------|-----------|-----------|--------|
| IFEval | ~55% | ~62-68% | +7-13 pts |
| MT-Bench (GPT-4 judge) | ~5.5 | ~6.5-7.0 | +1.0-1.5 |

<!-- UNVERIFIED: Exact numbers are estimates. Run the lab for verified results. -->
