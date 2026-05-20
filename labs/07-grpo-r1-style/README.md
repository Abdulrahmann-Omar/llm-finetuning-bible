---
status: drafted
last_reviewed: 2026-05-20
minimum_hardware: T1
tier: T2
---

# Lab 07: GRPO R1-Style Reasoning

Train a model to show chain-of-thought reasoning using Group Relative Policy Optimization, inspired by DeepSeek-R1.

## What you'll learn

1. Implement GRPO with TRL's `GRPOTrainer`
2. Design reward functions for reasoning quality
3. Use format rewards to encourage structured thinking
4. Compare GRPO vs DPO for reasoning tasks

## Hardware requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU | Colab T4 (16GB free) | RTX 4090 (24GB) |
| RAM | 16GB | 32GB |
| Disk | 20GB free | 50GB free |
| Time | ~120 min (T4) | ~40 min (4090) |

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

After GRPO on GSM8K-style problems:

| Metric | Before GRPO | After GRPO | Change |
|--------|------------|------------|--------|
| GSM8K (5-shot) | ~50% | ~58-65% | +8-15 pts |
| Format compliance | ~20% | ~80-90% | +60-70 pts |

<!-- UNVERIFIED: Exact numbers are estimates. Run the lab for verified results. -->
