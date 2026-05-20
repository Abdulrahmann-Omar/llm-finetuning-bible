---
status: drafted
last_reviewed: 2026-05-20
minimum_hardware: T2
tier: T3
---

# Lab 09: Multi-Stage SFT → DPO → GRPO Pipeline

Run the complete three-stage alignment pipeline: supervised fine-tuning, preference alignment, then reasoning reinforcement.

## What you'll learn

1. Design a multi-stage training pipeline
2. Chain SFT → DPO → GRPO with adapter merging between stages
3. Track alignment tax across stages
4. Evaluate cumulative improvement vs single-stage training

## Hardware requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU | RTX 4090 (24GB) | 2x A100 (80GB) |
| RAM | 32GB | 128GB |
| Disk | 50GB free | 100GB free |
| Time | ~3h (4090) | ~1h (2x A100) |

## Quick start

```bash
pip install -r requirements.txt
bash run.sh

# Smoke test only
bash run.sh --smoke

# Run individual stages
bash run.sh --stage sft
bash run.sh --stage dpo
bash run.sh --stage grpo
```

## Files

| File | Purpose |
|------|---------|
| `run.sh` | Multi-stage pipeline script |
| `requirements.txt` | Pinned dependencies |
| `runs/42/manifest.yml` | Run manifest for seed=42 |

## Expected results

Cumulative improvement across three stages:

| Metric | Base | +SFT | +DPO | +GRPO |
|--------|------|------|------|-------|
| IFEval | ~40% | ~55% | ~65% | ~65% |
| GSM8K | ~50% | ~50% | ~48% | ~60% |
| MMLU | ~65% | ~64% | ~64% | ~63% |

<!-- UNVERIFIED: Exact numbers are estimates. Run the lab for verified results. -->
