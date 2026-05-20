---
status: drafted
last_reviewed: 2026-05-20
minimum_hardware: T1
tier: T1
---

# Lab 03: Axolotl YAML Walkthrough

Configure and run a QLoRA fine-tune using axolotl's YAML-driven interface.

## What you'll learn

1. Write an axolotl YAML config from scratch
2. Map hyperparameters to axolotl config fields
3. Use axolotl's dataset preprocessing and chat templates
4. Debug common axolotl configuration errors

## Hardware requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU | Colab T4 (16GB free) | RTX 4090 (24GB) |
| RAM | 16GB | 32GB |
| Disk | 20GB free | 50GB free |
| Time | ~90 min (T4) | ~25 min (4090) |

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
| `config.yml` | Axolotl training config |
| `requirements.txt` | Pinned dependencies |
| `runs/42/manifest.yml` | Run manifest for seed=42 |
