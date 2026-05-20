---
status: drafted
last_reviewed: 2026-05-20
minimum_hardware: T2
tier: T2
---

# Lab 04: Torchtune Recipe Walkthrough

Fine-tune Llama-3.1-8B using torchtune's recipe-based system with full PyTorch control.

## What you'll learn

1. Navigate torchtune's recipe + config architecture
2. Customize a QLoRA recipe for your dataset
3. Use torchtune's built-in quantization and evaluation
4. Compare torchtune vs TRL/axolotl training loops

## Hardware requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU | RTX 3090 (24GB) | RTX 4090 (24GB) |
| RAM | 32GB | 64GB |
| Disk | 30GB free | 50GB free |
| Time | ~40 min (3090) | ~25 min (4090) |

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
| `config.yaml` | Torchtune recipe config |
| `requirements.txt` | Pinned dependencies |
| `runs/42/manifest.yml` | Run manifest for seed=42 |
