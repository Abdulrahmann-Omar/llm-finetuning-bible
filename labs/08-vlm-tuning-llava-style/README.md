---
status: drafted
last_reviewed: 2026-05-20
minimum_hardware: T2
tier: T2
---

# Lab 08: VLM Fine-Tuning (LLaVA-Style)

Fine-tune a vision-language model by training the projection layer and language model LoRA on image-text data.

## What you'll learn

1. Understand the VLM architecture (vision encoder + projector + LLM)
2. Prepare image-text instruction data
3. Configure LoRA for multimodal training
4. Evaluate VLM outputs on visual question answering

## Hardware requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU | RTX 3090 (24GB) | RTX 4090 (24GB) |
| RAM | 32GB | 64GB |
| Disk | 50GB free | 100GB free |
| Time | ~60 min (3090) | ~30 min (4090) |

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
