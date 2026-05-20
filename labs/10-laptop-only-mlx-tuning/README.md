---
status: drafted
last_reviewed: 2026-05-20
minimum_hardware: T0
tier: T0
---

# Lab 10: Laptop-Only MLX Fine-Tuning

Fine-tune a small model on Apple Silicon using MLX, with no cloud GPU required.

## What you'll learn

1. Install and configure mlx-lm for fine-tuning
2. Convert a Hugging Face model to MLX format
3. Run QLoRA fine-tuning on Apple Silicon unified memory
4. Evaluate and export the fine-tuned model

## Hardware requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| Hardware | M1 Mac (16GB) | M2/M3 Pro/Max (32GB+) |
| RAM | 16GB unified | 32GB unified |
| Disk | 15GB free | 30GB free |
| Time | ~60 min (M1 16GB) | ~20 min (M3 Max 64GB) |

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

## Notes

- This lab only runs on Apple Silicon Macs (M1/M2/M3/M4)
- No CUDA or NVIDIA GPU required
- Uses MLX framework for native Metal acceleration
