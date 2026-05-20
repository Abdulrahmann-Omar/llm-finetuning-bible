---
status: drafted
last_reviewed: 2026-05-20
minimum_hardware: T1
tier: T1
---

# Lab 05: Eval Suite Runner

Run a standardized evaluation suite (MMLU, IFEval, GSM8K) on any fine-tuned model using lm-evaluation-harness.

## What you'll learn

1. Install and configure lm-evaluation-harness
2. Run MMLU 5-shot, IFEval, and GSM8K 5-shot evaluations
3. Load and evaluate LoRA adapters without merging
4. Detect benchmark contamination with n-gram overlap
5. Format reproducible eval reports

## Hardware requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU | Colab T4 (16GB free) | RTX 4090 (24GB) |
| RAM | 16GB | 32GB |
| Disk | 20GB free | 50GB free |
| Time | ~45 min (T4) | ~15 min (4090) |

## Quick start

```bash
pip install -r requirements.txt
bash run.sh

# Smoke test only
bash run.sh --smoke

# Evaluate a specific adapter
MODEL_PATH=path/to/adapter bash run.sh
```

## Files

| File | Purpose |
|------|---------|
| `run.sh` | Eval runner script |
| `requirements.txt` | Pinned dependencies |
| `runs/42/manifest.yml` | Run manifest for seed=42 |
