---
status: drafted
last_reviewed: 2026-05-20
minimum_hardware: T0
tier: T0
---

# Lab 06: Synthetic Data Pipeline

Generate and curate synthetic instruction-following data using an LLM API, then validate quality before training.

## What you'll learn

1. Design seed instructions for synthetic generation
2. Use an LLM API to generate instruction-response pairs
3. Filter and deduplicate synthetic data
4. Validate data quality with automated checks
5. Format data for SFT training

## Hardware requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| GPU | None (API-based) | None |
| RAM | 8GB | 16GB |
| Disk | 5GB free | 10GB free |
| API | Any OpenAI-compatible endpoint | Claude or GPT-4 |
| Time | ~30 min | ~30 min |

## Quick start

```bash
pip install -r requirements.txt

# Set your API endpoint
export OPENAI_API_BASE="https://api.openai.com/v1"
export OPENAI_API_KEY="your-key"

bash run.sh

# Smoke test only (no API needed)
bash run.sh --smoke
```

## Files

| File | Purpose |
|------|---------|
| `run.sh` | Data generation + validation pipeline |
| `seeds.jsonl` | Seed instructions for generation |
| `requirements.txt` | Pinned dependencies |
| `runs/42/manifest.yml` | Run manifest for seed=42 |
