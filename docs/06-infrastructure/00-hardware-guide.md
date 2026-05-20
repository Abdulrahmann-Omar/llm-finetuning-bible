---
status: drafted
last_reviewed: 2026-05-20
tier: T2
id: I0
---

# Hardware Guide

**Estimated reading time:** 8 minutes

## TL;DR

Your hardware determines which methods are viable. A single 24GB GPU handles QLoRA on 8B models. Full fine-tuning of 8B models needs 2-4x A100. Training 70B models needs 8x A100/H100. This chapter maps hardware tiers to viable training configurations.

## Hardware tiers

| Tier | Hardware | VRAM | Monthly cost | What you can train |
|------|----------|------|--------------|--------------------|
| T0 | Laptop (M1-M4 Mac) | 16-192GB unified | $0 | 1-8B with mlx-lm LoRA |
| T1 | Colab T4 / RTX 3060 | 16GB | $0-10 | 7-8B QLoRA |
| T2 | RTX 4090 / A100 40GB | 24-40GB | $50-300 | 7-8B QLoRA/LoRA, 13B QLoRA |
| T3 | 2-4x A100 80GB | 160-320GB | $1k-3k | 7-8B full FT, 70B QLoRA |
| T4 | 8x H100 80GB | 640GB | $10k+ | 70B full FT, 405B QLoRA |

## Memory calculator

### QLoRA (4-bit base + bf16 adapters)

```
Base model:     params × 0.5 bytes (4-bit)       = X GB
LoRA adapters:  r × (d_in + d_out) × layers × 2  = Y GB
Optimizer:      2 × Y (AdamW states)              = 2Y GB
Activations:    batch × seq_len × hidden × layers = Z GB
Overhead:       ~2 GB (CUDA context, buffers)

Total: X + 3Y + Z + 2 GB
```

### Practical VRAM estimates

| Model | Method | batch=1, seq=2048 | batch=2, seq=2048 | batch=4, seq=2048 |
|-------|--------|-------------------|-------------------|-------------------|
| Llama-3.1-8B | QLoRA r=16 | ~8GB | ~12GB | ~18GB |
| Llama-3.1-8B | LoRA r=16 (bf16) | ~20GB | ~24GB | ~32GB |
| Llama-3.1-8B | Full FT (bf16) | ~56GB | ~64GB | ~80GB |
| Llama-3.1-70B | QLoRA r=16 | ~40GB | ~52GB | ~76GB |
| Llama-3.1-70B | Full FT (bf16) | ~520GB | ~560GB | ~640GB |

<!-- UNVERIFIED: Memory estimates are approximate. Actual usage varies with framework, gradient checkpointing, and padding. -->

## GPU comparison for fine-tuning

| GPU | VRAM | bf16 TFLOPS | Memory BW | Price/hr (cloud) | Best for |
|-----|------|-------------|-----------|-------------------|----------|
| T4 | 16GB | 65 | 320 GB/s | ~$0.35 | QLoRA on 8B (tight) |
| RTX 3090 | 24GB | 71 | 936 GB/s | N/A (consumer) | QLoRA on 8B |
| RTX 4090 | 24GB | 165 | 1008 GB/s | N/A (consumer) | QLoRA on 8B (fast) |
| A100 40GB | 40GB | 312 | 2039 GB/s | ~$1.50 | LoRA on 8B, QLoRA on 70B |
| A100 80GB | 80GB | 312 | 2039 GB/s | ~$2.50 | Full FT on 8B |
| H100 80GB | 80GB | 990 | 3350 GB/s | ~$3.50 | Everything, 3x A100 speed |

## Cloud provider comparison

| Provider | GPU options | Spot pricing | Startup time | Best for |
|----------|-----------|--------------|--------------|----------|
| Google Colab | T4 (free), A100 (Pro) | N/A | Instant | Prototyping, education |
| Lambda Cloud | A100, H100 | Yes (50% off) | ~2 min | Medium-scale training |
| RunPod | T4 to H100 | Yes | ~1 min | Flexible spot training |
| AWS (SageMaker) | A100, H100 (p4/p5) | Yes (70% off) | ~5 min | Enterprise |
| Together AI | A100, H100 clusters | API-based | Instant | Fine-tuning API |

## Maximizing your GPU

### Gradient checkpointing

Recomputes activations during the backward pass instead of storing them. Cuts activation memory by ~60% at the cost of ~30% slower training. Always enable for QLoRA on consumer GPUs.

### Gradient accumulation

Simulates larger batch sizes without more memory. If `per_device_train_batch_size=2` and `gradient_accumulation_steps=8`, the effective batch size is 16 but memory usage is for batch=2.

### Mixed precision (bf16)

Train in bfloat16 instead of float32. Halves memory for activations and gradients with minimal quality loss. Always use bf16 on Ampere+ GPUs (A100, RTX 3090+).

### Sequence packing

Pack multiple short sequences into one long sequence instead of padding. Eliminates padding waste. Typical throughput improvement: 1.5-3x for datasets with variable-length examples. Enable with `packing=True` in TRL SFTConfig.
