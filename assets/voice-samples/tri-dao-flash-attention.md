# Voice Sample: Tri Dao — FlashAttention README

**Source:** https://github.com/Dao-AILab/flash-attention/blob/main/README.md
**Fetched:** 2026-05-20

## Key voice traits

1. **Specification-first.** Function signatures with full docstrings before prose.
2. **Version-explicit.** Every feature tied to a specific version (2.0, 2.1, ..., 4).
3. **Hardware-gated.** "Requirements: H100 / H800 GPU, CUDA >= 12.3" — no ambiguity.
4. **Benchmark-backed.** Performance claims come with graphs pinned to specific GPUs.
5. **Acknowledges contributors.** Credits Mistral, xformers team, specific individuals.
6. **Terse install instructions.** 2-3 lines, copy-pasteable.

## Representative excerpt

> FlashAttention-3 is optimized for Hopper GPUs (e.g. H100).
> Currently released: FP16 / BF16 forward and backward, FP8 forward.
> Requirements: H100 / H800 GPU, CUDA >= 12.3.
> We highly recommend CUDA 12.8 for best performance.

> FlashAttention-2 with CUDA currently supports:
> 1. Ampere, Ada, or Hopper GPUs (e.g., A100, RTX 3090, RTX 4090, H100).
> 2. Datatype fp16 and bf16 (bf16 requires Ampere, Ada, or Hopper GPUs).
> 3. All head dimensions up to 256.
