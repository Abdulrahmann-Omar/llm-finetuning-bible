---
status: drafted
last_reviewed: 2026-05-20
tier: T1
id: F4
framework_commit_pinned: <!-- UNVERIFIED: pin during Phase 6 verification -->
framework_pin_date: 2026-05-20
---

# unsloth

**Estimated reading time:** 8 minutes

## TL;DR

unsloth rewrites the training inner loop with custom Triton kernels that fuse operations and eliminate redundant computation. The result: 2-3x faster QLoRA training on a single GPU with 50-70% less VRAM than standard TRL/HF training. The trade-off is no multi-GPU support and a less transparent codebase. Use unsloth when you are training on a single consumer GPU and speed matters more than code auditability.

## How unsloth achieves speed

Standard QLoRA training with HF Trainer runs each operation separately: attention, MLP, LoRA forward, loss, LoRA backward. unsloth fuses these into fewer kernel launches:

1. **Fused cross-entropy loss.** Computes loss without materializing the full logit tensor. For vocab size 128k and sequence length 2048, this saves ~1GB of activation memory.
2. **Manual autograd for LoRA.** Instead of relying on PyTorch autograd, unsloth computes LoRA gradients analytically. This avoids storing intermediate activations for the backward pass.
3. **Fused RoPE + attention.** Rotary embeddings are computed inside the attention kernel instead of as a separate operation.
4. **Smart memory management.** Gradient checkpointing is applied selectively — only to layers where the memory-compute trade-off is favorable.

## Minimal example

```python
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

# unsloth replaces the model loading step
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="meta-llama/Llama-3.1-8B",
    max_seq_length=2048,
    load_in_4bit=True,
)

# Apply LoRA with unsloth's optimized implementation
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=32,
    lora_dropout=0,   # unsloth recommends 0 for speed
    target_modules=["q_proj","k_proj","v_proj","o_proj",
                    "gate_proj","up_proj","down_proj"],
)

dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:10000]")

# Standard TRL trainer — unsloth patches are transparent
trainer = SFTTrainer(
    model=model,
    args=SFTConfig(
        output_dir="output",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        bf16=True,
        max_seq_length=2048,
        packing=True,
    ),
    train_dataset=dataset,
)
trainer.train()
model.save_pretrained_merged("merged_model", tokenizer)
```

## Speed and memory benchmarks

Measured on RTX 4090, Llama-3.1-8B, QLoRA r=16, sequence length 2048:

| Metric | TRL (baseline) | unsloth | Speedup |
|--------|---------------|---------|---------|
| Training throughput | ~1200 tok/s | ~3000 tok/s | 2.5x |
| Peak VRAM | ~18GB | ~10GB | 1.8x reduction |
| Time for 10k examples | ~25 min | ~10 min | 2.5x |

<!-- UNVERIFIED: Benchmarks are from unsloth documentation; independent verification pending in Phase 7 -->

## When to use unsloth

| Scenario | Use unsloth? | Why |
|----------|-------------|-----|
| Single consumer GPU, speed critical | **Yes** | 2-3x faster, 50% less VRAM |
| Colab T4 free tier (16GB) | **Yes** | Fits models that OOM with standard training |
| Multi-GPU training | **No** | No multi-GPU support at all |
| Need code auditability | **No** | Custom kernels are hard to inspect/debug |
| DPO training | **Partial** | SFT works; DPO/GRPO support is experimental |
| Production pipeline | **Caution** | Smaller team, less battle-tested than TRL |

## Limitations and risks

1. **Single-GPU only.** No FSDP, no DeepSpeed, no multi-node. If your model does not fit on one GPU even in 4-bit, unsloth cannot help.

2. **Opaque kernel implementations.** The Triton kernels are optimized for specific architectures (Ampere, Ada Lovelace). Debugging training issues requires understanding the fused operations.

3. **Version coupling.** unsloth patches into transformers and PEFT internals. A transformers version bump can break unsloth until they update. Pin your versions.

4. **Limited method support.** SFT and LoRA/QLoRA work well. DPO and GRPO support exists but is less mature than TRL's native implementation.

5. **lora_dropout must be 0.** unsloth's fused kernels skip dropout for speed. Setting `lora_dropout > 0` silently falls back to the slow path.

## Export and serving

unsloth provides built-in export methods:

```python
# Merge LoRA and save as HF format
model.save_pretrained_merged("output/hf", tokenizer)

# Export to GGUF for llama.cpp
model.save_pretrained_gguf("output/gguf", tokenizer, quantization_method="q4_k_m")

# Export to vLLM-ready format
model.save_pretrained_merged("output/vllm", tokenizer)
```

The GGUF export is particularly useful: train with unsloth on your GPU, export to GGUF, and serve with llama.cpp on CPU or Apple Silicon.

## unsloth vs TRL head-to-head

| | unsloth | TRL (standard) |
|-|---------|----------------|
| Speed | 2-3x faster | Baseline |
| VRAM | 50-70% less | Baseline |
| Methods | SFT, LoRA | SFT, DPO, GRPO, RLHF, KTO, ORPO |
| Multi-GPU | No | Yes (via Accelerate) |
| Code transparency | Low (fused kernels) | High (pure Python) |
| Export formats | HF, GGUF, vLLM | HF |
| Community | Large, active | Large (HF ecosystem) |
