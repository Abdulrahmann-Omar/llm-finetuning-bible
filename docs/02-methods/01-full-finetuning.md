---
status: drafted
last_reviewed: 2026-05-20
tier: T2
id: M8
---

# Full Fine-Tuning

**Estimated reading time:** 7 minutes

## TL;DR

Full fine-tuning updates every parameter in the model. It produces the highest quality results but requires 4-8x more memory than LoRA and risks catastrophic forgetting on small datasets. Use full fine-tuning when you have sufficient hardware (≥2x A100 for 8B models), large datasets (≥50k examples), and need maximum quality. For most practitioners, QLoRA achieves 95-99% of full fine-tuning quality at a fraction of the cost.

## Memory requirements

For a 7-8B parameter model in bf16:

| Component | Memory | Notes |
|-----------|--------|-------|
| Model parameters | ~16GB | 8B × 2 bytes (bf16) |
| Gradients | ~16GB | Same size as parameters |
| Optimizer states (AdamW) | ~32GB | 2 states × 4 bytes × 8B |
| Activations | ~8-16GB | Depends on batch size and sequence length |
| **Total** | **~72-80GB** | Without gradient checkpointing |

With gradient checkpointing: ~48-56GB (saves activation memory, costs ~30% speed).

**Minimum hardware:** 2x A100 80GB with FSDP/DeepSpeed ZeRO-2, or 4x A100 40GB.

Compare to QLoRA: ~12-18GB total on a single 24GB GPU.

## When full fine-tuning outperforms LoRA

Full fine-tuning consistently beats LoRA when:

1. **Large datasets (>50k examples).** LoRA's low-rank constraint limits expressiveness. With enough data, full updates learn better representations.
2. **Domain shift.** If the target domain is far from pretraining data (e.g., legal, medical, non-English), full parameter updates better adapt the model's internal representations.
3. **Continued pretraining.** When adding new knowledge (not just instruction following), full fine-tuning with next-token prediction on domain text is more effective than LoRA.

Full fine-tuning rarely outperforms LoRA for:
- Instruction following (LoRA captures the behavioral shift adequately)
- Small datasets (<10k examples) — full FT overfits
- Chat/alignment (behavioral change, not knowledge change)

## Code example with FSDP

```python
from transformers import AutoModelForCausalLM, TrainingArguments, Trainer

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    torch_dtype=torch.bfloat16,
)

args = TrainingArguments(
    output_dir="output",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=16,
    learning_rate=2e-5,  # Lower than LoRA (2e-4)
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    bf16=True,
    fsdp="full_shard auto_wrap",
    fsdp_config={"fsdp_transformer_layer_cls_to_wrap": "LlamaDecoderLayer"},
    gradient_checkpointing=True,
    save_strategy="epoch",
)

trainer = Trainer(model=model, args=args, train_dataset=dataset)
trainer.train()
```

## Catastrophic forgetting

Full fine-tuning's main risk: the model forgets pretrained knowledge.

**Symptoms:**
- MMLU drops by 5-15+ points after fine-tuning
- Model loses ability to answer general knowledge questions
- Fluency degrades on out-of-domain prompts

**Mitigations:**

| Strategy | How it works | Effectiveness |
|----------|-------------|--------------|
| Lower learning rate | 2e-5 instead of 2e-4 | Moderate |
| Shorter training | 1-3 epochs, not 10 | High |
| Replay buffer | Mix 10-20% pretraining data | High |
| Elastic weight consolidation | Penalize changing important weights | Moderate |
| LoRA instead | Freeze base, only adapt adapter | Eliminates the problem |

The simplest and most effective mitigation is to use LoRA. If you insist on full fine-tuning, keep epochs low and mix in pretraining data.

## Full FT vs LoRA decision matrix

| Factor | Full FT | LoRA |
|--------|---------|------|
| Hardware | ≥2x A100 80GB | Single 24GB GPU |
| Dataset size | ≥50k preferred | Any size |
| Task type | Domain adaptation, continued pretraining | Instruction following, alignment |
| Forgetting risk | High | Low |
| Training cost | 10-50x more | Baseline |
| Quality ceiling | Highest | 95-99% of full FT |
| Iteration speed | Slow | Fast |
