---
status: drafted
last_reviewed: 2026-05-20
tier: T1
id: F10
framework_commit_pinned: <!-- UNVERIFIED: pin during Phase 6 verification -->
framework_pin_date: 2026-05-20
---

# LitGPT

**Estimated reading time:** 5 minutes

## TL;DR

LitGPT (formerly lit-llama/lit-gpt) is Lightning AI's training framework. It provides clean, hackable model implementations with Lightning Fabric for distribution. Use LitGPT if you are already in the Lightning ecosystem or want a readable single-file model implementation to modify. For production fine-tuning, axolotl or TRL offer more features.

## Architecture

LitGPT takes a different approach from axolotl or TRL: each model is a self-contained Python file. There are no hidden abstractions — you can read the entire forward pass in one file.

```bash
litgpt finetune_lora \
    --checkpoint_dir meta-llama/Llama-3.1-8B \
    --data Alpaca \
    --out_dir output \
    --precision bf16-true
```

## When to use LitGPT

| Scenario | Use it? | Why |
|----------|---------|-----|
| Learning how LLMs work | **Yes** | Single-file model implementations are readable |
| Lightning ecosystem user | **Yes** | Native Fabric integration |
| LoRA fine-tuning | **Yes** | Works, well-documented |
| DPO/GRPO | **No** | Not implemented |
| Multi-GPU at scale | **Partial** | Fabric handles distribution but less tested |
| Production pipeline | **No** | Smaller community, fewer battle-tested configs |

## Strengths

1. **Code readability.** Model implementations are single files you can understand in 30 minutes.
2. **Lightning Fabric.** Handles multi-GPU without the full Lightning Trainer overhead.
3. **Built-in quantization.** GPTQ and QLoRA support built in.

## Weaknesses

1. **Limited method support.** SFT and LoRA only. No DPO, GRPO, or other alignment methods.
2. **Smaller community.** Fewer users means fewer debugging resources and community configs.
3. **Lightning dependency.** Requires the Lightning ecosystem even for single-GPU training.

## LitGPT vs alternatives

| Feature | LitGPT | TRL | axolotl |
|---------|--------|-----|---------|
| SFT | Yes | Yes | Yes |
| LoRA | Yes | Yes | Yes |
| DPO | No | Yes | Yes |
| GRPO | No | Yes | Yes |
| Config style | CLI | Python | YAML |
| Code readability | High | Medium | Low (wrappers) |
| Community size | Small | Large | Large |
