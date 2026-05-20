---
status: drafted
last_reviewed: 2026-05-20
tier: T1
id: F5
framework_commit_pinned: <!-- UNVERIFIED: pin during Phase 6 verification -->
framework_pin_date: 2026-05-20
---

# LLaMA-Factory

**Estimated reading time:** 8 minutes

## TL;DR

LLaMA-Factory provides the fastest path from zero to fine-tuned model. Its web UI (LLaMA-Board) lets you configure and launch training without writing code. Under the hood it wraps transformers + PEFT + DeepSpeed with a unified YAML/JSON config. The trade-off: heavy abstraction makes debugging harder, and the codebase moves fast with occasional breaking changes. Use LLaMA-Factory for rapid prototyping or when team members lack Python ML experience.

## Architecture

LLaMA-Factory is a monolithic training framework:

```
┌──────────────────────────────────┐
│  LLaMA-Board (Gradio Web UI)     │
├──────────────────────────────────┤
│  CLI: llamafactory-cli train     │
├──────────────────────────────────┤
│  Unified config (YAML/JSON)      │
├──────────┬───────────┬───────────┤
│ transformers │  PEFT  │ DeepSpeed │
└──────────┴───────────┴───────────┘
```

## Minimal CLI example

```bash
# Install
pip install llamafactory

# Train with config
llamafactory-cli train \
    --model_name_or_path meta-llama/Llama-3.1-8B \
    --dataset ultrachat_200k \
    --template llama3 \
    --finetuning_type lora \
    --lora_rank 16 \
    --lora_alpha 32 \
    --quantization_bit 4 \
    --output_dir output \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-4 \
    --num_train_epochs 1 \
    --bf16 true
```

## Web UI (LLaMA-Board)

```bash
llamafactory-cli webui
# Opens Gradio interface at http://localhost:7860
```

The web UI exposes all training parameters as form fields. This is the primary onboarding path for users who want to skip Python scripting.

## Supported methods

| Method | Support | Notes |
|--------|---------|-------|
| Full SFT | Yes | With DeepSpeed ZeRO for multi-GPU |
| LoRA/QLoRA | Yes | Via PEFT, all target modules configurable |
| DPO | Yes | Requires preference dataset format |
| GRPO | Yes | Added in recent versions |
| KTO | Yes | Single-signal preference learning |
| ORPO | Yes | Odds Ratio Preference Optimization |
| PPO/RLHF | Yes | With reward model training |

## Dataset format

LLaMA-Factory uses a `dataset_info.json` registry. Built-in datasets are pre-registered; custom datasets need an entry:

```json
{
  "my_dataset": {
    "file_name": "data/my_data.json",
    "formatting": "sharegpt",
    "columns": {
      "messages": "conversations"
    }
  }
}
```

Supported formats: `alpaca` (instruction/input/output), `sharegpt` (multi-turn conversations), `preference` (chosen/rejected pairs).

## When to use LLaMA-Factory

| Scenario | Use it? | Why |
|----------|---------|-----|
| Rapid prototyping | **Yes** | Web UI gets you training in minutes |
| Team with limited ML experience | **Yes** | No Python required via LLaMA-Board |
| Need many methods quickly | **Yes** | SFT, DPO, GRPO, KTO, ORPO all built in |
| Production pipeline | **Caution** | Breaking changes between versions |
| Custom training loops | **No** | Abstractions fight customization |
| Debugging training issues | **No** | Layers of abstraction obscure root causes |
| Multi-node at scale | **Partial** | DeepSpeed works but less tested than axolotl |

## Strengths

1. **Fastest onboarding.** Web UI + CLI means zero Python for basic training runs.
2. **Broadest method coverage.** SFT, LoRA, DPO, GRPO, KTO, ORPO, PPO, reward modeling all in one tool.
3. **Template system.** Chat templates for 50+ model families are built in — no manual prompt formatting.
4. **Largest non-English community.** Extensive Chinese documentation and community support.

## Weaknesses

1. **Abstraction depth.** When training fails, the error surfaces through 3+ layers of wrappers. Debugging requires reading LLaMA-Factory source, not just transformers docs.
2. **Version instability.** The project moves fast. Config keys change between releases. Pin your version.
3. **Monolithic design.** Cannot easily use LLaMA-Factory's data pipeline with a different trainer, or vice versa.
4. **Dataset registry friction.** Custom datasets require `dataset_info.json` entries rather than direct path loading.

## LLaMA-Factory vs axolotl

| Feature | LLaMA-Factory | axolotl |
|---------|--------------|---------|
| Config style | CLI flags / YAML / Web UI | YAML only |
| Web UI | Yes (LLaMA-Board) | No |
| Method coverage | SFT, LoRA, DPO, GRPO, KTO, ORPO, PPO | SFT, LoRA, DPO, GRPO |
| Multi-GPU | DeepSpeed | DeepSpeed + FSDP |
| Dataset format | Registry-based | Direct path + type |
| Community | Very large (Chinese-dominant) | Large (English-dominant) |
| Stability | Moderate (fast-moving) | Moderate |
| Customization | Low (use the provided options) | Medium (YAML is extensive) |
