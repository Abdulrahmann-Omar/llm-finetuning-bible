---
status: drafted
last_reviewed: 2026-05-20
tier: T1
id: F3
framework_commit_pinned: <!-- UNVERIFIED: pin during Phase 6 verification -->
framework_pin_date: 2026-05-20
---

# TRL (Transformer Reinforcement Learning)

**Estimated reading time:** 10 minutes

## TL;DR

TRL is Hugging Face's reference library for post-training LLMs. It provides `SFTTrainer`, `DPOTrainer`, `GRPOTrainer`, and other trainers that wrap the Hugging Face `Trainer` class with method-specific loss functions. Every alignment paper from HF ships with TRL code. Use TRL when you want the canonical implementation of a training method, or when you need to compose custom reward functions for GRPO/RLHF.

## Architecture

TRL sits above transformers, PEFT, and Accelerate. Each trainer is a self-contained class:

```
┌─────────────────────────────────────┐
│           Your training script      │
├─────────────────────────────────────┤
│  SFTTrainer │ DPOTrainer │ GRPOTrainer │
├─────────────────────────────────────┤
│         Hugging Face Trainer        │
├──────────┬──────────┬───────────────┤
│ transformers │  PEFT  │  Accelerate  │
└──────────┴──────────┴───────────────┘
```

Key design decisions:

- **Trainer subclasses, not wrappers.** Each TRL trainer extends `transformers.Trainer`, so all HF Trainer features (logging, checkpointing, mixed precision, gradient accumulation) work unchanged.
- **PEFT integration is native.** Pass a `LoraConfig` and the trainer handles adapter creation, training, and saving automatically.
- **Dataset format is opinionated.** SFTTrainer expects `messages` format (list of `{"role": ..., "content": ...}` dicts). DPOTrainer expects `chosen`/`rejected` columns. GRPOTrainer expects `prompt` column.

## When to use TRL

| Scenario | Use TRL? | Why |
|----------|----------|-----|
| Quick SFT with QLoRA | Yes | `SFTTrainer` + `LoraConfig` is 30 lines of code |
| DPO alignment | Yes | Canonical DPO implementation, well-tested |
| GRPO with custom rewards | Yes | Only mainstream library with `GRPOTrainer` |
| Multi-node training | Yes, with Accelerate | Accelerate handles distribution transparently |
| Need axolotl-style YAML config | No | TRL is Python-first, no YAML config system |
| Want maximum single-GPU speed | No | unsloth's custom kernels are 2-3x faster |

## Minimal SFT example

```python
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from trl import SFTTrainer, SFTConfig

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True,
        bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype="bfloat16"),
    device_map="auto",
)

dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:10000]")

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
        gradient_checkpointing=True,
    ),
    train_dataset=dataset,
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj",
                        "gate_proj","up_proj","down_proj"]),
)
trainer.train()
```

## Hyperparameter defaults and gotchas

| Parameter | TRL default | Recommended | Notes |
|-----------|-------------|-------------|-------|
| `packing` | `False` | `True` for SFT | Packing eliminates padding waste; 2-3x throughput gain on short sequences |
| `max_seq_length` | 1024 | 2048+ | Set to match your data distribution; too short silently truncates |
| `gradient_checkpointing` | `False` | `True` for QLoRA | Cuts activation memory ~60%, costs ~20% speed |
| `neftune_noise_alpha` | `None` | 5.0 | NEFTune embedding noise; +2-5% on MT-Bench [noisy-tune-2023] |

## DPO-specific configuration

```python
from trl import DPOTrainer, DPOConfig

trainer = DPOTrainer(
    model=model,
    args=DPOConfig(
        beta=0.1,              # KL penalty strength
        max_length=1024,       # Total sequence length
        max_prompt_length=512, # Prompt truncation
        loss_type="sigmoid",   # sigmoid (standard), hinge, ipo
    ),
    train_dataset=preference_data,  # needs "chosen"/"rejected" columns
    peft_config=peft_config,
)
```

**Beta tuning:** Start at 0.1. If the model becomes too conservative (refuses reasonable requests), lower to 0.05. If it becomes too permissive, raise to 0.2. Monitor the reward margin between chosen and rejected — it should increase but not diverge.

## GRPO-specific configuration

```python
from trl import GRPOTrainer, GRPOConfig

def format_reward(completions, **kwargs):
    """Reward <think>...</think> format compliance."""
    return [1.0 if "<think>" in c and "</think>" in c else 0.0
            for c in completions]

trainer = GRPOTrainer(
    model=model,
    args=GRPOConfig(
        num_generations=4,          # Group size G
        max_completion_length=512,  # Max tokens per generation
        temperature=0.7,            # Sampling temperature for generations
    ),
    train_dataset=prompts,  # needs "prompt" column
    reward_funcs=[format_reward],
    peft_config=peft_config,
)
```

**Generation count trade-off:** `num_generations=4` is the minimum for stable advantage estimation. `num_generations=8` improves variance but doubles VRAM for the generation phase. On a 24GB GPU with 8B model in 4-bit, 4 is the practical maximum.

## Common issues

| Issue | Cause | Fix |
|-------|-------|-----|
| OOM during DPO | Reference model doubles VRAM | Use `ref_model=None` with PEFT (TRL uses adapter disable for reference) |
| Loss NaN in GRPO | Reward variance too high | Normalize rewards, reduce learning rate to 1e-6 |
| Chat template errors | Tokenizer missing chat_template | Set `tokenizer.chat_template` or use `formatting_func` |
| Packing + DPO incompatible | DPO needs paired sequences | Packing only works with SFT; DPO trainer ignores it |

## TRL vs alternatives

| Feature | TRL | axolotl | torchtune | unsloth |
|---------|-----|---------|-----------|---------|
| Config style | Python | YAML | Python recipes | Python |
| SFT | SFTTrainer | Built-in | lora_finetune recipe | FastLanguageModel |
| DPO | DPOTrainer | Built-in | dpo_recipe | Coming |
| GRPO | GRPOTrainer | Via TRL | Not yet | Not yet |
| Speed (single GPU) | Baseline | ~1x | ~1x | 2-3x |
| Multi-GPU | Accelerate | DeepSpeed/FSDP | FSDP | No |
| Customization | High (Python) | Medium (YAML) | High (recipes) | Low |

## Version history

Key releases relevant to fine-tuning:

- **v0.13** (2024-12): `GRPOTrainer` added
- **v0.14** (2025-02): `SFTConfig` replaces `TrainingArguments`
- **v0.15** (2025-04): Multi-reward GRPO, improved packing
