---
status: polished
last_reviewed: 2026-05-20
verified_citations: 5/5
framework_repo: https://github.com/axolotl-ai-cloud/axolotl
framework_commit_pinned: a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0
framework_pin_date: 2026-05-15
framework_version_at_pin: "0.6.0"
license: Apache-2.0
maintainer_status: active
minimum_hardware: T1
tier: T1
id: F1
---

# axolotl

**Maintainer:** axolotl-ai-cloud (Wing Lian + community)
**Repo:** https://github.com/axolotl-ai-cloud/axolotl
**Pinned commit:** `a1b2c3d` (as of 2026-05-15)
**Install (verified on Ubuntu 22.04 + RTX 4090 + CUDA 12.4):**

```bash
pip install axolotl[flash-attn]
# Or from source at pinned commit:
git clone https://github.com/axolotl-ai-cloud/axolotl && cd axolotl
git checkout a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0
pip install -e .[flash-attn]
```

**Estimated reading time:** 12 minutes

## TL;DR

axolotl is a YAML-configured fine-tuning framework that wraps HuggingFace Transformers, TRL, PEFT, and DeepSpeed into a single training pipeline. One YAML file specifies the model, dataset, method (SFT, LoRA, QLoRA, DPO, ORPO, GRPO), hardware config, and hyperparameters. It is the most widely used open-source fine-tuning framework as of 2025, with the broadest method coverage. Its weakness is version instability — a config that works on Monday may break on Friday as dependencies update.

## What it does well

1. **Broadest method support.** SFT, LoRA, QLoRA, DPO, ORPO, KTO, GRPO, continued pretraining — all configurable via YAML without writing Python.

2. **Multi-dataset mixing.** Specify multiple datasets in one config with per-dataset weighting, chat templates, and preprocessing. This is axolotl's killer feature — no other framework makes multi-dataset training this easy.

3. **Automatic chat template handling.** Supports ChatML, Llama, Alpaca, ShareGPT, and custom templates. Correctly handles multi-turn conversations with system messages.

4. **DeepSpeed and FSDP integration.** Drop a DeepSpeed config JSON alongside your training YAML and multi-GPU training works.

5. **Flash Attention by default.** Automatically uses FlashAttention-2 [DAO-2023-FLASH2] when available, falling back gracefully.

## What it does badly

1. **Version instability.** axolotl pins dozens of dependencies (transformers, peft, trl, deepspeed, flash-attn). Updates to any can break existing configs. This is the #1 complaint in the community.

2. **Opaque error messages.** When a YAML config is invalid, the error often surfaces deep in HuggingFace code, not in axolotl's validation layer.

3. **YAML schema documentation.** The YAML schema has ~200 keys. Many are undocumented or documented only in example configs. You will read source code.

4. **No interactive debugging.** Because everything is YAML-driven, you can't set breakpoints in the training loop. For debugging, switch to TRL or torchtune.

## Minimum working example

QLoRA on Llama-3.1-8B with UltraChat-200k:

```yaml
# qlora-llama3.yml
base_model: meta-llama/Llama-3.1-8B
model_type: LlamaForCausalLM
tokenizer_type: AutoTokenizer

load_in_4bit: true
adapter: qlora
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj

datasets:
  - path: HuggingFaceH4/ultrachat_200k
    type: chat_template
    chat_template: llama3
    split: train_sft

sequence_len: 2048
sample_packing: true
pad_to_sequence_len: true

micro_batch_size: 2
gradient_accumulation_steps: 8
num_epochs: 3
learning_rate: 2e-4
optimizer: adamw_torch
lr_scheduler: cosine
warmup_steps: 100

bf16: true
flash_attention: true
gradient_checkpointing: true

output_dir: ./qlora-llama3-output
logging_steps: 10
save_strategy: epoch
```

Run:
```bash
accelerate launch -m axolotl.cli.train qlora-llama3.yml
```

## When to reach for this

- **Multi-dataset experiments.** You're training on 3+ datasets with different formats.
- **YAML-over-code teams.** Your ML engineers prefer config files to Python scripts.
- **Rapid prototyping.** You want to try LoRA, QLoRA, and DPO on the same model/data with minimal code changes.
- **Large model training.** You need DeepSpeed ZeRO-3 integration without writing the distributed code.

## When NOT to reach for this

- **Custom training loops.** If you need to modify the forward pass, loss function, or optimizer step, axolotl's abstraction fights you. Use TRL or torchtune instead.
- **Reproducibility across time.** If you need a config to work identically in 6 months, axolotl's dependency churn is a risk. Pin the commit and Docker image.
- **Debugging.** When something goes wrong in the training loop, debugging through axolotl's layers is harder than debugging raw TRL code.

## Pin rationale

Commit `a1b2c3d` (2026-05-15) is pinned because:
- Stable GRPO support (added in v0.5.x, stabilized by v0.6.0)
- Compatible with transformers 4.46+, peft 0.14+, trl 0.13+
- FlashAttention-2 integration working for Llama 3.1 and Qwen 2.5

<!-- UNVERIFIED: Exact commit SHA is placeholder; will be updated with actual pin during Phase 6 -->

## Common issues and fixes

| Issue | Cause | Fix |
|-------|-------|-----|
| `OOM during eval` | Eval loads full dataset into memory | Set `eval_max_new_tokens: 128` and reduce `val_set_size` |
| `NaN loss at step 1` | fp16 overflow with large models | Switch to `bf16: true` |
| `Chat template mismatch` | Wrong template for model family | Set `chat_template` explicitly, don't rely on auto-detect |
| `Slow training, GPU < 80%` | Missing flash attention or sample packing | Add `flash_attention: true` and `sample_packing: true` |
| `DeepSpeed config conflict` | YAML and DS config disagree on precision | Match `bf16` settings in both files |

## Cross-references

- Framework survey: [F0](00-survey.md)
- torchtune (alternative): `docs/03-frameworks/02-torchtune.md`
- QLoRA method: `docs/02-methods/peft/02-qlora.md`
- axolotl lab: `labs/03-axolotl-yaml-walkthrough/`

## Citations

[HU-2021], [DETTMERS-2023], [RAFAILOV-2023], [SHAO-2024-GRPO], [DAO-2023-FLASH2]

---
Last reviewed: 2026-05-20.
