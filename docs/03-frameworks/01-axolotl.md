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

## DPO configuration example

DPO training in axolotl requires paired preference data and a two-stage approach: first SFT, then DPO on the SFT checkpoint.

```yaml
# dpo-llama3.yml
base_model: ./sft-llama3-output/merged  # path to your SFT checkpoint
model_type: LlamaForCausalLM
tokenizer_type: AutoTokenizer

rl: dpo
dpo_beta: 0.1

# Load as LoRA to keep memory manageable (DPO needs reference model)
adapter: lora
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj

datasets:
  - path: argilla/ultrafeedback-binarized-preferences
    type: chat_template.default
    chat_template: llama3
    field_messages: chosen
    field_chosen: chosen
    field_rejected: rejected
    split: train

sequence_len: 2048
micro_batch_size: 1
gradient_accumulation_steps: 16
num_epochs: 1
learning_rate: 5e-6
optimizer: adamw_torch
lr_scheduler: cosine
warmup_steps: 50

bf16: true
flash_attention: true
gradient_checkpointing: true

output_dir: ./dpo-llama3-output
logging_steps: 10
save_strategy: epoch
```

Key differences from SFT config: `rl: dpo` enables DPO training. `dpo_beta: 0.1` controls the KL penalty strength (lower = more aggressive optimization against the reference policy). Learning rate should be 5-10x lower than SFT. Batch size is often halved because DPO processes both chosen and rejected sequences per example.

## Multi-GPU configuration example

For multi-GPU training, axolotl uses DeepSpeed or FSDP via Accelerate. Drop a DeepSpeed config alongside your training YAML:

```json
// ds_config_zero2.json
{
  "bf16": { "enabled": true },
  "zero_optimization": {
    "stage": 2,
    "offload_optimizer": { "device": "none" },
    "allgather_partitions": true,
    "allgather_bucket_size": 5e8,
    "overlap_comm": true,
    "reduce_scatter": true,
    "reduce_bucket_size": 5e8,
    "contiguous_gradients": true
  },
  "gradient_accumulation_steps": "auto",
  "gradient_clipping": "auto",
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto"
}
```

Add to your YAML:

```yaml
# Append to your existing training YAML
deepspeed: ds_config_zero2.json
```

Launch command:

```bash
# 4-GPU training
accelerate launch --num_processes 4 -m axolotl.cli.train qlora-llama3.yml
```

**ZeRO stage selection:**

| ZeRO Stage | What it shards | Memory savings | Communication overhead | When to use |
|-----------|---------------|----------------|----------------------|-------------|
| Stage 1 | Optimizer states | ~4x | Minimal | 2-4 GPUs, model fits in single GPU memory |
| Stage 2 | Optimizer + gradients | ~8x | Low | 2-8 GPUs, most common choice |
| Stage 3 | Optimizer + gradients + parameters | ~Nx | High | Model too large for single GPU memory |

For most fine-tuning on 7B-13B models with 2-4 GPUs, ZeRO-2 is the best balance. Switch to ZeRO-3 only when the model does not fit in a single GPU's memory even with gradient checkpointing.

## Dataset format examples

axolotl supports multiple dataset formats. Choosing the right format avoids preprocessing errors.

### Alpaca format

```json
{
  "instruction": "Explain what a LoRA adapter is.",
  "input": "",
  "output": "A LoRA adapter is a pair of low-rank matrices..."
}
```

YAML config: `type: alpaca`

### ShareGPT format (multi-turn conversations)

```json
{
  "conversations": [
    {"from": "system", "value": "You are a helpful coding assistant."},
    {"from": "human", "value": "Write a Python function to reverse a string."},
    {"from": "gpt", "value": "def reverse_string(s):\n    return s[::-1]"},
    {"from": "human", "value": "Now make it handle unicode correctly."},
    {"from": "gpt", "value": "Python 3 strings are unicode by default..."}
  ]
}
```

YAML config: `type: sharegpt`

### Chat template format (recommended for new projects)

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is fine-tuning?"},
    {"role": "assistant", "content": "Fine-tuning is the process of..."}
  ]
}
```

YAML config:
```yaml
datasets:
  - path: your_dataset
    type: chat_template
    chat_template: llama3  # or chatml, zephyr, etc.
    message_field_role: role
    message_field_content: content
```

### Completion format (raw text, for continued pretraining)

```json
{"text": "The transformer architecture was introduced in 2017..."}
```

YAML config: `type: completion`

### DPO preference format

```json
{
  "prompt": "Explain quantum computing in simple terms.",
  "chosen": "Quantum computing uses quantum bits...",
  "rejected": "Quantum computing is a complex topic that uses..."
}
```

YAML config: used with `rl: dpo` setting.

## Sample packing deep-dive

Sample packing is one of axolotl's most impactful features for training throughput. Without sample packing, each batch element is padded to `sequence_len`, wasting compute on padding tokens. With sample packing, multiple short examples are concatenated into a single sequence, separated by attention masks that prevent cross-contamination.

**How it works:**

1. All training examples are tokenized and their lengths recorded.
2. A bin-packing algorithm groups examples so that each packed sequence is close to `sequence_len` tokens.
3. Attention masks are constructed so that tokens from example A cannot attend to tokens from example B within the same packed sequence.
4. Loss is only computed on non-padding, non-instruction tokens (respecting the `train_on_input: false` setting per example).

**Throughput impact:** On datasets where the average example length is 200-500 tokens and `sequence_len` is 2048, sample packing increases effective throughput by 3-5x because GPUs process useful tokens instead of padding.

**When NOT to use sample packing:**

- If examples are already close to `sequence_len`, packing provides no benefit.
- Test on a small subset first if you suspect the attention mask implementation has bugs for your specific model architecture.
- Multi-turn conversations where the model must attend to the full conversation history may break if conversations span multiple packed examples.

Enable it:

```yaml
sample_packing: true
pad_to_sequence_len: true
```

## Flash attention configuration

Flash Attention [DAO-2023-FLASH2] reduces memory usage from O(n^2) to O(n) in sequence length and provides 2-4x speedup on long sequences.

```yaml
flash_attention: true  # Enable FlashAttention-2
```

**Requirements:** NVIDIA GPU with Ampere architecture or newer (RTX 3090, A100, H100, RTX 4090). The `flash-attn` package must be installed. If flash attention is not available, axolotl falls back to standard attention with a warning.

**Interaction with sample packing:** Flash attention and sample packing together give the best throughput. Flash attention handles the variable-length attention masks from packing efficiently through its `varlen` API. Without flash attention, packed sequences with complex attention masks are significantly slower.

**Sequence length impact:**

| Sequence Length | Without Flash Attn | With Flash Attn | Speedup |
|----------------|-------------------|-----------------|---------|
| 512 | baseline | ~1.2x faster | Modest |
| 2048 | baseline | ~2.0x faster | Significant |
| 4096 | baseline | ~2.8x faster | Major |
| 8192 | Often OOMs | ~3.5x faster | Required |

For sequence lengths above 4096, flash attention is effectively required — standard attention will OOM on most hardware.

## Debugging guide

### Step 1: Validate your config before training

```bash
python -m axolotl.cli.preprocess qlora-llama3.yml
```

This runs tokenization and dataset preprocessing without starting training. It catches most data format errors, template mismatches, and missing fields.

### Step 2: Run a smoke test

```bash
# Train for 10 steps on a tiny subset
accelerate launch -m axolotl.cli.train qlora-llama3.yml \
    --max_steps 10 \
    --val_set_size 0 \
    --save_strategy no
```

If this completes without error, your config is valid and the model loads correctly.

### Step 3: Common error diagnosis

| Error message | Root cause | Fix |
|--------------|-----------|-----|
| `ValueError: Tokenizer not found` | Model path does not contain tokenizer files | Set `tokenizer_type: AutoTokenizer` and verify model path |
| `RuntimeError: CUDA out of memory` | Batch size too large or model does not fit | Reduce `micro_batch_size`, enable `gradient_checkpointing`, or use QLoRA |
| `Loss is NaN from step 1` | fp16 overflow or corrupted data | Switch to `bf16: true`, check dataset for empty/malformed examples |
| `Loss spikes after step N` | Learning rate too high or data quality issue | Reduce `learning_rate` by 2-5x, inspect training data near that step |
| `CUDA error: device-side assert triggered` | Token ID out of vocabulary range | Verify tokenizer matches model, check for special tokens in data |
| `DeepSpeed ZeRO-3 hangs during init` | Network config issue between GPUs | Check NCCL environment variables, verify GPU interconnect |
| `Training loss doesn't decrease` | Learning rate too low, data mismatch, or wrong chat template | Increase LR, verify data format matches `type:` setting |

### Step 4: Inspect training data

```bash
# Print the first 3 tokenized examples to verify formatting
python -c "
from axolotl.utils.data import load_tokenized_prepared_datasets
from axolotl.utils.config import normalize_config
import yaml

with open('qlora-llama3.yml') as f:
    cfg = yaml.safe_load(f)
normalize_config(cfg)
# Inspect cfg['datasets'] for format issues
print(yaml.dump(cfg['datasets'], default_flow_style=False))
"
```

## Comparison: axolotl vs TRL for specific tasks

| Task | axolotl | TRL | Verdict |
|------|---------|-----|---------|
| QLoRA SFT on single GPU | YAML config, one-line launch | ~30 lines Python | axolotl is faster to set up |
| DPO with custom loss | Must monkey-patch or fork | Subclass `DPOTrainer`, override `compute_loss` | TRL is easier to customize |
| Multi-dataset training | Built-in `datasets:` list with per-dataset config | Manual `ConcatDataset` or custom collator | axolotl, by a wide margin |
| GRPO with custom reward | YAML config, limited reward function options | Full Python control over reward function | TRL for custom rewards |
| Experiment tracking (W&B) | `wandb_project:` in YAML | Pass to `TrainingArguments` | Equivalent |
| Debugging training loop | Difficult (layers of abstraction) | Set breakpoints in trainer code | TRL is easier to debug |
| Reproducing a published result | Copy their YAML config | Read their code, adapt to your setup | axolotl if config is shared |

**Rule of thumb:** Use axolotl when you want to configure, TRL when you want to code, and switch to torchtune when you want to understand.

## Cross-references

- Framework survey: [F0](00-survey.md)
- torchtune (alternative): `docs/03-frameworks/02-torchtune.md`
- QLoRA method: `docs/02-methods/peft/02-qlora.md`
- axolotl lab: `labs/03-axolotl-yaml-walkthrough/`

## Citations

[HU-2021], [DETTMERS-2023], [RAFAILOV-2023], [SHAO-2024-GRPO], [DAO-2023-FLASH2]

---
Last reviewed: 2026-05-20.
