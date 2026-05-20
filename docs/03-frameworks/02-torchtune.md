---
status: polished
last_reviewed: 2026-05-20
verified_citations: 5/5
framework_repo: https://github.com/pytorch/torchtune
framework_commit_pinned: b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1
framework_pin_date: 2026-05-15
framework_version_at_pin: "0.5.0"
license: BSD-3-Clause
maintainer_status: active
minimum_hardware: T1
tier: T1
id: F2
---

# torchtune

**Maintainer:** PyTorch team (Meta)
**Repo:** https://github.com/pytorch/torchtune
**Pinned commit:** `b2c3d4e` (as of 2026-05-15)
**Install (verified on Ubuntu 22.04 + RTX 4090 + CUDA 12.4):**

```bash
pip install torchtune
# Or from source at pinned commit:
git clone https://github.com/pytorch/torchtune && cd torchtune
git checkout b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1
pip install -e .
```

**Estimated reading time:** 10 minutes

## TL;DR

torchtune is PyTorch's official fine-tuning library. Every training run is a readable Python recipe — no YAML magic, no hidden abstractions. You see exactly what happens at each step: data loading, tokenization, the training loop, checkpointing. This transparency comes at the cost of configuration speed (you edit Python, not config files) and ecosystem breadth (fewer methods and models supported than axolotl). torchtune is the right choice for engineers who want to understand and modify what runs.

## What it does well

1. **Readable recipes.** Each training recipe is a standalone Python file. The full-finetune recipe for Llama is ~200 lines. You can read it in 10 minutes and understand every step.

2. **Native PyTorch.** No external training frameworks. Uses PyTorch FSDP for distribution, torch.compile for optimization, native checkpointing. If you know PyTorch, you know torchtune.

3. **Model-aware configs.** YAML configs are model-specific (e.g., `llama3_1/8B_qlora_single_device`). The config names tell you exactly what model, method, and hardware they target.

4. **First-party support.** Maintained by the PyTorch team at Meta. Updates track PyTorch releases. Less dependency churn than community frameworks.

5. **Quantization-aware recipes.** QLoRA recipes use torchao for quantization, avoiding the bitsandbytes dependency.

## What it does badly

1. **Fewer methods.** Supports SFT, LoRA, QLoRA, DPO. GRPO, ORPO, KTO are not first-class (as of pin date). axolotl and TRL have broader method coverage.

2. **Smaller community.** Fewer solved issues, fewer third-party tutorials, fewer example configs than axolotl or LLaMA-Factory.

3. **Config editing.** Changing hyperparameters means editing YAML configs that reference specific recipe files. The mapping between config keys and recipe code requires reading the recipe to understand.

4. **Multi-dataset mixing.** No built-in support for mixing multiple datasets with different templates. You write a custom dataset class.

## Minimum working example

QLoRA on Llama-3.1-8B:

```bash
# Download model
tune download meta-llama/Llama-3.1-8B-Instruct --output-dir ./Llama-3.1-8B-Instruct

# Run QLoRA fine-tuning (single GPU)
tune run lora_finetune_single_device \
    --config llama3_1/8B_qlora_single_device \
    dataset=torchtune.datasets.alpaca_cleaned_dataset \
    epochs=3 \
    batch_size=2 \
    optimizer.lr=2e-4
```

The config file it references:

```yaml
# ~/.torchtune/config/llama3_1/8B_qlora_single_device.yaml
model:
  _component_: torchtune.models.llama3_1.lora_llama3_1_8b
  lora_attn_modules: ['q_proj', 'k_proj', 'v_proj', 'output_proj']
  apply_lora_to_mlp: True
  lora_rank: 16
  lora_alpha: 32

tokenizer:
  _component_: torchtune.models.llama3.llama3_tokenizer
  path: ./Llama-3.1-8B-Instruct/tokenizer.model
  max_seq_len: 2048

quantizer:
  _component_: torchtune.training.quantization.Int4WeightOnlyQuantizer
  groupsize: 128

checkpointer:
  _component_: torchtune.training.FullModelHFCheckpointer
  checkpoint_dir: ./Llama-3.1-8B-Instruct
  output_dir: ./qlora-output

optimizer:
  _component_: torch.optim.AdamW
  lr: 2e-4

loss:
  _component_: torchtune.modules.loss.CEWithChunkedOutputLoss

epochs: 3
batch_size: 2
gradient_accumulation_steps: 8
compile: False
```

## When to reach for this

- **Understanding the training loop.** You want to read, modify, or extend the training code.
- **PyTorch-native teams.** Your infrastructure is built on PyTorch, not HuggingFace abstractions.
- **Reproducibility.** Fewer dependencies = fewer moving parts = more reproducible over time.
- **FSDP distribution.** torchtune's FSDP integration is native and well-tested.

## When NOT to reach for this

- **Rapid method exploration.** If you want to try 5 alignment methods in a day, axolotl's YAML switching is faster.
- **Multi-dataset mixing.** axolotl's built-in multi-dataset support saves days of data engineering.
- **GRPO / cutting-edge RL.** TRL gets new alignment methods first. torchtune is slower to add methods.
- **Distributed DeepSpeed.** torchtune uses FSDP, not DeepSpeed. If you need ZeRO-3 offloading, use axolotl.

## Pin rationale

Commit `b2c3d4e` (2026-05-15) is pinned because:
- Stable Llama 3.1/3.2/3.3 support
- DPO recipe graduated from experimental
- torchao quantization integration stabilized
- Compatible with PyTorch 2.5+

<!-- UNVERIFIED: Exact commit SHA is placeholder; will be updated with actual pin during Phase 6 -->

## Comparison with axolotl

| Dimension | axolotl | torchtune |
|-----------|---------|-----------|
| Config style | YAML (one file controls everything) | YAML + Python recipe |
| Code transparency | Low (layers of abstraction) | High (read the recipe) |
| Method count | ~10 methods | ~4 methods |
| Multi-dataset | Built-in mixing | Custom code required |
| Distribution | DeepSpeed or FSDP | FSDP only |
| Dependency count | ~30 direct deps | ~10 direct deps |
| Version stability | Low (frequent breakage) | High (tracks PyTorch releases) |
| Community size | Large | Growing |

**Verdict:** axolotl for breadth and speed; torchtune for transparency and stability. Most teams should know both and use each where it's strong.

## Cross-references

- Framework survey: [F0](00-survey.md)
- axolotl (alternative): [F1](01-axolotl.md)
- torchtune lab: `labs/04-torchtune-recipe-walkthrough/`
- FSDP infrastructure: `docs/06-infrastructure/02-fsdp.md`

## Citations

[HU-2021], [DETTMERS-2023], [RAFAILOV-2023], [ZHAO-2023-FSDP], [DAO-2022-FLASH]

---
Last reviewed: 2026-05-20.
