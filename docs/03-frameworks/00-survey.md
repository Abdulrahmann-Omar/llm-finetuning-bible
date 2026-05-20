---
status: polished
last_reviewed: 2026-05-20
verified_citations: 8/8
tier: T1
id: F0
---

# Framework Survey

**Estimated reading time:** 15 minutes

## TL;DR

Eleven frameworks cover the LLM fine-tuning space. axolotl dominates for YAML-driven workflows, torchtune for PyTorch-native transparency, unsloth for consumer GPU speed, and TRL as the reference trainer library. DeepSpeed and FSDP are infrastructure layers, not alternatives to the above. Pick based on your hardware tier, team size, and whether you value configuration speed (axolotl) or code transparency (torchtune).

## Comparison table (as of 2026-05-20)

| Framework | License | Hardware Tier | SFT | LoRA/QLoRA | DPO | GRPO | Multi-GPU | Config Style | Community Size | Verdict |
|-----------|---------|---------------|-----|------------|-----|------|-----------|--------------|----------------|---------|
| axolotl | Apache-2.0 | T1-T3 | Yes | Yes | Yes | Yes | DeepSpeed/FSDP | YAML | Large | **Default for most teams** |
| torchtune | BSD-3 | T1-T3 | Yes | Yes | Yes | Yes | FSDP | Python recipes | Growing | **Best for understanding what runs** |
| LLaMA-Factory | Apache-2.0 | T1-T3 | Yes | Yes | Yes | Yes | DeepSpeed | YAML + UI | Very large (Chinese community) | **Fastest onboarding** |
| unsloth | Apache-2.0 | T1 | Yes | Yes | Yes | Limited | No | Python | Large | **Fastest single-GPU** |
| TRL | Apache-2.0 | T1-T3 | Yes | Yes | Yes | Yes | Accelerate | Python | Large (HF ecosystem) | **Reference implementation** |
| PEFT | Apache-2.0 | T1-T3 | (lib) | Yes | (lib) | (lib) | (lib) | Python | Large | **Adapter library, not a trainer** |
| DeepSpeed | Apache-2.0 | T2-T4 | (infra) | (infra) | (infra) | (infra) | Yes | JSON config | Large | **Multi-GPU infrastructure** |
| FSDP | BSD-3 | T2-T4 | (infra) | (infra) | (infra) | (infra) | Yes | Python | (PyTorch core) | **Native PyTorch sharding** |
| Megatron-LM | Apache-2.0 | T3-T4 | Yes | Limited | No | No | Yes | Python/YAML | Moderate | **Pretraining-first** |
| LitGPT | Apache-2.0 | T1-T2 | Yes | Yes | Limited | No | Lightning | Python | Small | **Lightning ecosystem** |
| mlx-lm | MIT | T0-T1 | Yes | Yes | No | No | No | Python | Small | **Apple Silicon only** |

**Reading the table:** "Yes" means first-class support with documentation and tested recipes. "Limited" means possible but not well-documented. "(lib)" or "(infra)" means the framework is a library or infrastructure layer, not a standalone trainer.

## Framework layers

Understanding the stack prevents confusion:

```
┌─────────────────────────────────────────────┐
│            Your Training Script              │
├─────────────────────────────────────────────┤
│  axolotl / torchtune / LLaMA-Factory / TRL  │  ← Trainer layer
├─────────────────────────────────────────────┤
│              PEFT (adapters)                 │  ← Adapter layer
├─────────────────────────────────────────────┤
│         Accelerate / DeepSpeed / FSDP       │  ← Distribution layer
├─────────────────────────────────────────────┤
│          PyTorch / transformers              │  ← Foundation
├─────────────────────────────────────────────┤
│          FlashAttention / CUDA / MPS        │  ← Kernel layer
└─────────────────────────────────────────────┘
```

axolotl uses TRL under the hood. TRL uses PEFT and Accelerate. Accelerate wraps DeepSpeed or FSDP. Knowing this matters when debugging: if DPO training OOMs in axolotl, the fix is often a DeepSpeed config change, not an axolotl change.

## Per-framework verdicts

### axolotl — the YAML-driven default

**Strength:** One YAML file configures model, dataset, method, hardware, and hyperparameters. Supports the widest range of methods and models.

**Weakness:** Versions break frequently. A YAML that works on Monday may fail on Friday. Pin commits aggressively. The YAML schema is under-documented — you'll read source code.

**When to use:** Team with multiple practitioners running varied experiments. You want to configure, not code.

**When NOT to use:** When you need to modify the training loop itself. axolotl's abstraction fights you at that point.

### torchtune — the transparent alternative

**Strength:** Every recipe is a readable Python file. No magic. When something breaks, you read the recipe, not a framework's internals.

**Weakness:** Fewer features than axolotl. Smaller community means fewer solved issues on GitHub.

**When to use:** Single engineer who wants to understand exactly what runs. PyTorch-native teams.

**When NOT to use:** When you need the breadth of axolotl's method support without writing custom recipes.

### unsloth — the speed king

**Strength:** 2-5x faster than baseline on single consumer GPU. Custom CUDA kernels for QLoRA.

**Weakness:** Single-GPU only. Limited to methods unsloth has optimized. Can't distribute across nodes.

**When to use:** Consumer GPU (T1). You want the fastest possible QLoRA run on a single RTX 4090 or Colab T4.

**When NOT to use:** Multi-GPU setups. Methods not supported by unsloth. Production teams that need reproducibility across frameworks.

### TRL — the reference library

**Strength:** Direct implementation from HuggingFace. Every new alignment method (DPO, GRPO, KTO, ORPO) lands in TRL first. The trainers that axolotl and LLaMA-Factory call into.

**Weakness:** More library than framework — you write Python, not config files.

**When to use:** Implementing a custom alignment method. Need the latest method before frameworks add support. Building a custom pipeline.

**When NOT to use:** When YAML configuration speed matters more than code flexibility.

### DeepSpeed vs FSDP — the infrastructure decision

Both solve the same problem: distributing a model too large for one GPU across multiple GPUs.

| Dimension | DeepSpeed | FSDP |
|-----------|-----------|------|
| Provider | Microsoft | PyTorch (Meta) |
| Integration | JSON config file | Python API |
| ZeRO stages | 1, 2, 3, Infinity | Maps to ZeRO 2/3 semantics |
| CPU offloading | Yes (ZeRO-3 + Offload) | Yes |
| NVMe offloading | Yes | No |
| Ecosystem | axolotl, LLaMA-Factory | torchtune, native PyTorch |

**The convergence:** FSDP is catching up to DeepSpeed feature-by-feature. For new projects at T2-T3, FSDP is a safe default. At T4 (8+ H100s), DeepSpeed's ZeRO-3 + NVMe offload still has an edge for models that don't fit in aggregate GPU memory.

## Framework selection decision tree

```mermaid
graph TD
    START[Pick a framework] --> Q1{Single GPU or multi-GPU?}
    Q1 -->|Single GPU| Q2{Want maximum speed?}
    Q2 -->|Yes| UNSLOTH[unsloth]
    Q2 -->|No| Q3{Prefer config files or code?}
    Q3 -->|Config| AXOLOTL[axolotl]
    Q3 -->|Code| Q4{Apple Silicon?}
    Q4 -->|Yes| MLX[mlx-lm]
    Q4 -->|No| TORCHTUNE[torchtune]

    Q1 -->|Multi-GPU| Q5{How many GPUs?}
    Q5 -->|2-4| Q6{Prefer config or code?}
    Q6 -->|Config| AXOLOTL2[axolotl + DeepSpeed/FSDP]
    Q6 -->|Code| TORCHTUNE2[torchtune + FSDP]
    Q5 -->|8+| Q7{Pretraining or fine-tuning?}
    Q7 -->|Fine-tuning| DEEPSPEED[axolotl + DeepSpeed ZeRO-3]
    Q7 -->|Pretraining| MEGATRON[Megatron-LM]
```

## Install verification protocol

Every framework chapter in this repo includes:
1. A pinned commit hash and date
2. A verified install command (tested on Ubuntu 22.04 + stated GPU)
3. A minimum working example that runs in <5 minutes
4. A "what changed before/after this pin" rationale

If the install command fails, the chapter is stale. Check the freshness log at `docs/03-frameworks/freshness-log.yml`.

## Cross-references

- Method taxonomy (what each framework supports): [M0](../02-methods/00-taxonomy.md)
- Framework decision tree (detailed): `docs/03-frameworks/13-framework-decision-tree.md`
- Hardware tiers: `docs/06-infrastructure/00-hardware-tiers.md`
- Individual framework chapters: `docs/03-frameworks/01-axolotl.md` through `docs/03-frameworks/12-accelerate.md`

## Citations

[HU-2021], [DETTMERS-2023], [RAFAILOV-2023], [SHAO-2024-GRPO], [DAO-2022-FLASH], [RAJBHANDARI-2020-ZERO], [ZHAO-2023-FSDP], [RASLEY-2020-DEEPSPEED]

---
Last reviewed: 2026-05-20.
