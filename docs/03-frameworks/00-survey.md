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

## Extended framework verdicts

### LLaMA-Factory — the low-code option

**Strength:** Web UI for configuring training runs. The lowest barrier to entry of any framework — click through model selection, dataset upload, hyperparameters, and launch. The YAML backend is similar to axolotl. Extremely popular in the Chinese ML community, with extensive documentation in both English and Chinese.

**Weakness:** The web UI creates a false sense of understanding. Users launch training runs without knowing what hyperparameters mean or what the training loop does. When something fails, debugging through the UI layer is harder than debugging config files directly. The dependency on a running web server adds a failure mode that pure CLI tools avoid.

**When to use:** Onboarding new team members. Quick experiments where you want to try multiple model/dataset/method combinations interactively. Teams that want a GUI for experiment tracking.

**When NOT to use:** Production pipelines (use axolotl or torchtune for CI/CD integration). Custom training loops. When you need fine-grained control over data preprocessing.

### PEFT — the adapter library

PEFT is not a trainer. It provides LoRA, QLoRA, IA3, prefix tuning, AdaLoRA, and other adapter implementations as a library. Every trainer framework (axolotl, torchtune, TRL, LLaMA-Factory) calls PEFT under the hood for adapter management.

**When to use PEFT directly:** (1) Building a custom training script from scratch. (2) Serving multiple LoRA adapters simultaneously with a single base model (PEFT's adapter merging and swapping APIs). (3) Converting between adapter formats.

**Key API patterns:**

```python
from peft import get_peft_model, LoraConfig

config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM",
)
model = get_peft_model(base_model, config)
model.print_trainable_parameters()
# trainable params: 16,777,216 || all params: 6,754,054,144 || trainable%: 0.2484
```

### Megatron-LM — when you outgrow fine-tuning frameworks

Megatron-LM is NVIDIA's framework for training and fine-tuning models at scales of 20B+ parameters across 8-1024+ GPUs. It implements tensor parallelism, pipeline parallelism, and sequence parallelism — distribution strategies that FSDP and DeepSpeed do not fully cover.

**When Megatron matters:** When you need to fine-tune a 70B+ model with full parameter updates across 16+ GPUs, Megatron's parallelism strategies provide 20-40% better throughput than FSDP at that scale. Below 8 GPUs or for PEFT methods, Megatron is overkill.

**The integration gap:** Megatron uses its own model format, optimizer, and data pipeline. Converting HuggingFace models to Megatron format and back is a multi-step process with known failure modes. NeMo (NVIDIA's higher-level framework) wraps Megatron and provides conversion scripts, but adds another dependency layer.

### mlx-lm — Apple Silicon fine-tuning

mlx-lm runs on Apple's MLX framework, targeting M1/M2/M3/M4 chips. It is the only viable option for fine-tuning on Mac hardware. Unified memory on Apple Silicon means a 64GB M2 Max can fine-tune models that would need a 48GB GPU on NVIDIA hardware, because the memory pool is shared between CPU and GPU.

**Practical limits:** An M3 Max with 128GB can QLoRA-tune a 70B model, though at 3-5x slower throughput than an A100. For 7B models, an M2 Pro with 32GB handles QLoRA comfortably. SFT and DPO are not supported — only LoRA-family methods.

## Version compatibility matrix

Framework versions must align with their dependencies. Mismatches cause silent errors (wrong results) or loud errors (crashes on import). This matrix captures known-good combinations.

| Framework | Version | transformers | peft | trl | torch | flash-attn | deepspeed | CUDA |
|-----------|---------|-------------|------|-----|-------|------------|-----------|------|
| axolotl | 0.6.0 | 4.46-4.48 | 0.14+ | 0.13+ | 2.4-2.5 | 2.6+ | 0.15+ | 12.1-12.4 |
| axolotl | 0.5.x | 4.44-4.46 | 0.12+ | 0.11+ | 2.3-2.4 | 2.5+ | 0.14+ | 12.1-12.4 |
| torchtune | 0.5.0 | N/A (native) | N/A | N/A | 2.5+ | N/A | N/A | 12.1-12.4 |
| torchtune | 0.4.x | N/A | N/A | N/A | 2.4+ | N/A | N/A | 12.1-12.4 |
| TRL | 0.13+ | 4.46+ | 0.14+ | - | 2.4+ | Optional | Optional | 12.1+ |
| TRL | 0.11-0.12 | 4.44-4.46 | 0.12+ | - | 2.3+ | Optional | Optional | 12.1+ |
| unsloth | 2025.3+ | 4.46+ | 0.14+ | 0.13+ | 2.4+ | Built-in | N/A | 12.1+ |
| LLaMA-Factory | 0.9+ | 4.46+ | 0.14+ | 0.13+ | 2.4+ | 2.6+ | 0.15+ | 12.1-12.4 |

**Reading the matrix:** "N/A" for torchtune means it does not depend on that library — it uses native PyTorch implementations. "Optional" means the framework works without it but can use it for acceleration.

**Common version conflict symptoms:**

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| `ImportError: cannot import name 'prepare_model_for_kbit_training'` | peft version mismatch | Upgrade peft to 0.12+ |
| `KeyError: 'sft'` in TRL | TRL version too old for current axolotl | Pin TRL to version in compatibility matrix |
| `RuntimeError: FlashAttention only supports Ampere GPUs` | flash-attn built for wrong architecture | Rebuild flash-attn with correct CUDA arch |
| `TypeError: __init__() got unexpected keyword argument 'attn_implementation'` | transformers version too old | Upgrade transformers to 4.44+ |
| `NCCL timeout during FSDP init` | PyTorch/CUDA version mismatch across nodes | Ensure identical torch+CUDA versions on all nodes |

## Migration guides between frameworks

### Migrating from axolotl to torchtune

**Why migrate:** You need to modify the training loop (custom loss, custom data augmentation per step), or you want fewer dependencies and more reproducibility.

**Key differences to handle:**

| axolotl concept | torchtune equivalent |
|----------------|---------------------|
| `datasets:` YAML block | Dataset class in recipe or config `dataset=` |
| `adapter: qlora` + `load_in_4bit: true` | `quantizer:` config block with torchao |
| `sample_packing: true` | Not built-in; requires custom dataset class |
| `deepspeed:` config reference | FSDP via `tune run --nproc_per_node` |
| `chat_template: llama3` | Tokenizer handles templates natively |
| `micro_batch_size` / `gradient_accumulation_steps` | `batch_size` / `gradient_accumulation_steps` in config |

**Migration steps:**

1. Identify the torchtune recipe closest to your axolotl config (e.g., `lora_finetune_single_device` for single-GPU LoRA).
2. Copy the recipe's default config and modify: model path, dataset, hyperparameters.
3. Test on a 100-example subset before full training.
4. Compare loss curves and eval metrics against the axolotl baseline.

### Migrating from TRL to axolotl

**Why migrate:** You want config-driven experimentation without rewriting Python for each experiment. You need multi-dataset mixing.

**Key mapping:**

```python
# TRL Python code:
from trl import SFTTrainer, SFTConfig
training_args = SFTConfig(
    output_dir="./output",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    num_train_epochs=3,
    bf16=True,
)
```

becomes:

```yaml
# axolotl YAML:
micro_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 2e-4
num_epochs: 3
bf16: true
output_dir: ./output
```

Most TRL `SFTConfig` / `DPOConfig` parameters have direct axolotl YAML equivalents. The exceptions: custom collators, custom data preprocessing functions, and callback hooks must be implemented as axolotl plugins or monkey-patches.

## Community health metrics

Framework longevity depends on community health. Dead projects leave you maintaining a fork.

| Framework | GitHub Stars (approx) | Monthly Commits (2025 avg) | Open Issues | Median Issue Response | Bus Factor | Corporate Backing |
|-----------|----------------------|---------------------------|-------------|----------------------|------------|-------------------|
| axolotl | ~8,000 | 40-60 | ~200 | 2-5 days | 3-5 (Wing Lian + core team) | Community-funded |
| torchtune | ~14,000 | 30-50 | ~100 | 1-3 days | 5+ (PyTorch team) | Meta |
| TRL | ~10,000 | 50-80 | ~150 | 1-2 days | 5+ (HuggingFace team) | HuggingFace |
| LLaMA-Factory | ~35,000 | 30-50 | ~300 | 3-7 days | 2-3 | Community |
| unsloth | ~20,000 | 20-30 | ~100 | 1-3 days | 1-2 (Daniel Han) | Unsloth AI |
| DeepSpeed | ~36,000 | 20-40 | ~500 | 5-14 days | 5+ (Microsoft) | Microsoft |
| PEFT | ~17,000 | 30-50 | ~100 | 1-2 days | 5+ (HuggingFace) | HuggingFace |
| Megatron-LM | ~10,000 | 10-20 | ~200 | 7-30 days | 3-5 (NVIDIA) | NVIDIA |
| LitGPT | ~10,000 | 10-20 | ~50 | 3-7 days | 2-3 | Lightning AI |

**Risk assessment by bus factor:**

- **Low risk (bus factor 5+):** torchtune, TRL, PEFT, DeepSpeed. Corporate teams with multiple active maintainers.
- **Medium risk (bus factor 3-4):** axolotl, Megatron-LM. Active communities but dependent on a small core team.
- **Higher risk (bus factor 1-2):** unsloth, LLaMA-Factory. High-quality projects, but dependent on one or two individuals. Consider your exit strategy if the maintainer steps away.

**The practical implication:** If you build a production pipeline on a framework, you are betting on that framework's continued maintenance. For production systems with multi-year lifetimes, prefer frameworks with corporate backing (torchtune, TRL) or plan to maintain a fork.

## Cross-references

- Method taxonomy (what each framework supports): [M0](../02-methods/00-taxonomy.md)
- Framework decision tree (detailed): `docs/03-frameworks/13-framework-decision-tree.md`
- Hardware tiers: `docs/06-infrastructure/00-hardware-tiers.md`
- Individual framework chapters: `docs/03-frameworks/01-axolotl.md` through `docs/03-frameworks/12-accelerate.md`

## Citations

[HU-2021], [DETTMERS-2023], [RAFAILOV-2023], [SHAO-2024-GRPO], [DAO-2022-FLASH], [RAJBHANDARI-2020-ZERO], [ZHAO-2023-FSDP], [RASLEY-2020-DEEPSPEED]

---
Last reviewed: 2026-05-20.
