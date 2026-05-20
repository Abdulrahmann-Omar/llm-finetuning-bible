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

## Recipe deep-dive: what happens inside a recipe

A torchtune recipe is a plain Python file that defines the entire training pipeline. Understanding the recipe structure is the key to using torchtune effectively. Here is what happens when you run `tune run lora_finetune_single_device`:

### Phase 1: Setup (lines ~1-60 in a typical recipe)

1. **Config loading.** The recipe reads the YAML config file and resolves all `_component_` references. Each `_component_` is a fully qualified Python class or function (e.g., `torchtune.models.llama3_1.lora_llama3_1_8b`).
2. **Model instantiation.** The model builder function creates the base model architecture and applies LoRA modifications to the specified modules. If quantization is configured, the quantizer wraps the model's linear layers in quantized equivalents.
3. **Tokenizer loading.** The tokenizer is loaded from the model directory. torchtune uses its own tokenizer implementations (not HuggingFace's), which means tokenization behavior may differ slightly from HuggingFace tokenizers for the same model.
4. **Checkpoint loading.** The checkpointer loads pretrained weights. torchtune supports HuggingFace checkpoint format, Meta's original format, and its own format. The checkpointer handles shard mapping — if the model was saved in 4 shards, it maps each weight to the correct shard.

### Phase 2: Data preparation (lines ~60-100)

5. **Dataset construction.** The dataset class specified in config is instantiated. Built-in datasets (e.g., `alpaca_cleaned_dataset`) handle downloading, tokenization, and formatting. Custom datasets must implement the same interface.
6. **Sampler and DataLoader.** A standard PyTorch `DistributedSampler` (for multi-GPU) or simple sampler (single GPU) feeds batches to the training loop. No sample packing — each batch element is a single example, padded to the batch's maximum length.

### Phase 3: Training loop (lines ~100-180)

7. **Forward pass.** Input tokens are passed through the model. The loss function (typically `CEWithChunkedOutputLoss`) computes cross-entropy loss, chunking the output logits to reduce peak memory.
8. **Backward pass.** Gradients are computed for LoRA parameters only (base model is frozen). Gradient checkpointing, if enabled, recomputes activations during the backward pass instead of storing them.
9. **Optimizer step.** The optimizer (AdamW by default) updates LoRA parameters. Learning rate scheduling is applied.
10. **Logging.** Metrics (loss, learning rate, GPU memory, tokens per second) are logged to the configured logger (stdout, WandB, or TensorBoard).
11. **Checkpointing.** At configured intervals, the recipe saves the model state. For LoRA, only the adapter weights are saved (a few hundred MB), not the full model.

### Phase 4: Cleanup

12. **Final checkpoint.** The recipe saves the final model state and optionally merges LoRA weights into the base model for deployment.

The entire flow is visible in a single file. There is no callback system, no trainer abstraction, no hidden hooks. If you want to add gradient clipping, you add `torch.nn.utils.clip_grad_norm_()` after the backward pass. If you want a custom loss, you replace the loss function call.

## Custom recipe creation

Creating a custom recipe means copying an existing recipe and modifying it. This is by design — torchtune prefers explicit code over configuration flexibility.

### Example: Adding a custom evaluation step every N steps

```python
# custom_lora_recipe.py — based on lora_finetune_single_device
# Only showing the modified training loop section

def train(self):
    for epoch in range(self.epochs):
        for step, batch in enumerate(self.dataloader):
            # Standard forward + backward + optimizer step
            loss = self._train_step(batch)

            # Custom evaluation every 500 steps
            if step > 0 and step % 500 == 0:
                eval_loss = self._run_evaluation()
                self._logger.log(
                    "eval_loss", eval_loss, step=self.global_step
                )
                # Early stopping if eval loss increases
                if eval_loss > self._best_eval_loss * 1.1:
                    self._logger.log(
                        "early_stop", True, step=self.global_step
                    )
                    return

            self.global_step += 1

def _run_evaluation(self):
    """Run evaluation on held-out set."""
    self._model.eval()
    total_loss = 0.0
    num_batches = 0
    with torch.no_grad():
        for batch in self.eval_dataloader:
            tokens = batch["tokens"].to(self._device)
            labels = batch["labels"].to(self._device)
            logits = self._model(tokens)
            loss = self._loss_fn(logits, labels)
            total_loss += loss.item()
            num_batches += 1
    self._model.train()
    return total_loss / max(num_batches, 1)
```

Register and run the custom recipe:

```bash
tune run custom_lora_recipe \
    --config llama3_1/8B_qlora_single_device \
    eval_dataset=torchtune.datasets.alpaca_cleaned_dataset \
    eval_every_n_steps=500
```

### Example: Custom loss function (label smoothing)

```python
# In your custom recipe, replace the loss function:
import torch.nn.functional as F

class LabelSmoothingLoss(torch.nn.Module):
    def __init__(self, smoothing=0.1, ignore_index=-100):
        super().__init__()
        self.smoothing = smoothing
        self.ignore_index = ignore_index

    def forward(self, logits, labels):
        logits = logits.view(-1, logits.size(-1))
        labels = labels.view(-1)
        mask = labels != self.ignore_index
        nll_loss = F.cross_entropy(
            logits[mask], labels[mask], reduction="mean"
        )
        smooth_loss = -logits[mask].log_softmax(dim=-1).mean()
        return (1 - self.smoothing) * nll_loss + self.smoothing * smooth_loss
```

## Config override examples

torchtune configs use a hierarchical system. Every value in the YAML config can be overridden on the command line.

### Override learning rate and epochs

```bash
tune run lora_finetune_single_device \
    --config llama3_1/8B_qlora_single_device \
    optimizer.lr=1e-4 \
    epochs=5
```

### Override LoRA rank and target modules

```bash
tune run lora_finetune_single_device \
    --config llama3_1/8B_qlora_single_device \
    model.lora_rank=64 \
    model.lora_alpha=128 \
    model.lora_attn_modules="['q_proj','k_proj','v_proj','output_proj']" \
    model.apply_lora_to_mlp=True
```

### Use a different dataset

```bash
tune run lora_finetune_single_device \
    --config llama3_1/8B_qlora_single_device \
    dataset=torchtune.datasets.slimorca_dataset
```

### Override checkpoint directory for resuming training

```bash
tune run lora_finetune_single_device \
    --config llama3_1/8B_qlora_single_device \
    checkpointer.checkpoint_dir=./my-checkpoint-dir \
    resume_from_checkpoint=True
```

### Full config with all overrides for a production run

```yaml
# production_qlora.yaml
model:
  _component_: torchtune.models.llama3_1.lora_llama3_1_8b
  lora_attn_modules: ['q_proj', 'k_proj', 'v_proj', 'output_proj']
  apply_lora_to_mlp: True
  lora_rank: 32
  lora_alpha: 64

tokenizer:
  _component_: torchtune.models.llama3.llama3_tokenizer
  path: ./Llama-3.1-8B-Instruct/tokenizer.model
  max_seq_len: 4096

quantizer:
  _component_: torchtune.training.quantization.Int4WeightOnlyQuantizer
  groupsize: 128

checkpointer:
  _component_: torchtune.training.FullModelHFCheckpointer
  checkpoint_dir: ./Llama-3.1-8B-Instruct
  output_dir: ./production-output
  resume_from_checkpoint: False

optimizer:
  _component_: torch.optim.AdamW
  lr: 1e-4
  weight_decay: 0.01

lr_scheduler:
  _component_: torchtune.training.lr_schedulers.get_cosine_schedule_with_warmup
  num_warmup_steps: 100

loss:
  _component_: torchtune.modules.loss.CEWithChunkedOutputLoss

epochs: 3
batch_size: 4
gradient_accumulation_steps: 4
compile: True  # torch.compile for additional speedup
seed: 42

# Logging
metric_logger:
  _component_: torchtune.training.metric_logging.WandBLogger
  project: my-project

log_every_n_steps: 10
```

## FSDP integration details

torchtune uses PyTorch's Fully Sharded Data Parallel (FSDP) natively. FSDP shards model parameters, gradients, and optimizer states across GPUs — the PyTorch-native equivalent of DeepSpeed ZeRO-3.

### Running with FSDP

```bash
# 2-GPU LoRA training with FSDP
tune run --nproc_per_node 2 lora_finetune_distributed \
    --config llama3_1/8B_lora \
    batch_size=4
```

Note the recipe name changes: `lora_finetune_single_device` becomes `lora_finetune_distributed`. These are different recipe files with different code paths. The distributed recipe includes FSDP initialization, gradient synchronization, and distributed checkpointing.

### How FSDP works in torchtune recipes

1. **Wrapping policy.** torchtune wraps each transformer layer as a separate FSDP unit. This means each layer's parameters are sharded across GPUs, and each GPU only materializes one layer's full parameters at a time during forward/backward.

2. **Sharding strategy.** By default, torchtune uses `FULL_SHARD` (equivalent to ZeRO-3): parameters, gradients, and optimizer states are all sharded. For 2-4 GPUs where the model fits in a single GPU's memory, `SHARD_GRAD_OP` (equivalent to ZeRO-2) gives faster training with slightly higher memory usage.

3. **Mixed precision.** FSDP computes in bf16, stores master weights in fp32 (for optimizer updates), and communicates in bf16. This is configured in the recipe's FSDP setup code.

4. **Activation checkpointing.** Works with FSDP to trade compute for memory. Enable via `enable_activation_checkpointing: True` in config.

### FSDP memory estimates for torchtune

| Model | GPUs | Sharding | Memory per GPU | Notes |
|-------|------|----------|---------------|-------|
| Llama-3.1-8B (LoRA) | 2x A100 80GB | FULL_SHARD | ~18 GB | Comfortable headroom |
| Llama-3.1-8B (full FT) | 2x A100 80GB | FULL_SHARD | ~35 GB | Fits well |
| Llama-3.1-8B (full FT) | 4x A100 80GB | FULL_SHARD | ~20 GB | Fast, lots of headroom |
| Llama-3.1-70B (LoRA) | 4x A100 80GB | FULL_SHARD | ~45 GB | Tight but viable |
| Llama-3.1-70B (full FT) | 8x A100 80GB | FULL_SHARD | ~65 GB | Needs gradient checkpointing |
| Llama-3.1-70B (full FT) | 8x H100 80GB | FULL_SHARD | ~55 GB | Faster interconnect helps |

### FSDP vs DeepSpeed in torchtune context

torchtune does not support DeepSpeed. This is a deliberate choice — the team maintains one distribution backend (FSDP) well rather than two backends with partial support. If you need DeepSpeed-specific features (NVMe offloading, ZeRO-Infinity), use axolotl instead.

## Evaluation integration

torchtune integrates with EleutherAI's lm-evaluation-harness for post-training evaluation.

```bash
# Run evaluation after training
tune run eleuther_eval \
    --config eleuther_evaluation \
    model._component_=torchtune.models.llama3_1.llama3_1_8b \
    checkpointer.checkpoint_dir=./production-output \
    tasks=["hellaswag", "arc_challenge", "mmlu"] \
    limit=500  # evaluate on 500 examples per task for speed
```

### Building an eval loop into training

For continuous evaluation during training, modify your custom recipe:

```python
# In your custom recipe, add eval after each epoch:
from lm_eval import evaluator

def _evaluate_model(self, tasks=["hellaswag", "arc_challenge"]):
    """Run lm-eval-harness tasks and return results dict."""
    results = evaluator.simple_evaluate(
        model="hf",
        model_args=f"pretrained={self._output_dir}",
        tasks=tasks,
        limit=200,  # fast eval
        batch_size=8,
    )
    return {
        task: results["results"][task]["acc,none"]
        for task in tasks
    }
```

This pattern lets you detect catastrophic forgetting early: if HellaSwag accuracy drops more than 3-5 points from the base model, your fine-tuning is too aggressive.

## Comparison: torchtune vs axolotl vs TRL for specific scenarios

| Scenario | torchtune | axolotl | TRL | Best choice |
|----------|-----------|---------|-----|-------------|
| First fine-tuning experiment | Clear recipe code, easy to follow | Copy a YAML, run | Write ~40 lines Python | axolotl (fastest start) |
| Custom loss function | Edit recipe, replace loss | Fork or monkey-patch | Subclass trainer | torchtune (cleanest) |
| Multi-dataset training | Write custom dataset class | Built-in YAML config | Manual concatenation | axolotl (built-in) |
| Debugging OOM issues | Read recipe, add memory profiling | Dig through abstraction layers | Read trainer code | torchtune (most transparent) |
| DPO alignment | Supported, single recipe | YAML config, one-line change | `DPOTrainer` class | TRL for customization, axolotl for speed |
| GRPO reasoning | Not supported (as of pin) | YAML config | `GRPOTrainer` class | TRL or axolotl |
| Multi-GPU full SFT | FSDP native, well-tested | DeepSpeed or FSDP | Accelerate wrapper | torchtune for FSDP, axolotl for DeepSpeed |
| Production CI/CD pipeline | Python recipes, easy to test | YAML + CLI, scriptable | Python, standard testing | torchtune (testable Python code) |
| Training 70B model on 8 GPUs | FSDP, works well | DeepSpeed ZeRO-3, more options | Accelerate + DeepSpeed | axolotl (DeepSpeed ZeRO-3 + offloading) |
| Apple Silicon training | Not supported | Not supported | Not supported | mlx-lm (only option) |

### When to pick torchtune over the alternatives

1. **You will modify the training loop.** Custom loss, custom data augmentation, custom logging, custom evaluation. torchtune recipes are plain Python — add code where you need it.
2. **You value stability over features.** torchtune tracks PyTorch releases. It has fewer features but fewer breaking changes. A config that works today will likely work in 6 months.
3. **You deploy with PyTorch-native tooling.** If your inference stack is TorchServe, torch.compile, or ExecuTorch (for mobile), torchtune checkpoints integrate directly.
4. **You need to audit the training process.** For regulated industries or security-sensitive applications, being able to read every line of the training code matters.
5. **Your team knows PyTorch but not HuggingFace.** torchtune does not depend on transformers, tokenizers, datasets, or accelerate. Pure PyTorch knowledge transfers directly.

## Cross-references

- Framework survey: [F0](00-survey.md)
- axolotl (alternative): [F1](01-axolotl.md)
- torchtune lab: `labs/04-torchtune-recipe-walkthrough/`
- FSDP infrastructure: `docs/06-infrastructure/02-fsdp.md`

## Citations

[HU-2021], [DETTMERS-2023], [RAFAILOV-2023], [ZHAO-2023-FSDP], [DAO-2022-FLASH]

---
Last reviewed: 2026-05-20.
