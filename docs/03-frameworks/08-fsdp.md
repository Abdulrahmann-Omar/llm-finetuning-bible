---
status: drafted
last_reviewed: 2026-05-20
tier: T2
id: F8
framework_commit_pinned: <!-- UNVERIFIED: pin during Phase 6 verification -->
framework_pin_date: 2026-05-20
---

# FSDP (Fully Sharded Data Parallel)

**Estimated reading time:** 7 minutes

## TL;DR

FSDP is PyTorch's native model-sharding strategy, equivalent to DeepSpeed ZeRO-3. It shards model parameters, gradients, and optimizer states across GPUs with no external dependencies. Use FSDP when you want to stay within the PyTorch ecosystem and avoid DeepSpeed's separate config system. torchtune uses FSDP exclusively; axolotl and HF Trainer support both.

## Sharding strategies

| Strategy | Equivalent | What is sharded | When to use |
|----------|-----------|----------------|-------------|
| `NO_SHARD` | DDP | Nothing | Model fits in one GPU |
| `SHARD_GRAD_OP` | ZeRO-2 | Gradients + optimizer | Default choice |
| `FULL_SHARD` | ZeRO-3 | Everything | Model weights exceed per-GPU VRAM |
| `HYBRID_SHARD` | ZeRO++ | Full shard within node, replicate across | Multi-node with fast intra-node interconnect |

`HYBRID_SHARD` is the recommended default for multi-node training. It avoids cross-node all-gather for parameters (the most bandwidth-intensive operation) while still sharding within a node.

## FSDP with Hugging Face Trainer

```python
from transformers import TrainingArguments

args = TrainingArguments(
    output_dir="output",
    fsdp="full_shard auto_wrap",
    fsdp_config={
        "fsdp_transformer_layer_cls_to_wrap": "LlamaDecoderLayer",
        "activation_checkpointing": True,
    },
    bf16=True,
    per_device_train_batch_size=2,
)
```

Launch:

```bash
torchrun --nproc_per_node=4 train.py
```

## FSDP with torchtune

torchtune uses FSDP natively in its distributed recipes:

```bash
tune run --nproc_per_node 4 full_finetune_distributed \
    --config llama3_1/8B_full
```

The recipe handles FSDP wrapping, activation checkpointing, and mixed precision configuration internally.

## FSDP + QLoRA

FSDP with QLoRA requires careful configuration. The base model is in 4-bit (not shardable in the standard way), while LoRA parameters are in bf16:

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision

# Only shard the trainable (LoRA) parameters
fsdp_config = {
    "fsdp_transformer_layer_cls_to_wrap": "LlamaDecoderLayer",
    "fsdp_backward_prefetch": "backward_pre",
}
```

This is an active area of development. As of 2026, the recommended approach is: use FSDP for full fine-tuning or LoRA (16-bit base), and use DeepSpeed ZeRO-2 for QLoRA multi-GPU.

## Activation checkpointing

FSDP's activation checkpointing is separate from `gradient_checkpointing` in transformers:

```python
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing,
    checkpoint_wrapper,
)

apply_activation_checkpointing(
    model,
    checkpoint_wrapper_fn=checkpoint_wrapper,
    auto_wrap_policy=transformer_auto_wrap_policy,
)
```

This recomputes activations during the backward pass, trading ~30% speed for ~60% memory reduction.

## Common issues

| Issue | Cause | Fix |
|-------|-------|-----|
| `RuntimeError: FSDP does not support` | Attempting to wrap quantized modules | Use `use_orig_params=True` or switch to DeepSpeed for QLoRA |
| Slow training with FULL_SHARD | All-gather overhead | Switch to HYBRID_SHARD or SHARD_GRAD_OP |
| Checkpoint saving OOM | FSDP gathers full state to rank 0 | Use `StateDictType.SHARDED_STATE_DICT` |
| Incompatible with PEFT | FSDP wrapping conflicts with adapter injection | Inject adapters after FSDP wrapping, or use `use_orig_params=True` |

## FSDP2 (torch.distributed.fsdp2)

PyTorch 2.4+ introduces FSDP2, a rewrite with per-parameter sharding:

- **Per-parameter sharding** instead of flat-parameter groups
- **Better composability** with torch.compile
- **Simpler API** — no more wrapping policies
- torchtune is migrating to FSDP2 as the default

FSDP2 is the future direction. New projects should evaluate FSDP2 availability in their PyTorch version.
