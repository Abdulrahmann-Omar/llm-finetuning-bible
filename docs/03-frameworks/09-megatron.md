---
status: drafted
last_reviewed: 2026-05-20
tier: T3
id: F9
framework_commit_pinned: <!-- UNVERIFIED: pin during Phase 6 verification -->
framework_pin_date: 2026-05-20
---

# Megatron-LM

**Estimated reading time:** 6 minutes

## TL;DR

Megatron-LM is NVIDIA's framework for training LLMs at massive scale using tensor parallelism, pipeline parallelism, and data parallelism simultaneously (3D parallelism). It is built for pretraining, not fine-tuning. Use Megatron-LM only when you are doing continued pretraining on hundreds of GPUs or need tensor-parallel inference. For fine-tuning, use other frameworks that use DeepSpeed or FSDP.

## When Megatron-LM makes sense

| Scenario | Use Megatron? | Better alternative |
|----------|---------------|-------------------|
| Pretraining from scratch on 64+ GPUs | **Yes** | None at this scale |
| Continued pretraining on 8+ GPUs | **Maybe** | DeepSpeed ZeRO-3 is simpler |
| LoRA/QLoRA fine-tuning | **No** | axolotl, TRL, unsloth |
| DPO/GRPO alignment | **No** | TRL, axolotl |
| Single GPU | **No** | Any other framework |

## 3D parallelism

Megatron-LM's core contribution is combining three parallelism strategies:

1. **Tensor Parallelism (TP):** Splits individual weight matrices across GPUs within a node. Requires NVLink bandwidth. Typically TP=4 or TP=8 within a node.

2. **Pipeline Parallelism (PP):** Splits model layers across GPU groups. GPU 0-3 run layers 0-15, GPU 4-7 run layers 16-31. Introduces pipeline bubbles but reduces communication volume.

3. **Data Parallelism (DP):** Replicates the (TP×PP) model group across nodes. Standard gradient all-reduce across replicas.

```
Node 0 [TP=4]: GPU 0-3 → Layers 0-15    ┐
Node 1 [TP=4]: GPU 4-7 → Layers 16-31   ┘ PP=2

Node 2 [TP=4]: GPU 8-11 → Layers 0-15   ┐
Node 3 [TP=4]: GPU 12-15 → Layers 16-31 ┘ PP=2, DP=2
```

## Integration with fine-tuning

Megatron-LM does support SFT through its `megatron.core.finetuning` module, but the setup complexity is significant:

1. Convert model to Megatron checkpoint format
2. Configure TP/PP/DP degrees
3. Write a custom training script using Megatron's training loop
4. Convert back to HF format for deployment

For most fine-tuning use cases, this overhead is not justified. The exception is continued pretraining of 70B+ models where you already have Megatron infrastructure.

## NeMo Framework

NVIDIA's NeMo Framework wraps Megatron-LM with a higher-level API:

```python
from nemo.collections.llm import finetune, SFTConfig

finetune(
    model=nemo_model,
    data=sft_dataset,
    config=SFTConfig(
        tensor_parallel_size=4,
        pipeline_parallel_size=2,
    ),
)
```

NeMo adds LoRA support, SFT/DPO trainers, and checkpoint conversion utilities on top of Megatron-LM. If you must use NVIDIA's stack for fine-tuning, use NeMo rather than raw Megatron-LM.

## Key limitations for fine-tuning

1. **No QLoRA support.** Megatron-LM's tensor-parallel weight sharding is incompatible with bitsandbytes 4-bit quantization.
2. **Checkpoint conversion required.** Models must be converted to Megatron format and back. This adds complexity and disk usage.
3. **Pipeline bubble overhead.** PP introduces idle time (bubbles) that reduces efficiency for small batch sizes typical in fine-tuning.
4. **Overkill for adapters.** LoRA adapters are small enough that ZeRO-2 or FSDP can handle them without tensor parallelism.
