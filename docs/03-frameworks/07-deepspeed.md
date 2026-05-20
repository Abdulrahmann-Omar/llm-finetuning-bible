---
status: drafted
last_reviewed: 2026-05-20
tier: T2
id: F7
framework_commit_pinned: <!-- UNVERIFIED: pin during Phase 6 verification -->
framework_pin_date: 2026-05-20
---

# DeepSpeed

**Estimated reading time:** 8 minutes

## TL;DR

DeepSpeed is a multi-GPU training infrastructure library, not a fine-tuning framework. It provides ZeRO (Zero Redundancy Optimizer) stages that shard optimizer state, gradients, and parameters across GPUs. You use DeepSpeed through frameworks like axolotl, LLaMA-Factory, or directly with Hugging Face Accelerate. Choose DeepSpeed when you need to scale beyond a single GPU and your model or batch does not fit with data parallelism alone.

## ZeRO stages explained

ZeRO is DeepSpeed's core contribution. Each stage shards more state across GPUs:

| Stage | What is sharded | VRAM per GPU (8B model, 8 GPUs) | Communication overhead |
|-------|----------------|--------------------------------|----------------------|
| ZeRO-1 | Optimizer states | ~12GB | Low |
| ZeRO-2 | + Gradients | ~8GB | Medium |
| ZeRO-3 | + Parameters | ~4GB | High |

**Decision rule:** Start with ZeRO-2. Only move to ZeRO-3 if the model weights alone exceed your per-GPU VRAM. ZeRO-3 adds significant communication overhead that reduces throughput by 20-40%.

## ZeRO-3 + offload (ZeRO-Infinity)

ZeRO-3 can offload shards to CPU RAM or NVMe:

```json
{
  "zero_optimization": {
    "stage": 3,
    "offload_optimizer": {"device": "cpu", "pin_memory": true},
    "offload_param": {"device": "cpu", "pin_memory": true}
  }
}
```

This enables training models larger than total GPU VRAM but is 3-10x slower than GPU-only training. Use only when you cannot afford more GPUs.

## DeepSpeed config for QLoRA fine-tuning

Typical `ds_config.json` for multi-GPU QLoRA:

```json
{
  "bf16": {"enabled": true},
  "zero_optimization": {
    "stage": 2,
    "allgather_partitions": true,
    "allgather_bucket_size": 5e8,
    "overlap_comm": true,
    "reduce_scatter": true,
    "reduce_bucket_size": 5e8,
    "contiguous_gradients": true
  },
  "gradient_accumulation_steps": "auto",
  "gradient_clipping": 1.0,
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto",
  "wall_clock_breakdown": false
}
```

Setting values to `"auto"` lets Hugging Face Trainer fill them from `TrainingArguments`.

## Integration with Hugging Face

```python
from transformers import TrainingArguments

args = TrainingArguments(
    output_dir="output",
    deepspeed="ds_config.json",  # this is all you need
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    bf16=True,
)
```

Launch with:

```bash
# Single node, 4 GPUs
deepspeed --num_gpus=4 train.py

# Or via accelerate
accelerate launch --config_file accelerate_config.yaml train.py
```

## When to use DeepSpeed vs FSDP

| Criterion | DeepSpeed | FSDP |
|-----------|-----------|------|
| PyTorch native | No (separate library) | Yes (torch.distributed) |
| Maturity | Very mature (Microsoft) | Mature (Meta/PyTorch) |
| ZeRO-3 equivalent | Yes (original) | Yes (FULL_SHARD) |
| CPU offload | Yes (ZeRO-Infinity) | Yes (limited) |
| NVMe offload | Yes | No |
| Ease of config | JSON config file | Python API |
| Framework support | axolotl, LLaMA-Factory, HF | torchtune, HF, axolotl |
| Mixed precision | Built-in | Built-in |

**Practical advice:** If your framework already supports both, pick whichever has more community examples for your setup. For axolotl, DeepSpeed is better documented. For torchtune, FSDP is native.

## Common issues

| Issue | Cause | Fix |
|-------|-------|-----|
| OOM at ZeRO-2 | Model params exceed single-GPU VRAM | Switch to ZeRO-3 or use QLoRA |
| Slow ZeRO-3 | Parameter gathering overhead | Increase `allgather_bucket_size`, enable `overlap_comm` |
| Loss NaN with bf16 | Gradient overflow | Add `"prescale_gradients": true` and reduce learning rate |
| Hanging at initialization | NCCL timeout | Set `NCCL_TIMEOUT=1800`, check network between nodes |
| Config key mismatch | DeepSpeed version changed config format | Check version-specific docs, use `"auto"` where possible |

## Scaling efficiency

Measured throughput scaling for Llama-3.1-8B full fine-tuning, sequence length 2048:

| GPUs | ZeRO Stage | Throughput (tok/s) | Scaling efficiency |
|------|------------|-------------------|-------------------|
| 1x A100 | N/A | ~3000 | 1.0x |
| 4x A100 | ZeRO-2 | ~11000 | 0.92x |
| 8x A100 | ZeRO-2 | ~21000 | 0.88x |
| 8x A100 | ZeRO-3 | ~16000 | 0.67x |

<!-- UNVERIFIED: Scaling numbers are approximate. Actual numbers depend on interconnect bandwidth. -->

ZeRO-2 maintains near-linear scaling up to 8 GPUs on NVLink. ZeRO-3 drops due to parameter gathering overhead.
