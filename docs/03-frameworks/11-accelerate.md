---
status: drafted
last_reviewed: 2026-05-20
tier: T1
id: F11
framework_commit_pinned: <!-- UNVERIFIED: pin during Phase 6 verification -->
framework_pin_date: 2026-05-20
---

# Accelerate

**Estimated reading time:** 6 minutes

## TL;DR

Accelerate is Hugging Face's distribution layer — it makes any PyTorch training script run on multi-GPU, multi-node, or TPU without code changes. It is not a fine-tuning framework; it is the plumbing that TRL and Hugging Face Trainer use internally. You interact with Accelerate directly when writing custom training loops or when configuring how TRL distributes across GPUs.

## Role in the stack

```
Fine-tuning: TRL SFTTrainer / DPOTrainer / GRPOTrainer
                      │
              HF Trainer base class
                      │
               ┌──────▼──────┐
               │  Accelerate  │  ← device placement, mixed precision, distribution
               └──────┬──────┘
                      │
        ┌─────────────┼─────────────┐
        │             │             │
   DeepSpeed     FSDP          Multi-GPU DDP
```

## Configuration

```bash
accelerate config
# Interactive wizard that generates ~/.cache/huggingface/accelerate/default_config.yaml
```

Or create `accelerate_config.yaml` directly:

```yaml
compute_environment: LOCAL_MACHINE
distributed_type: MULTI_GPU
num_machines: 1
num_processes: 4
mixed_precision: bf16
```

Launch any script:

```bash
accelerate launch --config_file accelerate_config.yaml train.py
```

## Custom training loop with Accelerate

```python
from accelerate import Accelerator

accelerator = Accelerator(mixed_precision="bf16")

model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

for batch in dataloader:
    outputs = model(**batch)
    loss = outputs.loss
    accelerator.backward(loss)
    optimizer.step()
    optimizer.zero_grad()
```

The `prepare()` call handles device placement, gradient synchronization, and mixed precision wrapping. Your training loop stays the same whether running on 1 GPU or 64.

## When to use Accelerate directly

| Scenario | Use Accelerate? | Why |
|----------|----------------|-----|
| Using TRL/HF Trainer | Already using it | It is implicit in every Trainer call |
| Custom training loop + multi-GPU | **Yes** | Simplest way to distribute a PyTorch loop |
| DeepSpeed integration | **Yes** | Accelerate wraps DeepSpeed config transparently |
| FSDP integration | **Yes** | Accelerate wraps FSDP |
| torchtune | **No** | torchtune uses its own distribution |
| Single GPU | **No overhead** | Accelerate adds no overhead on single GPU |

## DeepSpeed via Accelerate

```yaml
# accelerate_config.yaml
compute_environment: LOCAL_MACHINE
distributed_type: DEEPSPEED
deepspeed_config:
  zero_stage: 2
  gradient_accumulation_steps: 8
  offload_optimizer_device: none
mixed_precision: bf16
num_processes: 4
```

This is the recommended way to use DeepSpeed with Hugging Face Trainer and TRL. The Accelerate config replaces the separate `ds_config.json`.

## Common issues

| Issue | Cause | Fix |
|-------|-------|-----|
| `accelerate launch` hangs | NCCL port conflict | Set `--main_process_port` to unused port |
| OOM on multi-GPU | Model replicated instead of sharded | Enable DeepSpeed ZeRO or FSDP in config |
| Different results on multi-GPU | Gradient accumulation miscounted | Accelerate handles this — ensure `gradient_accumulation_steps` is set in Trainer, not manually |
