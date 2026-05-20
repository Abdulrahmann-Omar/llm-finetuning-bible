---
status: drafted
last_reviewed: 2026-05-20
tier: T1
id: F6
framework_commit_pinned: <!-- UNVERIFIED: pin during Phase 6 verification -->
framework_pin_date: 2026-05-20
---

# PEFT (Parameter-Efficient Fine-Tuning)

**Estimated reading time:** 8 minutes

## TL;DR

PEFT is not a trainer — it is the adapter library that every other framework uses internally. It implements LoRA, QLoRA, DoRA, IA3, prefix tuning, and other adapter methods as drop-in wrappers around any Hugging Face model. You interact with PEFT directly when configuring adapters, but the actual training loop comes from TRL, axolotl, or your own code.

## Role in the stack

```
Training frameworks: TRL, axolotl, torchtune, LLaMA-Factory
                          │
                    ┌─────▼─────┐
                    │    PEFT    │  ← adapter creation, merge, save/load
                    └─────┬─────┘
                          │
              ┌───────────▼───────────┐
              │     transformers      │  ← base model loading
              └───────────────────────┘
```

PEFT wraps a model's linear layers with adapter modules. The base model weights are frozen; only adapter parameters receive gradients. After training, adapters can be merged back into the base weights or kept separate for multi-adapter serving.

## Supported methods

| Method | Parameter overhead | Memory savings | Quality | Use case |
|--------|-------------------|----------------|---------|----------|
| LoRA | r × (d_in + d_out) per layer | ~60-80% vs full FT | Near full-FT | Default choice |
| QLoRA | Same as LoRA + 4-bit base | ~75-90% vs full FT | Slight degradation | Consumer GPU |
| DoRA | LoRA + magnitude vector | ~60-80% vs full FT | Slightly better than LoRA | When LoRA plateaus |
| IA3 | 3 vectors per layer | ~95% vs full FT | Lower than LoRA | Extreme parameter budget |
| Prefix Tuning | Virtual tokens prepended | ~95% vs full FT | Task-dependent | Classification tasks |
| Prompt Tuning | Soft prompt embeddings | ~99% vs full FT | Lowest | Simple tasks only |

## Core API

### Creating an adapter

```python
from peft import LoraConfig, get_peft_model, TaskType

config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(base_model, config)
model.print_trainable_parameters()
# trainable params: 41,943,040 || all params: 8,072,204,288 || trainable%: 0.52%
```

### Saving and loading

```python
# Save adapter only (~80MB for r=16 on 8B model)
model.save_pretrained("adapter_dir")

# Load adapter onto base model
from peft import PeftModel
model = PeftModel.from_pretrained(base_model, "adapter_dir")
```

### Merging into base weights

```python
# Merge adapter into base model (for deployment)
merged_model = model.merge_and_unload()
merged_model.save_pretrained("merged_dir")
```

After merging, the model behaves like a standard transformers model with no adapter overhead. This is the standard path for deploying LoRA models with vLLM or TGI.

### Multiple adapters

```python
model.load_adapter("adapter_a", adapter_name="task_a")
model.load_adapter("adapter_b", adapter_name="task_b")

# Switch between adapters at inference time
model.set_adapter("task_a")
output_a = model.generate(...)

model.set_adapter("task_b")
output_b = model.generate(...)
```

Multi-adapter serving is PEFT's unique capability. vLLM and LoRAX use this for serving multiple fine-tuned variants from a single base model in VRAM.

## Target module selection

Which modules to apply LoRA to matters more than rank for quality:

| Target set | Trainable params (8B, r=16) | Quality | Recommendation |
|-----------|---------------------------|---------|----------------|
| `q_proj, v_proj` only | ~10M | Baseline | Not recommended (legacy default) |
| All attention | ~20M | Better | Minimum viable |
| Attention + MLP | ~42M | Best | **Recommended default** |
| All linear | ~42M | Same as above | Equivalent for most architectures |

The original LoRA paper targeted only `q_proj` and `v_proj`. Subsequent work [lora-2021, qlora-2023] showed that targeting all attention projections plus MLP layers (gate, up, down) consistently improves quality with minimal additional cost.

## Quantization integration

PEFT + bitsandbytes enables QLoRA:

```python
from transformers import BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

base_model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb_config, device_map="auto"
)
# Then apply PEFT as normal — adapters train in bf16 on frozen 4-bit base
model = get_peft_model(base_model, lora_config)
```

**Double quantization** (`bnb_4bit_use_double_quant=True`) quantizes the quantization constants themselves, saving an additional ~0.4GB on a 7B model. Always enable it.

## Common issues

| Issue | Cause | Fix |
|-------|-------|-----|
| `ValueError: target modules not found` | Module names don't match model architecture | Run `model.named_modules()` to find correct names |
| Adapter not saving correctly | Called `model.save_pretrained` instead of PEFT save | Use `model.save_pretrained()` on the PeftModel, not the base |
| Quality degradation after merge | Numerical precision loss during merge | Merge in float32: `model.merge_and_unload(progressbar=True)` in fp32 |
| OOM with multiple adapters | Each adapter adds VRAM | Use adapter offloading or reduce loaded adapter count |

## PEFT vs manual LoRA

You could implement LoRA manually (inject `nn.Linear` wrappers). PEFT's value is:

1. **Standardized save/load format** — every framework reads PEFT adapters
2. **Merge/unmerge** — toggle adapters without reloading the model
3. **Multi-adapter** — swap adapters at runtime
4. **Integration** — TRL, axolotl, and vLLM all expect PEFT format
