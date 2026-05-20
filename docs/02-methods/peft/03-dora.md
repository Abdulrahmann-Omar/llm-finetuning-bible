---
status: drafted
last_reviewed: 2026-05-20
tier: T2
id: M3
---

# DoRA (Weight-Decomposed Low-Rank Adaptation)

**Estimated reading time:** 6 minutes

## TL;DR

DoRA decomposes pretrained weights into magnitude and direction components, then applies LoRA only to the direction. This preserves the weight norm distribution of the pretrained model while adapting its direction. DoRA consistently matches or slightly outperforms LoRA at the same rank with minimal overhead (~0.5% more parameters). Use DoRA as a drop-in LoRA replacement when you want marginal quality improvement without changing your training setup.

## Mechanism

Standard LoRA approximates the weight update as W' = W + BA, where B and A are low-rank matrices. DoRA instead decomposes:

W = m × (V / ||V||)

where m is the magnitude (scalar per output dimension) and V/||V|| is the direction (unit vector). DoRA then applies LoRA only to V:

W' = m' × ((V + BA) / ||V + BA||)

The magnitude m' is a learnable vector (one scalar per output neuron). The direction V + BA uses standard LoRA.

**Why this helps:** Full fine-tuning changes both magnitude and direction of weights. LoRA can only approximate combined changes through BA. By separating magnitude (learned directly) from direction (learned via LoRA), DoRA more closely matches the update patterns of full fine-tuning [LIU-2024-DORA].

## Code example

```python
from peft import LoraConfig, get_peft_model

# DoRA is enabled by a single flag in LoraConfig
config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    use_dora=True,  # This is the only change from standard LoRA
    task_type="CAUSAL_LM",
)

model = get_peft_model(base_model, config)
model.print_trainable_parameters()
# trainable params: ~42.5M (vs ~42M for LoRA — magnitude vectors add ~0.5%)
```

## DoRA vs LoRA comparison

| Aspect | LoRA | DoRA |
|--------|------|------|
| Trainable parameters | r × (d_in + d_out) per layer | Same + d_out magnitude per layer |
| Parameter overhead | ~0.5% of base | ~0.52% of base |
| Training speed | Baseline | ~5% slower (magnitude normalization) |
| Quality (commonsense) | Baseline | +0.5-1.5% average [LIU-2024-DORA] |
| Quality (instruction following) | Baseline | +0.5-1.0% average |
| Merging into base | Standard | Requires magnitude merge step |
| Framework support | All | PEFT ≥0.10 |

## When to use DoRA over LoRA

- **Use DoRA when:** You want marginally better quality and can accept 5% slower training. Quality-sensitive applications where every fraction of a percent matters.
- **Stick with LoRA when:** Training speed matters more than marginal quality. Your rank is already high (r≥64), where the quality gap narrows. You need compatibility with older PEFT versions.

## Common issues

| Issue | Cause | Fix |
|-------|-------|-----|
| `use_dora not recognized` | PEFT version too old | Upgrade to PEFT ≥0.10 |
| Slightly slower training | Magnitude normalization step | Expected — ~5% overhead is normal |
| Merge issues | Magnitude vectors need special handling | Use PEFT's `merge_and_unload()` which handles DoRA correctly |
