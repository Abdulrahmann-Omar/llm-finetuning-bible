---
status: drafted
last_reviewed: 2026-05-20
tier: T2
id: M5
---

# ORPO (Odds Ratio Preference Optimization)

**Estimated reading time:** 5 minutes

## TL;DR

ORPO combines SFT and preference alignment into a single training step. It adds an odds-ratio-based penalty to the standard SFT loss that penalizes generating rejected responses. The result: no separate SFT stage needed, no reference model needed, and comparable alignment quality to two-stage SFT→DPO. Use ORPO when you want to skip the SFT step and have preference data with both chosen and rejected responses.

## Mechanism

Standard DPO requires an SFT model as the reference. ORPO eliminates this by computing two losses simultaneously:

1. **SFT loss:** Standard cross-entropy on the chosen response (teaches the model to generate good responses)
2. **Odds ratio penalty:** log(odds(chosen) / odds(rejected)) — pushes the model to assign higher likelihood to chosen over rejected

Combined loss: L = L_SFT + lambda × L_OR

The odds ratio is computed as:

odds(y|x) = P(y|x) / (1 - P(y|x))

where P(y|x) is the average token probability of response y given prompt x.

## Code example

```python
from trl import ORPOTrainer, ORPOConfig

trainer = ORPOTrainer(
    model=model,
    args=ORPOConfig(
        output_dir="output",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=5e-5,
        beta=0.1,  # Weight of odds ratio loss
        bf16=True,
        max_length=1024,
        max_prompt_length=512,
    ),
    train_dataset=preference_dataset,  # needs chosen/rejected columns
    peft_config=peft_config,
)
trainer.train()
```

## ORPO vs DPO

| Aspect | DPO | ORPO |
|--------|-----|------|
| Requires SFT first | Yes | No (combined) |
| Reference model | Yes (SFT model) | No |
| Training stages | 2 (SFT → DPO) | 1 |
| Memory | 2 models in memory | 1 model |
| Total training time | SFT time + DPO time | ~1.5x single SFT |
| Quality | Baseline | Comparable [HONG-2024-ORPO] |
| Hyperparameter sensitivity | beta tuning | beta + lambda tuning |

## When to use ORPO

- **Use ORPO when:** You want single-stage alignment, memory is constrained (no reference model), or you want to reduce total pipeline complexity.
- **Use DPO when:** You already have an SFT model, need more control over the alignment stage, or prefer the better-studied DPO optimization landscape.
