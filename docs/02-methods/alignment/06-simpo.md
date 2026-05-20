---
status: drafted
last_reviewed: 2026-05-20
tier: T2
id: M7
---

# SimPO (Simple Preference Optimization)

**Estimated reading time:** 5 minutes

## TL;DR

SimPO simplifies DPO by removing the reference model entirely and using average log-probability as the implicit reward. Instead of computing the reward as the difference between policy and reference log-probabilities (DPO), SimPO uses length-normalized log-probability of the policy alone. This eliminates the reference model from memory and training, while matching or slightly exceeding DPO quality on several benchmarks [MENG-2024-SIMPO].

## Mechanism

DPO reward: r(x,y) = beta × (log pi(y|x) - log pi_ref(y|x))

SimPO reward: r(x,y) = (beta / |y|) × log pi(y|x) - gamma

Key differences:
1. **No reference model** — only the policy's own log-probability matters
2. **Length normalization** — dividing by |y| prevents the model from favoring longer responses
3. **Target reward margin gamma** — a constant that sets the minimum desired margin between chosen and rejected

## Code example

```python
from trl import DPOTrainer, DPOConfig

# SimPO is available as a loss_type in DPOTrainer
trainer = DPOTrainer(
    model=model,
    ref_model=None,  # No reference model needed
    args=DPOConfig(
        output_dir="output",
        loss_type="simpo",  # Activates SimPO loss
        beta=2.0,           # Higher beta than DPO (no reference model to anchor)
        simpo_gamma=0.5,    # Target reward margin
        bf16=True,
        max_length=1024,
        max_prompt_length=512,
    ),
    train_dataset=preference_dataset,
    peft_config=peft_config,
)
trainer.train()
```

## SimPO vs DPO

| Aspect | DPO | SimPO |
|--------|-----|-------|
| Reference model | Required | Not needed |
| Memory (8B model) | ~32GB (policy + ref) | ~16GB (policy only) |
| Length bias | Can favor longer responses | Length-normalized |
| beta range | 0.05 - 0.2 typical | 1.0 - 5.0 typical |
| Quality | Baseline | Comparable to slightly better |
| Stability | Stable | Slightly less stable (no KL anchor) |

## When to use SimPO

- **Use SimPO when:** Memory is tight (saves ~50% by eliminating reference model), or you observe DPO favoring excessively long responses.
- **Use DPO when:** You want the most stable training (reference model acts as an anchor), or you are fine with the memory overhead.
