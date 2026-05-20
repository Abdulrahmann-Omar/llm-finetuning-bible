---
status: drafted
last_reviewed: 2026-05-20
tier: T2
id: M6
---

# KTO (Kahneman-Tversky Optimization)

**Estimated reading time:** 5 minutes

## TL;DR

KTO aligns LLMs using only binary feedback (thumbs up/down) rather than paired preferences (A is better than B). This is significant because binary feedback is far cheaper to collect than pairwise comparisons. KTO uses Kahneman and Tversky's prospect theory to weight losses asymmetrically — losses from bad outputs are penalized more heavily than gains from good outputs, matching how humans evaluate outcomes. Use KTO when you have binary quality labels but not paired preferences.

## Key insight: unpaired preferences

DPO requires paired data: for each prompt, you need both a chosen and a rejected response. KTO only needs:

| Prompt | Response | Label |
|--------|----------|-------|
| "Explain LoRA" | "LoRA is a method..." | good |
| "Write a poem" | "Here is a bad poem..." | bad |

No pairing required. Each example stands alone with a binary label. This makes data collection much simpler — you can use thumbs up/down from production logs directly.

## Code example

```python
from trl import KTOTrainer, KTOConfig

# Dataset format: prompt, completion, label (True=good, False=bad)
trainer = KTOTrainer(
    model=model,
    args=KTOConfig(
        output_dir="output",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        learning_rate=5e-5,
        beta=0.1,
        desirable_weight=1.0,    # Weight for "good" examples
        undesirable_weight=1.0,  # Weight for "bad" examples
        bf16=True,
        max_length=1024,
        max_prompt_length=512,
    ),
    train_dataset=binary_feedback_dataset,
    peft_config=peft_config,
)
trainer.train()
```

## KTO vs DPO

| Aspect | DPO | KTO |
|--------|-----|-----|
| Data format | Paired (chosen + rejected) | Unpaired (response + binary label) |
| Data collection cost | High (need comparisons) | Low (thumbs up/down) |
| Quality (with paired data) | Slightly better | Comparable [ETHAYARAJH-2024] |
| Quality (with unpaired data) | Cannot use | Only option |
| Reference model | Required | Required |
| Implementation complexity | Simple | Simple |

## When to use KTO

- **Use KTO when:** You have binary feedback (production thumbs up/down, quality labels) but not paired preferences. Your data collection pipeline produces quality scores per response rather than comparisons.
- **Use DPO when:** You have paired preference data or can generate it (e.g., from a reward model or LLM-as-judge).
