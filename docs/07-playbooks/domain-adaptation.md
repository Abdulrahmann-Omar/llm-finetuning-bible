---
status: drafted
last_reviewed: 2026-05-20
tier: T2
id: P1
---

# Domain Adaptation Playbook

**Estimated reading time:** 7 minutes

## TL;DR

Domain adaptation takes a general-purpose LLM and specializes it for a specific field (legal, medical, financial, code). The standard pipeline is: continued pretraining on domain text → SFT on domain instructions → optional DPO on domain preferences. This playbook covers each stage with concrete decisions.

## Decision tree

```
Do you need domain-specific KNOWLEDGE or domain-specific BEHAVIOR?

Knowledge (facts, terminology, jargon):
  → Continued pretraining on domain text (full FT or LoRA)
  → Then SFT on domain instructions

Behavior (style, format, reasoning patterns):
  → SFT on domain instructions (skip continued pretraining)
  → Optional DPO for preference alignment
```

## Stage 1: Continued pretraining (optional)

When the model lacks domain knowledge (e.g., it doesn't know legal precedents or medical terminology):

```python
# Continued pretraining = next-token prediction on domain text
from trl import SFTTrainer, SFTConfig

trainer = SFTTrainer(
    model=model,
    args=SFTConfig(
        output_dir="output",
        num_train_epochs=1,
        learning_rate=2e-5,   # Lower than SFT (1/10th)
        max_seq_length=4096,  # Longer for documents
        packing=True,
    ),
    train_dataset=domain_text,  # Plain text, no instruction format
    peft_config=lora_config,    # Or full FT if hardware allows
)
```

**Key decisions:**
- Data volume: need 100M+ tokens of domain text for measurable knowledge gain
- Learning rate: 2e-5 to 5e-5 (lower than SFT to avoid forgetting)
- Mix in 10-20% general data to prevent forgetting

## Stage 2: Domain SFT

Fine-tune on instruction-response pairs specific to your domain:

```python
# Domain SFT dataset format
{"messages": [
    {"role": "user", "content": "Summarize the key holding in Miranda v. Arizona"},
    {"role": "assistant", "content": "In Miranda v. Arizona (1966), the Supreme Court held that..."}
]}
```

**Data collection strategies:**
1. Convert domain documents into Q&A pairs using a teacher model
2. Have domain experts write 100-500 gold examples
3. Augment with Evol-Instruct for diversity
4. Target: 5k-20k domain-specific examples

## Stage 3: Domain DPO (optional)

If you need the model to prefer domain-appropriate responses:

```python
# Preference pair: domain-expert style vs generic style
{"prompt": "Explain the statute of limitations for medical malpractice",
 "chosen": "In most US jurisdictions, the statute of limitations for medical malpractice is 2-3 years from discovery of injury. The 'discovery rule' tolls...",
 "rejected": "The statute of limitations varies by state and type of claim. Generally speaking, you should consult a lawyer for specific advice..."}
```

## Evaluation for domain models

Standard benchmarks (MMLU, IFEval) measure general capability. For domain models, add:

1. **Domain-specific eval set.** 100-500 questions from the target domain with known answers. This is your primary metric.
2. **MMLU alignment tax.** Run MMLU to verify general knowledge retention. Accept ≤5% drop.
3. **Expert evaluation.** Have 2-3 domain experts rate 50 outputs on accuracy, completeness, and terminology correctness.

## Common failure modes

| Failure | Symptom | Fix |
|---------|---------|-----|
| Catastrophic forgetting | MMLU drops >5%, loses general capabilities | Mix in 10-20% general data, lower learning rate |
| Hallucinated domain facts | Confidently states wrong domain information | More continued pretraining data, RAG instead of memorization |
| Style mismatch | Correct content but wrong tone for domain | Add DPO stage with domain-appropriate preferences |
| Overfitting | Perfect on training examples, poor on new queries | More data, regularization (LoRA dropout), fewer epochs |
