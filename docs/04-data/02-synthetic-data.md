---
status: drafted
last_reviewed: 2026-05-20
tier: T2
id: D2
---

# Synthetic Data Generation

**Estimated reading time:** 7 minutes

## TL;DR

Synthetic data generation uses a stronger model (teacher) to create training data for a weaker model (student). This is the dominant approach for creating instruction-following datasets when human annotation is too expensive. The key risks are: model collapse from self-reinforcing errors, license restrictions from teacher model ToS, and quality degradation without careful filtering.

## Generation approaches

### 1. Self-Instruct pipeline

Generate instructions, then generate responses [WANG-2023-SELF-INSTRUCT]:

1. Start with a small seed set of instructions (50-200 examples)
2. Prompt the teacher model to generate new instructions inspired by seeds
3. Filter for diversity (remove near-duplicates of existing instructions)
4. Generate responses for each instruction
5. Filter for quality (length, format, coherence)

### 2. Evol-Instruct (WizardLM approach)

Start with simple instructions and evolve them to be more complex:

1. Take a base instruction: "Write a sorting function"
2. Evolve: "Write a sorting function that handles nested objects, supports custom comparators, and is stable"
3. Generate response for the evolved instruction
4. This creates a natural curriculum from easy to hard

### 3. LLM-as-Judge for preferences

Use a strong model to generate preference pairs for DPO:

1. Collect prompts from production or existing datasets
2. Generate multiple responses with different models or temperatures
3. Use GPT-4/Claude as judge to rank responses
4. Create chosen/rejected pairs from rankings

## Quality control pipeline

```
Raw generations → Length filter → Dedup → Quality score → Format check → Final dataset
    1000          → 950          → 820  → 700           → 680          → 680 examples
```

**Essential filters:**

| Filter | What it catches | Implementation |
|--------|----------------|----------------|
| Length filter | Empty, truncated, or excessively long responses | Min 50 tokens, max 4096 tokens |
| Dedup | Repeated or near-identical responses | MinHash (Jaccard > 0.8) or exact match |
| Quality score | Incoherent, off-topic, or low-effort responses | Teacher model scoring or heuristic rules |
| Format check | Missing structure, broken code, HTML artifacts | Regex validation for expected format |
| Refusal filter | "As an AI language model..." refusals | String matching for common refusal patterns |

## Risks and mitigations

### Model collapse

If you train on synthetic data from model A, then use the fine-tuned model as a new teacher, quality degrades with each generation. After 3-4 iterations, outputs become repetitive and generic.

**Mitigation:** Always use the original strong teacher for generation. Never use your own fine-tuned model as the teacher unless you have a separate quality verification step.

### License restrictions

Many teacher models have ToS that restrict using their outputs for training:

| Teacher | Can you train on outputs? |
|---------|--------------------------|
| GPT-4/GPT-4o | No (OpenAI ToS prohibits training competitors) |
| Claude | Check current Anthropic usage policy |
| Llama 3.1 405B | Yes (Meta's license allows this) |
| Mixtral/Mistral | Yes (Apache-2.0) |
| Qwen-2.5-72B | Yes (Apache-2.0) |

**Safe path:** Use open-weight models with permissive licenses as teachers.

### Diversity collapse

Synthetic data tends to be less diverse than human data. The teacher model has preferred styles and vocabulary that get amplified.

**Mitigation:** Vary temperature (0.5-1.0), use different system prompts, sample from multiple teacher models, and explicitly prompt for diverse response styles.

## Practical recipe

For a 10k SFT dataset:

1. Collect 200 seed instructions covering your target domain
2. Use Evol-Instruct to expand to 2000 diverse instructions
3. Generate 5 responses per instruction at temperature 0.7
4. Score all responses with a judge model
5. Keep the top-1 response per instruction
6. Dedup and quality-filter to ~1500-1800 examples
7. Supplement with 8k examples from open datasets (UltraChat, SlimOrca)
8. Final dataset: 10k examples with ~18% synthetic domain-specific data
