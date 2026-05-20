---
status: polished
last_reviewed: 2026-05-20
verified_citations: 8/8
tier: T1
id: W1
---

# When to Fine-Tune (and When Not To)

**Estimated reading time:** 14 minutes

## TL;DR

Fine-tuning is one of four adaptation strategies: prompting, RAG, fine-tuning, and pretraining from scratch. Most tasks that seem to need fine-tuning actually need better prompting or RAG. Fine-tuning is the right choice when you need to change the model's behavior, style, or capabilities in ways that can't be achieved through prompting alone, and you have enough data to teach that change reliably.

## The decision tree

```mermaid
graph TD
    START[Need to adapt an LLM] --> Q1{Can you solve it with<br/>a better prompt?}
    Q1 -->|Yes| PROMPT[Use prompting.<br/>Cost: $0. Time: minutes.]
    Q1 -->|Not sure| TRY_PROMPT[Try 5 prompt variations first.<br/>If none work, continue.]
    Q1 -->|No| Q2{Do you need the model to<br/>use external knowledge?}
    Q2 -->|Yes| Q3{Is the knowledge<br/>mostly static?}
    Q3 -->|Yes, static| RAG[Use RAG.<br/>Fine-tuning won't help<br/>with factual recall.]
    Q3 -->|No, evolving| RAG2[Use RAG with<br/>updatable index.]
    Q2 -->|No| Q4{What do you need to change?}
    Q4 -->|Output format / style| Q5{Can a system prompt<br/>enforce the format?}
    Q5 -->|Yes| PROMPT2[Use prompting with<br/>structured output constraints.]
    Q5 -->|No, complex format| SFT[Fine-tune with SFT.<br/>10k-50k examples.]
    Q4 -->|Behavior / capabilities| Q6{How different from<br/>base model behavior?}
    Q6 -->|Minor adjustment| LORA[LoRA / QLoRA.<br/>1k-10k examples.]
    Q6 -->|Major behavioral shift| Q7{Do you have preference data?}
    Q7 -->|Yes, paired| DPO_PATH[SFT then DPO.]
    Q7 -->|No| Q8{Verifiable task?<br/>Math, code, etc.}
    Q8 -->|Yes| GRPO_PATH[SFT then GRPO.]
    Q8 -->|No| FULL_SFT[Full SFT or<br/>high-rank LoRA.]
    Q4 -->|Domain knowledge injection| Q9{How much domain text?}
    Q9 -->|< 1M tokens| SFT2[SFT on domain Q&A pairs.]
    Q9 -->|> 1M tokens| CPT[Continued pretraining<br/>then SFT.]
    TRY_PROMPT --> Q2
```

## When fine-tuning is NOT the answer

### Anti-pattern 1: Fine-tuning for factual updates

**Symptom:** "Our model doesn't know about our product released last month."

**Why fine-tuning fails:** Fine-tuning teaches behavior, not facts. A model fine-tuned on product documentation will learn the format of product descriptions, but won't reliably recall specific facts. Retrieval (RAG) is the correct tool for factual grounding.

**Exception:** If the "fact" is really a behavioral pattern (e.g., "always mention our product name in the specific format TM-2000X"), that's a style change, and fine-tuning can help.

### Anti-pattern 2: Fine-tuning for simple format transforms

**Symptom:** "I need the model to output JSON with specific fields."

**Why fine-tuning is overkill:** Modern models (Llama 3.1+, Qwen 2.5+, Gemma 2+) follow structured output constraints reliably with prompting alone. Constrained decoding (via outlines or vLLM structured output) guarantees valid JSON with zero training.

**When fine-tuning IS needed:** When the format is complex (multi-level nested structures with conditional fields) AND the model consistently fails with prompting AND constrained decoding is too slow for your latency budget.

### Anti-pattern 3: Fine-tuning things solvable with few-shot prompting

**Symptom:** "I need the model to classify sentiment / extract entities / translate."

**Test:** Create 5-10 examples in the prompt. If accuracy exceeds your threshold, you're done. Fine-tuning on 1,000 examples might gain you 2-5 points, but costs engineering time, compute, and ongoing model maintenance.

**When fine-tuning IS needed:** When latency matters (few-shot prompts are long and slow), when you need to serve at scale (shorter prompts = lower cost per request), or when the task requires capabilities the model doesn't have at all.

### Anti-pattern 4: Fine-tuning to fix hallucination

**Symptom:** "The model makes things up. Let's fine-tune it to be more accurate."

**Why fine-tuning makes it worse:** SFT can reduce hallucination rate on in-distribution prompts but increase it on out-of-distribution prompts. The model learns to be confident about your training data's claims, but doesn't learn to be uncertain about other claims. RAG with attribution is the correct approach.

**Exception:** RLHF/DPO with specific "I don't know" preference data can teach refusal behavior, but this is alignment fine-tuning, not SFT.

## When fine-tuning IS the answer

### Signal 1: You need a behavior the base model can't exhibit

The base model can't write in your company's specific technical documentation style, no matter how many examples you put in the prompt. Fine-tuning on 5k-20k examples of your house style teaches the model to produce it by default.

### Signal 2: You need to distill a larger model's capabilities

[TUNSTALL-2023-ZEPHYR] showed that a 7B model fine-tuned on outputs from a 70B model can approach the larger model's quality on specific tasks. This is the distillation use case: trade training compute once for cheaper inference forever.

### Signal 3: You need alignment that prompting can't enforce

The model follows harmful instructions despite system-prompt guardrails. DPO or RLHF fine-tuning on preference data teaches refusal patterns that are more durable than prompt-based safety [QI-2023]. Conversely, if you need to adjust alignment (make the model less cautious for a specific enterprise use case), that's also a fine-tuning task.

### Signal 4: You need reasoning improvement on verifiable tasks

GRPO [SHAO-2024-GRPO] and related methods teach chain-of-thought reasoning through reinforcement learning on tasks where correctness can be verified (math, code, structured extraction). This is a capability improvement that prompting alone can't achieve beyond the model's pretraining ceiling.

### Signal 5: You need to reduce inference cost

A fine-tuned 7B model with LoRA that achieves 90% of GPT-4's quality on your specific task costs 50-100x less per token to serve. The fine-tuning compute is amortized across millions of inference calls.

## The data readiness checklist

Before starting any fine-tuning project:

| Requirement | Why | Minimum |
|-------------|-----|---------|
| Task-specific examples | The model learns from examples, not instructions | 1,000 for LoRA, 10,000 for SFT |
| Quality validation | Low-quality data = low-quality model | Human-reviewed sample of 100+ |
| Evaluation set | You can't measure improvement without a test set | 200+ held-out examples |
| Baseline measurement | Know where you start before you train | Run eval on base model first |
| License clearance | Training on restricted data creates legal liability | Check every source dataset |

## Cost-benefit analysis

| Approach | Setup Time | Compute Cost | Per-Request Cost | Maintenance |
|----------|-----------|--------------|------------------|-------------|
| Prompting | Hours | $0 | Base inference cost | Low |
| RAG | Days | Index building | +retrieval latency | Index updates |
| LoRA/QLoRA | Days | $5-50 (T1 GPU) | Base inference cost | Model versioning |
| Full SFT | Weeks | $50-5,000 (T2-T4) | Base inference cost | Model versioning |
| Continued pretrain | Weeks-months | $5,000+ (T3-T4) | Base inference cost | Full ML ops |

**The 10x rule:** Fine-tuning is worth it when the model will be called >10,000 times on the target task. Below that, prompting or RAG gives better ROI.

## The method selection shortcut

Once you've decided to fine-tune:

| Your situation | Method | Chapter |
|---------------|--------|---------|
| Consumer GPU, instruction-following | QLoRA | [docs/02-methods/peft/02-qlora.md](../02-methods/peft/02-qlora.md) |
| Datacenter GPU, max quality | Full SFT then DPO | [docs/07-playbooks/multi-stage-sft-then-dpo.md](../07-playbooks/multi-stage-sft-then-dpo.md) |
| Math/code improvement | SFT then GRPO | [docs/02-methods/alignment/05-grpo.md](../02-methods/alignment/05-grpo.md) |
| Style/format change | LoRA | [docs/02-methods/peft/01-lora.md](../02-methods/peft/01-lora.md) |
| Preference alignment | DPO | [docs/02-methods/alignment/01-dpo.md](../02-methods/alignment/01-dpo.md) |
| Domain knowledge | Continued pretrain + SFT | [docs/02-methods/full-finetune/03-continued-pretraining.md](../02-methods/full-finetune/03-continued-pretraining.md) |

## What could go wrong

1. **Catastrophic forgetting.** Fine-tuning too aggressively on a narrow dataset erases the model's general capabilities. Mitigation: evaluate the full benchmark stack before and after, not just the target task.
2. **Safety erosion.** Even benign fine-tuning data can degrade safety alignment [QI-2023]. Mitigation: include safety evaluation in every fine-tuning pipeline.
3. **Overfitting on small data.** With <1,000 examples, the model memorizes rather than generalizes. Mitigation: use LoRA with low rank, aggressive regularization, and validate on held-out data.
4. **Data quality amplification.** The model amplifies patterns in the training data, including errors. 5% error rate in data becomes 15% in model outputs. Mitigation: invest in data quality over data quantity [ZHOU-2023-LIMA].

## Cross-references

- Method taxonomy: [M0](../02-methods/00-taxonomy.md)
- Anti-patterns: `docs/01-foundations/07-anti-patterns.md`
- Prompting vs RAG vs FT comparison: `docs/01-foundations/02-prompting-vs-rag-vs-finetune.md`
- Getting started playbook: `docs/07-playbooks/getting-started.md`

## Citations

[ZHOU-2023-LIMA], [QI-2023], [TUNSTALL-2023-ZEPHYR], [SHAO-2024-GRPO], [BIDERMAN-2024], [HU-2021], [DETTMERS-2023], [RAFAILOV-2023]

---
Last reviewed: 2026-05-20.
