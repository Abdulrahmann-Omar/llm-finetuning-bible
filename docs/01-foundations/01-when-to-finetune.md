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

## RAG vs Fine-Tuning: a deeper comparison

The RAG-vs-fine-tuning question deserves more granularity than a binary decision. Many production systems use both together.

### Where RAG wins outright

- **Frequently changing data.** Product catalogs, documentation, legal filings. RAG indexes can be updated in minutes. Re-training a model takes hours to days.
- **Attribution requirements.** When the user needs to see the source document, RAG provides it natively. Fine-tuned models produce text without provenance.
- **Long-tail knowledge.** If your knowledge base has 500,000 articles and the user might ask about any of them, no fine-tuning run can encode all of those facts into parameters. Retrieval scales to arbitrary corpus sizes.
- **Multi-tenant knowledge.** Each customer has different documents. RAG lets you swap indexes per tenant. Fine-tuning per tenant is cost-prohibitive.

### Where fine-tuning wins outright

- **Behavior change.** You need the model to respond in a specific tone, follow a multi-step protocol, or structure outputs in a domain-specific format. RAG can retrieve relevant content, but it does not change how the model writes.
- **Latency-sensitive paths.** RAG adds retrieval latency (50-300ms for a vector search, more with re-ranking). A fine-tuned model responds directly without a retrieval step.
- **Offline or edge deployment.** Models deployed on-device or in air-gapped environments cannot call a retrieval service. All knowledge must be in the weights or the prompt.
- **Capability acquisition.** Teaching a model to do chain-of-thought reasoning, produce valid SQL, or generate code in a proprietary DSL. These are not retrieval problems.

### The hybrid pattern: RAG + fine-tuning

The most effective production systems combine both:

1. Fine-tune the model to follow the output format, tone, and reasoning style.
2. Use RAG to inject current facts, user-specific data, and context.
3. The fine-tuned model processes retrieved context more effectively than a base model with a long prompt, because it already knows the output conventions.

Example: a customer support agent. Fine-tuning teaches the model the company's response protocol, escalation language, and ticket formatting. RAG retrieves the customer's account details, recent interactions, and relevant knowledge base articles. Neither alone solves the problem.

### Decision matrix: prompting vs RAG vs fine-tuning

| Dimension | Prompting | RAG | Fine-Tuning | RAG + Fine-Tuning |
|-----------|-----------|-----|-------------|-------------------|
| Setup time | Minutes | 1-3 days | 3-7 days | 1-2 weeks |
| Data requirement | 0-10 examples | Document corpus | 1k-50k labeled pairs | Both |
| Knowledge freshness | Frozen at training | Real-time | Frozen at training | Real-time |
| Behavioral change | Weak | None | Strong | Strong |
| Per-request latency | Base | +50-300ms | Base | +50-300ms |
| Per-request cost | High (long prompts) | Medium (retrieval + LLM) | Low (short prompts) | Medium |
| Maintenance burden | Low | Index pipeline | Model versioning | Both |

## Cost-benefit calculations with real numbers

Abstract cost comparisons are less useful than concrete examples. Here are three scenarios with approximate numbers (2025-2026 cloud pricing).

### Scenario 1: Customer support classifier (7B model, QLoRA)

**Task:** Route incoming tickets to one of 12 categories. Current accuracy with few-shot prompting: 78%. Target: 90%.

| Cost component | Prompting baseline | QLoRA fine-tune |
|---------------|-------------------|-----------------|
| Training compute | $0 | ~$8 (1x A100 for 2 hours) |
| Data labeling (5,000 examples) | $0 | ~$1,500 (at $0.30/label) |
| Engineering time (setup, eval) | 4 hours | 20 hours |
| Per-request inference cost | $0.0012 (2,000 token prompt) | $0.0003 (200 token prompt) |
| Monthly cost at 100k requests | $120 | $30 |
| Break-even point | - | ~2.5 months |

The fine-tuned model pays for itself in about 10 weeks through reduced prompt length. The accuracy gain from 78% to 91% is the real value, but even on cost alone, fine-tuning wins at scale.

### Scenario 2: Legal document summarizer (70B model, full SFT)

**Task:** Summarize legal contracts in a specific house style. Few-shot prompting produces acceptable output but inconsistent formatting.

| Cost component | Prompting + RAG | Full SFT |
|---------------|----------------|----------|
| Training compute | $0 | ~$2,400 (8x A100 for 12 hours) |
| Data creation (20,000 summaries) | $0 | ~$40,000 (lawyer review) |
| Engineering time | 40 hours | 120 hours |
| Per-request inference cost | $0.008 | $0.008 |
| Monthly cost at 10k requests | $80 | $80 |
| Total year-one cost | $960 + eng time | $43,360 + eng time |

Here, fine-tuning is expensive and only justified if the formatting consistency has direct business value (e.g., regulatory compliance). For most teams, prompting with few-shot examples and structured output constraints is the better choice.

### Scenario 3: Code generation distillation (7B model, LoRA, distilling from 70B)

**Task:** Distill a 70B model's code generation ability into a 7B model for self-hosted deployment.

| Cost component | Serving 70B directly | LoRA-distilled 7B |
|---------------|---------------------|-------------------|
| Training compute | $0 | ~$50 (1x A100 for 6 hours, generating + training) |
| Data generation (50k samples from 70B) | $0 | ~$200 (API calls to 70B) |
| Inference hardware | 2x A100 ($5.60/hr) | 1x RTX 4090 ($0.40/hr) |
| Monthly serving cost (24/7) | $4,032 | $288 |
| Quality retention | 100% (baseline) | ~88-92% on target tasks |
| Break-even point | - | ~1 week |

Distillation is one of the highest-ROI fine-tuning patterns. The 14x inference cost reduction pays for training within days.

## Latency vs quality tradeoffs

Fine-tuning decisions often come down to a three-way tension between latency, quality, and cost. Here is how different approaches stack on real-world latency budgets.

### Latency budget: <100ms (real-time autocomplete, inline suggestions)

At this budget, you cannot afford RAG retrieval or long prompts. Options:

- **Small fine-tuned model (1B-3B).** Fine-tune a small model on your specific task. Inference on a single GPU completes in 20-50ms for short outputs.
- **Speculative decoding with fine-tuned draft model.** Fine-tune the small draft model on domain data so its acceptance rate by the larger verifier model increases from ~40% to ~70%, cutting latency nearly in half.

### Latency budget: 100-500ms (chatbots, search, API responses)

This is the sweet spot for most production applications.

- **Fine-tuned 7B-13B model.** Direct inference without retrieval. Latency is dominated by generation length, not model size.
- **RAG + base model.** Retrieval adds 50-150ms. Acceptable if the model's base capabilities suffice.
- **Fine-tuned model + RAG.** The full pipeline. Fine-tuning reduces prompt length (fewer examples needed), which partially offsets retrieval latency.

### Latency budget: >1s (batch processing, email generation, report writing)

Latency is not a constraint. Optimize for quality and cost.

- **Large model with RAG.** Use a 70B model with retrieval for maximum quality.
- **Multi-stage pipeline.** First generate with a fine-tuned model, then validate with a separate model or rule engine.
- **Ensemble.** Run multiple fine-tuned models and select the best output.

### Latency comparison table

| Approach | Time to First Token (7B, A100) | Full Response (200 tokens) | Notes |
|----------|-------------------------------|---------------------------|-------|
| Base model, no prompt | ~15ms | ~300ms | Fastest possible |
| Base model, 2k token prompt | ~40ms | ~340ms | Prompt processing dominates TTFT |
| Fine-tuned model, 200 token prompt | ~18ms | ~305ms | Short prompt, same generation speed |
| RAG + base model, 2k context | ~90-190ms | ~390-490ms | Retrieval adds 50-150ms |
| RAG + fine-tuned model, 500 context | ~70-170ms | ~320-470ms | Shorter context due to fine-tuning |

## Case studies

### Case study 1: Reducing GPT-4 dependence at a fintech startup

**Situation.** A fintech company used GPT-4 to generate compliance reports. Monthly API cost: $12,000. Latency: 3-8 seconds per report. Privacy concern: customer financial data sent to third-party API.

**Approach.** Collected 15,000 report pairs (input data, GPT-4 output). Fine-tuned Llama-3.1-8B with QLoRA on this distillation dataset. Training cost: $12 on a single A100. Deployed on two RTX 4090s in-house.

**Result.** Report quality scored 87% match with GPT-4 outputs on human evaluation. Latency dropped to 1.2 seconds. Monthly serving cost: $600 (GPU amortization + electricity). Customer data never left company infrastructure. ROI: positive within 5 weeks.

### Case study 2: Teaching a model a proprietary query language

**Situation.** A database company needed a model that could translate natural language to their proprietary query language (not SQL, not in any training data). Prompting with grammar specifications and 20 examples in the prompt achieved 42% correctness.

**Approach.** Generated 8,000 (natural language, query) pairs using a combination of template expansion and human writing. Fine-tuned Qwen-2.5-7B with LoRA (r=32) targeting all linear layers. Two-stage: SFT on the pairs, then GRPO using query execution correctness as the reward signal.

**Result.** Correctness jumped to 79% after SFT and 86% after GRPO. The GRPO stage was critical — it taught the model to self-correct syntax errors through chain-of-thought. Total training cost: $35. Ongoing maintenance: re-train monthly with new query patterns.

### Case study 3: When fine-tuning was the wrong choice

**Situation.** An e-commerce company fine-tuned a 7B model on product descriptions to answer customer questions about products. Training data: 50,000 product pages.

**Result.** The model learned the style of product descriptions perfectly but hallucinated product specifications. It would confidently state incorrect prices, dimensions, and compatibility information. The fine-tuning taught format, not facts.

**Correct approach.** RAG with a product database. The model retrieves the actual product page and generates answers grounded in retrieved text. Hallucination rate dropped from 23% to 4% after switching to RAG.

## Cross-references

- Method taxonomy: [M0](../02-methods/00-taxonomy.md)
- Anti-patterns: `docs/01-foundations/07-anti-patterns.md`
- Prompting vs RAG vs FT comparison: `docs/01-foundations/02-prompting-vs-rag-vs-finetune.md`
- Getting started playbook: `docs/07-playbooks/getting-started.md`

## Citations

[ZHOU-2023-LIMA], [QI-2023], [TUNSTALL-2023-ZEPHYR], [SHAO-2024-GRPO], [BIDERMAN-2024], [HU-2021], [DETTMERS-2023], [RAFAILOV-2023]

---
Last reviewed: 2026-05-20.
