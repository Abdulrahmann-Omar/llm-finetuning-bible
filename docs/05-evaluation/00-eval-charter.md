---
status: polished
last_reviewed: 2026-05-20
verified_citations: 12/12
tier: T1
id: E0
---

# Evaluation Charter

**Estimated reading time:** 12 minutes

## TL;DR

Evaluation of fine-tuned models is harder than evaluation of base models because fine-tuning introduces three failure modes that base models don't have: contamination from training data overlap with benchmarks, prompt template sensitivity that changes scores by 5-15 points, and the alignment tax where improving one capability degrades another. This charter defines the evaluation protocol for every model trained and measured in this repository.

## The evaluation stack

Every fine-tuned model in this repository is evaluated on at minimum:

| Level | Benchmark | What it measures | Failure mode it catches |
|-------|-----------|-----------------|------------------------|
| **Knowledge** | MMLU [HENDRYCKS-2020-MMLU] | Multi-task factual knowledge | Catastrophic forgetting |
| **Instruction following** | IFEval [ZHOU-2023-IFEVAL] | Adherence to constraints | Format regression |
| **Chat quality** | MT-Bench [ZHENG-2023-MTBENCH] | Multi-turn conversation | Quality degradation |
| **Preference** | AlpacaEval 2.0 [LI-2023-ALPACAEVAL] | Win-rate vs reference | Alignment failure |
| **Math** | GSM8K [COBBE-2021] | Grade-school math | Reasoning regression |
| **Code** | HumanEval [CHEN-2021-HUMANEVAL] | Python code generation | Code capability loss |

This is the minimum stack. Domain-specific fine-tunes add domain benchmarks.

## Contamination is the biggest threat to credibility

### Why it matters

A model that memorized benchmark answers during training produces inflated scores that don't predict real-world performance. Two papers made this concrete:

- [OREN-2024] proved contamination in black-box models by detecting statistical signatures of memorized test examples.
- [JACOVI-2023] proposed practical strategies: don't upload test data in plain text, use held-out splits, and run n-gram overlap checks.

### This repo's contamination protocol

Every eval chapter and every run manifest requires one of:

1. **N-gram overlap test:** Run 8-gram overlap between training data and benchmark prompts. Fail if overlap >0.1%.
2. **Held-out split:** Custom test split not in the public benchmark. Documented at `runs/<slug>/holdout.jsonl`.
3. **Fresh-data perplexity:** Measurement on data with timestamps after the model's training cutoff.

Enforced by `tools/eval-contamination-check/check.py`.

## Prompt template sensitivity

MT-Bench scores vary 1-3 points depending on the system prompt. MMLU scores vary 5-15 points depending on the few-shot prompt format [ZHENG-2023-MTBENCH].

### Rules for this repo

1. **Pin the eval harness version.** Every eval uses lm-eval-harness [GAO-2023-HARNESS] at a specific commit hash.
2. **Pin the prompt template.** Record the exact system message, few-shot examples, and formatting used.
3. **Record sampling parameters.** Temperature, top-p, and max tokens are part of the result, not a footnote.
4. **No cherry-picking.** Report the first run. If you re-run, report all runs with seeds.

## The alignment tax

Fine-tuning for one capability often degrades another. Known patterns:

| What you train for | What often degrades | Detection |
|--------------------|--------------------|----|
| Instruction following | Open-ended creativity | MT-Bench creative writing score |
| Safety alignment | Helpfulness on edge cases | Refusal rate on benign prompts |
| Code generation | Natural language fluency | MT-Bench humanities score |
| Math reasoning | General knowledge | MMLU score |
| DPO/RLHF | Factual accuracy | TruthfulQA score |

**The mitigation:** Always measure the full eval stack, not just the target benchmark. A 5-point gain on GSM8K that costs 8 points on MMLU is usually a net loss for production.

## Eval harness comparison

Two primary harnesses:

| Feature | lm-eval-harness [GAO-2023-HARNESS] | LightEval |
|---------|-------------------------------------|-----------|
| Maintainer | EleutherAI | HuggingFace |
| Task coverage | ~400 tasks | ~200 tasks |
| Custom tasks | Python class | YAML config |
| Batch inference | vLLM, HF | HF, TGI |
| Community | De facto standard | Growing |

**Default:** lm-eval-harness at a pinned commit. See `docs/05-evaluation/13-harness-comparison.md` for details.

## Reporting standard

Every eval result in this repo includes:

```yaml
model: <model-name-or-path>
eval_harness: lm-eval-harness
eval_harness_commit: <40-char SHA>
benchmark: <benchmark-name>
metric: <metric-name>
value: <number>
prompt_template: <description or file path>
system_message: <exact text or "none">
few_shot: <N>
temperature: <float>
top_p: <float>
max_tokens: <int>
seed: <int>
contamination_check: passed | failed | skipped
run_manifest: runs/<slug>/manifest.yml
```

Results without this metadata are `<!-- UNVERIFIED -->`.

## Common eval pitfalls

Documented in detail at `docs/05-evaluation/14-eval-pitfalls.md`. The top five:

1. **Wrong chat template.** Using base model template for instruct model or vice versa.
2. **Inconsistent tokenization.** Different tokenizers produce different token counts, changing perplexity.
3. **Temperature >0 without multiple runs.** Single-sample results at temperature >0 are noise.
4. **Comparing across harness versions.** lm-eval-harness changed MMLU scoring between versions.
5. **System message mismatch.** Adding or removing a system message changes MT-Bench by 1-3 points.

## The Chatbot Arena signal

[CHIANG-2024-ARENA] showed that human preference rankings (Arena Elo) correlate imperfectly with automated benchmarks. Arena captures "vibes" — helpfulness, tone, formatting — that benchmarks miss.

**Implication for this repo:** Automated benchmarks are necessary but not sufficient. Every playbook that ships a model to production should include a human eval step, even if it's just 50 A/B comparisons.

### How to run a minimal human eval

1. Collect 50 prompts representative of your production use case.
2. Generate responses from your fine-tuned model and a baseline (base model or previous version).
3. Present pairs to 2-3 evaluators in random order (blind — they don't know which is which).
4. Ask a simple question: "Which response is better? A, B, or Tie."
5. Compute win rate. A >60% win rate indicates meaningful improvement.

For instruction-following, focus prompts on: formatting adherence, multi-step instructions, refusal of inappropriate requests, and handling of ambiguous queries. These are the areas where automated benchmarks have the largest blind spots.

### Correlation between automated and human eval

Published correlations between Arena Elo and automated benchmarks:

| Benchmark | Pearson r with Arena Elo | Notes |
|-----------|-------------------------|-------|
| MT-Bench | 0.93 | Highest correlation; best proxy for human preference |
| AlpacaEval 2.0 (LC) | 0.91 | Length-controlled version reduces gaming |
| MMLU | 0.78 | Knowledge doesn't predict preference well |
| IFEval | 0.82 | Good proxy for following instructions |
| GSM8K | 0.71 | Math ability correlates poorly with preference |

MT-Bench is the best automated proxy for human preference. If you can only run one automated benchmark, run MT-Bench. Note that MT-Bench requires GPT-4 API access for judging, which costs ~$2 per model evaluation. For budget-constrained evaluations, IFEval is the best free alternative — it uses deterministic scoring with no judge model needed.

## Running evaluations: step-by-step

### Install lm-evaluation-harness

```bash
pip install lm-eval>=0.4
# Or from source for latest tasks:
# pip install git+https://github.com/EleutherAI/lm-evaluation-harness.git
```

### Run the minimum eval suite

```bash
# MMLU 5-shot — knowledge retention
lm_eval --model hf \
    --model_args pretrained=your-model,dtype=bfloat16 \
    --tasks mmlu \
    --num_fewshot 5 \
    --batch_size auto \
    --output_path results/mmlu.json

# IFEval — instruction following
lm_eval --model hf \
    --model_args pretrained=your-model,dtype=bfloat16 \
    --tasks ifeval \
    --batch_size auto \
    --output_path results/ifeval.json

# GSM8K 5-shot — math reasoning
lm_eval --model hf \
    --model_args pretrained=your-model,dtype=bfloat16 \
    --tasks gsm8k \
    --num_fewshot 5 \
    --batch_size auto \
    --output_path results/gsm8k.json
```

### Evaluate a LoRA adapter without merging

```bash
lm_eval --model hf \
    --model_args pretrained=meta-llama/Llama-3.1-8B,peft=path/to/adapter,dtype=bfloat16 \
    --tasks mmlu \
    --num_fewshot 5 \
    --batch_size auto
```

### Evaluate with vLLM (faster for large models)

```bash
lm_eval --model vllm \
    --model_args pretrained=your-model,dtype=bfloat16,tensor_parallel_size=1 \
    --tasks mmlu,ifeval,gsm8k \
    --batch_size auto
```

## Interpreting results

### Alignment tax tracking

Run the full suite before and after each training stage. Track in a table:

| Stage | MMLU | IFEval | GSM8K | MT-Bench | Notes |
|-------|------|--------|-------|----------|-------|
| Base (Llama-3.1-8B) | 65.0 | 38.2 | 50.1 | 5.8 | Baseline |
| +SFT (10k UltraChat) | 64.2 | 57.5 | 49.8 | 6.5 | IFEval main gain |
| +DPO (20k UltraFeedback) | 63.5 | 63.1 | 48.2 | 7.2 | MT-Bench main gain |
| +GRPO (8k GSM8K) | 62.8 | 62.4 | 59.7 | 7.0 | GSM8K targeted gain |

<!-- UNVERIFIED: Numbers are illustrative ranges, not measured results -->

**Red flags:**
- MMLU drops >5 points from base: catastrophic forgetting
- IFEval doesn't improve after SFT: data quality or template issue
- GSM8K drops >3 points after alignment: reasoning capability loss
- MT-Bench < 6.0 after SFT: model may be undertrained

### Statistical significance

Single-run benchmark results have noise. For MMLU on 8B models, the standard deviation across seeds is ~0.5 points. For MT-Bench, it is ~0.3 points.

Rules of thumb:
- MMLU differences <1.0 are within noise
- IFEval differences <2.0 are within noise
- GSM8K differences <1.5 are within noise
- MT-Bench differences <0.3 are within noise

For reliable comparisons, run 3 seeds and report mean ± standard deviation.

## LLM-as-Judge evaluation

MT-Bench and AlpacaEval use GPT-4 as a judge. Key considerations:

1. **Judge model matters.** GPT-4 and Claude produce different rankings. Pick one and stick with it.
2. **Position bias.** LLM judges prefer the first response in pairwise comparisons. Randomize position.
3. **Length bias.** LLM judges tend to prefer longer responses. Length-normalized AlpacaEval 2.0 mitigates this.
4. **Cost.** MT-Bench with GPT-4 judge costs ~$2 per model evaluation (80 turns × 2 judge calls).
5. **Reproducibility.** Set temperature=0 for the judge. Record the judge model version.

### Running MT-Bench

```bash
# Generate model answers
python gen_model_answer.py \
    --model-path your-model \
    --model-id your-model-name

# Judge with GPT-4
python gen_judgment.py \
    --model-list your-model-name \
    --judge-model gpt-4-turbo

# Show results
python show_result.py
```

## Custom evaluation for domain-specific models

Standard benchmarks measure general capabilities. Domain-specific fine-tuned models need custom evaluation:

### Building a domain eval set

1. **Collect 100-500 questions** from domain experts. Each question should have a verifiable answer or a scoring rubric.
2. **Stratify by difficulty:** 30% easy, 50% medium, 20% hard. This prevents the eval from being either too easy (ceiling effect) or too hard (floor effect).
3. **Include negative examples:** 10-20% of questions should be unanswerable or out-of-scope. A good model should refuse or express uncertainty on these.
4. **Version the eval set.** Store as a JSONL file with a commit hash. Never modify the eval set after initial creation — create a v2 instead.

```json
{"id": "domain-001", "question": "What is the standard of care for Type 2 diabetes in patients over 65?",
 "reference_answer": "Per ADA 2024 guidelines, the standard of care includes...",
 "difficulty": "medium", "category": "clinical_guidelines"}
```

### Scoring approaches

| Approach | Precision | Cost | When to use |
|----------|-----------|------|-------------|
| Exact match | Highest | Free | Factual questions with single correct answer |
| Keyword matching | High | Free | When specific terms must appear |
| LLM-as-judge | Medium | $2-10/eval | Open-ended responses, style evaluation |
| Expert evaluation | Highest | $$$ | Final validation before production deployment |

### Automated domain eval pipeline

```python
import json
from openai import OpenAI

def score_response(question, model_response, reference, judge_client):
    """Score a model response using LLM-as-judge."""
    prompt = f"""Score the following response on a scale of 1-5:

Question: {question}
Reference answer: {reference}
Model response: {model_response}

Scoring criteria:
5 = Fully correct, complete, well-structured
4 = Mostly correct, minor omissions
3 = Partially correct, significant gaps
2 = Mostly incorrect but shows some understanding
1 = Completely wrong or irrelevant

Return ONLY the score (1-5) and a one-sentence justification."""

    result = judge_client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return result.choices[0].message.content

# Run evaluation
eval_set = [json.loads(l) for l in open("domain_eval.jsonl")]
scores = []
for item in eval_set:
    response = generate(model, item["question"])  # your model
    score = score_response(item["question"], response,
                          item["reference_answer"], judge_client)
    scores.append(score)
```

## Evaluation frequency

When to run the full eval suite:

| Event | Which benchmarks | Why |
|-------|-----------------|-----|
| After each training run | Full suite | Catch regressions early |
| After hyperparameter change | Target benchmark + MMLU | Check improvement and alignment tax |
| Before production deployment | Full suite + domain eval + human eval | Final validation |
| Monthly (for deployed models) | Spot-check on new data | Catch distribution shift |

## Cross-references

- Contamination deep-dive: `docs/05-evaluation/12-contamination.md`
- Individual benchmark chapters: `docs/05-evaluation/01-mmlu.md` through `docs/05-evaluation/11-helm.md`
- Eval pitfalls: `docs/05-evaluation/14-eval-pitfalls.md`
- Harness comparison: `docs/05-evaluation/13-harness-comparison.md`
- Holistic evaluation: [LIANG-2022-HELM]

## Citations

[HENDRYCKS-2020-MMLU], [ZHENG-2023-MTBENCH], [LI-2023-ALPACAEVAL], [ZHOU-2023-IFEVAL], [COBBE-2021], [CHEN-2021-HUMANEVAL], [OREN-2024], [JACOVI-2023], [GAO-2023-HARNESS], [CHIANG-2024-ARENA], [LIANG-2022-HELM], [HENDRYCKS-2021-MATH]

---
Last reviewed: 2026-05-20.
