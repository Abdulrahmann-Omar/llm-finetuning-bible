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
