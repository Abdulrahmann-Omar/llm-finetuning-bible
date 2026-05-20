---
status: drafted
last_reviewed: 2026-05-20
tier: T2
id: E1
---

# Benchmark Guide

**Estimated reading time:** 8 minutes

## TL;DR

No single benchmark captures model quality. Use a suite: MMLU for knowledge retention (alignment tax), IFEval for instruction following, GSM8K for reasoning, and MT-Bench or AlpacaEval for open-ended generation. Always report contamination checks alongside results.

## Recommended evaluation suite

| Benchmark | What it measures | Format | Shots | Time (8B, A100) |
|-----------|-----------------|--------|-------|-----------------|
| MMLU | Broad knowledge (57 subjects) | Multiple choice | 5-shot | ~20 min |
| IFEval | Instruction following precision | Verifiable instructions | 0-shot | ~5 min |
| GSM8K | Math reasoning | Word problems | 5-shot | ~10 min |
| MT-Bench | Open-ended quality | Multi-turn dialogue | 0-shot | ~30 min (needs judge) |
| HumanEval | Code generation | Python functions | 0-shot | ~15 min |

### MMLU [HENDRYCKS-2020-MMLU]

57 academic subjects (STEM, humanities, social sciences, other). Tests knowledge retention — fine-tuning should not significantly degrade MMLU scores. A drop of >3 points suggests catastrophic forgetting.

**Interpreting results:**
- Llama-3.1-8B base: ~65%
- After good SFT: ~63-66% (flat is good)
- After bad SFT: <60% (forgetting)
- After DPO: ~63-66% (slight drop acceptable)

### IFEval

Tests whether the model follows specific formatting instructions (e.g., "respond in exactly 3 paragraphs", "include the word 'elephant'", "write in all caps"). This is the most direct measure of instruction-following improvement from SFT.

**Interpreting results:**
- Base model: ~35-45%
- After SFT: ~55-65% (main improvement target)
- After DPO: ~60-70% (further improvement)

### GSM8K [HENDRYCKS-2021-MATH]

Grade-school math word problems. Tests chain-of-thought reasoning. Sensitive to training on math data — GRPO on GSM8K directly can boost scores by 10-15 points but may not generalize.

**Interpreting results:**
- Llama-3.1-8B base: ~50%
- After SFT on general data: ~48-52% (flat)
- After GRPO on math: ~58-65% (targeted improvement)

### MT-Bench [ZHENG-2023-MTBENCH]

80 multi-turn questions across 8 categories, scored by GPT-4 on a 1-10 scale. The best measure of conversational quality but requires GPT-4 API access for judging.

**Interpreting results:**
- Base instruct model: ~6.0-7.0
- After good SFT: ~6.5-7.5
- After DPO: ~7.0-8.0

## Running evaluations

### lm-evaluation-harness

```bash
# Install
pip install lm-eval

# MMLU 5-shot
lm_eval --model hf \
    --model_args pretrained=your-model,dtype=bfloat16 \
    --tasks mmlu --num_fewshot 5 --batch_size auto

# IFEval
lm_eval --model hf \
    --model_args pretrained=your-model,dtype=bfloat16 \
    --tasks ifeval --batch_size auto

# GSM8K 5-shot
lm_eval --model hf \
    --model_args pretrained=your-model,dtype=bfloat16 \
    --tasks gsm8k --num_fewshot 5 --batch_size auto
```

### Evaluating LoRA adapters without merging

```bash
# Use PEFT model directly
lm_eval --model hf \
    --model_args pretrained=base-model,peft=adapter-path,dtype=bfloat16 \
    --tasks mmlu --num_fewshot 5
```

## Alignment tax

The "alignment tax" is the degradation in benchmark scores caused by alignment training. Track it by running MMLU before and after each training stage:

| Stage | MMLU | IFEval | Alignment tax |
|-------|------|--------|---------------|
| Base | 65% | 40% | - |
| +SFT | 64% | 58% | -1% MMLU |
| +DPO | 63% | 65% | -2% MMLU cumulative |
| +GRPO | 62% | 65% | -3% MMLU cumulative |

A total alignment tax of 3-5% on MMLU is acceptable. More than 5% indicates over-training or poor data quality.

## Reporting standard

Always report:

1. **Exact model version** (commit hash or HF revision)
2. **Evaluation harness version** (lm-eval version + commit)
3. **Number of few-shot examples** (MMLU 5-shot ≠ MMLU 0-shot)
4. **Contamination check results** (see [E12] contamination chapter)
5. **Hardware and inference settings** (dtype, batch size)

## Contamination treatment

All benchmark numbers in this chapter are reference ranges from published evaluations of Llama-3.1-8B. For your own fine-tuned models, verify contamination before reporting:

1. **n-gram overlap:** Run 8-gram overlap between your training data and benchmark prompts. Flag any overlap >0.1%.
2. **Held-out split:** If using a dataset known to overlap with benchmarks (e.g., FLAN contains MMLU-like examples), hold out those subsets.
3. **Fresh-data perplexity:** Compare perplexity on benchmark prompts vs held-out data of similar difficulty. A large gap suggests memorization.

See [E12] for detailed contamination detection methods.
