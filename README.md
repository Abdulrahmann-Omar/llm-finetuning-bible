---
status: stub
last_reviewed: 2026-05-20
tier: T1
---

# LLM Fine-Tuning Bible

The peer-grade reference on LLM fine-tuning: methods, frameworks, datasets, evaluations, infrastructure, and open problems.

> **Status:** Phase 0 — scaffold and CI tooling. Content begins at Phase 1.

## What this is

A single repository covering every method, framework, dataset, and evaluation practice a Staff ML Engineer needs to fine-tune large language models in production. Every claim is cited. Every benchmark number has a reproducibility receipt. Every framework chapter pins a specific commit.

## What this is not

- A tutorial for beginners (start with Karpathy's nanoGPT or HuggingFace NLP Course)
- A model zoo (see HuggingFace Hub)
- A paper list (see the bibliography for that)

## Repository structure

```
docs/
  00-charter/          Truthfulness rules, compute honesty, dataset licensing
  01-foundations/      When to fine-tune, prompting vs RAG vs FT, glossary
  02-methods/          PEFT, alignment, reasoning, safety, quantization, multimodal
  03-frameworks/       Axolotl, torchtune, llama-factory, unsloth, trl, DeepSpeed, ...
  04-data/             Data charter, synthetic data, corpora catalogue
  05-evaluation/       Benchmark chapters, contamination treatment, eval pitfalls
  06-infrastructure/   Hardware tiers, cloud providers, cost tracking
  07-playbooks/        End-to-end recipes: getting started through production
  08-open-weights/     Model catalogue with decision tree
  09-open-problems/    Catastrophic forgetting, eval contamination, RL stability
  99-bibliography/     references.bib, paper annotations, reading paths
labs/                  Reproducible labs with committed run logs
tools/                 8 CI checker tools enforcing the charter
runs/                  Committed manifests + logs for reproducibility receipts
```

## Hardware tiers

| Tier | Hardware | Typical use |
|------|----------|------------|
| T0 | Laptop CPU / Apple Silicon <=16GB | Data prep, mlx-lm 1-3B |
| T1 | 1x consumer GPU (RTX 4090 / Colab T4) | QLoRA 7-8B, DPO 7B |
| T2 | 1x A100/H100 40-80GB | Full FT 7-8B, LoRA 30-70B |
| T3 | 4x A100/H100 80GB | Full FT 30-70B |
| T4 | 8x H100 80GB+ | Full FT 70B+, pretraining |

## License

Apache-2.0. See [LICENSE](LICENSE).
