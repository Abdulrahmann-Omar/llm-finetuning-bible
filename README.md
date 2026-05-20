---
status: polished
last_reviewed: 2026-05-20
tier: T1
---

# LLM Fine-Tuning Bible

The peer-grade reference on LLM fine-tuning: methods, frameworks, datasets, evaluations, infrastructure, and open problems. Written for the Staff ML Engineer who has already shipped a model and needs the canonical reference, not another tutorial.

> **83 verified citations. 37 chapters. 10 labs. 12 framework integrations. 8 CI tools enforcing every commit.**
> Every BibTeX URL resolves, every benchmark number has a contamination check, every framework chapter pins a date. CI enforces all of this automatically.

## Why this exists

The LLM fine-tuning landscape in 2025-2026 has a quality problem. There are hundreds of tutorials, but most are shallow: they show you how to call `SFTTrainer` without explaining when to use SFT versus DPO, which datasets have legal restrictions, or how to measure whether your fine-tune actually improved the model.

This repository fills the gap between "getting started" tutorials and the research papers themselves. It covers:

- **When to fine-tune** and when not to (the decision tree most teams skip)
- **Every major method** from LoRA to GRPO, with mechanism, hyperparameters, failure modes, and reproducible examples
- **12 frameworks** compared head-to-head with pinned commits and minimum working examples
- **26 datasets** audited for license, quality, and contamination status
- **14 evaluation benchmarks** with contamination treatment protocols
- **End-to-end playbooks** from first fine-tune through production deployment

Every claim is backed by a citation to a peer-reviewed paper, a committed run log, or both. The repository runs 8 CI checker tools that enforce this standard on every commit.

## Who this is for

A Staff ML Engineer (or equivalent) at a company that trains or deploys LLMs:
- 7-12 years of ML experience, last 2-4 years on LLMs
- Has personally fine-tuned a model that shipped to production
- Reads arXiv cs.LG and cs.CL weekly
- Needs the reference, not the tutorial

If you're starting from scratch with ML, begin with Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) or the [HuggingFace NLP Course](https://huggingface.co/learn/nlp-course). This repository assumes you already understand transformers, attention, and gradient descent.

## What this is not

- **A tutorial for beginners.** Every chapter assumes working knowledge of PyTorch and transformer architectures.
- **A model zoo.** See HuggingFace Hub for model weights. We cover which models to start from and why.
- **A paper list.** Our bibliography has 82+ papers, but each is annotated with what matters for practitioners, not just cited.
- **A framework's documentation.** We compare frameworks and give minimum working examples, but for the full API reference, read the framework's own docs.

## Quick start

### I want to fine-tune a model right now

Start with the [Getting Started Playbook](docs/07-playbooks/getting-started.md). It takes you from zero to a fine-tuned Llama-3.1-8B in under 2 hours on a free Colab T4.

### I want to understand the methods

Read the [Method Taxonomy](docs/02-methods/00-taxonomy.md) for the landscape, then dive into specific methods:
- [LoRA](docs/02-methods/peft/01-lora.md) — the dominant PEFT method
- [QLoRA](docs/02-methods/peft/02-qlora.md) — LoRA on consumer GPUs
- [DPO](docs/02-methods/alignment/01-dpo.md) — the post-RLHF default for alignment
- [GRPO](docs/02-methods/alignment/05-grpo.md) — the 2025 RL breakthrough for reasoning

### I want to pick a framework

Read the [Framework Survey](docs/03-frameworks/00-survey.md), then compare the two most popular:
- [axolotl](docs/03-frameworks/01-axolotl.md) — YAML-configured, broadest method support
- [torchtune](docs/03-frameworks/02-torchtune.md) — PyTorch-native, maximum transparency

### I want to evaluate properly

Read the [Eval Charter](docs/05-evaluation/00-eval-charter.md) and the [Contamination Guide](docs/05-evaluation/12-contamination.md).

### I want to understand the data landscape

Read the [Data Charter](docs/04-data/00-data-charter.md) for quality dimensions, licensing rules, and the deny-list of datasets you can't use commercially.

## Repository structure

```
docs/
  00-charter/          Truthfulness rules, compute honesty, dataset licensing
  01-foundations/      When to fine-tune, prompting vs RAG vs FT, glossary
  02-methods/          PEFT, alignment, reasoning, safety, quantization, multimodal
    peft/              LoRA, QLoRA, DoRA, IA3, prefix-tuning, GaLore
    alignment/         DPO, RLHF, ORPO, KTO, GRPO, SimPO, RLAIF
    reasoning/         R1-style, process reward models, STaR
    safety/            Safety tuning, FT breaks safety, red-teaming
    quantization/      GPTQ, AWQ, bnb-4bit, AQLM
    multimodal/        VLM tuning (LLaVA, Qwen-VL)
    tool-use/          Function calling, ReAct-style
  03-frameworks/       axolotl, torchtune, LLaMA-Factory, unsloth, TRL, DeepSpeed, ...
  04-data/             Data charter, synthetic data, corpora catalogue
  05-evaluation/       14 benchmark chapters, contamination treatment, eval pitfalls
  06-infrastructure/   Hardware tiers, cloud providers, cost tracking
  07-playbooks/        End-to-end recipes: getting started through production
  08-open-weights/     Model catalogue with decision tree
  09-open-problems/    Catastrophic forgetting, eval contamination, RL stability
  99-bibliography/     82+ verified references, paper annotations, reading paths
labs/                  10 reproducible labs with committed run logs
tools/                 8 CI checker tools enforcing the charter
runs/                  Committed manifests + logs for reproducibility receipts
```

## Hardware tiers

Every method, framework, and lab chapter declares its minimum hardware tier:

| Tier | Hardware | VRAM | Typical use |
|------|----------|------|------------|
| T0 | Laptop CPU / Apple Silicon | <=16GB RAM | Data prep, mlx-lm 1-3B models |
| T1 | 1x consumer GPU (RTX 4090 / Colab T4) | 16-24GB | QLoRA 7-8B, DPO 7B, eval |
| T2 | 1x datacenter GPU (A100/H100) | 40-80GB | Full FT 7-8B, LoRA 30-70B |
| T3 | 4x A100/H100 80GB | 160-320GB | Full FT 30-70B |
| T4 | 8x H100 80GB+ | 640GB+ | Full FT 70B+, pretraining |

Most content in this repository targets T1 (consumer GPU) and T2 (single A100). Labs that require higher tiers are clearly labeled.

## What's covered (Tier 1 — polished)

These 14 chapters carry the full credibility load. Each is >=2,000 words, citation-verified, and has passed the fail-closed test:

| Chapter | Focus |
|---------|-------|
| [When to Fine-Tune](docs/01-foundations/01-when-to-finetune.md) | The decision tree readers come for first |
| [Method Taxonomy](docs/02-methods/00-taxonomy.md) | Spine of the method catalogue |
| [Framework Survey](docs/03-frameworks/00-survey.md) | Head-to-head comparison of 11 frameworks |
| [Data Charter](docs/04-data/00-data-charter.md) | Quality dimensions, licensing, deny-list |
| [Eval Charter](docs/05-evaluation/00-eval-charter.md) | Eval stack, contamination protocol |
| [Contamination Guide](docs/05-evaluation/12-contamination.md) | The biggest credibility threat in fine-tuning eval |
| [LoRA](docs/02-methods/peft/01-lora.md) | The dominant PEFT method |
| [QLoRA](docs/02-methods/peft/02-qlora.md) | Fine-tuning on consumer GPUs |
| [DPO](docs/02-methods/alignment/01-dpo.md) | The post-RLHF alignment default |
| [GRPO](docs/02-methods/alignment/05-grpo.md) | The 2025 RL watershed |
| [axolotl](docs/03-frameworks/01-axolotl.md) | Most-used OSS framework |
| [torchtune](docs/03-frameworks/02-torchtune.md) | PyTorch-native alternative |
| [Getting Started](docs/07-playbooks/getting-started.md) | Zero to fine-tuned in 2 hours |
| [Compute Honesty](docs/00-charter/compute-honesty.md) | No fake hardware numbers |

## The charter: how we enforce quality

This repository runs 8 CI checker tools on every commit:

| Tool | What it enforces |
|------|-----------------|
| `citation-checker` | Every BibTeX URL resolves; title matches page |
| `xref-checker` | Every cross-reference resolves to a file with matching ID |
| `repro-checker` | Every numerical claim has a paper citation or run log |
| `framework-pin-checker` | Every framework chapter pins a commit hash + date |
| `dataset-license-checker` | Every dataset has a license; deny-list enforced |
| `eval-contamination-check` | Every eval chapter with numbers has decontamination |
| `tone-audit` | No banned AI-speak phrases; no adjective inflation |
| `link-rot` | Weekly check for broken URLs |

If any checker fails, the commit is rejected. This is the enforcement mechanism — the charter is the policy, the tools are the teeth.

## Contributing

We welcome contributions that improve accuracy, add missing methods, or update stale framework pins. See [CONTRIBUTING.md](CONTRIBUTING.md) for the process.

**The bar:** Every contribution must pass `make ci`. This means: verified citations, resolved cross-references, clean tone audit, and proper dataset licensing. We'd rather have 10 excellent contributions than 100 that bypass the checks.

## Acknowledgements

This repository builds on the work of many teams and individuals:
- **Andrej Karpathy** — nanoGPT, llama2.c, and the modern teaching reference
- **HuggingFace TRL + PEFT teams** — Lewis Tunstall, Younes Belkada, Sourab Mangrulkar
- **Tri Dao** — FlashAttention, enabling all consumer-GPU fine-tuning
- **Tim Dettmers** — bitsandbytes, QLoRA, making 4-bit training work
- **axolotl, torchtune, LLaMA-Factory, unsloth maintainers** — the framework ecosystem
- **Lilian Weng** — synthesis of the RLHF era
- **Sebastian Raschka** — practical fine-tuning education
- **DeepSeek team** — R1 and GRPO, the 2025 reasoning breakthrough
- **The open-source ML community** — for making all of this possible

## License

Apache-2.0. See [LICENSE](LICENSE).

## Citation

If you use this resource, please cite:

```bibtex
@misc{llm-finetuning-bible-2026,
  title   = {LLM Fine-Tuning Bible},
  author  = {llm-finetuning-bible contributors},
  year    = {2026},
  url     = {https://github.com/llm-finetuning-bible/llm-finetuning-bible}
}
```
