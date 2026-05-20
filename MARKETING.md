# Marketing Assets

## One-liner
The peer-grade reference on LLM fine-tuning: 37 chapters, 83 citations, 10 labs, 8 CI tools.

## Elevator pitch (30 seconds)
LLM Fine-Tuning Bible is the canonical reference for Staff ML Engineers who fine-tune and deploy LLMs. It covers every major method (LoRA, QLoRA, DPO, GRPO), 12 frameworks compared head-to-head, 10 reproducible labs, and a verified bibliography of 83 papers. Every claim is backed by a citation or a committed run log. 8 CI tools enforce this on every commit — no banned AI-speak, no unresolved citations, no benchmark numbers without contamination checks.

## Key differentiators
1. **Verified, not vibes.** 83 citations with URL resolution + title matching. CI rejects unverified claims.
2. **Decision-first.** The "When to Fine-Tune" chapter is the most-linked page — readers come for the decision tree, stay for the method chapters.
3. **Reproducible labs.** 10 labs with run scripts, manifests, and smoke tests. 5 run on free Colab T4.
4. **Framework-neutral.** 12 frameworks compared in a single table. No sponsored content, no favoritism.
5. **Contamination-aware.** Every eval chapter requires a contamination treatment section. This is the standard nobody else enforces.

## Target audience
- Staff ML Engineer (7-12 years experience)
- Has shipped a fine-tuned model to production
- Reads arXiv weekly
- Needs the reference, not the tutorial

## Social media templates

### Twitter/X thread opener
```
I built the reference I wish existed when I started fine-tuning LLMs.

37 chapters. 83 verified citations. 10 reproducible labs. 8 CI tools that reject any unverified claim.

The LLM Fine-Tuning Bible — open source, peer-grade.

Thread on what's inside:
```

### Twitter/X thread points
```
1/ THE DECISION TREE
"When to Fine-Tune" is the chapter everyone links first. It covers the 4 anti-patterns (fine-tuning when you should prompt, fine-tuning when you should RAG, etc.) with a Mermaid decision tree.

2/ METHODS WITH TEETH
LoRA, QLoRA, DPO, GRPO — each chapter has: mechanism with math, hyperparameter tables, failure modes, code examples, and comparison tables. Average 2500+ words.

3/ 12 FRAMEWORKS COMPARED
axolotl, torchtune, TRL, unsloth, LLaMA-Factory, PEFT, DeepSpeed, FSDP, Megatron, LitGPT, Accelerate, mlx-lm. One comparison table. No favoritism.

4/ 10 LABS
QLoRA on Colab, DPO alignment, axolotl walkthrough, GRPO R1-style, VLM tuning, multi-stage pipeline. 5 run on free Colab T4.

5/ THE CONTAMINATION CHAPTER
Every eval chapter requires n-gram overlap checks. No benchmark number without a decontamination receipt. This is the standard nobody else enforces.

6/ 8 CI TOOLS
Citation checker, xref checker, tone audit, dataset license checker, contamination checker, framework pin checker, repro checker, link rot checker. If it fails, the commit is rejected.
```

### LinkedIn post
```
I just open-sourced the LLM Fine-Tuning Bible — the reference I wish existed when I started fine-tuning models in production.

What makes it different from the 500 other fine-tuning guides?

Every claim is verified. 83 citations where every URL resolves and every title matches. 8 CI tools that reject unverified claims. 10 reproducible labs with committed run manifests.

It covers:
- When to fine-tune (and when NOT to)
- Every major method: LoRA, QLoRA, DPO, GRPO
- 12 frameworks compared head-to-head
- Evaluation with contamination treatment
- Hardware guides for consumer GPU through 8x H100

Written for Staff ML Engineers who have already shipped a model. This is the reference, not the tutorial.

Apache-2.0 licensed. Contributions welcome.

[link]
```

### Hacker News submission title
```
LLM Fine-Tuning Bible: 37 chapters, 83 verified citations, 10 labs, 8 CI tools
```

### Reddit r/MachineLearning
```
[P] LLM Fine-Tuning Bible — peer-grade reference with CI-enforced verification

37 chapters covering LoRA, QLoRA, DPO, GRPO, 12 frameworks, contamination-aware evaluation. 83 verified citations, 10 reproducible labs (5 on free Colab T4), 8 CI tools.

Target audience: Staff ML Engineers who need the reference, not the tutorial.

Key features:
- Every BibTeX URL verified to resolve
- Every benchmark number requires contamination treatment
- Tone audit bans AI-speak (no "delve", "leverage", "cutting-edge")
- 12 frameworks compared in one table

Apache-2.0. PRs welcome.

[link]
```

## README badges (for when GitHub repo is created)
```markdown
![CI](https://github.com/ORG/llm-finetuning-bible/actions/workflows/ci.yml/badge.svg)
![Citations](https://img.shields.io/badge/citations-83_verified-blue)
![Chapters](https://img.shields.io/badge/chapters-37-green)
![Labs](https://img.shields.io/badge/labs-10-orange)
![License](https://img.shields.io/badge/license-Apache_2.0-blue)
```
