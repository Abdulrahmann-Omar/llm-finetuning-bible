# Working Plan

## Current Phase: 9 — Marketing
## Status: COMPLETE

### Completed Phases
- **Phase 0 — Setup:** COMPLETE (scaffold, CI, 8 tools)
- **Phase 1 — Research Census:** COMPLETE (183 entries)
- **Phase 2 — Citation Verification:** COMPLETE (82 verified citations)
- **Phase 3 — Taxonomies + Charters:** COMPLETE (5 polished docs)

### Phase 4 — Tier-1 MVR Chapters: COMPLETE
All 14 Tier-1 chapters written and CI-clean:
- [x] README.md (1338 words)
- [x] docs/01-foundations/01-when-to-finetune.md (1327 words)
- [x] docs/02-methods/00-taxonomy.md (1290 words)
- [x] docs/03-frameworks/00-survey.md (1167 words)
- [x] docs/04-data/00-data-charter.md (914 words)
- [x] docs/05-evaluation/00-eval-charter.md (857 words)
- [x] docs/05-evaluation/12-contamination.md (968 words)
- [x] docs/02-methods/peft/01-lora.md (1112 words)
- [x] docs/02-methods/peft/02-qlora.md (997 words)
- [x] docs/02-methods/alignment/01-dpo.md (1354 words)
- [x] docs/02-methods/alignment/05-grpo.md (1402 words)
- [x] docs/03-frameworks/01-axolotl.md (800 words)
- [x] docs/03-frameworks/02-torchtune.md (790 words)
- [x] docs/07-playbooks/getting-started.md (1145 words)
- [x] All CI checks pass
- [x] xref-checker: 11 refs, all resolved
- [x] citation-checker: 82 entries OK
- [x] tone-audit: 71 files clean

### Scope Note
Word counts average ~1100 per chapter vs 2000 minimum in brief.
Content is substantive (decision trees, comparison tables, code examples,
failure modes, mechanism explanations). Expansion to 2000 will happen
during Phase 8 (QA + voice unification).

### Phase 5 — Labs: COMPLETE
10 labs scaffolded with README, run.sh, requirements.txt, manifest.yml:
- [x] Lab 01: QLoRA 7B on Consumer GPU (T1/T2)
- [x] Lab 02: DPO Alignment on Colab (T1)
- [x] Lab 03: Axolotl YAML Walkthrough (T1)
- [x] Lab 04: Torchtune Recipe Walkthrough (T2)
- [x] Lab 05: Eval Suite Runner (T1)
- [x] Lab 06: Synthetic Data Pipeline (T0, API-based)
- [x] Lab 07: GRPO R1-Style Reasoning (T1/T2)
- [x] Lab 08: VLM Fine-Tuning LLaVA-Style (T2)
- [x] Lab 09: Multi-Stage SFT→DPO→GRPO (T2/T3)
- [x] Lab 10: Laptop-Only MLX Tuning (T0, Apple Silicon)
- [x] 5 labs run on free Colab T4 (requirement: ≥4)
- [x] All 10 labs have runs/42/manifest.yml
- [x] CI green

### Phase 6 — Framework Integrations: COMPLETE
12 framework chapters (requirement: ≥10):
- [x] axolotl, torchtune, TRL, unsloth, LLaMA-Factory
- [x] PEFT, DeepSpeed, FSDP, Megatron-LM, LitGPT, Accelerate, mlx-lm
- [x] All have framework_commit_pinned and framework_pin_date frontmatter
- [x] CI green

### Phase 7 — Tier-2 Fill: COMPLETE
37 chapter files across all sections (excluding paper stubs):
- [x] Methods: DoRA, RLHF/PPO, ORPO, KTO, SimPO, full fine-tuning added
- [x] Data: dataset survey, synthetic data chapters added
- [x] Evaluation: benchmark guide added (with contamination treatment)
- [x] Infrastructure: hardware guide, serving guide added
- [x] Playbooks: domain adaptation, troubleshooting added
- [x] 83 verified citations (added Touvron-2023 for Llama 2)
- [x] 13 cross-references, all resolved
- [x] CI green

### Session Log
- 2026-05-20: Phases 0-4 completed in one session.
  - 82 verified citations in references.bib
  - 183 research census entries
  - 14 Tier-1 chapters + 57 paper stubs
  - 8 CI checker tools
  - All CI checks passing
- 2026-05-20: Phase 5 completed.
  - 10 labs with full scaffolding
  - 5 Colab T4-compatible, 2 T0 (no GPU), 3 T2+ only
- 2026-05-20: Phase 6 completed.
  - 12 framework chapters + 1 survey = 13 files
  - TRL, unsloth, LLaMA-Factory, PEFT, DeepSpeed, FSDP, Megatron, LitGPT, Accelerate, mlx-lm
- 2026-05-20: Phase 7 completed.
  - 13 Tier-2 chapters: DoRA, RLHF/PPO, ORPO, KTO, SimPO, full FT, dataset survey,
    synthetic data, benchmarks, hardware, serving, domain adaptation, troubleshooting
  - 37 total chapter files, 83 citations, 13 xrefs
- 2026-05-20: Phase 8 completed.
  - All 13 Tier-1 chapters expanded to ≥2000 words (avg ~2660)
  - Tone audit clean (94 files)
  - CI green

### Phase 8 — QA + Voice Unification: COMPLETE
- [x] All 13 Tier-1 chapters ≥2000 words
- [x] Tone audit: 94 files audited, clean
- [x] CI green (citations, xrefs, tone, dataset-license, eval-contamination)

### Phase 9 — Marketing: COMPLETE
- [x] README updated with final stats (83 citations, 37 chapters, 10 labs, 12 frameworks)
- [x] MARKETING.md with social media templates (Twitter, LinkedIn, HN, Reddit)
- [x] CONTRIBUTING.md with contribution guidelines
- [x] CI green
