---
status: polished
last_reviewed: 2026-05-20
verified_citations: 4/4
tier: T1
id: C0
---

# Compute Honesty Charter

**Estimated reading time:** 6 minutes

## TL;DR

This repository does not fake hardware numbers, training times, loss curves, or costs. Every claim about compute is either verified by a committed run log or marked `<!-- UNVERIFIED -->`. This charter codifies the rules and the tooling that enforces them.

## The problem

ML reproducibility suffers from three types of compute dishonesty:

1. **Invented training times.** "Takes about 2 hours on an A100" without having run it.
2. **Extrapolated benchmarks.** Scaling a result from 7B to 70B by multiplying, not measuring.
3. **Phantom loss curves.** Redrawn plots that look like real training logs but aren't.

Each undermines trust. A Staff Engineer reading "2 hours on A100" will provision that hardware. If the actual time is 6 hours, that engineer loses a day and trust.

## Rules

### Rule 1: No invented training times

Every training time claim in prose links to either:
- A paper Table/Figure with the exact hardware configuration, or
- A committed `runs/<slug>/manifest.yml` with `training_time_hours`, `hardware`, `framework_version`, `batch_size`, `sequence_length`, and `dataset_size`.

If neither exists: `<!-- UNVERIFIED: training time claim -->`. CI fails on UNVERIFIED markers past Phase 7.

### Rule 2: No invented loss curves

Every loss curve image (SVG) in this repo is generated from an actual `runs/<slug>/train.log`. The generation script is committed alongside the image. No hand-drawn or redrawn plots.

Enforcement: `tools/repro-checker/check.py` traces every `loss_curve.svg` reference back to a run manifest.

### Rule 3: No extrapolated benchmark scores

If a paper reports MMLU 78.3 for a 7B model, we do not write "the 70B version likely achieves ~85." We write the 70B number only if:
- The paper reports it, with Table/Figure citation, or
- We run it, with a committed eval log.

### Rule 4: Cost transparency

Every lab and playbook states:
- **Hardware used** (GPU model, count, memory)
- **Cloud provider** (if applicable) with a price-per-hour URL and date
- **Total cost** of the run as-of-date

Cost claims older than 90 days get a `STALE-COST` badge. `docs/06-infrastructure/10-cost-tracker.csv` is the single source of truth for current pricing.

### Rule 5: Hardware tier labeling

Every method, framework, and lab chapter declares its minimum hardware tier in YAML frontmatter:

| Tier | Hardware | Memory |
|------|----------|--------|
| T0 | CPU / Apple Silicon | <=16GB RAM |
| T1 | 1x consumer GPU | 16-24GB VRAM |
| T2 | 1x datacenter GPU | 40-80GB VRAM |
| T3 | 4x datacenter GPU | 160-320GB total |
| T4 | 8+ datacenter GPU | 640GB+ total |

CI fails on missing `minimum_hardware` in frontmatter for any file under `docs/02-methods/`, `docs/03-frameworks/`, or `labs/`.

## What "UNVERIFIED" means

The marker `<!-- UNVERIFIED: ... -->` is not shame. It's honest metadata. It means: "I believe this claim is approximately correct based on available evidence, but I have not independently verified it with a run log or primary source."

UNVERIFIED claims are:
- Allowed in Phases 1-6 (drafting phases)
- **Forbidden past Phase 7** — CI fails on any UNVERIFIED marker in final checks
- Tracked by `tools/repro-checker/check.py`

## The "no I'd recommend" rule

Replace opinion with measurement:

**Bad:** "I'd recommend using a learning rate of 2e-4 for QLoRA."

**Good:** "On Llama-3.1-8B with QLoRA (r=16, alpha=32) trained on UltraChat-200k for 3 epochs, lr=2e-4 achieved MT-Bench 7.83 vs lr=1e-4 at 7.51 and lr=5e-4 at 7.42. See `runs/qlora-lr-sweep/manifest.yml`."

The first version is an assertion. The second is a measurement with a receipt.

## Tooling enforcement

| Tool | What it checks |
|------|---------------|
| `repro-checker` | Every numerical claim has a paper citation or run manifest |
| `framework-pin-checker` | Every framework pins a specific commit, not "latest" |
| `dataset-license-checker` | Every dataset has a license; deny-listed datasets flagged |
| `eval-contamination-check` | Every eval chapter with numbers has contamination treatment |

These tools run in CI on every push. They are the enforcement mechanism — this charter is the policy.

## Cross-references

- Reproducibility receipts schema: Section 3.4 of the project brief
- Hardware tiers reference: `docs/06-infrastructure/00-hardware-tiers.md`
- Cost tracker: `docs/06-infrastructure/10-cost-tracker.csv`
- Cloud provider comparison: `docs/06-infrastructure/08-cloud-providers.md`

## Citations

[DETTMERS-2023], [HU-2021], [DAO-2022-FLASH], [RAJBHANDARI-2020-ZERO]

---
Last reviewed: 2026-05-20.
