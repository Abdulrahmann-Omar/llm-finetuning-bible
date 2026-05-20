#!/usr/bin/env python3
"""Evaluation contamination checker: benchmark chapters must treat contamination.

Enforces §3.6:
- Every chapter under docs/05-evaluation/ that reports benchmark numbers must include
  a "Contamination treatment" (or "Decontamination") section with at least one of:
  1. N-gram overlap test
  2. Held-out split
  3. Fresh-data perplexity

Exit 0 if all pass or no eval chapters exist yet.
Exit 1 on any eval chapter reporting numbers without contamination treatment.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

EVAL_DIR = Path("docs/05-evaluation")

# Patterns indicating benchmark numbers are reported
NUMBER_CLAIM = re.compile(r"\d+\.?\d*\s*%|\b\d+\.\d+\b.*(?:score|accuracy|pass@|F1|BLEU)", re.IGNORECASE)

# Patterns for contamination treatment sections
CONTAMINATION_HEADERS = re.compile(
    r"#+\s*(?:contamination|decontamination|data overlap|benchmark leakage)",
    re.IGNORECASE,
)

TREATMENT_SIGNALS = [
    re.compile(r"n-gram\s+overlap", re.IGNORECASE),
    re.compile(r"held[- ]out\s+split", re.IGNORECASE),
    re.compile(r"fresh[- ]data\s+perplexity", re.IGNORECASE),
    re.compile(r"decontam", re.IGNORECASE),
    re.compile(r"overlap\s+test", re.IGNORECASE),
]


def has_contamination_treatment(text: str) -> bool:
    """Check if text contains a contamination treatment section."""
    # Must have a contamination-related header
    if not CONTAMINATION_HEADERS.search(text):
        return False
    # Must have at least one treatment signal
    return any(pattern.search(text) for pattern in TREATMENT_SIGNALS)


def reports_numbers(text: str) -> bool:
    """Check if the chapter reports benchmark numbers (beyond frontmatter)."""
    # Skip frontmatter
    if text.startswith("---"):
        end = text.find("---", 3)
        if end != -1:
            text = text[end + 3:]
    return bool(NUMBER_CLAIM.search(text))


def main() -> int:
    if not EVAL_DIR.exists():
        print("[eval-contamination-check] No evaluation dir — scaffold phase, passing.")
        return 0

    md_files = list(EVAL_DIR.glob("*.md"))
    if not md_files:
        print("[eval-contamination-check] No eval chapters yet — scaffold phase, passing.")
        return 0

    failures: list[str] = []

    for md_file in md_files:
        text = md_file.read_text()

        # Skip charter/overview files and stubs
        if md_file.name in ("00-eval-charter.md",):
            continue

        # Only check files that report numbers
        if not reports_numbers(text):
            continue

        if not has_contamination_treatment(text):
            failures.append(
                f"{md_file.name}: Reports benchmark numbers but has no "
                f"contamination treatment section (need n-gram overlap, "
                f"held-out split, or fresh-data perplexity)."
            )

    if failures:
        print(f"[eval-contamination-check] {len(failures)} failure(s):")
        for f in failures:
            print(f"  FAIL: {f}")
        return 1

    print(f"[eval-contamination-check] {len(md_files)} eval chapters checked. OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
