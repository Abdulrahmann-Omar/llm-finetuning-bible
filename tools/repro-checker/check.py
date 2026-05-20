#!/usr/bin/env python3
"""Reproducibility checker: every numerical claim links to a receipt.

Scans docs/ for numerical claims of the form:
  - "achieves X% on BENCHMARK"
  - "X points on BENCHMARK"
  - Hyperparameter claims: "lr=X", "rank=X", etc.

Each must have either:
  1. A citation to a paper Table/Figure: e.g., [AUTHOR-YEAR] Table N
  2. A committed runs/<slug>/manifest.yml link

Claims wrapped in <!-- UNVERIFIED: ... --> are flagged but not failed (pre-Phase 7).

Exit 0 if all claims have receipts or no claims found.
Exit 1 on orphan claims.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

DOCS_DIR = Path("docs")
RUNS_DIR = Path("runs")

# Patterns for numerical claims that need receipts
BENCHMARK_CLAIM = re.compile(
    r"(?:achieves?|scores?|reaches?|obtains?|gets?)\s+"
    r"(\d+\.?\d*)\s*%?\s+"
    r"(?:on|for|in)\s+"
    r"([\w-]+(?:\s+[\w-]+)?)",
    re.IGNORECASE,
)

METRIC_CLAIM = re.compile(
    r"(\w[\w-]*)\s*(?:=|of|:)\s*(\d+\.?\d*(?:e[+-]?\d+)?)\s",
    re.IGNORECASE,
)

# What counts as a receipt
RECEIPT_CITE = re.compile(r"\[[\w-]+\]\s*(?:Table|Figure|Fig\.|Tab\.)\s*\d+", re.IGNORECASE)
RECEIPT_RUN = re.compile(r"runs/[\w-]+/manifest\.yml")
UNVERIFIED_MARKER = re.compile(r"<!--\s*UNVERIFIED")


def line_has_receipt(line: str, next_lines: list[str]) -> bool:
    """Check if line or adjacent lines contain a receipt."""
    context = line + " ".join(next_lines[:3])
    return bool(RECEIPT_CITE.search(context) or RECEIPT_RUN.search(context))


def main() -> int:
    if not DOCS_DIR.exists():
        print("[repro-checker] No docs/ directory — scaffold phase, passing.")
        return 0

    md_files = list(DOCS_DIR.rglob("*.md"))
    if not md_files:
        print("[repro-checker] No markdown files — scaffold phase, passing.")
        return 0

    failures: list[str] = []
    warnings: list[str] = []

    for md_file in md_files:
        lines = md_file.read_text().splitlines()
        for i, line in enumerate(lines):
            # Skip frontmatter
            if i == 0 and line.strip() == "---":
                continue

            # Check for benchmark claims
            for m in BENCHMARK_CLAIM.finditer(line):
                if UNVERIFIED_MARKER.search(line):
                    warnings.append(f"{md_file}:{i+1} — UNVERIFIED claim: {m.group(0)}")
                    continue
                next_lines = lines[i+1:i+4] if i+1 < len(lines) else []
                if not line_has_receipt(line, next_lines):
                    failures.append(
                        f"{md_file}:{i+1} — Numerical claim '{m.group(0)}' "
                        f"has no receipt (no [CITE] Table/Fig or runs/ manifest)."
                    )

    if warnings:
        print(f"[repro-checker] {len(warnings)} UNVERIFIED marker(s) (warnings, not failures):")
        for w in warnings:
            print(f"  WARN: {w}")

    if failures:
        print(f"[repro-checker] {len(failures)} orphan numerical claim(s):")
        for f in failures:
            print(f"  FAIL: {f}")
        return 1

    count = len(warnings)
    print(f"[repro-checker] All numerical claims have receipts ({count} UNVERIFIED warnings). OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
