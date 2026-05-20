#!/usr/bin/env python3
"""Tone audit: banned phrases and rule-of-three openers.

Enforces §4.2:
- Fails on any banned phrase found in docs/*.md.
- Flags three-bullet lists where bullets repeat the same syntactic shape.

Exit 0 if clean or no docs yet.
Exit 1 on any banned phrase.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

DOCS_DIR = Path("docs")

BANNED_PHRASES = [
    "in the rapidly evolving landscape",
    "in this comprehensive guide",
    "navigating the complexities",
    "it is important to note",
    "let us delve into",
    "unleash the power",
    "in conclusion",
    "to summarize",
    "leverage",
    "leveraging",
    "harness the power of",
    "blazing fast",
    "lightning fast",
]

# These need context — only banned as standalone adjectives (not in technical contexts)
CONTEXTUAL_BANS = [
    (re.compile(r"\brobust\b(?!\s+(?:loss|estimat|statistic|optimization|regression))", re.IGNORECASE), "robust"),
    (re.compile(r"\bscalable\b(?!\s+(?:to|from|across|parallel))", re.IGNORECASE), "scalable"),
]

# "state-of-the-art" without a date + benchmark number
SOTA_PATTERN = re.compile(r"state[- ]of[- ]the[- ]art", re.IGNORECASE)
SOTA_WITH_DATE = re.compile(r"state[- ]of[- ]the[- ]art.*\b20\d{2}\b.*\d+\.?\d*", re.IGNORECASE)

# "industry-standard" without a source
INDUSTRY_STD = re.compile(r"industry[- ]standard", re.IGNORECASE)

# Em-dash sentences where both halves restate each other (heuristic: same key nouns)
EM_DASH = re.compile(r"(.+)\s*[—]\s*(.+)")


def check_three_bullet_pattern(lines: list[str]) -> list[tuple[int, str]]:
    """Detect three consecutive bullets with same syntactic opening shape."""
    issues: list[tuple[int, str]] = []
    bullet_runs: list[tuple[int, str]] = []

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("- ") or stripped.startswith("* "):
            bullet_runs.append((i + 1, stripped[2:].strip()))
        else:
            if len(bullet_runs) == 3:
                # Check if all three start with the same POS pattern (simple: same first word)
                first_words = [b[1].split()[0].lower() if b[1].split() else "" for b in bullet_runs]
                if len(set(first_words)) == 1 and first_words[0]:
                    issues.append((bullet_runs[0][0], f"Rule-of-three bullets all start with '{first_words[0]}'"))
            bullet_runs = []

    return issues


def main() -> int:
    if not DOCS_DIR.exists():
        print("[tone-audit] No docs/ directory — scaffold phase, passing.")
        return 0

    md_files = list(DOCS_DIR.rglob("*.md"))
    if not md_files:
        print("[tone-audit] No markdown files — scaffold phase, passing.")
        return 0

    failures: list[str] = []

    for md_file in md_files:
        # Skip paper annotation stubs — they contain paper titles verbatim
        if "99-bibliography/papers" in str(md_file):
            continue

        text = md_file.read_text()
        lines = text.splitlines()
        text_lower = text.lower()

        # Skip frontmatter for checks
        body_start = 0
        if text.startswith("---"):
            end = text.find("---", 3)
            if end != -1:
                body_start = text.count("\n", 0, end + 3)

        # Check banned phrases
        for phrase in BANNED_PHRASES:
            if phrase in text_lower:
                # Find line number
                for i, line in enumerate(lines):
                    if phrase in line.lower() and i >= body_start:
                        failures.append(f"{md_file}:{i+1} — Banned phrase: '{phrase}'")

        # Check contextual bans
        for pattern, name in CONTEXTUAL_BANS:
            for i, line in enumerate(lines):
                if i >= body_start and pattern.search(line):
                    failures.append(f"{md_file}:{i+1} — Standalone adjective: '{name}' (needs qualifier)")

        # Check SOTA without date+number
        for i, line in enumerate(lines):
            if i >= body_start and SOTA_PATTERN.search(line):
                if not SOTA_WITH_DATE.search(line):
                    failures.append(f"{md_file}:{i+1} — 'state-of-the-art' without date + benchmark number")

        # Check industry-standard without source
        for i, line in enumerate(lines):
            if i >= body_start and INDUSTRY_STD.search(line):
                # Check if there's a citation on the same or next line
                context = line + (lines[i+1] if i+1 < len(lines) else "")
                if not re.search(r"\[[\w-]+\]", context):
                    failures.append(f"{md_file}:{i+1} — 'industry-standard' without a source citation")

        # Check rule-of-three bullets
        three_issues = check_three_bullet_pattern(lines[body_start:])
        for line_no, msg in three_issues:
            failures.append(f"{md_file}:{body_start + line_no} — {msg}")

    if failures:
        print(f"[tone-audit] {len(failures)} violation(s):")
        for f in failures:
            print(f"  FAIL: {f}")
        return 1

    print(f"[tone-audit] {len(md_files)} files audited. Clean.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
