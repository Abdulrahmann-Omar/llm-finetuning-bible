#!/usr/bin/env python3
"""Dataset license checker: every cited dataset has a license field.

Enforces §11.5:
- Every dataset reference in docs/04-data/corpora/*.md has a `license:` frontmatter field.
- Datasets on the commercial-use deny-list are flagged when referenced from
  production-playbook chapters (docs/07-playbooks/) without a
  "non-commercial demo only" warning.

Exit 0 if all pass or no dataset files exist yet.
Exit 1 on missing licenses or unlabelled deny-list references.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import yaml

CORPORA_DIR = Path("docs/04-data/corpora")
PLAYBOOKS_DIR = Path("docs/07-playbooks")
DENY_LIST_PATH = Path("docs/00-charter/dataset-licensing.md")

# Known deny-list patterns (loaded from charter if available, else defaults)
DEFAULT_DENY_LIST = [
    "sharegpt",
    "alpaca",
    "gpt4all",
    "gpt-4-llm",
    "openassistant-oasst",
]


def parse_frontmatter(text: str) -> dict | None:
    if not text.startswith("---"):
        return None
    end = text.find("---", 3)
    if end == -1:
        return None
    try:
        return yaml.safe_load(text[3:end])
    except yaml.YAMLError:
        return None


def load_deny_list() -> list[str]:
    """Load deny-list from charter doc or use defaults."""
    if DENY_LIST_PATH.exists():
        text = DENY_LIST_PATH.read_text().lower()
        # Extract dataset names from bullet points
        deny = []
        for line in text.splitlines():
            if line.strip().startswith("-"):
                # Grab the first word/phrase after the bullet
                m = re.search(r"-\s+\*?\*?([\w/-]+)", line)
                if m:
                    deny.append(m.group(1).lower())
        return deny if deny else DEFAULT_DENY_LIST
    return DEFAULT_DENY_LIST


def main() -> int:
    failures: list[str] = []

    # Check all corpora files have license field
    if CORPORA_DIR.exists():
        for md_file in CORPORA_DIR.glob("*.md"):
            text = md_file.read_text()
            fm = parse_frontmatter(text)
            if fm is None:
                failures.append(f"{md_file.name}: No frontmatter found.")
                continue
            if "license" not in fm or not fm["license"]:
                failures.append(f"{md_file.name}: Missing `license:` field in frontmatter.")
            if "commercial_ok" not in fm:
                failures.append(f"{md_file.name}: Missing `commercial_ok:` field in frontmatter.")

    # Check playbook chapters don't reference deny-list datasets without warning
    deny_list = load_deny_list()
    if PLAYBOOKS_DIR.exists():
        for md_file in PLAYBOOKS_DIR.glob("*.md"):
            text = md_file.read_text()
            text_lower = text.lower()
            for denied in deny_list:
                if denied in text_lower:
                    # Check for non-commercial warning
                    if "non-commercial" not in text_lower and "demo only" not in text_lower:
                        failures.append(
                            f"{md_file.name}: References deny-listed dataset '{denied}' "
                            f"without 'non-commercial demo only' warning."
                        )

    if not CORPORA_DIR.exists() and not PLAYBOOKS_DIR.exists():
        print("[dataset-license-checker] No corpora or playbooks yet — scaffold phase, passing.")
        return 0

    if failures:
        print(f"[dataset-license-checker] {len(failures)} failure(s):")
        for f in failures:
            print(f"  FAIL: {f}")
        return 1

    print("[dataset-license-checker] All dataset references licensed. OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
