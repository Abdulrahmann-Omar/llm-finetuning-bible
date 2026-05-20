#!/usr/bin/env python3
"""Generate paper annotation stubs from RESEARCH_LOG.md entries.

Reads paper entries from the research log and creates stub files under
docs/99-bibliography/papers/<slug>.md with the §3.3 gate template.

Usage:
    python tools/paper-stub-generator.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

RESEARCH_LOG = Path("RESEARCH_LOG.md")
PAPERS_DIR = Path("docs/99-bibliography/papers")

STUB_TEMPLATE = """---
status: stub
last_reviewed: {date}
---

# {title}

**Read-status:** UNREAD
**Source consulted:** title + venue + 1-paragraph summary from {url} only.

## Key claims relevant to this repo

<!-- To be filled during Phase 2 verification -->

## BibTeX key

`{slug}`
"""


def slugify(text: str) -> str:
    """Convert text to a filesystem-safe slug."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")[:80]


def main() -> int:
    if not RESEARCH_LOG.exists():
        print("No RESEARCH_LOG.md found.")
        return 1

    PAPERS_DIR.mkdir(parents=True, exist_ok=True)

    text = RESEARCH_LOG.read_text()
    # Match entries like: - [SLUG] "Title" — Authors (Year). Venue. URL
    pattern = re.compile(
        r'-\s*\[(\S+)\]\s*"([^"]+)"\s*[—-]\s*(.+?)\s*\((\d{4})\)\.\s*(.+?)\.\s*(https?\S+)'
    )

    created = 0
    for match in pattern.finditer(text):
        slug = match.group(1)
        title = match.group(2)
        url = match.group(6)
        year = match.group(4)

        stub_path = PAPERS_DIR / f"{slugify(slug)}.md"
        if stub_path.exists():
            continue

        content = STUB_TEMPLATE.format(
            date="2026-05-20",
            title=title,
            url=url,
            slug=slug,
        )
        stub_path.write_text(content)
        created += 1

    print(f"[paper-stub-generator] Created {created} stubs in {PAPERS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
