#!/usr/bin/env python3
"""Cross-reference checker: every [M3], [F2], [E5]-style xref resolves.

Scans all markdown files under docs/ for cross-references of the form:
  [M<N>], [F<N>], [E<N>], [D<N>], [P<N>], [I<N>], [L<N>]

Each must resolve to a file whose YAML frontmatter contains a matching `id:` field.

Exit 0 if all resolve or no xrefs found (scaffold phase).
Exit 1 on any orphan xref.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

DOCS_DIR = Path("docs")
# Match [M3], [F12], [E5], [D1], [P2], [I4], [L7] style refs
XREF_PATTERN = re.compile(r"\[([MFEDPIL]\d+)\]")
# Match id: in YAML frontmatter
FRONTMATTER_ID = re.compile(r"^id:\s*(\S+)", re.MULTILINE)


def extract_frontmatter(text: str) -> str | None:
    """Extract YAML frontmatter from markdown text."""
    if not text.startswith("---"):
        return None
    end = text.find("---", 3)
    if end == -1:
        return None
    return text[3:end]


def main() -> int:
    if not DOCS_DIR.exists():
        print("[xref-checker] No docs/ directory — scaffold phase, passing.")
        return 0

    # Build registry of all declared IDs from frontmatter
    id_registry: dict[str, str] = {}  # id -> filepath
    md_files = list(DOCS_DIR.rglob("*.md"))

    for md_file in md_files:
        text = md_file.read_text()
        fm = extract_frontmatter(text)
        if fm:
            match = FRONTMATTER_ID.search(fm)
            if match:
                id_registry[match.group(1)] = str(md_file)

    # Scan all files for xrefs
    all_xrefs: list[tuple[str, str, int]] = []  # (filepath, xref, line_no)
    for md_file in md_files:
        lines = md_file.read_text().splitlines()
        for i, line in enumerate(lines, 1):
            for m in XREF_PATTERN.finditer(line):
                all_xrefs.append((str(md_file), m.group(1), i))

    if not all_xrefs:
        print("[xref-checker] No cross-references found — scaffold phase, passing.")
        return 0

    # Check each xref resolves
    failures: list[str] = []
    for filepath, xref, line_no in all_xrefs:
        if xref not in id_registry:
            failures.append(f"{filepath}:{line_no} — [{xref}] has no matching id: in any frontmatter.")

    if failures:
        print(f"[xref-checker] {len(failures)} orphan cross-reference(s):")
        for f in failures:
            print(f"  FAIL: {f}")
        return 1

    print(f"[xref-checker] {len(all_xrefs)} cross-references, all resolved. OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
