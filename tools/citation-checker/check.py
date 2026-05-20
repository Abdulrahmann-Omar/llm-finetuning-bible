#!/usr/bin/env python3
"""Citation checker: verifies every BibTeX entry in references.bib.

Enforces §3.1 of the charter:
- Every entry has a `url` field.
- URL resolves to HTTP 200 (no 404-redirect).
- Page <title> contains >=40% of cited title (substring, case-insensitive).
- `note` field contains date-of-access stamp.

Exit 0 if all pass or bib file has no entries yet (scaffold phase).
Exit 1 on any failure.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

BIB_PATH = Path("docs/99-bibliography/references.bib")
# Patterns for inline citations: [AUTHOR-YEAR] style (must contain a digit to distinguish from links)
CITE_PATTERN = re.compile(r"\[([\w]+-\d[\w-]*)\]")
# Cross-reference patterns to skip: [M0], [F2], [E5], [D1], [C0], etc.
XREF_PATTERN = re.compile(r"^[MFEDCPIL]\d+$")


def parse_bib_entries(bib_text: str) -> list[dict[str, str]]:
    """Minimal BibTeX parser — extracts key, title, url, note per entry."""
    entries: list[dict[str, str]] = []
    # Match @type{key, ... }
    entry_pattern = re.compile(
        r"@\w+\s*\{\s*([\w:/-]+)\s*,\s*(.*?)\n\s*\}",
        re.DOTALL,
    )
    field_pattern = re.compile(
        r"(\w+)\s*=\s*\{(.*?)\}",
        re.DOTALL,
    )
    for match in entry_pattern.finditer(bib_text):
        key = match.group(1)
        body = match.group(2)
        fields: dict[str, str] = {"key": key}
        for fm in field_pattern.finditer(body):
            fields[fm.group(1).lower()] = fm.group(2).strip()
        entries.append(fields)
    return entries


def check_url_resolves(url: str) -> tuple[bool, str, str]:
    """Check if URL resolves to HTTP 200 and return page title.

    Returns (ok, status_msg, page_title).
    """
    try:
        import requests
        resp = requests.get(
            url,
            timeout=15,
            headers={"User-Agent": "llm-finetuning-bible-ci/1.0"},
            allow_redirects=True,
        )
        if resp.status_code != 200:
            return False, f"HTTP {resp.status_code}", ""
        # Extract <title>
        title_match = re.search(r"<title>(.*?)</title>", resp.text, re.IGNORECASE | re.DOTALL)
        title = title_match.group(1).strip() if title_match else ""
        return True, "200 OK", title
    except Exception as e:
        return False, str(e), ""


def title_overlap(cited_title: str, page_title: str) -> float:
    """Return fraction of cited title words found in page title."""
    if not cited_title or not page_title:
        return 0.0
    cited_words = set(cited_title.lower().split())
    page_lower = page_title.lower()
    if not cited_words:
        return 0.0
    hits = sum(1 for w in cited_words if w in page_lower)
    return hits / len(cited_words)


def main() -> int:
    if not BIB_PATH.exists():
        print(f"[citation-checker] No bib file at {BIB_PATH} — scaffold phase, passing.")
        return 0

    bib_text = BIB_PATH.read_text()
    entries = parse_bib_entries(bib_text)

    if not entries:
        print("[citation-checker] Bib file exists but has no entries — scaffold phase, passing.")
        return 0

    # Check that all inline citations in docs/ have a matching bib entry
    bib_keys = {e["key"] for e in entries}
    doc_dir = Path("docs")
    orphan_cites: list[tuple[str, str]] = []
    if doc_dir.exists():
        for md_file in doc_dir.rglob("*.md"):
            text = md_file.read_text()
            # Strip code blocks and mermaid blocks before scanning
            stripped = re.sub(r"```[\s\S]*?```", "", text)
            # Skip paper stubs
            if "99-bibliography/papers" in str(md_file):
                continue
            for m in CITE_PATTERN.finditer(stripped):
                cite_key = m.group(1)
                # Skip cross-references [M0], [F2], etc.
                if XREF_PATTERN.match(cite_key):
                    continue
                if cite_key not in bib_keys and not cite_key.startswith("http"):
                    orphan_cites.append((str(md_file), cite_key))

    failures: list[str] = []
    online = os.environ.get("CI_ONLINE_CHECK", "0") == "1"

    for entry in entries:
        key = entry["key"]
        # Must have url
        if "url" not in entry:
            failures.append(f"[{key}] Missing `url` field.")
            continue
        # Must have note with date-of-access
        note = entry.get("note", "")
        if not re.search(r"\d{4}-\d{2}-\d{2}", note):
            failures.append(f"[{key}] Missing date-of-access in `note` field.")

        # Online checks (opt-in via env var to avoid rate-limiting in local dev)
        if online:
            url = entry["url"]
            ok, status, page_title = check_url_resolves(url)
            if not ok:
                failures.append(f"[{key}] URL {url} failed: {status}")
                continue
            cited_title = entry.get("title", "")
            overlap = title_overlap(cited_title, page_title)
            if overlap < 0.4:
                failures.append(
                    f"[{key}] Title overlap {overlap:.0%} < 40%. "
                    f"Cited: '{cited_title}' vs Page: '{page_title}'"
                )

    if orphan_cites:
        for filepath, cite_key in orphan_cites:
            failures.append(f"Orphan citation [{cite_key}] in {filepath} — no bib entry.")

    if failures:
        print(f"[citation-checker] {len(failures)} failure(s):")
        for f in failures:
            print(f"  FAIL: {f}")
        return 1

    print(f"[citation-checker] {len(entries)} entries verified. OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
