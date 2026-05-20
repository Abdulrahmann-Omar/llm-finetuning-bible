#!/usr/bin/env python3
"""Link-rot checker: finds all URLs in docs/ and checks for 404s.

Weekly cron mode (--github-issues): opens GitHub issues on 404s.
Local mode: prints failures to stdout.

Exit 0 if all links resolve or no docs yet.
Exit 1 on any 404.
"""
from __future__ import annotations

import os
import re
import sys
import json
import subprocess
from pathlib import Path

DOCS_DIR = Path("docs")
URL_PATTERN = re.compile(r"https?://[^\s\)\]>\"'`]+")
# Skip known non-HTTP-checkable patterns
SKIP_PATTERNS = [
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "example.com",
]


def extract_urls(text: str) -> list[str]:
    """Extract all URLs from text, excluding skip patterns."""
    urls = URL_PATTERN.findall(text)
    # Clean trailing punctuation
    cleaned = []
    for url in urls:
        url = url.rstrip(".,;:!?)")
        if not any(skip in url for skip in SKIP_PATTERNS):
            cleaned.append(url)
    return cleaned


def check_url(url: str) -> tuple[bool, str]:
    """Check if URL resolves. Returns (ok, status_msg)."""
    try:
        import requests
        resp = requests.head(
            url,
            timeout=10,
            headers={"User-Agent": "llm-finetuning-bible-linkcheck/1.0"},
            allow_redirects=True,
        )
        if resp.status_code == 405:
            # HEAD not allowed, try GET
            resp = requests.get(url, timeout=10, allow_redirects=True,
                                headers={"User-Agent": "llm-finetuning-bible-linkcheck/1.0"})
        if resp.status_code < 400:
            return True, f"{resp.status_code}"
        return False, f"HTTP {resp.status_code}"
    except Exception as e:
        return False, str(e)[:80]


def open_github_issue(url: str, filepath: str, status: str) -> None:
    """Open a GitHub issue for a broken link."""
    title = f"Link rot: {url[:60]}"
    body = f"**Broken link detected by weekly link-rot check.**\n\n- URL: {url}\n- File: {filepath}\n- Status: {status}\n- Date: {__import__('datetime').date.today().isoformat()}"

    try:
        subprocess.run(
            ["gh", "issue", "create", "--title", title, "--body", body, "--label", "link-rot"],
            check=True,
            capture_output=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        print(f"  Could not create GitHub issue for {url}")


def main() -> int:
    github_issues = "--github-issues" in sys.argv

    if not DOCS_DIR.exists():
        print("[link-rot] No docs/ directory — scaffold phase, passing.")
        return 0

    # Collect all URLs with their source files
    url_sources: dict[str, list[str]] = {}
    for md_file in DOCS_DIR.rglob("*.md"):
        text = md_file.read_text()
        for url in extract_urls(text):
            url_sources.setdefault(url, []).append(str(md_file))

    # Also check references.bib
    bib_path = Path("docs/99-bibliography/references.bib")
    if bib_path.exists():
        for url in extract_urls(bib_path.read_text()):
            url_sources.setdefault(url, []).append(str(bib_path))

    if not url_sources:
        print("[link-rot] No URLs found — scaffold phase, passing.")
        return 0

    online = os.environ.get("CI_ONLINE_CHECK", "0") == "1" or github_issues
    if not online:
        print(f"[link-rot] Found {len(url_sources)} unique URLs. Set CI_ONLINE_CHECK=1 to verify.")
        return 0

    failures: list[tuple[str, str, str]] = []
    for url, sources in url_sources.items():
        ok, status = check_url(url)
        if not ok:
            failures.append((url, sources[0], status))

    if failures:
        print(f"[link-rot] {len(failures)} broken link(s):")
        for url, source, status in failures:
            print(f"  FAIL: {url} ({status}) in {source}")
            if github_issues:
                open_github_issue(url, source, status)
        return 1

    print(f"[link-rot] {len(url_sources)} URLs checked. All OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
