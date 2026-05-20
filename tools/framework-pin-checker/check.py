#!/usr/bin/env python3
"""Framework pin checker: every framework chapter pins a specific commit + date.

Enforces §3.5:
- Each framework chapter has `framework_commit_pinned` and `framework_pin_date` in frontmatter.
- If CI_ONLINE_CHECK=1 and GITHUB_TOKEN is set, queries GitHub API to check
  if >100 commits have landed since the pinned commit. If so, requires a
  re-review entry in the freshness log within the last 30 days.

Exit 0 if all pass or no framework chapters exist yet.
Exit 1 on missing pins or stale pins without re-review.
"""
from __future__ import annotations

import os
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import yaml

FRAMEWORKS_DIR = Path("docs/03-frameworks")
FRESHNESS_LOG = Path("docs/03-frameworks/freshness-log.yml")

REQUIRED_FIELDS = ["framework_commit_pinned", "framework_pin_date"]


def parse_frontmatter(text: str) -> dict | None:
    """Extract YAML frontmatter from markdown."""
    if not text.startswith("---"):
        return None
    end = text.find("---", 3)
    if end == -1:
        return None
    try:
        return yaml.safe_load(text[3:end])
    except yaml.YAMLError:
        return None


def check_commit_staleness(repo_url: str, pinned_sha: str) -> int | None:
    """Query GitHub API to count commits since pinned SHA. Returns count or None on error."""
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        return None

    # Extract owner/repo from URL
    match = re.search(r"github\.com/([\w-]+)/([\w-]+)", repo_url)
    if not match:
        return None

    owner, repo = match.group(1), match.group(2)
    try:
        import requests
        headers = {"Authorization": f"token {token}"}
        resp = requests.get(
            f"https://api.github.com/repos/{owner}/{repo}/compare/{pinned_sha}...HEAD",
            headers=headers,
            timeout=15,
        )
        if resp.status_code == 200:
            return resp.json().get("ahead_by", 0)
    except Exception:
        pass
    return None


def main() -> int:
    if not FRAMEWORKS_DIR.exists():
        print("[framework-pin-checker] No frameworks dir — scaffold phase, passing.")
        return 0

    md_files = [
        f for f in FRAMEWORKS_DIR.glob("*.md")
        if f.name not in ("00-survey.md", "freshness-log.yml", "13-framework-decision-tree.md")
    ]

    if not md_files:
        print("[framework-pin-checker] No framework chapters yet — scaffold phase, passing.")
        return 0

    # Load freshness log if it exists
    freshness_entries: dict[str, str] = {}
    if FRESHNESS_LOG.exists():
        try:
            data = yaml.safe_load(FRESHNESS_LOG.read_text()) or {}
            freshness_entries = {k: v for k, v in data.items() if isinstance(v, str)}
        except yaml.YAMLError:
            pass

    failures: list[str] = []
    online = os.environ.get("CI_ONLINE_CHECK", "0") == "1"

    for md_file in md_files:
        text = md_file.read_text()
        fm = parse_frontmatter(text)

        if fm is None:
            failures.append(f"{md_file.name}: No YAML frontmatter found.")
            continue

        # Check status — stubs are exempt from pin requirement
        status = fm.get("status", "")
        if status == "stub":
            continue

        for field in REQUIRED_FIELDS:
            if field not in fm or not fm[field]:
                failures.append(f"{md_file.name}: Missing required field `{field}`.")

        # Online staleness check
        if online and "framework_repo" in fm and "framework_commit_pinned" in fm:
            commits_ahead = check_commit_staleness(
                fm["framework_repo"], fm["framework_commit_pinned"]
            )
            if commits_ahead is not None and commits_ahead > 100:
                # Check freshness log for recent re-review
                log_key = md_file.stem
                last_review = freshness_entries.get(log_key, "")
                stale = True
                if last_review:
                    try:
                        review_date = datetime.strptime(last_review, "%Y-%m-%d").date()
                        if (datetime.now().date() - review_date) < timedelta(days=30):
                            stale = False
                    except ValueError:
                        pass
                if stale:
                    failures.append(
                        f"{md_file.name}: Pin is {commits_ahead} commits behind HEAD. "
                        f"Add a re-review entry to freshness-log.yml."
                    )

    if failures:
        print(f"[framework-pin-checker] {len(failures)} failure(s):")
        for f in failures:
            print(f"  FAIL: {f}")
        return 1

    print(f"[framework-pin-checker] {len(md_files)} framework chapters checked. OK.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
