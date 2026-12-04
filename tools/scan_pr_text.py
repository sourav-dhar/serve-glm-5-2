"""Scan PR text for the two banned names.

Checks the PR title, the PR body and every commit message in a range, using the
digest-based matcher in guard_names (the names themselves never appear here).

The title and body are never taken from the command line, because they are
attacker-controlled text. In CI they are read from the event payload file
(`$GITHUB_EVENT_PATH`): the runner prints `env:` values into the job log, so a
workflow must not pass them through `env:` either. The `PR_TITLE` / `PR_BODY`
environment variables remain as the local and test fallback and win when set.
`SCRUB_EXTRA_SENTINEL`, if set, is one more banned plain string (CI proof runs).

The report names only the source (title, body, commit <short sha>) and the label
of the banned name. It never prints the matched text or any part of it.

Usage:
    [PR_TITLE=... PR_BODY=...] uv run python tools/scan_pr_text.py [--range BASE..HEAD]

Exit status: 0 clean, 1 a banned name was found, 2 the scan itself failed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from guard_names import BANNED, Banned, banned_with_env_sentinel, text_matches
from pr_event import pr_text

Commit = tuple[str, str]  # (full sha, message)
SHORT_SHA = 7


def scan(
    title: str, body: str, commits: Sequence[Commit], banned: tuple[Banned, ...] = BANNED
) -> list[str]:
    """One report line per (source, banned name): source and label only."""
    sources = [("title", title), ("body", body)]
    sources += [(f"commit {sha[:SHORT_SHA]}", msg) for sha, msg in commits]
    return [
        f"{source}: banned name '{b.label}'"
        for source, text in sources
        for b in banned
        if text_matches(b, text)
    ]


def commit_messages(rev_range: str, cwd: Path | None = None) -> list[Commit]:
    """Full messages of the commits in `rev_range` (as given to `git log`)."""
    proc = subprocess.run(
        ["git", "log", "--format=%H%x01%B%x00", rev_range],
        cwd=cwd,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git log failed with exit status {proc.returncode}")
    commits: list[Commit] = []
    for record in proc.stdout.decode("utf-8", "replace").split("\0"):
        record = record.lstrip("\n")
        if not record:
            continue
        sha, _, message = record.partition("\x01")
        commits.append((sha.strip(), message))
    return commits


def main(
    argv: Sequence[str] | None = None,
    environ: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        description="Scan PR title, body and commits for banned names."
    )
    parser.add_argument("--range", dest="rev_range", help="commit range, e.g. origin/main..HEAD")
    args = parser.parse_args(argv)
    env = os.environ if environ is None else environ

    try:
        banned = banned_with_env_sentinel(BANNED, env)
        commits = commit_messages(args.rev_range, cwd) if args.rev_range else []
        title = pr_text(env, "PR_TITLE", "title")
        body = pr_text(env, "PR_BODY", "body")
    except (RuntimeError, ValueError) as exc:
        print(f"scan failed: {exc}")
        return 2

    hits = scan(title, body, commits, banned)
    for hit in hits:
        print(f"FAIL {hit}")
    if hits:
        print("Remove the name from the PR text or the commit and push again (text is not shown).")
        return 1
    print(f"no banned names in the PR title, body and {len(commits)} commit message(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
