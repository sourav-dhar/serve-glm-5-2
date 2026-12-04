"""Read a tracked file as it is at another git ref (used by the ratchet `--against` checks)."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path


def _git(
    args: list[str], cwd: Path, env: Mapping[str, str] | None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        env={**os.environ, **(env or {})},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def show_at_ref(ref: str, path: Path, env: Mapping[str, str] | None = None) -> str | None:
    """Contents of `path` at `ref` (`git show ref:path`), or None if it does not exist there.

    A ref that cannot be resolved raises RuntimeError: a missing base must never pass silently.
    """
    cwd = path.resolve().parent
    if _git(["rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}"], cwd, env).returncode != 0:
        raise RuntimeError(f"cannot resolve git ref {ref!r} (fetch it first, e.g. origin/main)")
    spec = f"{ref}:./{path.name}"
    if _git(["cat-file", "-e", spec], cwd, env).returncode != 0:
        return None
    shown = _git(["show", spec], cwd, env)
    if shown.returncode != 0:
        raise RuntimeError(f"git show {spec} failed with exit status {shown.returncode}")
    return shown.stdout
