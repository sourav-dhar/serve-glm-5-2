"""Type-check and coverage scope must cover every directory that holds tracked Python.

`pyproject.toml` defines the scope once: mypy `files` and `[tool.coverage.run] source`. A new
top-level package (for example `modal_app`) that nobody adds there would silently escape the
type ratchet and the coverage floors. This test fails when that happens.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent.parent
NOT_MEASURED = {"tests"}  # test code is type-checked but not measured for coverage


def top_level_python_dirs(paths: list[str]) -> set[str]:
    """Top-level directories holding at least one of the given tracked `*.py` paths."""
    return {p.replace("\\", "/").split("/", 1)[0] for p in paths if "/" in p.replace("\\", "/")}


def uncovered(config: dict[str, Any], dirs: set[str]) -> list[str]:
    """Problems: directories missing from mypy `files` or (except tests) coverage `source`."""
    tool = config.get("tool", {})
    files = tool.get("mypy", {}).get("files", [])
    source = tool.get("coverage", {}).get("run", {}).get("source", [])
    problems = [f"{d}: not in [tool.mypy] files" for d in sorted(dirs) if d not in files]
    problems += [
        f"{d}: not in [tool.coverage.run] source"
        for d in sorted(dirs - NOT_MEASURED)
        if d not in source
    ]
    return problems


def _tracked_python() -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        pytest.skip("not a git checkout")
    return proc.stdout.splitlines()


def test_every_tracked_python_directory_is_in_the_type_and_coverage_scope() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dirs = top_level_python_dirs(_tracked_python())
    assert dirs, "git ls-files found no Python directories"
    assert uncovered(config, dirs) == []


def test_checker_reports_a_directory_missing_from_either_list() -> None:
    config = {"tool": {"mypy": {"files": ["a", "tests"]}, "coverage": {"run": {"source": ["a"]}}}}
    assert uncovered(config, {"a", "tests"}) == []
    assert uncovered(config, {"a", "new"}) == [
        "new: not in [tool.mypy] files",
        "new: not in [tool.coverage.run] source",
    ]


def test_top_level_python_dirs_ignores_root_files_and_normalises_separators() -> None:
    assert top_level_python_dirs(["setup.py", "a/b.py", "c\\d\\e.py", "a/x/y.py"]) == {"a", "c"}
