"""tools/base_ref.py: read a tracked file as it is at another git ref."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import base_ref
import pytest


def git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
    }
    return subprocess.run(
        ["git", *args], cwd=repo, env=env, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "a.json").write_text('{"x": 1}\n', encoding="utf-8")
    git(tmp_path, "add", "a.json")
    git(tmp_path, "commit", "-q", "-m", "base")
    return tmp_path


def test_reads_the_committed_version_not_the_working_tree(repo: Path) -> None:
    (repo / "a.json").write_text('{"x": 2}\n', encoding="utf-8")
    assert base_ref.show_at_ref("main", repo / "a.json") == '{"x": 1}\n'


def test_reads_from_a_subdirectory_path(repo: Path) -> None:
    (repo / "sub").mkdir()
    (repo / "sub" / "b.json").write_text("[]\n", encoding="utf-8")
    git(repo, "add", "sub/b.json")
    git(repo, "commit", "-q", "-m", "sub")
    assert base_ref.show_at_ref("HEAD", repo / "sub" / "b.json") == "[]\n"


def test_a_file_absent_at_the_ref_is_none(repo: Path) -> None:
    (repo / "new.json").write_text("{}\n", encoding="utf-8")
    git(repo, "add", "new.json")
    git(repo, "commit", "-q", "-m", "add new")
    assert base_ref.show_at_ref("HEAD~1", repo / "new.json") is None


def test_an_unknown_ref_is_an_error_not_a_skip(repo: Path) -> None:
    with pytest.raises(RuntimeError, match="origin/nope"):
        base_ref.show_at_ref("origin/nope", repo / "a.json")


def test_outside_a_git_repository_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text("{}\n", encoding="utf-8")
    env_guard = {"GIT_CEILING_DIRECTORIES": str(tmp_path.parent)}
    with pytest.raises(RuntimeError):
        base_ref.show_at_ref("main", tmp_path / "a.json", env=env_guard)
