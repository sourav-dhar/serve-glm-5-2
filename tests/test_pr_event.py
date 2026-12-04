"""tools/pr_event.py: PR title/body from env vars (local, tests) or the event payload file (CI)."""

from __future__ import annotations

import json
from pathlib import Path

import pr_event
import pytest


def write_event(tmp_path: Path, pull_request: object) -> dict[str, str]:
    path = tmp_path / "event.json"
    path.write_text(json.dumps({"pull_request": pull_request}), encoding="utf-8")
    return {"GITHUB_EVENT_PATH": str(path)}


def test_env_var_wins_when_set_even_if_empty(tmp_path: Path) -> None:
    env = {**write_event(tmp_path, {"title": "from file"}), "PR_TITLE": ""}
    assert pr_event.pr_text(env, "PR_TITLE", "title") == ""
    env["PR_TITLE"] = "from env"
    assert pr_event.pr_text(env, "PR_TITLE", "title") == "from env"


def test_falls_back_to_the_event_file_when_the_env_var_is_unset(tmp_path: Path) -> None:
    env = write_event(tmp_path, {"title": "T", "body": "B\nline"})
    assert pr_event.pr_text(env, "PR_TITLE", "title") == "T"
    assert pr_event.pr_text(env, "PR_BODY", "body") == "B\nline"


def test_a_null_body_is_empty(tmp_path: Path) -> None:
    env = write_event(tmp_path, {"title": "T", "body": None})
    assert pr_event.pr_text(env, "PR_BODY", "body") == ""


def test_nothing_set_is_empty() -> None:
    assert pr_event.pr_text({}, "PR_TITLE", "title") == ""


def test_an_event_without_a_pull_request_is_empty(tmp_path: Path) -> None:
    path = tmp_path / "push.json"
    path.write_text(json.dumps({"ref": "refs/heads/main"}), encoding="utf-8")
    assert pr_event.pr_text({"GITHUB_EVENT_PATH": str(path)}, "PR_TITLE", "title") == ""


def test_a_non_string_field_is_rejected(tmp_path: Path) -> None:
    env = write_event(tmp_path, {"title": 7})
    with pytest.raises(ValueError, match="title"):
        pr_event.pr_text(env, "PR_TITLE", "title")


@pytest.mark.parametrize("content", ["not json", "[1, 2]", '{"pull_request": 3}'])
def test_a_malformed_event_file_is_an_error_not_an_empty_text(tmp_path: Path, content: str) -> None:
    path = tmp_path / "event.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        pr_event.pr_text({"GITHUB_EVENT_PATH": str(path)}, "PR_TITLE", "title")


def test_an_unreadable_event_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        pr_event.pr_text({"GITHUB_EVENT_PATH": str(tmp_path / "absent.json")}, "PR_TITLE", "title")
