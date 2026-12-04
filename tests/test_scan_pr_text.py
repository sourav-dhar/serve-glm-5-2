"""Unit tests for tools/scan_pr_text.py (PR title, body and commit message scan)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import scan_pr_text as sp
from guard_names import BANNED, make_banned, text_matches

PLANT = "SentinelProbe"
SENTINEL = make_banned("sentinel", "sentinelprobe")
TOOL = Path(sp.__file__).resolve()


def test_clean_text_has_no_findings() -> None:
    assert sp.scan("Add CI", "All good\n", [("abc1234", "msg")], banned=(SENTINEL,)) == []


@pytest.mark.parametrize(
    ("title", "body", "commits", "expected"),
    [
        (f"fix {PLANT}", "", [], "title: banned name 'sentinel'"),
        ("ok", f"line1\nsee {PLANT}\n", [], "body: banned name 'sentinel'"),
        ("ok", "", [("abc1234def", f"x\n\n{PLANT}")], "commit abc1234: banned name 'sentinel'"),
    ],
)
def test_each_source_is_scanned_and_reported_by_label_only(
    title: str, body: str, commits: list[tuple[str, str]], expected: str
) -> None:
    hits = sp.scan(title, body, commits, banned=(SENTINEL,))
    assert hits == [expected]
    assert all("probe" not in h.lower() for h in hits)


def test_encoded_and_split_forms_are_caught() -> None:
    hits = sp.scan("sentinel-\nprobe", "sentinel%70robe", [], banned=(SENTINEL,))
    assert [h.split(":")[0] for h in hits] == ["title", "body"]


def test_main_clean_passes(capsys: pytest.CaptureFixture[str]) -> None:
    rc = sp.main([], environ={"PR_TITLE": "Add CI", "PR_BODY": "body"})
    assert rc == 0
    assert "no banned" in capsys.readouterr().out.lower()


def test_main_missing_env_is_treated_as_empty() -> None:
    assert sp.main([], environ={}) == 0


@pytest.mark.parametrize("where", ["PR_TITLE", "PR_BODY"])
def test_main_fails_on_extra_sentinel_in_title_or_body(
    where: str, capsys: pytest.CaptureFixture[str]
) -> None:
    env = {"PR_TITLE": "t", "PR_BODY": "b", "SCRUB_EXTRA_SENTINEL": "sentinelprobe"}
    env[where] = f"hello {PLANT}"
    assert sp.main([], environ=env) == 1
    out = capsys.readouterr()
    text = out.out + out.err
    assert "sentinel" in text and "probe" not in text.lower() and PLANT not in text
    assert ("title" if where == "PR_TITLE" else "body") in text


def _git(repo: Path, *args: str) -> str:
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
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", f"base commit mentions {PLANT}")
    return tmp_path


def test_commit_messages_returns_sha_and_full_message(repo: Path) -> None:
    _git(repo, "commit", "-q", "--allow-empty", "-m", "subject", "-m", "body paragraph")
    commits = sp.commit_messages("HEAD~1..HEAD", cwd=repo)
    assert len(commits) == 1
    sha, msg = commits[0]
    assert sha == _git(repo, "rev-parse", "HEAD")
    assert msg.startswith("subject") and "body paragraph" in msg


def test_main_scans_only_the_commits_in_the_range(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The base commit (outside the range) carries the plant; the range itself is clean.
    _git(repo, "commit", "-q", "--allow-empty", "-m", "clean change")
    env = {"PR_TITLE": "t", "PR_BODY": "b", "SCRUB_EXTRA_SENTINEL": "sentinelprobe"}
    assert sp.main(["--range", "HEAD~1..HEAD"], environ=env, cwd=repo) == 0
    assert "no banned" in capsys.readouterr().out.lower()


def test_main_fails_on_a_planted_commit_message_and_never_echoes_it(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _git(repo, "commit", "-q", "--allow-empty", "-m", "fine")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "subject", "-m", f"body with {PLANT}")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "also fine")
    planted = _git(repo, "rev-parse", "--short=7", "HEAD~1")
    env = {"PR_TITLE": "t", "PR_BODY": "b", "SCRUB_EXTRA_SENTINEL": "sentinelprobe"}
    assert sp.main(["--range", "HEAD~3..HEAD"], environ=env, cwd=repo) == 1
    out = capsys.readouterr()
    text = out.out + out.err
    assert f"commit {planted}" in text
    assert "probe" not in text.lower() and PLANT not in text


def test_main_without_range_skips_commits(repo: Path) -> None:
    env = {"PR_TITLE": "t", "PR_BODY": "b", "SCRUB_EXTRA_SENTINEL": "sentinelprobe"}
    assert sp.main([], environ=env, cwd=repo) == 0


def test_bad_range_is_an_operational_error_not_a_pass(repo: Path) -> None:
    assert sp.main(["--range", "nope..nada"], environ={}, cwd=repo) == 2


def test_title_and_body_cannot_be_passed_on_the_command_line() -> None:
    with pytest.raises(SystemExit):
        sp.main(["--title", "x"], environ={})


def test_script_source_contains_neither_real_name() -> None:
    source = TOOL.read_text(encoding="utf-8")
    assert not any(text_matches(b, source) for b in BANNED)


def _event(tmp_path: Path, title: str, body: str | None) -> dict[str, str]:
    import json

    path = tmp_path / "event.json"
    path.write_text(json.dumps({"pull_request": {"title": title, "body": body}}), encoding="utf-8")
    return {"GITHUB_EVENT_PATH": str(path), "SCRUB_EXTRA_SENTINEL": "sentinelprobe"}


def test_main_reads_title_and_body_from_the_event_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CI passes PR text through the event payload, not env: (runner logs echo env: values)."""
    assert sp.main([], environ=_event(tmp_path, "Add CI", "body")) == 0
    assert sp.main([], environ=_event(tmp_path, f"x {PLANT}", "body")) == 1
    assert "title" in capsys.readouterr().out
    assert sp.main([], environ=_event(tmp_path, "t", f"see {PLANT}")) == 1
    assert sp.main([], environ=_event(tmp_path, "t", None)) == 0


def test_main_unreadable_event_file_is_an_operational_error(tmp_path: Path) -> None:
    assert sp.main([], environ={"GITHUB_EVENT_PATH": str(tmp_path / "absent.json")}) == 2
