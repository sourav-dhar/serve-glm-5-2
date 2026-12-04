"""`.github/labeler.yml` must label every major path from CLAUDE.md as `major`.

The format is actions/labeler v5:

    major:
      - changed-files:
          - any-glob-to-any-file: [harness/protocol.py, ...]

This test fails if the file is missing: the path labeler is part of the CI gates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

LABELER = Path(__file__).resolve().parent.parent / ".github" / "labeler.yml"

REQUIRED_GLOBS = [
    "harness/protocol.py",
    "harness/metrics.py",
    "analysis/**",
    "modal_app/**",
    "studies/**",
    "engine/config.py",
    "README.md",
    "website/**",
    "book/**",
    "pyproject.toml",
    "requirements.txt",
    "uv.lock",
    # The CI gates and what they run on: a PR must not be able to change them unreviewed.
    ".github/**",
    "tools/**",
    ".coverage-floors.json",
    ".mypy-baseline.json",
    ".gitleaks.toml",
    ".lychee.toml",
    "Dockerfile",
    "docker-compose.yml",
]
DECK_PREFIXES = ("deck/", "slides/")


def major_globs(config: Any) -> list[str]:
    """Every glob under `major: - changed-files: - any-glob-to-any-file`."""
    assert isinstance(config, dict) and "major" in config, "labeler.yml needs a top-level 'major:'"
    rules = config["major"]
    assert isinstance(rules, list) and rules, "'major' must be a non-empty list of rules"
    globs: list[str] = []
    for rule in rules:
        assert isinstance(rule, dict) and "changed-files" in rule, f"unexpected rule: {rule!r}"
        for matcher in rule["changed-files"]:
            assert isinstance(matcher, dict) and "any-glob-to-any-file" in matcher, (
                f"unexpected changed-files entry: {matcher!r}"
            )
            value = matcher["any-glob-to-any-file"]
            globs.extend([value] if isinstance(value, str) else list(value))
    assert all(isinstance(g, str) for g in globs)
    return globs


@pytest.fixture(scope="module")
def globs() -> list[str]:
    assert LABELER.is_file(), f"{LABELER} is missing"
    return major_globs(yaml.safe_load(LABELER.read_text(encoding="utf-8")))


@pytest.mark.parametrize("required", REQUIRED_GLOBS)
def test_required_glob_is_present(globs: list[str], required: str) -> None:
    assert required in globs, f"labeler.yml does not label {required} as major"


def test_slide_deck_directory_is_covered(globs: list[str]) -> None:
    assert any(g.startswith(DECK_PREFIXES) for g in globs), (
        "no glob for the slide deck directory (expected one starting with deck/ or slides/)"
    )


def test_checker_rejects_a_config_without_major() -> None:
    with pytest.raises(AssertionError):
        major_globs({"other": []})


def test_checker_reads_string_and_list_forms() -> None:
    cfg = {
        "major": [
            {"changed-files": [{"any-glob-to-any-file": "a/**"}]},
            {"changed-files": [{"any-glob-to-any-file": ["b", "c"]}]},
        ]
    }
    assert major_globs(cfg) == ["a/**", "b", "c"]
