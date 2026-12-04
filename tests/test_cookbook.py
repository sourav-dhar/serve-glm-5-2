"""Run every recipe under docs/cookbook/ (WP-04 step 14), and test the runner itself.

A recipe is executed, not just written: ``tools/run_cookbook.py`` extracts the ``ci:run`` blocks,
runs each command from the repo root and checks the ``ci:expect`` output lines. The meta-tests
use throw-away recipes in ``tmp_path`` so a broken runner cannot pass silently.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import run_cookbook

ROOT = Path(__file__).resolve().parent.parent
RECIPES = sorted((ROOT / "docs" / "cookbook").glob("*.md"))


def _recipe(commands: str, expect: str | None = None) -> str:
    text = f"# t\n\n<!-- ci:run -->\n```bash\n{commands}\n```\n"
    if expect is not None:
        text += f"\n<!-- ci:expect -->\n```text\n{expect}\n```\n"
    return text


def test_there_is_at_least_one_recipe() -> None:
    assert RECIPES, "docs/cookbook/ has no recipe"


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda p: p.name)
def test_recipe_runs_and_its_documented_output_is_real(recipe: Path) -> None:
    blocks = run_cookbook.extract_blocks(recipe.read_text(encoding="utf-8"))
    assert blocks, f"{recipe.name} has no <!-- ci:run --> block"
    problems = [p for b in blocks for p in run_cookbook.run_block(b)]
    assert not problems, "\n".join(problems)


def test_extract_blocks_pairs_expect_with_the_run_block_before_it() -> None:
    text = (
        "intro\n<!-- ci:run -->\n```bash\n# a comment\nmake a\n\nmake b\n```\n"
        "<!-- ci:expect -->\n```text\nline one\n\nline two  \n```\n"
        "```bash\nrm -rf /\n```\n"  # unmarked: never run
        "<!-- ci:run -->\n```bash\nmake c\n```\n"
    )
    first, second = run_cookbook.extract_blocks(text)
    assert first.commands == ["make a", "make b"]
    assert first.expect == ["line one", "line two"]
    assert first.line == 2
    assert second.commands == ["make c"]
    assert second.expect == []


@pytest.mark.parametrize(
    "text",
    [
        "<!-- ci:run -->\n```bash\nmake a\n",  # not closed
        "<!-- ci:expect -->\n```text\nx\n```\n",  # expect before any run
        "<!-- ci:run -->\n```text\nmake a\n```\n",  # run marker on a text block
        "<!-- ci:run -->\n```bash\nmake a\n```\n<!-- ci:expect -->\n```bash\nx\n```\n",
    ],
)
def test_extract_blocks_rejects_malformed_recipes(text: str) -> None:
    with pytest.raises(ValueError):
        run_cookbook.extract_blocks(text)


def test_marker_without_a_fence_is_ignored() -> None:
    assert run_cookbook.extract_blocks("<!-- ci:run -->\nplain text\n") == []


@pytest.mark.parametrize(
    "command",
    ["rm -rf /", "echo hi", "bash -c 'make x'", "uv run pytest", "uv sync", "pythonx a.py", ""],
)
def test_disallowed_commands_are_rejected(command: str) -> None:
    with pytest.raises(ValueError, match="not allowed"):
        run_cookbook.check_command(command)


def test_allowed_prefixes_and_python_resolves_to_this_interpreter() -> None:
    assert run_cookbook.check_command("uv run python -m x --a 'b c'") == [
        "uv",
        "run",
        "python",
        "-m",
        "x",
        "--a",
        "b c",
    ]
    assert run_cookbook.check_command("make test") == ["make", "test"]
    assert run_cookbook.check_command("python -c pass") == [sys.executable, "-c", "pass"]


def test_runner_rejects_a_disallowed_command_in_a_recipe(tmp_path: Path) -> None:
    recipe = tmp_path / "bad.md"
    recipe.write_text(_recipe("echo hi"), encoding="utf-8")
    (block,) = run_cookbook.extract_blocks(recipe.read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="not allowed"):
        run_cookbook.run_block(block, cwd=tmp_path)
    with pytest.raises(ValueError, match="not allowed"):
        run_cookbook.main([str(recipe)])


def test_runner_fails_on_a_non_zero_exit(tmp_path: Path) -> None:
    (block,) = run_cookbook.extract_blocks(_recipe('python -c "raise SystemExit(3)"'))
    problems = run_cookbook.run_block(block, cwd=tmp_path)
    assert len(problems) == 1
    assert "exit 3" in problems[0]
    assert problems[0].startswith("line 3:")


def test_runner_checks_every_documented_output_line(tmp_path: Path) -> None:
    cmd = "python -c \"print('alpha'); print('  beta  ')\""
    (ok,) = run_cookbook.extract_blocks(_recipe(cmd, "alpha\n  beta"))
    assert run_cookbook.run_block(ok, cwd=tmp_path) == []
    (bad,) = run_cookbook.extract_blocks(_recipe(cmd, "alpha\ngamma"))
    problems = run_cookbook.run_block(bad, cwd=tmp_path)
    assert problems == ["line 3: output lacks: gamma"]


def test_a_documented_line_must_be_a_whole_line_not_a_fragment(tmp_path: Path) -> None:
    (block,) = run_cookbook.extract_blocks(_recipe("python -c \"print('alphabet')\"", "alpha"))
    assert run_cookbook.run_block(block, cwd=tmp_path) == ["line 3: output lacks: alpha"]


def test_runner_runs_from_the_given_directory(tmp_path: Path) -> None:
    (tmp_path / "marker.txt").write_text("x", encoding="utf-8")
    cmd = "python -c \"import os; print(os.path.exists('marker.txt'))\""
    (block,) = run_cookbook.extract_blocks(_recipe(cmd, "True"))
    assert run_cookbook.run_block(block, cwd=tmp_path) == []


def test_main_reports_ok_and_failures(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = tmp_path / "good.md"
    good.write_text(_recipe('python -c "pass"'), encoding="utf-8")
    assert run_cookbook.main([str(good)]) == 0
    assert capsys.readouterr().out.strip() == "cookbook ok"
    bad = tmp_path / "bad.md"
    bad.write_text(_recipe('python -c "raise SystemExit(1)"'), encoding="utf-8")
    empty = tmp_path / "empty.md"
    empty.write_text("# nothing to run\n", encoding="utf-8")
    assert run_cookbook.main([str(bad), str(empty)]) == 1
    out = capsys.readouterr().out
    assert f"{bad}: line 3: exit 1" in out
    assert f"{empty}: no ci:run block" in out


def test_main_defaults_to_the_command_line_arguments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = tmp_path / "good.md"
    good.write_text(_recipe('python -c "pass"'), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_cookbook.py", str(good)])
    assert run_cookbook.main() == 0
    assert "cookbook ok" in capsys.readouterr().out
