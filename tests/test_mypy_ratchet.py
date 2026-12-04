"""Unit tests for tools/mypy_ratchet.py: parse, compare and update with fixture output."""

from __future__ import annotations

import json
from pathlib import Path

import mypy_ratchet as mr
import pytest
from test_base_ref import git

OUTPUT = """\
gateway/fallback.py:132: error: Argument 1 has incompatible type  [arg-type]
gateway/fallback.py:155:9: error: Item "None" has no attribute "aclose"  [union-attr]
gateway/fallback.py:155: note: Right operand is of type "None"
tests/test_gateway.py:32: error: bad call  [arg-type]
C:\\work\\repo\\harness\\slo.py:7: error: windows style path  [misc]
gateway/app.py:3: error: second error mentions foo.py:9: error: inside the message  [misc]
Found 5 errors in 4 files (checked 9 source files)
"""


def test_parse_counts_errors_per_file_and_ignores_notes_and_summary() -> None:
    assert mr.parse_mypy_output(OUTPUT) == {
        "gateway/fallback.py": 2,
        "tests/test_gateway.py": 1,
        "C:/work/repo/harness/slo.py": 1,
        "gateway/app.py": 1,
    }


def test_parse_empty_output_is_empty() -> None:
    assert mr.parse_mypy_output("") == {}
    assert mr.parse_mypy_output("Success: no issues found in 3 source files\n") == {}


def test_parse_normalises_backslashes_and_leading_dot_slash() -> None:
    out = ".\\gateway\\app.py:1: error: x  [misc]\n./harness/slo.py:2: error: y  [misc]\n"
    assert mr.parse_mypy_output(out) == {"gateway/app.py": 1, "harness/slo.py": 1}


def test_equal_counts_pass() -> None:
    assert mr.compare({"a.py": 2}, {"a.py": 2}) == []


def test_lower_counts_and_vanished_modules_pass() -> None:
    assert mr.compare({"a.py": 2, "b.py": 1}, {"a.py": 1}) == []


def test_a_rising_count_fails_and_names_the_module() -> None:
    problems = mr.compare({"a.py": 2}, {"a.py": 3})
    assert len(problems) == 1
    assert "a.py" in problems[0] and "2" in problems[0] and "3" in problems[0]


def test_a_module_absent_from_the_baseline_with_errors_fails() -> None:
    problems = mr.compare({"a.py": 2}, {"a.py": 2, "new.py": 1})
    assert len(problems) == 1 and "new.py" in problems[0]


def test_improvements_lists_lowered_modules() -> None:
    assert mr.improvements({"a.py": 3, "b.py": 1, "c.py": 2}, {"a.py": 1, "c.py": 2}) == [
        "a.py: 3 -> 1",
        "b.py: 1 -> 0",
    ]


def test_update_lowers_counts_and_drops_clean_modules() -> None:
    new, problems = mr.updated_baseline({"a.py": 3, "b.py": 1}, {"a.py": 1}, force=False)
    assert new == {"a.py": 1} and problems == []


def test_update_refuses_to_raise_a_count() -> None:
    new, problems = mr.updated_baseline({"a.py": 1}, {"a.py": 2}, force=False)
    assert new == {"a.py": 1}
    assert "a.py" in problems[0] and any("--force" in p for p in problems)


def test_update_refuses_a_new_module_with_errors() -> None:
    new, problems = mr.updated_baseline({"a.py": 1}, {"a.py": 1, "n.py": 4}, force=False)
    assert new == {"a.py": 1} and "n.py" in problems[0] and any("--force" in p for p in problems)


def test_update_with_force_accepts_everything() -> None:
    new, problems = mr.updated_baseline({"a.py": 1}, {"a.py": 2, "n.py": 4}, force=True)
    assert new == {"a.py": 2, "n.py": 4} and problems == []


def test_baseline_file_roundtrip_is_sorted_and_stable(tmp_path: Path) -> None:
    path = tmp_path / ".mypy-baseline.json"
    mr.write_baseline(path, {"b.py": 1, "a.py": 2})
    assert list(json.loads(path.read_text())) == ["a.py", "b.py"]
    assert path.read_text().endswith("\n")
    assert mr.read_baseline(path) == {"a.py": 2, "b.py": 1}


def test_missing_baseline_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        mr.read_baseline(tmp_path / "nope.json")


def test_invalid_baseline_contents_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "b.json"
    path.write_text('{"a.py": "three"}', encoding="utf-8")
    with pytest.raises(ValueError):
        mr.read_baseline(path)


def _runner(output: str, code: int = 1):  # type: ignore[no-untyped-def]
    return lambda root: (output, code)


def test_main_fails_when_a_count_rises(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = tmp_path / "base.json"
    mr.write_baseline(base, {"gateway/fallback.py": 1})
    rc = mr.main(["--baseline", str(base)], run_mypy=_runner(OUTPUT), root=tmp_path)
    assert rc == 1
    assert "gateway/fallback.py" in capsys.readouterr().out


def test_main_passes_when_counts_hold(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    mr.write_baseline(base, mr.parse_mypy_output(OUTPUT))
    assert mr.main(["--baseline", str(base)], run_mypy=_runner(OUTPUT), root=tmp_path) == 0


def test_main_fails_when_mypy_itself_crashes(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    mr.write_baseline(base, {})
    rc = mr.main(["--baseline", str(base)], run_mypy=_runner("usage: mypy ...", 2), root=tmp_path)
    assert rc == 1


def test_main_update_writes_lowered_baseline(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    mr.write_baseline(base, {"gateway/fallback.py": 5, "gone.py": 2})
    rc = mr.main(["--baseline", str(base), "--update"], run_mypy=_runner(OUTPUT), root=tmp_path)
    # OUTPUT has other modules with errors that are not in the baseline: update must refuse.
    assert rc == 1
    assert mr.read_baseline(base) == {"gateway/fallback.py": 5, "gone.py": 2}


def test_main_update_succeeds_when_only_lowering(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    current = mr.parse_mypy_output(OUTPUT)
    mr.write_baseline(base, {**current, "gateway/fallback.py": 5, "gone.py": 2})
    rc = mr.main(["--baseline", str(base), "--update"], run_mypy=_runner(OUTPUT), root=tmp_path)
    assert rc == 0
    assert mr.read_baseline(base) == current


def test_main_update_force_accepts_a_raise(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    mr.write_baseline(base, {})
    rc = mr.main(
        ["--baseline", str(base), "--update", "--force"], run_mypy=_runner(OUTPUT), root=tmp_path
    )
    assert rc == 0 and mr.read_baseline(base) == mr.parse_mypy_output(OUTPUT)


def test_error_lines_without_a_line_number_are_counted() -> None:
    """Regression (code review): 'path.py: error: ...' lines were silently dropped."""
    text = (
        "tests/foo.py: error: Source file found twice under different module names\n"
        "tests/foo.py:3: error: Incompatible types in assignment\n"
    )
    assert mr.parse_mypy_output(text) == {"tests/foo.py": 2}


# --- --against <ref>: the PR may not loosen the baseline file ------------------------------


def test_against_allows_equal_and_lower_counts_and_vanished_modules() -> None:
    base = {"a.py": 3, "b.py": 1}
    assert mr.compare_to_base(base, {"a.py": 3, "b.py": 1}) == []
    assert mr.compare_to_base(base, {"a.py": 1}) == []
    assert mr.compare_to_base(base, {}) == []


def test_against_rejects_a_raised_count() -> None:
    problems = mr.compare_to_base({"a.py": 1}, {"a.py": 2})
    assert (
        len(problems) == 1 and "a.py" in problems[0] and "1" in problems[0] and "2" in problems[0]
    )


def test_against_rejects_a_module_added_with_errors_but_accepts_a_zero_entry() -> None:
    problems = mr.compare_to_base({"a.py": 1}, {"a.py": 1, "new.py": 4})
    assert len(problems) == 1 and "new.py" in problems[0]
    assert mr.compare_to_base({"a.py": 1}, {"a.py": 1, "new.py": 0}) == []


def _commit(repo: Path, baseline: dict[str, int]) -> None:
    mr.write_baseline(repo / ".mypy-baseline.json", baseline)
    git(repo, "add", ".mypy-baseline.json")
    git(repo, "commit", "-q", "-m", "baseline")


def _init(repo: Path) -> None:
    git(repo, "init", "-q", "-b", "main")


def test_main_against_fails_when_head_raised_the_baseline_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init(tmp_path)
    _commit(tmp_path, {"a.py": 1})
    mr.write_baseline(tmp_path / ".mypy-baseline.json", {"a.py": 2, "n.py": 3})
    rc = mr.main(["--baseline", str(tmp_path / ".mypy-baseline.json"), "--against", "main"])
    out = capsys.readouterr().out
    assert rc == 1 and "a.py" in out and "n.py" in out


def test_main_against_passes_when_head_only_lowers_it(tmp_path: Path) -> None:
    _init(tmp_path)
    _commit(tmp_path, {"a.py": 2, "b.py": 1})
    mr.write_baseline(tmp_path / ".mypy-baseline.json", {"a.py": 1})
    assert mr.main(["--baseline", str(tmp_path / ".mypy-baseline.json"), "--against", "main"]) == 0


def test_main_against_skips_when_the_base_has_no_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _init(tmp_path)
    (tmp_path / "other.txt").write_text("x", encoding="utf-8")
    git(tmp_path, "add", "other.txt")
    git(tmp_path, "commit", "-q", "-m", "no baseline yet")
    mr.write_baseline(tmp_path / ".mypy-baseline.json", {"a.py": 5})
    rc = mr.main(["--baseline", str(tmp_path / ".mypy-baseline.json"), "--against", "main"])
    assert rc == 0 and "no base file, skipped" in capsys.readouterr().out


def test_main_against_an_unknown_ref_fails(tmp_path: Path) -> None:
    _init(tmp_path)
    _commit(tmp_path, {"a.py": 1})
    assert mr.main(["--baseline", str(tmp_path / ".mypy-baseline.json"), "--against", "zz"]) == 1


def test_main_against_does_not_run_mypy(tmp_path: Path) -> None:
    _init(tmp_path)
    _commit(tmp_path, {"a.py": 1})

    def boom(root: Path) -> tuple[str, int]:
        raise AssertionError("mypy must not run for --against")

    assert (
        mr.main(
            ["--baseline", str(tmp_path / ".mypy-baseline.json"), "--against", "main"],
            run_mypy=boom,
        )
        == 0
    )


@pytest.mark.integration
def test_run_mypy_against_real_mypy_output_on_a_tiny_project(tmp_path: Path) -> None:
    """The parser is only as good as the output it meets: run the real mypy once."""
    pytest.importorskip("mypy")
    (tmp_path / "pyproject.toml").write_text(
        '[tool.mypy]\nfiles = ["pkg"]\nshow_error_codes = true\nno_error_summary = true\n',
        encoding="utf-8",
    )
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "mod.py").write_text('x: int = "not an int"\n', encoding="utf-8")
    (tmp_path / "pkg" / "clean.py").write_text("y: int = 1\n", encoding="utf-8")

    output, code = mr.run_mypy(tmp_path)

    assert code == 1
    assert mr.parse_mypy_output(output) == {"pkg/mod.py": 1}


def test_main_against_a_corrupt_base_or_head_file_fails(tmp_path: Path) -> None:
    _init(tmp_path)
    path = tmp_path / ".mypy-baseline.json"
    path.write_text('{"a.py": "three"}', encoding="utf-8")
    git(tmp_path, "add", ".mypy-baseline.json")
    git(tmp_path, "commit", "-q", "-m", "corrupt base")
    mr.write_baseline(path, {"a.py": 1})
    assert mr.main(["--baseline", str(path), "--against", "HEAD"]) == 1
    _commit(tmp_path, {"a.py": 1})
    path.write_text("not json", encoding="utf-8")
    assert mr.main(["--baseline", str(path), "--against", "HEAD"]) == 1
