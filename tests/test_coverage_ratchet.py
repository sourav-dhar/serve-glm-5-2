"""Unit tests for tools/coverage_ratchet.py with fixture coverage.json data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import coverage_ratchet as cr
import pytest
from test_base_ref import git


def _file(covered: int, total: int, **branches: int) -> dict[str, Any]:
    return {"summary": {"covered_lines": covered, "num_statements": total, **branches}}


REPORT: dict[str, Any] = {
    "files": {
        "gateway/app.py": _file(80, 100),
        "gateway/shed.py": _file(10, 20),
        "harness/metrics.py": _file(9, 10),
        "analysis/ceiling.py": _file(0, 0),
        "tests/test_x.py": _file(5, 5),
        "setup.py": _file(1, 1),
    }
}


def test_package_coverage_sums_statements_per_top_level_directory() -> None:
    result = cr.package_coverage(REPORT, ("gateway", "harness", "analysis"))
    assert result["gateway"] == pytest.approx(75.0)  # 90 / 120
    assert result["harness"] == pytest.approx(90.0)
    assert result["analysis"] == pytest.approx(100.0)  # no statements: nothing uncovered


def test_package_coverage_includes_branches_when_present() -> None:
    report = {"files": {"gateway/a.py": _file(8, 10, covered_branches=1, num_branches=10)}}
    assert cr.package_coverage(report, ("gateway",))["gateway"] == pytest.approx(45.0)  # 9 / 20


def test_package_coverage_handles_backslash_and_dot_slash_paths() -> None:
    report = {"files": {"gateway\\a.py": _file(1, 2), "./gateway/b.py": _file(1, 2)}}
    assert cr.package_coverage(report, ("gateway",))["gateway"] == pytest.approx(50.0)


def test_package_without_any_file_is_reported_as_missing() -> None:
    result = cr.package_coverage({"files": {}}, ("gateway",))
    assert result == {}


def test_check_passes_at_or_above_the_floor() -> None:
    assert cr.check({"gateway": 75.0}, {"gateway": 75.0}) == []
    assert cr.check({"gateway": 75.0}, {"gateway": 80.0}) == []


def test_check_tolerates_rounding_of_a_hundredth() -> None:
    assert cr.check({"gateway": 75.0}, {"gateway": 74.995}) == []


def test_check_fails_below_the_floor_and_names_the_package() -> None:
    problems = cr.check({"gateway": 75.0}, {"gateway": 74.5})
    assert len(problems) == 1 and "gateway" in problems[0] and "74.5" in problems[0]


def test_check_fails_when_a_floored_package_has_no_data() -> None:
    problems = cr.check({"gateway": 75.0, "harness": 10.0}, {"gateway": 90.0})
    assert len(problems) == 1 and "harness" in problems[0]


def test_new_floors_round_down_to_a_tenth_and_never_lower() -> None:
    new = cr.new_floors({"gateway": 70.0, "harness": 50.0}, {"gateway": 75.96, "harness": 40.0})
    assert new == {"gateway": 75.9, "harness": 50.0}


def test_new_floors_adds_packages_and_does_not_round_up() -> None:
    assert cr.new_floors({}, {"analysis": 99.99}) == {"analysis": 99.9}
    assert cr.new_floors({}, {"analysis": 100.0}) == {"analysis": 100.0}


def test_floors_file_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / ".coverage-floors.json"
    cr.write_floors(path, {"harness": 50.0, "gateway": 75.9})
    assert list(json.loads(path.read_text())) == ["gateway", "harness"]
    assert cr.read_floors(path) == {"gateway": 75.9, "harness": 50.0}


def test_invalid_floors_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "f.json"
    path.write_text('{"gateway": "high"}', encoding="utf-8")
    with pytest.raises(ValueError):
        cr.read_floors(path)


def _write(tmp_path: Path, floors: dict[str, float], report: dict[str, Any] = REPORT) -> list[str]:
    (tmp_path / "coverage.json").write_text(json.dumps(report), encoding="utf-8")
    cr.write_floors(tmp_path / "floors.json", floors)
    return [
        "--coverage",
        str(tmp_path / "coverage.json"),
        "--floors",
        str(tmp_path / "floors.json"),
    ]


def test_main_passes_and_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = _write(tmp_path, {"gateway": 75.0, "harness": 90.0})
    assert cr.main(args) == 0
    args = _write(tmp_path, {"gateway": 80.0})
    assert cr.main(args) == 1
    assert "gateway" in capsys.readouterr().out


def test_main_fails_when_the_coverage_file_is_missing(tmp_path: Path) -> None:
    cr.write_floors(tmp_path / "floors.json", {"gateway": 1.0})
    args = ["--coverage", str(tmp_path / "absent.json"), "--floors", str(tmp_path / "floors.json")]
    assert cr.main(args) == 1


def test_main_update_raises_but_never_lowers(tmp_path: Path) -> None:
    args = _write(tmp_path, {"gateway": 70.0, "harness": 85.0})
    assert cr.main([*args, "--update"]) == 0
    assert cr.read_floors(tmp_path / "floors.json") == {
        "gateway": 75.0,
        "harness": 90.0,
        "analysis": 100.0,
    }


def test_main_update_does_not_write_when_below_a_floor(tmp_path: Path) -> None:
    args = _write(tmp_path, {"gateway": 99.0})
    assert cr.main([*args, "--update"]) == 1
    assert cr.read_floors(tmp_path / "floors.json") == {"gateway": 99.0}


def test_coverage_sources_are_read_from_a_pyproject_file(tmp_path: Path) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[tool.coverage.run]\nsource = ["a", "b"]\n', encoding="utf-8")
    assert cr.coverage_sources(pyproject) == ("a", "b")


@pytest.mark.parametrize(
    "text", ["", "[tool.coverage.run]\n", "[tool.coverage.run]\nsource = []\n"]
)
def test_coverage_sources_missing_or_empty_is_an_error(tmp_path: Path, text: str) -> None:
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        cr.coverage_sources(pyproject)


def test_packages_come_from_the_repository_coverage_config() -> None:
    assert cr.coverage_sources(cr.ROOT / "pyproject.toml") == cr.PACKAGES
    assert "engine" in cr.PACKAGES


# --- --against <ref>: the PR may not lower a floor in the floors file ----------------------


def test_against_allows_equal_and_higher_floors_and_new_packages() -> None:
    assert cr.compare_to_base({"gateway": 80.0}, {"gateway": 80.0}) == []
    assert cr.compare_to_base({"gateway": 80.0}, {"gateway": 85.0, "engine": 0.0}) == []


def test_against_rejects_a_lowered_floor_and_names_the_package() -> None:
    problems = cr.compare_to_base(
        {"gateway": 80.0, "harness": 28.9}, {"gateway": 70.0, "harness": 28.9}
    )
    assert len(problems) == 1 and "gateway" in problems[0] and "70" in problems[0]


def test_against_rejects_a_dropped_package_floor() -> None:
    problems = cr.compare_to_base({"gateway": 80.0, "harness": 28.9}, {"gateway": 80.0})
    assert len(problems) == 1 and "harness" in problems[0]


def _commit(repo: Path, floors: dict[str, float]) -> Path:
    path = repo / ".coverage-floors.json"
    cr.write_floors(path, floors)
    git(repo, "add", ".coverage-floors.json")
    git(repo, "commit", "-q", "-m", "floors")
    return path


def test_main_against_fails_on_a_lowered_floor_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    git(tmp_path, "init", "-q", "-b", "main")
    path = _commit(tmp_path, {"gateway": 80.0})
    cr.write_floors(path, {"gateway": 10.0})
    assert cr.main(["--floors", str(path), "--against", "main"]) == 1
    assert "gateway" in capsys.readouterr().out


def test_main_against_passes_when_floors_only_rise(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q", "-b", "main")
    path = _commit(tmp_path, {"gateway": 80.0})
    cr.write_floors(path, {"gateway": 81.0, "engine": 0.0})
    assert cr.main(["--floors", str(path), "--against", "main"]) == 0


def test_main_against_skips_when_the_base_has_no_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "x.txt").write_text("x", encoding="utf-8")
    git(tmp_path, "add", "x.txt")
    git(tmp_path, "commit", "-q", "-m", "empty")
    path = tmp_path / ".coverage-floors.json"
    cr.write_floors(path, {"gateway": 1.0})
    assert cr.main(["--floors", str(path), "--against", "main"]) == 0
    assert "no base file, skipped" in capsys.readouterr().out


def test_main_against_needs_no_coverage_report(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q", "-b", "main")
    path = _commit(tmp_path, {"gateway": 80.0})
    missing = tmp_path / "absent.json"
    assert cr.main(["--floors", str(path), "--coverage", str(missing), "--against", "main"]) == 0


def test_main_against_an_unknown_ref_or_a_corrupt_base_file_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    git(tmp_path, "init", "-q", "-b", "main")
    path = _commit(tmp_path, {"gateway": 80.0})
    assert cr.main(["--floors", str(path), "--against", "nope"]) == 1
    assert "cannot compare" in capsys.readouterr().out
    path.write_text('{"gateway": "high"}', encoding="utf-8")
    git(tmp_path, "commit", "-q", "-am", "corrupt")
    cr.write_floors(path, {"gateway": 80.0})
    assert cr.main(["--floors", str(path), "--against", "HEAD"]) == 1


def test_main_against_a_corrupt_head_file_fails(tmp_path: Path) -> None:
    git(tmp_path, "init", "-q", "-b", "main")
    path = _commit(tmp_path, {"gateway": 80.0})
    path.write_text("not json", encoding="utf-8")
    assert cr.main(["--floors", str(path), "--against", "main"]) == 1
