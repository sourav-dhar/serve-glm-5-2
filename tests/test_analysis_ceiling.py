"""analysis.ceiling prints the contiguous ceiling and the best-cost point, and says why they differ.

The summary fixture is synthetic: it exercises the report, it is not a measurement.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from analysis import ceiling
from analysis.cost_per_goodput import main as cost_main

REPO = Path(__file__).resolve().parents[1]


def _level(load: int, *, passing: bool, good_tps: float) -> dict[str, Any]:
    return {
        "offered_concurrency": load,
        "goodput_fraction": 0.99 if passing else 0.5,
        "success_rate": 1.0 if passing else 0.6,
        "ttft_p95_ms": 400.0,
        "e2e_p99_s": 5.0,
        "slo_met": passing,
        "good_output_tokens_per_s": good_tps,
        "good_visible_tokens_per_s": good_tps / 2,
        "percentile_population": "ok_plus_censored_timeouts",
    }


def _write(tmp_path: Path, levels: list[dict[str, Any]]) -> Path:
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"levels": levels}))
    return path


# 1 and 2 pass; 4 fails; 8 passes again with the most good tokens, so the best-cost point sits
# above the first failing level while the contiguous ceiling stops at 2.
DIFFERING = [
    _level(1, passing=True, good_tps=100),
    _level(2, passing=True, good_tps=200),
    _level(4, passing=False, good_tps=50),
    _level(8, passing=True, good_tps=400),
]


def test_prints_both_numbers_and_says_they_differ(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _write(tmp_path, DIFFERING)
    rc = ceiling.main(
        ["--report", str(report), "--slo", str(REPO / "loadtest/slo.yaml"), "--usd-per-hour", "36"]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "contiguous full-SLO ceiling: 2" in out
    assert "best-cost point: 8" in out
    assert "differ" in out
    assert "$/1M" in out or "per 1M" in out
    assert "all generated" in out  # the token basis is named


def test_says_they_agree_when_they_agree(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    levels = [_level(1, passing=True, good_tps=100), _level(2, passing=True, good_tps=200)]
    report = _write(tmp_path, levels)
    ceiling.main(
        ["--report", str(report), "--slo", str(REPO / "loadtest/slo.yaml"), "--usd-per-hour", "36"]
    )
    out = capsys.readouterr().out
    assert "contiguous full-SLO ceiling: 2" in out
    assert "best-cost point: 2" in out
    assert "differ" not in out
    assert "same level" in out


def test_without_a_price_it_prints_the_ceiling_and_says_what_is_needed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NODE_USD_PER_HOUR", raising=False)
    report = _write(tmp_path, DIFFERING)
    ceiling.main(["--report", str(report), "--slo", str(REPO / "loadtest/slo.yaml")])
    out = capsys.readouterr().out
    assert "contiguous full-SLO ceiling: 2" in out
    assert "--usd-per-hour" in out and "NODE_USD_PER_HOUR" in out
    assert "best-cost point:" not in out


def test_price_can_come_from_the_environment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NODE_USD_PER_HOUR", "36")
    report = _write(tmp_path, DIFFERING)
    ceiling.main(["--report", str(report), "--slo", str(REPO / "loadtest/slo.yaml")])
    assert "best-cost point: 8" in capsys.readouterr().out


def test_visible_basis_is_selectable_and_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _write(tmp_path, DIFFERING)
    ceiling.main(
        [
            "--report",
            str(report),
            "--slo",
            str(REPO / "loadtest/slo.yaml"),
            "--usd-per-hour",
            "36",
            "--token-basis",
            "visible",
        ]
    )
    assert "visible tokens only" in capsys.readouterr().out


def test_no_passing_level_is_reported_without_a_cost(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _write(tmp_path, [_level(1, passing=False, good_tps=0)])
    ceiling.main(
        ["--report", str(report), "--slo", str(REPO / "loadtest/slo.yaml"), "--usd-per-hour", "36"]
    )
    out = capsys.readouterr().out
    assert "contiguous full-SLO ceiling: none" in out
    assert "best-cost point: none" in out


def test_a_missing_report_exits_with_a_message(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no report"):
        ceiling.main(["--report", str(tmp_path / "nope.json")])


def test_cost_per_goodput_names_the_token_basis_and_uses_the_best_cost_point(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NODE_USD_PER_HOUR", "36")
    report = _write(tmp_path, DIFFERING)
    rc = cost_main(["--report", str(report), "--slo", str(REPO / "loadtest/slo.yaml")])
    out = capsys.readouterr().out
    assert rc == 0
    assert "all generated tokens" in out
    assert "8 concurrent" in out


def test_cost_per_goodput_refuses_without_a_price_or_a_passing_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = _write(tmp_path, [_level(1, passing=False, good_tps=0)])
    monkeypatch.delenv("NODE_USD_PER_HOUR", raising=False)
    with pytest.raises(SystemExit, match="NODE_USD_PER_HOUR"):
        cost_main(["--report", str(report)])
    monkeypatch.setenv("NODE_USD_PER_HOUR", "36")
    with pytest.raises(SystemExit, match="no level"):
        cost_main(["--report", str(report), "--slo", str(REPO / "loadtest/slo.yaml")])
    with pytest.raises(SystemExit, match="no report"):
        cost_main(["--report", str(tmp_path / "nope.json")])


def test_sustainable_good_rate_is_gone() -> None:
    from analysis import cost_per_goodput

    assert not hasattr(cost_per_goodput, "sustainable_good_rate")


# ---- review fixes: score under the SLO the report was scored under (S10), CALC label (S11) -----

SLO_FILE = str(REPO / "loadtest/slo.yaml")
DEFAULT_TARGETS = {
    "ttft_p95_ms": 2000.0,
    "e2e_p99_s": 20.0,
    "success_rate": 0.99,
    "goodput_fraction": 0.95,
}


def _with_raw(level: dict[str, Any]) -> dict[str, Any]:
    level = dict(level)
    level["raw"] = {
        "ttft_p95_s": level["ttft_p95_ms"] / 1000.0,
        "e2e_p99_s": level["e2e_p99_s"],
        "success_rate": level["success_rate"],
        "goodput_fraction": level["goodput_fraction"],
        "good_output_tokens_per_s": level["good_output_tokens_per_s"],
        "good_visible_tokens_per_s": level["good_visible_tokens_per_s"],
    }
    return level


def _write_meta(tmp_path: Path, levels: list[dict[str, Any]], slo: dict[str, float] | None) -> Path:
    path = tmp_path / "summary.json"
    data: dict[str, Any] = {"levels": levels}
    if slo is not None:
        data["meta"] = {"slo": slo}
    path.write_text(json.dumps(data))
    return path


# Goodput 0.6 passes a 0.5 target and fails the default 0.95 one.
LOOSE = {**DEFAULT_TARGETS, "goodput_fraction": 0.5, "success_rate": 0.5}


def _mid_level(load: int) -> dict[str, Any]:
    lv = _level(load, passing=True, good_tps=100)
    lv["goodput_fraction"] = 0.6
    lv["success_rate"] = 0.6
    return _with_raw(lv)


def test_the_report_is_scored_under_its_own_slo_when_slo_is_not_passed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _write_meta(tmp_path, [_mid_level(1), _mid_level(2)], LOOSE)
    ceiling.main(["--report", str(report), "--usd-per-hour", "36"])
    out = capsys.readouterr().out
    assert "goodput target: 50%" in out
    assert "contiguous full-SLO ceiling: 2" in out
    assert "scored under the SLO recorded in the report" in out


def test_the_default_file_is_used_when_the_report_has_no_slo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _write_meta(tmp_path, [_mid_level(1)], None)
    ceiling.main(["--report", str(report)])
    out = capsys.readouterr().out
    assert "goodput target: 95%" in out
    assert "contiguous full-SLO ceiling: none" in out
    assert "loadtest/slo.yaml" in out


def test_a_conflicting_slo_flag_is_refused_naming_the_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NODE_USD_PER_HOUR", "36")
    report = _write_meta(tmp_path, [_mid_level(1)], LOOSE)
    with pytest.raises(SystemExit) as exc:
        ceiling.main(["--report", str(report), "--slo", SLO_FILE])
    msg = str(exc.value)
    assert "goodput_fraction" in msg and "success_rate" in msg
    assert "ttft_p95_ms" not in msg  # only the keys that differ
    with pytest.raises(SystemExit, match="goodput_fraction"):
        cost_main(["--report", str(report), "--slo", SLO_FILE])


def test_a_matching_slo_flag_is_accepted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lv = _with_raw(_level(1, passing=True, good_tps=100))
    report = _write_meta(tmp_path, [lv], DEFAULT_TARGETS)
    assert ceiling.main(["--report", str(report), "--slo", SLO_FILE]) == 0
    assert "contiguous full-SLO ceiling: 1" in capsys.readouterr().out


def test_cost_per_goodput_also_scores_under_the_reports_slo(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NODE_USD_PER_HOUR", "36")
    report = _write_meta(tmp_path, [_mid_level(1), _mid_level(2)], LOOSE)
    assert cost_main(["--report", str(report)]) == 0
    assert "operating point" in capsys.readouterr().out


def test_a_pre_wp04_summary_without_raw_values_warns_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NODE_USD_PER_HOUR", "36")
    report = _write(tmp_path, DIFFERING)  # no raw anywhere
    ceiling.main(["--report", str(report), "--slo", SLO_FILE])
    err = capsys.readouterr().err
    assert "no unrounded" in err and "rounded display values" in err
    cost_main(["--report", str(report), "--slo", SLO_FILE])
    assert "rounded display values" in capsys.readouterr().err


def test_no_warning_when_every_level_carries_raw_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lv = _with_raw(_level(1, passing=True, good_tps=100))
    ceiling.main(["--report", str(_write_meta(tmp_path, [lv], DEFAULT_TARGETS))])
    assert capsys.readouterr().err == ""


def test_the_warning_names_how_many_levels_lack_raw_values(tmp_path: Path) -> None:
    from analysis.report_slo import raw_warning

    with_raw = _with_raw(_level(1, passing=True, good_tps=1))
    without = _level(2, passing=True, good_tps=1)
    assert raw_warning([with_raw]) is None
    assert raw_warning([]) is None
    warning = raw_warning([with_raw, without, without])
    assert warning is not None and "2 of 3 levels" in warning


def test_resolve_slo_builds_the_slo_from_the_report_meta() -> None:
    from analysis.report_slo import resolve_slo

    data = {"meta": {"slo": {**LOOSE, "prompt_tokens": 1024, "output_tokens": 128}}, "levels": []}
    slo, source = resolve_slo(data, None)
    assert (slo.ttft_p95_ms, slo.e2e_p99_s, slo.success_rate, slo.goodput_fraction) == (
        2000.0,
        20.0,
        0.5,
        0.5,
    )
    assert (slo.prompt_tokens, slo.output_tokens) == (1024, 128)
    assert source == "the SLO recorded in the report (meta.slo)"
    # a report that does not record the request shape still resolves (the shape is not scored)
    bare, _ = resolve_slo({"meta": {"slo": LOOSE}}, None)
    assert (bare.prompt_tokens, bare.output_tokens) == (0, 0)


def test_resolve_slo_compares_numerically_not_textually(tmp_path: Path) -> None:
    from analysis.report_slo import resolve_slo

    data = {"meta": {"slo": {**DEFAULT_TARGETS, "ttft_p95_ms": 2000, "e2e_p99_s": 20}}}
    slo, source = resolve_slo(data, SLO_FILE)  # ints in the report, floats in the file: equal
    assert slo.goodput_fraction == 0.95
    # SLO_FILE is a Path, so the separator in `source` is the platform's (backslash on Windows)
    assert "slo.yaml" in source and "matches" in source


def test_resolve_slo_refuses_a_report_slo_with_missing_keys() -> None:
    from analysis.report_slo import resolve_slo

    with pytest.raises(SystemExit, match="e2e_p99_s"):
        resolve_slo({"meta": {"slo": {"ttft_p95_ms": 1.0}}}, None)


def test_cost_line_is_labelled_calc_and_says_what_was_measured(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NODE_USD_PER_HOUR", "36")
    report = _write(tmp_path, DIFFERING)
    cost_main(["--report", str(report), "--slo", SLO_FILE])
    out = capsys.readouterr().out
    assert "self-hosted (CALC)" in out
    assert "(MEASURE)" in out  # the good-token rate, from the run
    assert "self-hosted (MEASURE)" not in out
    assert "calculated" in out
