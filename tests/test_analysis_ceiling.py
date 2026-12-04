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
