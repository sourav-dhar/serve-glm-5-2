"""The harness entrypoint (WP-04 steps 8 and 9): warm-up, deadline, ceiling and best-cost output.

``main()`` runs end to end against the in-process mock engine through an ASGI transport, so no
socket is opened. The mock streams throwaway tokens: these tests check wiring, not performance.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from harness import load_client, mock_engine, run_harness

SLO = "loadtest/slo.yaml"
# The mock engine always ends with finish_reason=length at the requested count, which is only
# an `ok` for a fixed-length workload.
FIXED = ("--expect-length-stop",)


@pytest.fixture(autouse=True)
def in_process_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Route the harness's client to the mock engine app instead of a socket."""
    real = load_client.run_level
    monkeypatch.setattr(mock_engine, "PREFILL_DELAY_S", 0.0)
    monkeypatch.setattr(mock_engine, "PER_TOKEN_DELAY_S", 0.001)

    def wired(*args: Any, **kwargs: Any) -> Any:
        transport = httpx.ASGITransport(app=mock_engine.app)
        return functools.partial(real, transport=transport)(*args, **kwargs)

    monkeypatch.setattr("harness.run_harness.run_level", wired)


def argv(out: Path, *extra: str) -> list[str]:
    return [
        "--base-url",
        "http://engine.test/v1",
        "--levels",
        "1,2",
        "--requests-per-level",
        "6",
        "--prompt-tokens",
        "16",
        "--output-tokens",
        "4",
        "--slo",
        SLO,
        "--out",
        str(out),
        *extra,
    ]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_sweep_end_to_end_prints_the_ceiling_and_writes_the_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_harness.main(argv(tmp_path, *FIXED)) == 0
    out = capsys.readouterr().out
    assert "ceiling:" in out
    assert "best-cost point" not in out  # no --usd-per-hour, so no cost claim
    summary = json.loads((tmp_path / "summary.json").read_text())
    meta = summary["meta"]
    assert meta["deadline_s"] == 60.0
    assert meta["warmup_requests"] == 0
    assert meta["percentile_population"] == "ok_plus_censored_timeouts"
    assert meta["expect_length_stop"] is True
    assert [lv["offered"] for lv in summary["levels"]] == [6, 6]
    assert all(lv["n_ok"] == 6 for lv in summary["levels"])
    assert summary["best_cost"] is None
    assert summary["ceiling"]["ceiling_concurrency"] == 2
    assert len(read_jsonl(tmp_path / "records-c1.jsonl")) == 6


def test_warmup_records_are_kept_in_the_jsonl_but_excluded_from_the_stats(tmp_path: Path) -> None:
    assert run_harness.main(argv(tmp_path, *FIXED, "--warmup-requests", "2")) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["meta"]["warmup_requests"] == 2
    for lv, c in zip(summary["levels"], (1, 2), strict=True):
        assert lv["offered"] == 4
        assert lv["excluded_by_window"] == 2
        rows = read_jsonl(tmp_path / f"records-c{c}.jsonl")
        assert len(rows) == 6  # retained in the raw output
        flags = [bool(r.get("warmup")) for r in rows]
        assert flags == [True, True, False, False, False, False]  # the first two sent
        assert all("warmup" not in r for r in rows if not r.get("warmup"))


def test_the_best_cost_point_is_printed_beside_the_ceiling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_harness.main(argv(tmp_path, *FIXED, "--usd-per-hour", "10")) == 0
    out = capsys.readouterr().out
    assert "ceiling:" in out
    assert "best-cost point:" in out
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["best_cost"]["cost_usd_per_million_tokens"] > 0
    assert summary["meta"]["usd_per_hour"] == 10.0


def test_expect_length_stop_and_deadline_reach_the_run_and_the_meta(tmp_path: Path) -> None:
    # The mock finishes with finish_reason=length at the requested count: ok only when expected.
    assert run_harness.main(argv(tmp_path, "--expect-length-stop", "--deadline-s", "45")) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["meta"]["expect_length_stop"] is True
    assert summary["meta"]["deadline_s"] == 45.0
    assert all(lv["n_ok"] == 6 for lv in summary["levels"])


def test_without_expect_length_stop_a_length_finish_is_not_ok(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_harness.main(argv(tmp_path)) == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    # Same mock, same finish: the default run counts the length stop as a miss, not as success.
    assert all(lv["n_ok"] == 0 and lv["n_length_truncated"] == 6 for lv in summary["levels"])
    assert summary["ceiling"]["ceiling_concurrency"] is None
    assert "ceiling: None" in capsys.readouterr().out


def test_spike_profile_uses_warmup_and_writes_both_phases(tmp_path: Path) -> None:
    code = run_harness.main(
        argv(
            tmp_path,
            *FIXED,
            "--profile",
            "spike",
            "--base-concurrency",
            "1",
            "--warmup-requests",
            "1",
        )
    )
    assert code == 0
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["profile"] == "spike"
    assert [lv["phase"] for lv in summary["levels"]] == ["baseline", "spike_3x"]
    assert all(lv["offered"] == 5 for lv in summary["levels"])


def test_a_deadline_that_does_not_exceed_the_e2e_bound_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        run_harness.main(argv(tmp_path, "--deadline-s", "20"))
    assert exc.value.code == 2
    assert "deadline" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["-1", "6", "7"])
def test_warmup_must_leave_requests_to_measure(
    tmp_path: Path, bad: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        run_harness.main(argv(tmp_path, "--warmup-requests", bad))
    assert exc.value.code == 2
    assert "warmup" in capsys.readouterr().err


def test_fmt_handles_missing_values() -> None:
    assert run_harness._fmt(None) == "n/a"
    assert run_harness._fmt(1.5) == "1.5"


def test_best_cost_point_says_none_when_no_level_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_harness.main(argv(tmp_path, "--usd-per-hour", "10")) == 0  # length stops: misses
    assert "best-cost point: none" in capsys.readouterr().out
    assert json.loads((tmp_path / "summary.json").read_text())["best_cost"] is None


def test_the_summary_records_the_slo_it_was_scored_under_and_the_analysis_reads_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from analysis import ceiling

    assert run_harness.main(argv(tmp_path, *FIXED)) == 0
    slo = json.loads((tmp_path / "summary.json").read_text())["meta"]["slo"]
    # The run used the --prompt-tokens/--output-tokens overrides (16 and 4), not the SLO file's
    # 512 and 256, so the recorded values are the ones the requests were built from.
    assert slo == {
        "prompt_tokens": 16,
        "output_tokens": 4,
        "ttft_p95_ms": 2000.0,
        "e2e_p99_s": 20.0,
        "success_rate": 0.99,
        "goodput_fraction": 0.95,
    }
    capsys.readouterr()
    assert ceiling.main(["--report", str(tmp_path / "summary.json")]) == 0  # no --slo needed
    assert "scored under the SLO recorded in the report" in capsys.readouterr().out


def test_every_record_line_keeps_what_explains_its_outcome(tmp_path: Path) -> None:
    assert run_harness.main(argv(tmp_path, *FIXED)) == 0
    rows = read_jsonl(tmp_path / "records-c1.jsonl")
    assert rows and all(r["finish_reason"] == "length" and r["saw_done"] is True for r in rows)


def test_the_recorded_request_shape_is_the_slo_file_when_no_override_is_given(
    tmp_path: Path,
) -> None:
    args = [a for a in argv(tmp_path, *FIXED) if a not in ("--prompt-tokens", "--output-tokens")]
    args = [a for a in args if a not in ("16", "4")]
    assert run_harness.main(args) == 0
    slo = json.loads((tmp_path / "summary.json").read_text())["meta"]["slo"]
    assert (slo["prompt_tokens"], slo["output_tokens"]) == (512, 256)


# --- second review: --levels is checked before any request is sent -----------------------------


@pytest.fixture
def no_request_sent(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Fail loudly if the run reaches the load client: validation must come first."""
    calls: list[int] = []

    def boom(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        raise AssertionError("a request was sent before --levels was validated")

    monkeypatch.setattr("harness.run_harness.run_level", boom)
    return calls


def with_levels(out: Path, levels: str) -> list[str]:
    args = argv(out, *FIXED)
    args[args.index("--levels") + 1] = levels
    return args


@pytest.mark.parametrize(
    ("levels", "word"),
    [
        ("1,4,4", "duplicate"),
        ("2,2", "duplicate"),
        ("0", "positive"),
        ("1,0,2", "positive"),
        ("1,-3", "positive"),
        ("1,x", "integer"),
        ("", "at least one"),
        (" , ", "at least one"),
    ],
)
def test_bad_levels_are_refused_before_any_request(
    tmp_path: Path,
    levels: str,
    word: str,
    capsys: pytest.CaptureFixture[str],
    no_request_sent: list[int],
) -> None:
    with pytest.raises(SystemExit) as exc:
        run_harness.main(with_levels(tmp_path, levels))
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--levels" in err and word in err
    assert no_request_sent == []
    assert not list(tmp_path.glob("records-c*.jsonl"))  # nothing was opened for writing


def test_a_duplicate_level_error_names_the_repeated_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], no_request_sent: list[int]
) -> None:
    with pytest.raises(SystemExit):
        run_harness.main(with_levels(tmp_path, "1,4,4,8"))
    assert "4" in capsys.readouterr().err.split("duplicate")[1]


def test_levels_with_spaces_and_a_trailing_comma_still_run(tmp_path: Path) -> None:
    assert run_harness.main(with_levels(tmp_path, "1, 2,")) == 0
    levels = json.loads((tmp_path / "summary.json").read_text())["levels"]
    assert [lv["offered_concurrency"] for lv in levels] == [1, 2]


@pytest.mark.parametrize("base", ["0", "-1"])
def test_the_spike_profile_needs_a_positive_base_concurrency(
    tmp_path: Path, base: str, capsys: pytest.CaptureFixture[str], no_request_sent: list[int]
) -> None:
    with pytest.raises(SystemExit) as exc:
        run_harness.main(argv(tmp_path, *FIXED, "--profile", "spike", "--base-concurrency", base))
    assert exc.value.code == 2
    assert "--base-concurrency" in capsys.readouterr().err
    assert no_request_sent == []


def test_levels_are_not_checked_for_the_spike_profile(tmp_path: Path) -> None:
    args = argv(tmp_path, *FIXED, "--profile", "spike", "--base-concurrency", "1")
    args[args.index("--levels") + 1] = "4,4"  # ignored by the spike profile
    assert run_harness.main(args) == 0


def test_every_level_gets_its_own_records_file(tmp_path: Path) -> None:
    assert run_harness.main(with_levels(tmp_path, "1,2,4")) == 0
    for c in (1, 2, 4):
        assert len(read_jsonl(tmp_path / f"records-c{c}.jsonl")) == 6
