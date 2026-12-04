"""Full-SLO accounting: every SLO term decides a level, on unrounded values.

All numbers here are synthetic inputs that exercise the arithmetic. They are not measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from harness.metrics import (
    RequestRecord,
    best_cost_point,
    cost_per_million,
    find_ceiling,
    is_good,
    level_passes,
    percentile,
    summarize,
)
from harness.protocol import Outcome
from harness.slo import Slo

SLO = Slo(
    prompt_tokens=512,
    output_tokens=256,
    ttft_p95_ms=2000,
    e2e_p99_s=20,
    success_rate=0.99,
    goodput_fraction=0.95,
)


def ok(
    ttft: float = 0.4,
    e2e: float = 4.0,
    tokens: int = 256,
    sent_at: float | None = None,
    **kw: Any,
) -> RequestRecord:
    return RequestRecord(
        ttft_s=ttft,
        e2e_s=e2e,
        output_tokens=tokens,
        status=200,
        success=True,
        sent_at=sent_at,
        **kw,
    )


def failed(outcome: Outcome, status: int = 500, **kw: Any) -> RequestRecord:
    return RequestRecord(
        ttft_s=None,
        e2e_s=None,
        output_tokens=0,
        status=status,
        success=False,
        outcome=outcome.value,
        **kw,
    )


def timeout(**kw: Any) -> RequestRecord:
    return failed(Outcome.TIMEOUT, status=0, **kw)


def level(records: list[RequestRecord], load: int, slo: Slo = SLO, **kw: Any) -> dict[str, Any]:
    s = summarize(records, slo, duration_s=10.0, **kw)
    s["offered_concurrency"] = load
    return s


# --- the named regression --------------------------------------------------------------------


def test_96_percent_goodput_with_failed_p99_fails_from_records() -> None:
    healthy = level([ok() for _ in range(100)], 1)
    # 96 good requests and 4 that finish at 25 s: 96% goodput but p99 is above 20 s.
    bad = level([ok() for _ in range(96)] + [ok(e2e=25.0) for _ in range(4)], 2)
    assert bad["goodput_fraction"] == 0.96
    assert bad["raw"]["e2e_p99_s"] > SLO.e2e_p99_s
    assert bad["slo_checks"]["e2e_p99"] is False
    assert bad["slo_checks"]["goodput"] is True
    assert bad["slo_met"] is False
    assert level_passes(bad, SLO)[0] is False
    c = find_ceiling([healthy, bad], SLO)
    assert c["ceiling"] == 1
    assert c["first_failing"] == 2
    assert c["failed_terms"] == ["e2e_p99"]


def test_96_percent_goodput_with_failed_p99_fails_as_raw_level_dict() -> None:
    levels = [
        {
            "offered_concurrency": 1,
            "goodput_fraction": 1.0,
            "success_rate": 1.0,
            "ttft_p95_ms": 400.0,
            "e2e_p99_s": 5.0,
        },
        {
            "offered_concurrency": 2,
            "goodput_fraction": 0.96,
            "success_rate": 1.0,
            "ttft_p95_ms": 400.0,
            "e2e_p99_s": 25.0,
        },
    ]
    c = find_ceiling(levels, SLO)
    assert c["ceiling"] == 1
    assert c["ceiling_concurrency"] == 1
    assert c["first_failing"] == 2
    assert c["first_failing_concurrency"] == 2
    assert c["failed_terms"] == ["e2e_p99"]


# --- contiguity and the ceiling level --------------------------------------------------------


def _pass_level(load: int) -> dict[str, Any]:
    return level([ok() for _ in range(100)], load)


def _fail_level(load: int) -> dict[str, Any]:
    return level([ok() for _ in range(80)] + [failed(Outcome.ERROR) for _ in range(20)], load)


def test_a_pass_after_a_fail_does_not_extend_the_ceiling() -> None:
    levels = [_pass_level(1), _pass_level(2), _fail_level(4), _pass_level(8)]
    c = find_ceiling(levels, SLO)
    assert c["ceiling"] == 2
    assert c["first_failing"] == 4
    assert "ceiling_concurrency" in c


def test_ceiling_level_passes_and_first_failing_level_fails() -> None:
    levels = [_pass_level(1), _pass_level(2), _fail_level(4), _pass_level(8)]
    c = find_ceiling(levels, SLO)
    by_load = {lv["offered_concurrency"]: lv for lv in levels}
    assert level_passes(by_load[c["ceiling"]], SLO)[0] is True
    assert by_load[c["ceiling"]]["slo_met"] is True
    assert level_passes(by_load[c["first_failing"]], SLO)[0] is False
    assert by_load[c["first_failing"]]["slo_met"] is False


def test_levels_are_sorted_by_the_load_key() -> None:
    levels = [_fail_level(4), _pass_level(2), _pass_level(1)]
    assert find_ceiling(levels, SLO)["ceiling"] == 2


def test_all_levels_pass_says_ceiling_is_at_or_above_the_top() -> None:
    c = find_ceiling([_pass_level(1), _pass_level(2)], SLO)
    assert c["ceiling"] == 2
    assert c["first_failing"] is None
    assert c["failed_terms"] == []
    assert "at or above" in c["note"]


def test_no_level_passes_says_ceiling_is_below_the_smallest() -> None:
    c = find_ceiling([_fail_level(1), _pass_level(2)], SLO)
    assert c["ceiling"] is None
    assert c["first_failing"] == 1
    assert "below" in c["note"]
    assert c["ceiling_concurrency"] is None


def test_empty_levels_give_no_ceiling() -> None:
    c = find_ceiling([], SLO)
    assert c["ceiling"] is None
    assert c["first_failing"] is None


def test_note_names_the_bracketing_levels() -> None:
    c = find_ceiling([_pass_level(1), _pass_level(2), _fail_level(4)], SLO)
    assert "2" in c["note"] and "4" in c["note"]
    assert c["target_goodput"] == SLO.goodput_fraction


def test_load_key_is_a_parameter_and_compat_keys_only_for_concurrency() -> None:
    levels = []
    for rate, lv in [(1.0, _pass_level(0)), (2.0, _fail_level(0))]:
        lv = {k: v for k, v in lv.items() if k != "offered_concurrency"}
        lv["offered_rps"] = rate
        levels.append(lv)
    c = find_ceiling(levels, SLO, load_key="offered_rps")
    assert c["ceiling"] == 1.0
    assert c["first_failing"] == 2.0
    assert c["load_key"] == "offered_rps"
    assert "ceiling_concurrency" not in c
    assert "first_failing_concurrency" not in c


@pytest.mark.parametrize(
    "missing", ["ttft_p95_ms", "e2e_p99_s", "success_rate", "goodput_fraction"]
)
def test_a_level_missing_any_term_fails(missing: str) -> None:
    lv = {
        "offered_concurrency": 1,
        "goodput_fraction": 1.0,
        "success_rate": 1.0,
        "ttft_p95_ms": 400.0,
        "e2e_p99_s": 5.0,
    }
    assert find_ceiling([lv], SLO)["ceiling"] == 1
    del lv[missing]
    c = find_ceiling([lv], SLO)
    assert c["ceiling"] is None
    assert len(c["failed_terms"]) == 1


def test_a_none_percentile_fails() -> None:
    lv = {
        "offered_concurrency": 1,
        "goodput_fraction": 1.0,
        "success_rate": 1.0,
        "ttft_p95_ms": None,
        "e2e_p99_s": 5.0,
    }
    assert find_ceiling([lv], SLO)["ceiling"] is None


def test_each_term_alone_can_fail_a_raw_level() -> None:
    base = {
        "offered_concurrency": 1,
        "goodput_fraction": 0.95,
        "success_rate": 0.99,
        "ttft_p95_ms": 2000.0,
        "e2e_p99_s": 20.0,
    }
    assert level_passes(base, SLO) == (True, [])  # every bound is inclusive
    for key, bad, term in [
        ("ttft_p95_ms", 2000.1, "ttft_p95"),
        ("e2e_p99_s", 20.001, "e2e_p99"),
        ("success_rate", 0.9899, "success_rate"),
        ("goodput_fraction", 0.9499, "goodput"),
    ]:
        assert level_passes({**base, key: bad}, SLO) == (False, [term])


def test_raw_values_win_over_display_values_when_present() -> None:
    lv = {
        "offered_concurrency": 1,
        "goodput_fraction": 0.95,  # display rounded up
        "success_rate": 0.99,
        "ttft_p95_ms": 2000.0,
        "e2e_p99_s": 20.0,
        "raw": {"goodput_fraction": 0.94999, "ttft_p95_s": 1.0},
    }
    ok_, terms = level_passes(lv, SLO)
    assert (ok_, terms) == (False, ["goodput"])
    # A raw dict that lacks a key falls back to the display value for that term only.
    lv["raw"] = {"ttft_p95_s": 3.0}
    assert level_passes(lv, SLO) == (False, ["ttft_p95"])


# --- unrounded pass or fail ------------------------------------------------------------------


def test_goodput_0_9499_does_not_round_up_to_a_pass() -> None:
    # 37,999 good of 40,000 offered is 0.949975: display rounding shows 0.95, the truth is below.
    slo = Slo(512, 256, 2000, 20, success_rate=0.5, goodput_fraction=0.95)
    records = [ok() for _ in range(37_999)] + [failed(Outcome.ERROR) for _ in range(2_001)]
    lv = level(records, 1, slo=slo)
    assert lv["goodput_fraction"] == 0.95  # the display value
    assert lv["raw"]["goodput_fraction"] < 0.95  # the decision value
    assert lv["slo_checks"]["goodput"] is False
    assert lv["slo_met"] is False
    assert find_ceiling([lv], slo)["ceiling"] is None


def test_ttft_p95_just_over_the_bound_fails_even_if_it_displays_as_the_bound() -> None:
    # 2.00004 s displays as 2000.0 ms but is over the 2.0 s target.
    records = [ok(ttft=2.00004) for _ in range(100)]
    lv = level(records, 1)
    assert lv["ttft_p95_ms"] == 2000.0
    assert lv["raw"]["ttft_p95_s"] > 2.0
    assert lv["slo_checks"]["ttft_p95"] is False
    assert lv["slo_met"] is False


# --- timeouts and percentile population ------------------------------------------------------


def test_timeouts_raise_p99() -> None:
    base = [ok(e2e=4.0) for _ in range(98)]
    without = summarize(base, SLO, 10.0, timeout_s=30.0)
    with_timeout = summarize(base + [timeout(), timeout()], SLO, 10.0, timeout_s=30.0)
    assert without["raw"]["e2e_p99_s"] == pytest.approx(4.0)
    assert with_timeout["raw"]["e2e_p99_s"] == pytest.approx(30.0)
    assert with_timeout["slo_checks"]["e2e_p99"] is False
    assert with_timeout["n_timeout"] == 2
    assert with_timeout["p99_is_censored_lower_bound"] is True
    assert without["p99_is_censored_lower_bound"] is False


def test_a_timeout_counts_as_censored_at_timeout_for_ttft_too() -> None:
    records = [ok(ttft=0.5) for _ in range(90)] + [timeout() for _ in range(10)]
    s = summarize(records, SLO, 10.0, timeout_s=30.0)
    assert s["raw"]["ttft_p95_s"] == pytest.approx(30.0)
    assert s["ttft_p95_ms"] == 30000.0


def test_timeout_without_timeout_s_raises() -> None:
    with pytest.raises(ValueError, match="^timeout_s is required"):
        summarize([ok(), timeout()], SLO, 10.0)


def test_no_timeout_s_is_fine_without_timeout_records() -> None:
    assert summarize([ok()], SLO, 10.0)["offered"] == 1


def test_completed_only_population_ignores_timeouts_in_percentiles_but_counts_them() -> None:
    records = [ok(e2e=4.0) for _ in range(99)] + [timeout()]
    s = summarize(records, SLO, 10.0, population="completed_only")
    assert s["percentile_population"] == "completed_only"
    assert s["raw"]["e2e_p99_s"] == pytest.approx(4.0)
    assert s["n_timeout"] == 1
    assert s["p99_is_censored_lower_bound"] is False
    # Goodput and success rate still count the timeout as a failure.
    assert s["goodput_fraction"] == 0.99


def test_completed_only_needs_no_timeout_s() -> None:
    s = summarize([ok(), timeout()], SLO, 10.0, population="completed_only")
    assert s["n_timeout"] == 1


def test_population_is_echoed_and_the_default_is_named() -> None:
    s = summarize([ok()], SLO, 10.0)
    assert s["percentile_population"] == "ok_plus_censored_timeouts"
    with pytest.raises(ValueError, match="population"):
        summarize([ok()], SLO, 10.0, population="everything")


def test_the_two_populations_differ_where_a_timeout_exists() -> None:
    records = [ok(e2e=4.0) for _ in range(9)] + [timeout()]
    default = summarize(records, SLO, 10.0, timeout_s=30.0)
    alt = summarize(records, SLO, 10.0, timeout_s=30.0, population="completed_only")
    assert default["raw"]["e2e_p99_s"] > alt["raw"]["e2e_p99_s"]


def test_failed_requests_are_excluded_from_percentiles() -> None:
    records = [ok(e2e=4.0) for _ in range(50)] + [
        failed(Outcome.ERROR),
        failed(Outcome.UPSTREAM_TRUNCATED, status=200),
        failed(Outcome.EMPTY_VISIBLE_ANSWER, status=200),
        failed(Outcome.SHED, status=429),
        failed(Outcome.RATE_LIMITED, status=429),
        failed(Outcome.LENGTH_TRUNCATED, status=200),
    ]
    # Give the excluded ones latencies that would drag percentiles if they were included.
    for r in records[50:]:
        r.e2e_s = 0.001
        r.ttft_s = 0.001
    s = summarize(records, SLO, 10.0)
    assert s["raw"]["e2e_p99_s"] == pytest.approx(4.0)
    assert s["raw"]["ttft_p95_s"] == pytest.approx(0.4)
    assert s["e2e_p50_s"] == 4.0
    assert s["ttft_p50_ms"] == 400.0


# --- denominators, counts, shed --------------------------------------------------------------


def test_429s_stay_in_the_denominator_and_success_among_admitted_is_reported() -> None:
    records = (
        [ok() for _ in range(90)]
        + [failed(Outcome.SHED, status=429) for _ in range(5)]
        + [failed(Outcome.RATE_LIMITED, status=429) for _ in range(5)]
    )
    s = summarize(records, SLO, 10.0)
    assert s["offered"] == 100
    assert s["success_rate"] == 0.9
    assert s["success_among_admitted"] == 1.0
    assert s["goodput_fraction"] == 0.9
    assert s["shed"] == 5
    assert s["n_shed"] == 5
    assert s["n_rate_limited"] == 5
    assert s["slo_met"] is False


def test_success_among_admitted_is_none_when_nothing_was_admitted() -> None:
    s = summarize([failed(Outcome.SHED, status=429)], SLO, 10.0)
    assert s["success_among_admitted"] is None
    assert s["success_rate"] == 0.0


def test_each_outcome_is_counted_separately() -> None:
    records = (
        [ok()]
        + [failed(Outcome.LENGTH_TRUNCATED, status=200)] * 2
        + [failed(Outcome.UPSTREAM_TRUNCATED, status=200)] * 3
        + [failed(Outcome.EMPTY_VISIBLE_ANSWER, status=200)] * 4
        + [failed(Outcome.ERROR)] * 5
        + [timeout()] * 6
        + [failed(Outcome.SHED, status=429)] * 7
        + [failed(Outcome.RATE_LIMITED, status=429)] * 8
    )
    s = summarize(records, SLO, 10.0, timeout_s=30.0)
    assert s["offered"] == 36
    assert [
        s[k]
        for k in (
            "n_ok",
            "n_length_truncated",
            "n_upstream_truncated",
            "n_empty_visible_answer",
            "n_error",
            "n_timeout",
            "n_shed",
            "n_rate_limited",
        )
    ] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert s["completed"] == 1
    assert s["good"] == 1


def test_good_needs_ok_outcome_and_both_bounds() -> None:
    records = [
        ok(),
        ok(ttft=2.5),  # first token too late
        ok(e2e=25.0),  # finished too late
        failed(Outcome.EMPTY_VISIBLE_ANSWER, status=200),
    ]
    s = summarize(records, SLO, 10.0)
    assert s["good"] == 1
    assert s["completed"] == 3


def test_bounds_are_inclusive_for_goodput() -> None:
    s = summarize([ok(ttft=2.0, e2e=20.0)], SLO, 10.0)
    assert s["good"] == 1


def test_zero_offered_gives_zeros_without_raising() -> None:
    s = summarize([], SLO, 10.0)
    assert s["offered"] == 0
    assert s["success_rate"] == 0.0
    assert s["goodput_fraction"] == 0.0
    assert s["success_among_admitted"] is None
    assert s["ttft_p95_ms"] is None
    assert s["slo_met"] is False
    assert s["good_output_tokens_per_s"] == 0.0


def test_zero_duration_gives_zero_rates() -> None:
    s = summarize([ok()], SLO, 0.0)
    assert s["requests_per_s"] == 0.0
    assert s["output_tokens_per_s"] == 0.0


def test_display_keys_and_rounding_are_stable() -> None:
    records = [ok(ttft=0.4567, e2e=4.56789) for _ in range(3)]
    s = summarize(records, SLO, 7.0)
    assert s["duration_s"] == 7.0
    assert s["requests_per_s"] == round(3 / 7.0, 3)
    assert s["output_tokens_per_s"] == round(3 * 256 / 7.0, 2)
    assert s["ttft_p50_ms"] == 456.7
    assert s["e2e_p50_s"] == 4.568
    assert s["raw"]["e2e_p99_s"] == pytest.approx(4.56789)
    assert s["success_rate"] == 1.0
    for key in ("ttft_p99_ms", "e2e_p95_s", "itl_p50_ms", "itl_p95_ms"):
        assert key in s


def test_itl_and_inter_chunk_and_split_ttft_are_reported_beside() -> None:
    records = [
        ok(
            itl_samples=[0.01, 0.03],
            inter_chunk_s=[0.02, 0.04],
            ttft_reasoning_s=0.5,
            ttft_visible_s=1.5,
        )
        for _ in range(4)
    ]
    s = summarize(records, SLO, 10.0)
    assert s["itl_p50_ms"] == 20.0
    assert s["inter_chunk_p50_ms"] == 30.0
    assert s["inter_chunk_p95_ms"] == 40.0
    assert s["ttft_reasoning_p50_ms"] == 500.0
    assert s["ttft_visible_p50_ms"] == 1500.0
    # The SLO term still binds to first-token TTFT.
    assert s["ttft_p95_ms"] == 400.0
    assert s["ttft_reasoning_p95_ms"] == 500.0
    assert s["ttft_visible_p95_ms"] == 1500.0


def test_split_ttft_is_none_when_it_never_arrived() -> None:
    s = summarize([ok()], SLO, 10.0)
    assert s["ttft_reasoning_p50_ms"] is None
    assert s["ttft_visible_p95_ms"] is None
    assert s["inter_chunk_p50_ms"] is None


# --- window ----------------------------------------------------------------------------------


def test_window_excludes_warmup_by_sent_at_but_keeps_a_drain_finisher() -> None:
    warm = [ok(sent_at=1.0, e2e=2.0) for _ in range(5)]
    inside = [ok(sent_at=10.0 + i) for i in range(10)]
    # Sent at t=19, finishes 25 s later (during the drain): still counted.
    drain_finisher = ok(sent_at=19.0, e2e=25.0)
    after = [ok(sent_at=30.0)]
    s = summarize(warm + inside + [drain_finisher] + after, SLO, 10.0, window=(10.0, 20.0))
    assert s["offered"] == 11
    assert s["excluded_by_window"] == 6
    assert s["raw"]["e2e_p99_s"] > 20.0  # the drain finisher is in the percentile
    assert s["good"] == 10


def test_window_start_is_inclusive_and_end_exclusive() -> None:
    recs = [ok(sent_at=10.0), ok(sent_at=20.0)]
    assert summarize(recs, SLO, 10.0, window=(10.0, 20.0))["offered"] == 1


def test_records_without_sent_at_are_all_in_the_window() -> None:
    recs = [ok(sent_at=None), ok(sent_at=999.0), ok(sent_at=5.0)]
    s = summarize(recs, SLO, 10.0, window=(0.0, 10.0))
    assert s["offered"] == 2
    assert s["excluded_by_window"] == 1


# --- cost ------------------------------------------------------------------------------------


def test_cost_per_million_is_pure_arithmetic() -> None:
    # $36 / hour at 1,000 good tokens/s = 3.6M tokens/hour = $10 per million.
    assert cost_per_million(36.0, 1000.0) == pytest.approx(10.0)
    assert cost_per_million(36.0, 0.0) is None
    assert cost_per_million(36.0, None) is None
    assert cost_per_million(36.0, -1.0) is None


def test_zero_useful_tokens_gives_no_finite_cost() -> None:
    records = [ok(tokens=0) for _ in range(100)]
    lv = level(records, 1)
    assert lv["slo_met"] is True
    assert lv["good_output_tokens_per_s"] == 0.0
    assert best_cost_point([lv], SLO, usd_per_hour=36.0) is None


def _priced_levels() -> list[dict[str, Any]]:
    # 1: passes, 100 good tok/s; 2: passes, 200; 4: fails (errors); 8: passes, 400 (above the
    # first failing level, so not on the contiguous ceiling but the cheapest per token).
    out = []
    for load, tokens in [(1, 100), (2, 200), (8, 400)]:
        out.append(level([ok(tokens=tokens, e2e=4.0) for _ in range(100)], load))
    out.insert(2, _fail_level(4))
    return out


def test_best_cost_point_picks_the_cheapest_passing_level() -> None:
    levels = _priced_levels()
    best = best_cost_point(levels, SLO, usd_per_hour=36.0)
    assert best is not None
    assert best["offered_concurrency"] == 8
    assert best["token_basis"] == "all"
    assert best["good_tokens_per_s"] == pytest.approx(100 * 400 / 10.0)
    assert best["cost_usd_per_million_tokens"] == pytest.approx(36.0 / (4000.0 * 3600 / 1e6))


def test_best_cost_point_can_sit_above_the_first_failing_level() -> None:
    levels = _priced_levels()
    ceiling = find_ceiling(levels, SLO)
    best = best_cost_point(levels, SLO, usd_per_hour=36.0)
    assert best is not None
    assert ceiling["ceiling"] == 2
    assert best["offered_concurrency"] > ceiling["first_failing"]


def test_best_cost_point_ignores_failing_levels() -> None:
    levels = [_fail_level(1)]
    levels[0]["good_output_tokens_per_s"] = 1e9
    assert best_cost_point(levels, SLO, usd_per_hour=36.0) is None
    assert best_cost_point([], SLO, usd_per_hour=36.0) is None


def test_best_cost_point_load_key_and_missing_rate() -> None:
    lv = {k: v for k, v in _pass_level(1).items() if k != "offered_concurrency"}
    lv["offered_rps"] = 3.0
    best = best_cost_point([lv], SLO, usd_per_hour=36.0, load_key="offered_rps")
    assert best is not None and best["offered_rps"] == 3.0
    del lv["good_output_tokens_per_s"]
    del lv["raw"]
    assert best_cost_point([lv], SLO, usd_per_hour=36.0, load_key="offered_rps") is None


def test_best_cost_point_rejects_an_unknown_token_basis() -> None:
    with pytest.raises(ValueError, match="token_basis"):
        best_cost_point([_pass_level(1)], SLO, usd_per_hour=36.0, token_basis="bits")


def test_visible_basis_differs_from_all_when_reasoning_tokens_exist() -> None:
    records = [
        ok(
            tokens=256,
            visible_tokens=64,
            reasoning_tokens=192,
            usage_completion_tokens=256,
        )
        for _ in range(100)
    ]
    lv = level(records, 1)
    assert lv["good_output_tokens_per_s"] == pytest.approx(2560.0)
    assert lv["good_visible_tokens_per_s"] == pytest.approx(640.0)
    all_ = best_cost_point([lv], SLO, usd_per_hour=36.0)
    vis = best_cost_point([lv], SLO, usd_per_hour=36.0, token_basis="visible")
    assert all_ is not None and vis is not None
    assert vis["token_basis"] == "visible"
    assert vis["cost_usd_per_million_tokens"] == pytest.approx(
        4 * all_["cost_usd_per_million_tokens"]
    )


def test_usage_completion_tokens_beat_the_client_count_for_all_generated_tokens() -> None:
    records = [ok(tokens=100, usage_completion_tokens=250) for _ in range(10)]
    s = summarize(records, SLO, 10.0)
    assert s["good_output_tokens_per_s"] == pytest.approx(250.0)
    assert s["output_tokens_per_s"] == pytest.approx(250.0)


def test_legacy_records_count_their_tokens_as_visible() -> None:
    s = summarize([ok(tokens=100) for _ in range(10)], SLO, 10.0)
    assert s["good_visible_tokens_per_s"] == pytest.approx(100.0)


def test_only_good_requests_count_toward_good_tokens() -> None:
    records = [ok(tokens=100), ok(tokens=100, e2e=25.0), failed(Outcome.ERROR)]
    s = summarize(records, SLO, 10.0)
    assert s["good_output_tokens_per_s"] == pytest.approx(10.0)
    assert s["output_tokens_per_s"] == pytest.approx(20.0)


# --- the record: outcome derivation, success consistency, JSON -------------------------------


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"status": 200, "success": True}, "ok"),
        ({"status": 429, "success": False}, "shed"),
        ({"status": 200, "success": False, "shed": True}, "shed"),
        ({"status": 500, "success": False}, "error"),
        ({"status": 0, "success": False}, "error"),
        ({"status": 200, "success": False}, "error"),
        ({"status": 400, "success": False}, "error"),
    ],
)
def test_outcome_is_derived_for_legacy_call_sites(kwargs: dict[str, Any], expected: str) -> None:
    r = RequestRecord(ttft_s=None, e2e_s=None, output_tokens=0, **kwargs)
    assert r.outcome == expected
    assert r.success is (expected == "ok")
    assert r.shed is (expected == "shed")


def test_success_is_kept_consistent_with_outcome() -> None:
    r = RequestRecord(
        ttft_s=1, e2e_s=1, output_tokens=1, status=200, success=True, outcome="upstream_truncated"
    )
    assert r.success is False
    r2 = RequestRecord(
        ttft_s=1, e2e_s=1, output_tokens=1, status=200, success=False, outcome=Outcome.OK
    )
    assert r2.success is True
    assert r2.outcome == "ok"
    assert type(r2.outcome) is str


def test_an_unknown_outcome_is_rejected() -> None:
    with pytest.raises(ValueError):
        RequestRecord(ttft_s=1, e2e_s=1, output_tokens=1, status=200, success=True, outcome="great")


def test_to_json_is_small_and_round_trips() -> None:
    legacy = ok()
    d = legacy.to_json()
    assert set(d) == {"ttft_s", "e2e_s", "output_tokens", "status", "success", "shed", "outcome"}
    assert RequestRecord.from_json(d) == legacy

    rich = ok(
        itl_samples=[0.01],
        inter_chunk_s=[0.02],
        ttft_reasoning_s=0.2,
        ttft_visible_s=1.0,
        visible_tokens=10,
        reasoning_tokens=20,
        usage_completion_tokens=30,
        usage_missing=False,
        sent_at=3.5,
    )
    d2 = rich.to_json()
    for key in (
        "itl_samples",
        "inter_chunk_s",
        "ttft_reasoning_s",
        "ttft_visible_s",
        "visible_tokens",
        "reasoning_tokens",
        "usage_completion_tokens",
        "sent_at",
    ):
        assert key in d2
    assert "usage_missing" not in d2
    assert RequestRecord.from_json(d2) == rich
    flagged = ok(usage_missing=True)
    assert flagged.to_json()["usage_missing"] is True
    assert RequestRecord.from_json(flagged.to_json()).usage_missing is True


def test_from_json_reads_old_jsonl_without_the_new_fields() -> None:
    old = {
        "ttft_s": 0.5,
        "e2e_s": 3.0,
        "output_tokens": 12,
        "status": 200,
        "success": True,
    }
    r = RequestRecord.from_json(old)
    assert r.outcome == "ok" and r.success is True and r.shed is False
    old_shed = {"ttft_s": None, "e2e_s": None, "output_tokens": 0, "status": 429, "success": False}
    assert RequestRecord.from_json(old_shed).outcome == "shed"
    with_extra = {**old, "something_new": 1}
    assert RequestRecord.from_json(with_extra).output_tokens == 12


# --- from a stream result --------------------------------------------------------------------


@dataclass
class FakeStreamResult:
    """A stand-in with the attribute names the protocol's StreamResult carries."""

    outcome: Outcome = Outcome.OK
    http_status: int = 200
    ttft_first_s: float | None = 0.4
    ttft_reasoning_s: float | None = 0.4
    ttft_visible_s: float | None = 1.2
    e2e_s: float | None = 5.0
    inter_chunk_s: list[float] = field(default_factory=lambda: [0.05, 0.07])
    itl_samples_s: list[float] = field(default_factory=lambda: [0.01, 0.02])
    reasoning_tokens: int = 30
    visible_tokens: int = 20
    client_tokens: int = 50
    usage_completion_tokens: int | None = 50
    usage_missing: bool = False
    finish_reason: str | None = "stop"
    error_type: str | None = None
    saw_done: bool = True
    continuous_usage: bool = False
    usage_reasoning_tokens: int | None = None


def test_from_stream_result_maps_every_field() -> None:
    r = RequestRecord.from_stream_result(FakeStreamResult(), sent_at=12.5)
    assert r.outcome == "ok" and r.success is True
    assert (r.status, r.ttft_s, r.ttft_reasoning_s, r.ttft_visible_s, r.e2e_s) == (
        200,
        0.4,
        0.4,
        1.2,
        5.0,
    )
    assert r.inter_chunk_s == [0.05, 0.07]
    assert r.itl_samples == [0.01, 0.02]
    assert (r.reasoning_tokens, r.visible_tokens, r.output_tokens) == (30, 20, 50)
    assert r.usage_completion_tokens == 50
    assert r.usage_missing is False
    assert r.sent_at == 12.5
    assert (r.finish_reason, r.error_type, r.saw_done) == ("stop", None, True)
    assert (r.continuous_usage, r.usage_reasoning_tokens) == (False, None)


def test_from_stream_result_for_a_shed_and_a_truncation() -> None:
    shed = RequestRecord.from_stream_result(
        FakeStreamResult(outcome=Outcome.SHED, http_status=429, ttft_first_s=None, e2e_s=None),
        sent_at=0.0,
    )
    assert shed.shed is True and shed.success is False
    trunc = RequestRecord.from_stream_result(
        FakeStreamResult(outcome=Outcome.UPSTREAM_TRUNCATED, usage_missing=True), sent_at=0.0
    )
    assert trunc.outcome == "upstream_truncated" and trunc.usage_missing is True


def test_from_stream_result_copies_the_lists() -> None:
    res = FakeStreamResult()
    r = RequestRecord.from_stream_result(res, sent_at=0.0)
    res.inter_chunk_s.append(9.9)
    assert r.inter_chunk_s == [0.05, 0.07]


def test_there_is_no_module_level_from_stream_result_alias() -> None:
    import harness.metrics as metrics

    assert not hasattr(metrics, "from_stream_result")


# --- percentile helper -----------------------------------------------------------------------


def test_percentile_skips_none_and_handles_the_edges() -> None:
    assert percentile([None, 1.0, 3.0], 50) == 2.0
    assert percentile([1, 2, 3, 4, 5], 99) == pytest.approx(4.96)


# --- killing mutants: exact percentiles, rounding, boundaries --------------------------------


def _ramp() -> list[RequestRecord]:
    """101 ok records whose every latency is a clean ramp, so each percentile is exact."""
    return [
        ok(
            ttft=i / 100,
            e2e=i / 10,
            itl_samples=[i / 1000],
            inter_chunk_s=[i / 500],
            ttft_reasoning_s=i / 200,
            ttft_visible_s=i / 50,
        )
        for i in range(101)
    ]


def test_every_reported_percentile_is_the_exact_rank() -> None:
    s = summarize(_ramp(), SLO, 10.0)
    assert s["ttft_p50_ms"] == 500.0
    assert s["ttft_p95_ms"] == 950.0
    assert s["ttft_p99_ms"] == 990.0
    assert s["e2e_p50_s"] == 5.0
    assert s["e2e_p95_s"] == 9.5
    assert s["e2e_p99_s"] == 9.9
    assert s["itl_p50_ms"] == 50.0
    assert s["itl_p95_ms"] == 95.0
    assert s["inter_chunk_p50_ms"] == 100.0
    assert s["inter_chunk_p95_ms"] == 190.0
    assert s["ttft_reasoning_p50_ms"] == 250.0
    assert s["ttft_reasoning_p95_ms"] == 475.0
    assert s["ttft_visible_p50_ms"] == 1000.0
    assert s["ttft_visible_p95_ms"] == 1900.0
    assert s["raw"]["ttft_p95_s"] == pytest.approx(0.95)
    assert s["raw"]["e2e_p99_s"] == pytest.approx(9.9)


def test_display_rounding_digits() -> None:
    records = [ok(tokens=1), failed(Outcome.SHED, status=429), failed(Outcome.SHED, status=429)]
    records.append(failed(Outcome.ERROR))
    s = summarize(records, SLO, 0.123456789)
    assert s["duration_s"] == 0.1235
    assert s["success_rate"] == 0.25
    assert s["success_among_admitted"] == 0.5
    one_of_three = summarize([ok(), failed(Outcome.ERROR), failed(Outcome.ERROR)], SLO, 3.0)
    assert one_of_three["success_rate"] == 0.3333
    assert one_of_three["goodput_fraction"] == 0.3333
    admitted_three = summarize(
        [ok(), failed(Outcome.ERROR), failed(Outcome.ERROR), failed(Outcome.SHED, status=429)],
        SLO,
        3.0,
    )
    assert admitted_three["success_among_admitted"] == 0.3333
    tokens = summarize([ok(tokens=1)], SLO, 3.0)
    assert tokens["good_output_tokens_per_s"] == 0.33
    assert tokens["good_visible_tokens_per_s"] == 0.33
    assert tokens["output_tokens_per_s"] == 0.33
    assert tokens["requests_per_s"] == 0.333


def test_rates_with_a_short_but_positive_duration() -> None:
    s = summarize([ok(tokens=3)], SLO, 0.5)
    assert s["duration_s"] == 0.5
    assert s["requests_per_s"] == 2.0
    assert s["output_tokens_per_s"] == 6.0
    assert s["raw"]["good_output_tokens_per_s"] == 6.0
    assert s["raw"]["good_visible_tokens_per_s"] == 6.0


def test_cost_per_million_is_exact_and_finite_for_small_rates() -> None:
    assert cost_per_million(36.0, 1000.0) == pytest.approx(10.0, rel=1e-9)
    assert cost_per_million(3.6, 0.5) == pytest.approx(3.6 / (0.5 * 3600 / 1e6), rel=1e-9)


def test_a_failed_record_with_latencies_is_still_not_good() -> None:
    truncated = RequestRecord(
        ttft_s=0.1,
        e2e_s=1.0,
        output_tokens=10,
        status=200,
        success=False,
        outcome=Outcome.UPSTREAM_TRUNCATED.value,
    )
    assert is_good(truncated, SLO) is False
    no_ttft = ok()
    no_ttft.ttft_s = None
    assert is_good(no_ttft, SLO) is False
    no_e2e = ok()
    no_e2e.e2e_s = None
    assert is_good(no_e2e, SLO) is False
    assert is_good(ok(), SLO) is True


def test_visible_tokens_without_reasoning_are_used_as_given() -> None:
    s = summarize([ok(tokens=100, visible_tokens=60) for _ in range(10)], SLO, 10.0)
    assert s["good_visible_tokens_per_s"] == pytest.approx(60.0)
    assert s["good_output_tokens_per_s"] == pytest.approx(100.0)
    only_reasoning = summarize([ok(tokens=100, reasoning_tokens=100) for _ in range(10)], SLO, 10.0)
    assert only_reasoning["good_visible_tokens_per_s"] == 0.0


def _p99_flag(n_ok: int, n_timeout: int, *, tie_at: float | None = None) -> bool:
    records = [ok(e2e=4.0) for _ in range(n_ok)]
    if tie_at is not None:
        records[0].e2e_s = tie_at
    records += [timeout() for _ in range(n_timeout)]
    return bool(summarize(records, SLO, 10.0, timeout_s=30.0)["p99_is_censored_lower_bound"])


def test_p99_censored_flag_follows_the_rank() -> None:
    assert _p99_flag(99, 1) is True  # n=100: rank 98.01, the upper point is the timeout
    assert _p99_flag(100, 1) is False  # n=101: rank is exactly 99, an ok value
    assert _p99_flag(99, 2) is True  # n=101: index 99 is a timeout
    assert _p99_flag(199, 1) is False  # n=200: rank 197.01, upper point 198 is an ok value
    assert _p99_flag(0, 1) is True  # a lone timeout
    assert _p99_flag(5, 0) is False
    assert _p99_flag(0, 0) is False


def test_an_imputed_value_sorts_after_an_equal_measured_one() -> None:
    # 99 ok at 4 s, one ok at 30 s (the timeout value), one timeout: index 99 is the measured
    # 30 s, so the p99 is a measurement, not a bound.
    assert _p99_flag(100, 1, tie_at=30.0) is False


def test_the_ceiling_note_texts() -> None:
    assert find_ceiling([], SLO)["note"] == "no levels to evaluate"
    assert find_ceiling([_pass_level(1)], SLO)["note"] == (
        "the full SLO held at every load tested; the ceiling is at or above the top level"
    )
    two_terms = {
        "offered_concurrency": 1,
        "goodput_fraction": 0.5,
        "success_rate": 0.5,
        "ttft_p95_ms": 400.0,
        "e2e_p99_s": 5.0,
    }
    for levels in ([two_terms], [_pass_level(0), {**two_terms, "offered_concurrency": 2}]):
        c = find_ceiling(levels, SLO)
        assert c["failed_terms"] == ["success_rate", "goodput"]
        assert "success_rate, goodput failed" in c["note"]


def test_raw_e2e_and_success_decide_not_the_rounded_display() -> None:
    lv = {
        "offered_concurrency": 1,
        "goodput_fraction": 1.0,
        "success_rate": 0.99,
        "ttft_p95_ms": 400.0,
        "e2e_p99_s": 20.0,
        "raw": {"e2e_p99_s": 20.0004, "success_rate": 0.98999},
    }
    assert level_passes(lv, SLO) == (False, ["e2e_p99", "success_rate"])
    lv["raw"] = {"e2e_p99_s": 19.0, "success_rate": 0.995}
    assert level_passes(lv, SLO) == (True, [])


def test_best_cost_point_prefers_raw_rates_and_falls_back_to_display() -> None:
    lv = _pass_level(1)
    lv["good_output_tokens_per_s"] = 100.0  # display
    lv["raw"]["good_output_tokens_per_s"] = 2000.0  # unrounded truth
    best = best_cost_point([lv], SLO, usd_per_hour=36.0)
    assert best is not None
    assert best["good_tokens_per_s"] == 2000.0
    del lv["raw"]["good_output_tokens_per_s"]
    best = best_cost_point([lv], SLO, usd_per_hour=36.0)
    assert best is not None
    assert best["good_tokens_per_s"] == 100.0
    # A level with no raw dict at all still reads the display rate.
    del lv["raw"]
    best = best_cost_point([lv], SLO, usd_per_hour=36.0)
    assert best is not None
    assert best["good_tokens_per_s"] == 100.0


def test_best_cost_point_skips_a_priceless_level_and_keeps_looking() -> None:
    no_tokens = level([ok(tokens=0) for _ in range(100)], 1)
    priced = level([ok(tokens=50) for _ in range(100)], 2)
    best = best_cost_point([no_tokens, priced], SLO, usd_per_hour=36.0)
    assert best is not None
    assert best["offered_concurrency"] == 2


def test_best_cost_point_tie_goes_to_the_lower_load() -> None:
    a = level([ok(tokens=50) for _ in range(100)], 1)
    b = level([ok(tokens=50) for _ in range(100)], 2)
    best = best_cost_point([b, a], SLO, usd_per_hour=36.0)
    assert best is not None
    assert best["offered_concurrency"] == 1


def test_from_json_defaults_and_each_field() -> None:
    empty = RequestRecord.from_json({})
    assert (empty.output_tokens, empty.status, empty.outcome) == (0, 0, "error")
    assert empty.success is False and empty.shed is False and empty.usage_missing is False
    # An explicit outcome wins over what status and success would derive.
    r = RequestRecord.from_json({"outcome": "timeout", "status": 0, "success": False})
    assert r.outcome == "timeout"
    assert RequestRecord.from_json({"shed": True, "status": 200}).outcome == "shed"
    assert RequestRecord.from_json({"success": True, "status": 200}).outcome == "ok"
    full = {
        "ttft_s": 0.5,
        "e2e_s": 3.0,
        "output_tokens": 12,
        "status": 200,
        "outcome": "ok",
        "itl_samples": [0.01],
        "inter_chunk_s": [0.02],
        "ttft_reasoning_s": 0.2,
        "ttft_visible_s": 0.9,
        "visible_tokens": 4,
        "reasoning_tokens": 8,
        "usage_completion_tokens": 12,
        "usage_missing": True,
        "sent_at": 2.5,
    }
    got = RequestRecord.from_json(full)
    assert got.to_json() == {**full, "success": True, "shed": False}


# --- review fixes -----------------------------------------------------------------------------
# S6: TTFT censoring only for timeouts that never saw a first token


def timeout_with_ttft(ttft: float, **kw: Any) -> RequestRecord:
    return RequestRecord(
        ttft_s=ttft,
        e2e_s=None,
        output_tokens=3,
        status=200,
        outcome=Outcome.TIMEOUT.value,
        **kw,
    )


def test_a_timeout_that_saw_a_first_token_keeps_its_ttft() -> None:
    records = [ok(ttft=0.5) for _ in range(90)] + [timeout_with_ttft(0.5) for _ in range(10)]
    s = summarize(records, SLO, 10.0, timeout_s=30.0)
    assert s["raw"]["ttft_p95_s"] == pytest.approx(0.5)
    assert s["ttft_p95_ms"] == 500.0
    assert s["ttft_p95_is_censored_lower_bound"] is False
    assert s["ttft_is_censored_lower_bound"] is False
    assert s["slo_checks"]["ttft_p95"] is True
    # The latency of the same timeouts is still censored at the deadline.
    assert s["raw"]["e2e_p99_s"] == pytest.approx(30.0)
    assert s["p99_is_censored_lower_bound"] is True


def test_a_timeout_ttft_is_not_censored_even_when_it_is_slow() -> None:
    records = [ok(ttft=0.5) for _ in range(90)] + [timeout_with_ttft(7.5) for _ in range(10)]
    s = summarize(records, SLO, 10.0, timeout_s=30.0)
    assert s["raw"]["ttft_p95_s"] == pytest.approx(7.5)  # measured, not the 30 s deadline
    assert s["ttft_p95_is_censored_lower_bound"] is False


def test_timeouts_without_a_first_token_are_censored_and_flagged() -> None:
    records = [ok(ttft=0.5) for _ in range(90)] + [timeout() for _ in range(10)]
    s = summarize(records, SLO, 10.0, timeout_s=30.0)
    assert s["raw"]["ttft_p95_s"] == pytest.approx(30.0)
    assert s["ttft_p95_is_censored_lower_bound"] is True
    assert s["ttft_is_censored_lower_bound"] is True


def test_the_ttft_flags_follow_each_reported_percentile_rank() -> None:
    # 99 measured + 1 censored: only the p99 rank lands in the censored tail.
    one = summarize([ok() for _ in range(99)] + [timeout()], SLO, 10.0, timeout_s=30.0)
    assert one["ttft_p95_is_censored_lower_bound"] is False
    assert one["ttft_is_censored_lower_bound"] is True  # p99 is a reported TTFT percentile
    # 40 measured + 60 censored: the median is already a lower bound.
    most = summarize(
        [ok() for _ in range(40)] + [timeout() for _ in range(60)], SLO, 10.0, timeout_s=30.0
    )
    assert most["ttft_is_censored_lower_bound"] is True
    # Nothing censored: no flag.
    clean = summarize([ok() for _ in range(10)], SLO, 10.0)
    assert clean["ttft_is_censored_lower_bound"] is False
    assert clean["ttft_p95_is_censored_lower_bound"] is False


def test_mixed_timeouts_censor_only_those_without_a_first_token() -> None:
    records = (
        [ok(ttft=0.5) for _ in range(8)]
        + [timeout_with_ttft(0.9)]
        + [timeout()]  # 10 records: 8 ok, 1 observed, 1 censored
    )
    s = summarize(records, SLO, 10.0, timeout_s=30.0)
    # sorted TTFTs: 0.5 x8, 0.9, 30.0 -> p95 rank 8.55 interpolates 0.9..30
    assert s["raw"]["ttft_p95_s"] == pytest.approx(0.9 + (30.0 - 0.9) * 0.55)
    assert s["ttft_p95_is_censored_lower_bound"] is True


def test_completed_only_population_has_no_ttft_censoring_flag() -> None:
    records = [ok() for _ in range(90)] + [timeout() for _ in range(10)]
    s = summarize(records, SLO, 10.0, population="completed_only")
    assert s["ttft_p95_is_censored_lower_bound"] is False
    assert s["ttft_is_censored_lower_bound"] is False


# S8: the fields that explain a failure survive the record and the JSONL


def test_failure_fields_round_trip_through_json_and_default_to_omitted() -> None:
    plain = ok()
    d = plain.to_json()
    for key in (
        "finish_reason",
        "error_type",
        "saw_done",
        "continuous_usage",
        "usage_reasoning_tokens",
    ):
        assert key not in d
    rich = failed(
        Outcome.UPSTREAM_TRUNCATED,
        status=200,
        finish_reason="stop",
        error_type="upstream_truncated",
        saw_done=True,
        continuous_usage=True,
        usage_reasoning_tokens=7,
    )
    d2 = rich.to_json()
    assert d2["finish_reason"] == "stop"
    assert d2["error_type"] == "upstream_truncated"
    assert d2["saw_done"] is True
    assert d2["continuous_usage"] is True
    assert d2["usage_reasoning_tokens"] == 7
    assert RequestRecord.from_json(d2) == rich
    assert RequestRecord.from_json({}).finish_reason is None
    assert RequestRecord.from_json({}).saw_done is False


def test_from_stream_result_carries_the_failure_fields() -> None:
    res = FakeStreamResult(
        outcome=Outcome.LENGTH_TRUNCATED,
        finish_reason="length",
        error_type="finish_x",
        saw_done=False,
        continuous_usage=True,
        usage_reasoning_tokens=11,
    )
    r = RequestRecord.from_stream_result(res, sent_at=0.0)
    assert RequestRecord.from_stream_result(FakeStreamResult(), sent_at=0.0).saw_done is True
    assert r.finish_reason == "length"
    assert r.error_type == "finish_x"
    assert r.saw_done is False
    assert r.continuous_usage is True
    assert r.usage_reasoning_tokens == 11
    again = RequestRecord.from_json(r.to_json())
    assert again == r


# S9: say when the cost's token count includes client estimates


def test_no_estimate_note_when_every_good_request_has_a_usage_count() -> None:
    s = summarize([ok(usage_completion_tokens=256) for _ in range(10)], SLO, 10.0)
    assert s["good_requests_without_usage"] == 0
    assert s["good_requests_token_estimated"] == 0
    assert "token_basis_note" not in s


def test_good_requests_without_usage_are_counted_and_noted() -> None:
    records = [ok(usage_completion_tokens=256) for _ in range(6)] + [ok() for _ in range(4)]
    s = summarize(records, SLO, 10.0)
    assert s["good_requests_without_usage"] == 4
    assert s["good_requests_token_estimated"] == 4
    note = s["token_basis_note"]
    assert "includes estimates" in note
    assert "4 of 10 good requests use the client" in note


def test_only_good_requests_count_toward_the_estimate_counts() -> None:
    records = [ok(usage_completion_tokens=5), ok(e2e=25.0), failed(Outcome.ERROR), timeout()]
    s = summarize(records, SLO, 10.0, timeout_s=30.0)
    assert s["good_requests_without_usage"] == 0
    assert "token_basis_note" not in s


def test_usage_missing_flag_counts_as_without_usage() -> None:
    s = summarize([ok(usage_missing=True) for _ in range(3)], SLO, 10.0)
    assert s["good_requests_without_usage"] == 3
    assert "token_basis_note" in s


def test_visible_basis_uses_usage_minus_reasoning_when_both_exist() -> None:
    rec = ok(
        tokens=10,
        visible_tokens=7,
        reasoning_tokens=3,
        usage_completion_tokens=40,
        usage_reasoning_tokens=30,
    )
    s = summarize([rec], SLO, 1.0)
    assert s["raw"]["good_visible_tokens_per_s"] == pytest.approx(10.0)  # 40 - 30, not 7
    assert s["raw"]["good_output_tokens_per_s"] == pytest.approx(40.0)


def test_visible_basis_falls_back_to_the_client_visible_count() -> None:
    no_reasoning_usage = ok(
        tokens=10, visible_tokens=7, reasoning_tokens=3, usage_completion_tokens=40
    )
    no_completion_usage = ok(
        tokens=10, visible_tokens=7, reasoning_tokens=3, usage_reasoning_tokens=30
    )
    for rec in (no_reasoning_usage, no_completion_usage):
        assert summarize([rec], SLO, 1.0)["raw"]["good_visible_tokens_per_s"] == pytest.approx(7.0)


def test_visible_usage_difference_never_goes_negative() -> None:
    rec = ok(usage_completion_tokens=5, usage_reasoning_tokens=9)
    assert summarize([rec], SLO, 1.0)["raw"]["good_visible_tokens_per_s"] == 0.0


# NIT a: duplicate load values and non-finite rates


def test_find_ceiling_rejects_duplicate_load_values() -> None:
    with pytest.raises(ValueError, match=r"duplicate.*offered_concurrency.*2"):
        find_ceiling([_pass_level(1), _pass_level(2), _fail_level(2)], SLO)


def test_best_cost_point_rejects_duplicate_load_values() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        best_cost_point([_pass_level(1), _pass_level(1)], SLO, usd_per_hour=36.0)


def test_duplicate_check_uses_the_chosen_load_key() -> None:
    a = {**_pass_level(1), "offered_rps": 3.0}
    b = {**_pass_level(2), "offered_rps": 3.0}
    assert find_ceiling([a, b], SLO)["ceiling"] == 2  # distinct concurrency: fine
    with pytest.raises(ValueError, match="offered_rps"):
        find_ceiling([a, b], SLO, load_key="offered_rps")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_best_cost_point_skips_a_level_with_a_non_finite_rate(bad: float) -> None:
    first = _pass_level(1)
    first["raw"] = {**first["raw"], "good_output_tokens_per_s": bad}
    first["good_output_tokens_per_s"] = bad
    later = _pass_level(2)
    best = best_cost_point([first, later], SLO, usd_per_hour=36.0)
    assert best is not None
    assert best["offered_concurrency"] == 2  # the bad level did not block the later one


def test_cost_per_million_has_no_finite_cost_for_a_non_finite_rate() -> None:
    assert cost_per_million(36.0, float("nan")) is None
    assert cost_per_million(36.0, float("inf")) is None


def test_each_ttft_flag_has_its_own_rank() -> None:
    # 96 measured + 4 censored: the p95 rank (index 95) is measured, so only a lower rank lies
    # below the censored tail; p99 is inside it.
    s = summarize(
        [ok() for _ in range(96)] + [timeout() for _ in range(4)], SLO, 10.0, timeout_s=30.0
    )
    assert s["ttft_p95_is_censored_lower_bound"] is False
    assert s["ttft_is_censored_lower_bound"] is True
    # 100 measured + 1 censored: the p99 rank is exactly the 100th measured value.
    s = summarize([ok() for _ in range(100)] + [timeout()], SLO, 10.0, timeout_s=30.0)
    assert s["ttft_p95_is_censored_lower_bound"] is False
    assert s["ttft_is_censored_lower_bound"] is False


def test_the_ttft_median_is_checked_on_its_own() -> None:
    # A measured TTFT above the deadline sorts after the imputed ones (the client cannot produce
    # this, but summarize takes any records), so a censored value can sit at the median while
    # p95 and p99 are measured.
    records = [ok(ttft=100.0)] + [timeout(), timeout()]
    s = summarize(records, SLO, 10.0, timeout_s=30.0)
    assert s["ttft_p95_is_censored_lower_bound"] is False
    assert s["ttft_is_censored_lower_bound"] is True


def test_the_estimate_note_appears_for_either_count_and_reads_exactly() -> None:
    flagged = summarize([ok(usage_completion_tokens=5, usage_missing=True)], SLO, 10.0)
    assert (flagged["good_requests_without_usage"], flagged["good_requests_token_estimated"]) == (
        1,
        0,
    )
    assert flagged["token_basis_note"] == (
        "0 of 1 good requests use the client's token estimate and 1 lack an engine usage count, "
        "so the primary cost token count includes estimates (one token per streamed delta, "
        "which undercounts under MTP and so overstates cost)"
    )


# --- second review: every reported e2e percentile in the censored tail is flagged -------------


def test_e2e_p95_in_the_censored_tail_is_flagged() -> None:
    # 6 ok at 4 s, 4 timeouts censored at 30 s: n=10, p95 rank 8.55, upper point index 9.
    records = [ok(e2e=4.0) for _ in range(6)] + [timeout() for _ in range(4)]
    s = summarize(records, SLO, 10.0, timeout_s=30.0)
    assert s["raw"]["e2e_p99_s"] == pytest.approx(30.0)
    assert s["e2e_p95_s"] == 30.0  # the deadline, an imputed value, not a measurement
    assert s["e2e_is_censored_lower_bound"] is True
    assert s["e2e_p50_s"] == 4.0  # the median still lies on measured values


def test_e2e_flag_is_false_without_timeouts_and_under_completed_only() -> None:
    clean = summarize([ok(e2e=4.0) for _ in range(10)], SLO, 10.0)
    assert clean["e2e_is_censored_lower_bound"] is False
    records = [ok(e2e=4.0) for _ in range(6)] + [timeout() for _ in range(4)]
    s = summarize(records, SLO, 10.0, population="completed_only")
    assert s["e2e_is_censored_lower_bound"] is False


def test_e2e_flag_covers_the_median_and_p95_not_only_p99() -> None:
    # 4 ok, 6 timeouts: the median (rank 4.5, upper index 5) is already a timeout.
    median = summarize(
        [ok(e2e=4.0) for _ in range(4)] + [timeout() for _ in range(6)], SLO, 10.0, timeout_s=30.0
    )
    assert median["e2e_is_censored_lower_bound"] is True
    # The p99 flag alone is not enough when a measured request is slower than the deadline: 94 ok
    # at 4 s, 5 timeouts at 30 s and one measured 99 s request. p99 lands on the measured 99 s
    # value, p95 on a timeout: the p99 flag is False but the e2e flag is True.
    records = [ok(e2e=4.0) for _ in range(94)] + [timeout() for _ in range(5)] + [ok(e2e=99.0)]
    s = summarize(records, SLO, 10.0, timeout_s=30.0)
    assert s["p99_is_censored_lower_bound"] is False
    assert s["e2e_is_censored_lower_bound"] is True


def test_e2e_flag_per_percentile_boundaries() -> None:
    # 96 ok + 4 timeouts: p95 rank 94.05 (indices 94, 95, both ok): measured. p99 is censored.
    s = summarize(
        [ok(e2e=4.0) for _ in range(96)] + [timeout() for _ in range(4)], SLO, 10.0, timeout_s=30.0
    )
    assert s["p99_is_censored_lower_bound"] is True
    assert s["e2e_is_censored_lower_bound"] is True
    # 100 ok, 1 timeout: p99 rank 99 -> measured: nothing censored among the reported percentiles.
    t = summarize([ok(e2e=4.0) for _ in range(100)] + [timeout()], SLO, 10.0, timeout_s=30.0)
    assert t["p99_is_censored_lower_bound"] is False
    assert t["e2e_is_censored_lower_bound"] is False


def test_a_null_outcome_in_a_jsonl_row_is_derived_like_a_missing_one() -> None:
    base = {"ttft_s": 0.5, "e2e_s": 3.0, "output_tokens": 12, "status": 200, "success": True}
    assert RequestRecord.from_json({**base, "outcome": None}).outcome == "ok"
    shed = {"ttft_s": None, "e2e_s": None, "output_tokens": 0, "status": 429, "outcome": None}
    assert RequestRecord.from_json(shed).outcome == "shed"
    assert RequestRecord.from_json({**base, "outcome": ""}).outcome == "ok"
    err = {"ttft_s": None, "e2e_s": None, "output_tokens": 0, "status": 500, "outcome": None}
    assert RequestRecord.from_json(err).outcome == "error"
    with pytest.raises(ValueError):  # an unknown name is still refused
        RequestRecord.from_json({**base, "outcome": "bogus"})


def test_e2e_flag_follows_each_reported_percentile_on_its_own() -> None:
    # Measured requests slower than the deadline let an imputed value sit mid-ranking, so one
    # percentile can land on it while the others land on measurements.
    def flag(fast: int, slow: int) -> bool:
        records = [ok(e2e=4.0) for _ in range(fast)] + [timeout()]
        records += [ok(e2e=99.0) for _ in range(slow)]
        return bool(summarize(records, SLO, 10.0, timeout_s=30.0)["e2e_is_censored_lower_bound"])

    # n=11: only the median has an exact rank (5) and it is the timeout; p95 and p99 are 99 s.
    assert flag(5, 5) is True
    # one request either side moves the median off the timeout (rank 5 is then a measurement).
    assert flag(4, 6) is False
    assert flag(6, 4) is False
    # n=21: p95 has the exact rank 19, the timeout; the median and p99 are measurements.
    assert flag(19, 1) is True
    assert flag(18, 2) is False
    assert flag(20, 0) is True  # n=21, the timeout is last: p99 rank 19.8 -> index 20 is it
