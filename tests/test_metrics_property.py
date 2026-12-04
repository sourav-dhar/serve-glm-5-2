"""Property tests for the metric math (hypothesis). Inputs are synthetic."""

from __future__ import annotations

from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from harness.metrics import RequestRecord, find_ceiling, level_passes, percentile, summarize
from harness.protocol import Outcome
from harness.slo import Slo

SLO = Slo(512, 256, ttft_p95_ms=2000, e2e_p99_s=20, success_rate=0.99, goodput_fraction=0.95)
TIMEOUT_S = 60.0

_NOT_OK = [o for o in Outcome if o not in (Outcome.OK, Outcome.TIMEOUT)]


@st.composite
def ok_records(draw: st.DrawFn) -> RequestRecord:
    ttft = draw(st.floats(min_value=0.0, max_value=5.0, allow_nan=False))
    e2e = draw(st.floats(min_value=ttft, max_value=40.0, allow_nan=False))
    return RequestRecord(
        ttft_s=ttft,
        e2e_s=e2e,
        output_tokens=draw(st.integers(0, 500)),
        status=200,
        success=True,
    )


@st.composite
def failed_records(draw: st.DrawFn) -> RequestRecord:
    outcome = draw(st.sampled_from(_NOT_OK))
    return RequestRecord(
        ttft_s=None, e2e_s=None, output_tokens=0, status=500, success=False, outcome=outcome.value
    )


def timeout_record() -> RequestRecord:
    return RequestRecord(
        ttft_s=None,
        e2e_s=None,
        output_tokens=0,
        status=0,
        success=False,
        outcome=Outcome.TIMEOUT.value,
    )


any_records = st.lists(
    st.one_of(ok_records(), failed_records(), st.just(timeout_record())), max_size=40
)
floats = st.floats(min_value=0.0, max_value=1000.0, allow_nan=False)


def summ(records: list[RequestRecord]) -> dict[str, Any]:
    return summarize(records, SLO, 10.0, timeout_s=TIMEOUT_S)


@given(st.lists(floats, min_size=1, max_size=50))
def test_percentiles_lie_within_min_and_max_and_are_monotone(xs: list[float]) -> None:
    values = [percentile(xs, p) for p in (0, 25, 50, 75, 95, 99, 100)]
    assert all(v is not None for v in values)
    nums = [v for v in values if v is not None]
    assert nums[0] == min(xs)
    assert nums[-1] == max(xs)
    assert all(min(xs) <= v <= max(xs) for v in nums)
    assert nums == sorted(nums)


@given(any_records)
def test_summary_percentiles_are_ordered(records: list[RequestRecord]) -> None:
    s = summ(records)
    if s["raw"]["e2e_p99_s"] is not None:
        assert s["e2e_p50_s"] <= s["e2e_p95_s"] <= s["e2e_p99_s"]
    if s["raw"]["ttft_p95_s"] is not None:
        assert s["ttft_p50_ms"] <= s["ttft_p95_ms"] <= s["ttft_p99_ms"]


@given(any_records)
def test_adding_a_timeout_never_lowers_p99(records: list[RequestRecord]) -> None:
    before = summ(records)["raw"]["e2e_p99_s"]
    after = summ([*records, timeout_record()])["raw"]["e2e_p99_s"]
    assert after is not None
    assert before is None or after >= before


@given(any_records, failed_records())
def test_adding_a_failed_request_never_raises_goodput(
    records: list[RequestRecord], extra: RequestRecord
) -> None:
    before = summ(records)["raw"]
    after = summ([*records, extra])["raw"]
    assert after["goodput_fraction"] <= before["goodput_fraction"]
    assert after["success_rate"] <= before["success_rate"]


@given(any_records)
def test_the_outcome_counts_add_up_to_offered(records: list[RequestRecord]) -> None:
    s = summ(records)
    total = sum(s[f"n_{o.value}"] for o in Outcome)
    assert total == s["offered"] == len(records)
    assert s["good"] <= s["completed"] <= s["offered"]


@given(any_records)
def test_slo_met_agrees_with_the_level_pass(records: list[RequestRecord]) -> None:
    s = summ(records)
    passed, terms = level_passes(s, SLO)
    assert passed == s["slo_met"]
    assert passed == (terms == [])


@given(any_records, st.randoms(use_true_random=False))
def test_shuffling_records_leaves_the_summary_unchanged(
    records: list[RequestRecord], rnd: Any
) -> None:
    shuffled = list(records)
    rnd.shuffle(shuffled)
    assert summ(shuffled) == summ(records)


@settings(deadline=None)
@given(st.lists(any_records, min_size=1, max_size=6))
def test_the_ceiling_level_passes_and_the_first_failing_level_fails(
    level_records: list[list[RequestRecord]],
) -> None:
    levels = []
    for i, recs in enumerate(level_records):
        s = summ(recs)
        s["offered_concurrency"] = i + 1
        levels.append(s)
    c = find_ceiling(levels, SLO)
    flags = [lv["slo_met"] for lv in levels]
    if c["ceiling"] is not None:
        assert all(flags[: c["ceiling"]])  # every level up to the ceiling passes
    if c["first_failing"] is not None:
        assert flags[c["first_failing"] - 1] is False
        assert c["ceiling"] == c["first_failing"] - 1 or c["ceiling"] is None
    if c["ceiling"] is None and c["first_failing"] is not None:
        assert c["first_failing"] == 1
    if c["first_failing"] is None:
        assert all(flags)
