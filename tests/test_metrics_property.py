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


def _passing_level(n: int) -> list[RequestRecord]:
    return [
        RequestRecord(ttft_s=0.4, e2e_s=4.0, output_tokens=10, status=200, success=True)
        for _ in range(n)
    ]


def _failing_level(n: int, kind: str, outcome: Outcome) -> list[RequestRecord]:
    """``n`` good records plus one that breaks the SLO (n is at most 20, so one miss in n + 1
    records is below the 99% success rate and the 95% goodput)."""
    records = _passing_level(n)
    if kind == "failed":
        records.append(
            RequestRecord(
                ttft_s=None,
                e2e_s=None,
                output_tokens=0,
                status=500,
                success=False,
                outcome=outcome.value,
            )
        )
    elif kind == "timeout":
        records.append(timeout_record())
    else:  # one request over the latency bound: goodput and p99 both fail
        records.append(
            RequestRecord(ttft_s=0.4, e2e_s=25.0, output_tokens=10, status=200, success=True)
        )
    return records


@st.composite
def pass_fail_patterns(draw: st.DrawFn) -> list[tuple[bool, list[RequestRecord]]]:
    """Per level: (it must pass, its records), built to pass or to fail on purpose."""
    pattern = draw(st.lists(st.booleans(), min_size=1, max_size=8))
    levels = []
    for passes in pattern:
        n = draw(st.integers(1, 20))
        if passes:
            levels.append((True, _passing_level(n)))
        else:
            kind = draw(st.sampled_from(["failed", "timeout", "slow"]))
            outcome = draw(st.sampled_from(_NOT_OK))
            levels.append((False, _failing_level(n, kind, outcome)))
    return levels


@settings(deadline=None)
@given(pass_fail_patterns())
def test_the_ceiling_is_the_last_level_of_the_leading_all_pass_run(
    pattern: list[tuple[bool, list[RequestRecord]]],
) -> None:
    levels = []
    for i, (_, recs) in enumerate(pattern):
        s = summ(recs)
        s["offered_concurrency"] = (i + 1) * 4
        levels.append(s)
    # The records were built to pass or fail, and the summaries agree.
    assert [lv["slo_met"] for lv in levels] == [p for p, _ in pattern]

    lead = 0
    while lead < len(pattern) and pattern[lead][0]:
        lead += 1
    c = find_ceiling(levels, SLO)
    assert c["ceiling"] == (None if lead == 0 else levels[lead - 1]["offered_concurrency"])
    assert c["first_failing"] == (
        None if lead == len(pattern) else levels[lead]["offered_concurrency"]
    )
    # A pass above the first failure never extends the ceiling.
    if lead < len(pattern):
        assert c["ceiling"] is None or c["ceiling"] < c["first_failing"]
