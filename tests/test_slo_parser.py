"""The SLO file parses, and the goodput/ceiling math matches a fixed fixture.

The fixture numbers below are synthetic inputs invented to exercise the arithmetic.
They are not a measurement of any model; they are a unit test of the functions that
summarise a real run. Keeping the math under test means a surface can trust the
goodput and ceiling numbers the harness prints.
"""

from __future__ import annotations

from pathlib import Path

from harness.metrics import RequestRecord, find_ceiling, is_good, percentile, summarize
from harness.slo import Slo, load_slo

REPO = Path(__file__).resolve().parents[1]


def _slo() -> Slo:
    return Slo(
        prompt_tokens=512,
        output_tokens=256,
        ttft_p95_ms=2000,
        e2e_p99_s=20,
        success_rate=0.99,
        goodput_fraction=0.95,
    )


def test_slo_yaml_parses_to_pinned_targets() -> None:
    slo = load_slo(REPO / "loadtest" / "slo.yaml")
    assert slo.prompt_tokens == 512
    assert slo.output_tokens == 256
    assert slo.ttft_p95_ms == 2000
    assert slo.e2e_p99_s == 20
    assert slo.success_rate == 0.99
    assert slo.goodput_fraction == 0.95
    # The per-request bounds derive from the distributional targets.
    assert slo.ttft_bound_s == 2.0
    assert slo.e2e_bound_s == 20.0


def test_percentile_linear_interpolation() -> None:
    assert percentile([], 50) is None
    assert percentile([5.0], 99) == 5.0
    # For [1,2,3,4], p50 sits halfway between the 2nd and 3rd values.
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([1, 2, 3, 4], 0) == 1
    assert percentile([1, 2, 3, 4], 100) == 4


def test_is_good_requires_success_and_both_bounds() -> None:
    slo = _slo()
    good = RequestRecord(ttft_s=0.5, e2e_s=5.0, output_tokens=256, status=200, success=True)
    slow_ttft = RequestRecord(ttft_s=3.0, e2e_s=5.0, output_tokens=256, status=200, success=True)
    slow_e2e = RequestRecord(ttft_s=0.5, e2e_s=25.0, output_tokens=256, status=200, success=True)
    failed = RequestRecord(ttft_s=None, e2e_s=None, output_tokens=0, status=500, success=False)
    assert is_good(good, slo) is True
    assert is_good(slow_ttft, slo) is False   # first token too late
    assert is_good(slow_e2e, slo) is False    # finished too late
    assert is_good(failed, slo) is False


def test_summarize_goodput_and_success_on_fixture() -> None:
    slo = _slo()
    # 8 good, 1 slow (success but misses the latency bound), 1 hard failure.
    records = []
    for _ in range(8):
        records.append(RequestRecord(ttft_s=0.4, e2e_s=4.0, output_tokens=256, status=200, success=True))
    records.append(RequestRecord(ttft_s=0.4, e2e_s=25.0, output_tokens=256, status=200, success=True))
    records.append(RequestRecord(ttft_s=None, e2e_s=None, output_tokens=0, status=0, success=False))

    s = summarize(records, slo, duration_s=10.0)
    assert s["offered"] == 10
    assert s["completed"] == 9          # nine returned a valid response
    assert s["good"] == 8               # eight met both bounds
    assert s["success_rate"] == 0.9     # 9 / 10
    assert s["goodput_fraction"] == 0.8  # 8 / 10
    # Throughput divides completed output tokens by the wall time.
    assert s["output_tokens_per_s"] == round(9 * 256 / 10.0, 2)
    assert s["good_output_tokens_per_s"] == round(8 * 256 / 10.0, 2)
    # This level misses the 95% goodput target, so slo_met is False.
    assert s["slo_met"] is False


def _level(
    load: int, goodput: float, *, e2e_p99_s: float = 5.0, success: float = 1.0
) -> dict[str, float]:
    """A full level summary: every SLO term is present, as ``summarize`` produces them."""
    return {
        "offered_concurrency": load,
        "goodput_fraction": goodput,
        "success_rate": success,
        "ttft_p95_ms": 400.0,
        "e2e_p99_s": e2e_p99_s,
    }


def test_find_ceiling_crosses_between_two_levels() -> None:
    slo = _slo()  # goodput target 0.95
    levels = [
        _level(1, 0.99),
        _level(2, 0.97),
        _level(4, 0.90),
        _level(8, 0.60),
    ]
    ceiling = find_ceiling(levels, slo)
    assert ceiling["ceiling_concurrency"] == 2
    assert ceiling["first_failing_concurrency"] == 4
    assert ceiling["failed_terms"] == ["goodput"]


def test_find_ceiling_all_levels_pass() -> None:
    slo = _slo()
    levels = [_level(1, 0.99), _level(2, 0.98)]
    ceiling = find_ceiling(levels, slo)
    assert ceiling["ceiling_concurrency"] == 2
    assert ceiling["first_failing_concurrency"] is None


def test_find_ceiling_none_pass() -> None:
    slo = _slo()
    levels = [_level(1, 0.5)]
    ceiling = find_ceiling(levels, slo)
    assert ceiling["ceiling_concurrency"] is None
    assert ceiling["first_failing_concurrency"] == 1
