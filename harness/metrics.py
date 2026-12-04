"""The metric math: percentiles, goodput, and the concurrency ceiling.

This module is pure arithmetic over measured records, with no I/O and no network, so
the same functions produce the numbers in a run and are checked against a fixed
fixture in the tests. Nothing here invents a value; it summarises records the load
client actually collected.

The goodput rule, stated once:

    A request is *good* when it succeeded (a valid response, not a 5xx or a timeout)
    and its TTFT stayed under the SLO's TTFT bound and its end-to-end latency stayed
    under the SLO's latency bound. Goodput is the count of good requests over the
    count offered. A 429 response (shed or rate-limited) counts in the offered
    denominator as a failed request; success among admitted requests is reported
    alongside it. Success rate and goodput are reported side by side so shedding is
    visible as shedding, not as a crash.

    Status: `summarize` reports `success_rate` (completed over offered, so a 429 already
    counts against it) and the raw `shed` count. The admitted-only success figure
    named above is added in WP-04.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

from .slo import Slo


@dataclass
class RequestRecord:
    """One request's measured outcome."""

    ttft_s: Optional[float]          # None if no token ever arrived
    e2e_s: Optional[float]           # None if the request failed before completing
    output_tokens: int
    status: int                      # HTTP status, or 0 for a transport failure
    success: bool                    # a valid completion returned
    shed: bool = False               # refused with a clean 429 (rate limit / admission)
    itl_samples: List[float] = field(default_factory=list)

    def to_json(self) -> dict:
        d = asdict(self)
        # Keep the JSONL small: drop the per-token samples unless present.
        if not self.itl_samples:
            d.pop("itl_samples", None)
        return d


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    """Linear-interpolated percentile of ``values`` (``p`` in [0, 100]).

    Returns ``None`` for an empty input. Implemented without numpy so the metric
    math has no heavy dependency and runs anywhere the tests run.
    """
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    rank = (p / 100.0) * (len(xs) - 1)
    low = int(rank)
    high = min(low + 1, len(xs) - 1)
    frac = rank - low
    return xs[low] + (xs[high] - xs[low]) * frac


def is_good(record: RequestRecord, slo: Slo) -> bool:
    """Whether a record counts toward goodput under the SLO bounds."""
    if not record.success or record.ttft_s is None or record.e2e_s is None:
        return False
    return record.ttft_s <= slo.ttft_bound_s and record.e2e_s <= slo.e2e_bound_s


def summarize(records: Sequence[RequestRecord], slo: Slo, duration_s: float) -> Dict:
    """Aggregate a level's records into the numbers a surface reports.

    ``duration_s`` is the wall-clock length of the level, used for the throughput
    rates. All latency figures are in seconds unless the key says ``_ms``.
    """
    offered = len(records)
    completed = [r for r in records if r.success]
    good = [r for r in records if is_good(r, slo)]
    shed = [r for r in records if r.shed]

    ttfts = [r.ttft_s for r in completed if r.ttft_s is not None]
    e2es = [r.e2e_s for r in completed if r.e2e_s is not None]
    itls: List[float] = []
    for r in completed:
        itls.extend(r.itl_samples)

    total_output = sum(r.output_tokens for r in completed)
    good_output = sum(r.output_tokens for r in good)

    def rate(n: float) -> float:
        return n / duration_s if duration_s > 0 else 0.0

    summary = {
        "offered": offered,
        "completed": len(completed),
        "good": len(good),
        "shed": len(shed),
        "duration_s": round(duration_s, 4),
        "success_rate": round(len(completed) / offered, 4) if offered else 0.0,
        "goodput_fraction": round(len(good) / offered, 4) if offered else 0.0,
        "requests_per_s": round(rate(len(completed)), 3),
        "output_tokens_per_s": round(rate(total_output), 2),
        "good_output_tokens_per_s": round(rate(good_output), 2),
        "ttft_p50_ms": _ms(percentile(ttfts, 50)),
        "ttft_p95_ms": _ms(percentile(ttfts, 95)),
        "ttft_p99_ms": _ms(percentile(ttfts, 99)),
        "e2e_p50_s": _round(percentile(e2es, 50)),
        "e2e_p95_s": _round(percentile(e2es, 95)),
        "e2e_p99_s": _round(percentile(e2es, 99)),
        "itl_p50_ms": _ms(percentile(itls, 50)),
        "itl_p95_ms": _ms(percentile(itls, 95)),
    }
    summary["slo_met"] = _slo_met(summary, slo)
    return summary


def _slo_met(summary: Dict, slo: Slo) -> bool:
    """Whether this level met every SLO target at once."""
    checks = [
        (summary["ttft_p95_ms"] is not None and summary["ttft_p95_ms"] <= slo.ttft_p95_ms),
        (summary["e2e_p99_s"] is not None and summary["e2e_p99_s"] <= slo.e2e_p99_s),
        (summary["success_rate"] >= slo.success_rate),
        (summary["goodput_fraction"] >= slo.goodput_fraction),
    ]
    return all(checks)


def find_ceiling(levels: List[Dict], slo: Slo) -> Dict:
    """The concurrency ceiling: the highest offered load that still met goodput.

    ``levels`` is the per-level summary list, each item carrying its
    ``offered_concurrency`` and ``goodput_fraction``. The ceiling is the largest
    concurrency whose goodput stayed at or above the target before the first level
    that fell below it. If every level met the target, the ceiling is at or beyond
    the top level tested (say so, do not extrapolate). If none did, the ceiling is
    below the smallest level tested.
    """
    ordered = sorted(levels, key=lambda x: x["offered_concurrency"])
    target = slo.goodput_fraction

    last_good: Optional[int] = None
    first_bad: Optional[int] = None
    for level in ordered:
        if level["goodput_fraction"] >= target:
            last_good = level["offered_concurrency"]
        else:
            first_bad = level["offered_concurrency"]
            break

    if last_good is None:
        return {
            "ceiling_concurrency": None,
            "note": "goodput target not met even at the smallest load tested; the ceiling is below it",
            "first_failing_concurrency": first_bad,
            "target_goodput": target,
        }
    if first_bad is None:
        return {
            "ceiling_concurrency": last_good,
            "note": "goodput target held at every load tested; the ceiling is at or above the top level",
            "first_failing_concurrency": None,
            "target_goodput": target,
        }
    return {
        "ceiling_concurrency": last_good,
        "note": f"goodput crossed below {target:.0%} between {last_good} and {first_bad} concurrent",
        "first_failing_concurrency": first_bad,
        "target_goodput": target,
    }


def _ms(value: Optional[float]) -> Optional[float]:
    return round(value * 1000.0, 1) if value is not None else None


def _round(value: Optional[float]) -> Optional[float]:
    return round(value, 3) if value is not None else None
