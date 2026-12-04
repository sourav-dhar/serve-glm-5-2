"""The metric math: percentiles, goodput, the full-SLO ceiling and the best-cost point.

This module is pure arithmetic over measured records, with no I/O and no network, so
the same functions produce the numbers in a run and are checked against a fixed
fixture in the tests. Nothing here invents a value; it summarises records the load
client actually collected. The definitions are FACTS section 5.

The goodput rule, stated once:

    A request is *good* when it succeeded (a valid response, not a 5xx or a timeout)
    and its TTFT stayed under the SLO's TTFT bound and its end-to-end latency stayed
    under the SLO's latency bound. Goodput is the count of good requests over the
    count offered. A 429 response (shed or rate-limited) counts in the offered
    denominator as a failed request; success among admitted requests is reported
    alongside it. Success rate and goodput are reported side by side so shedding is
    visible as shedding, not as a crash.

    Status: `summarize` reports `success_rate` (ok over offered, so a 429 already counts
    against it), `success_among_admitted` (ok over offered minus shed and rate-limited),
    and a separate count for every outcome. Every pass or fail is decided on unrounded
    values; the rounded numbers are for display only.

Other rules, all predeclared so the choice is visible in every summary:

- **Percentile population.** The default, ``ok_plus_censored_timeouts``, takes the
  requests sent inside the measurement window and admitted, and within those the ``ok``
  requests plus timeouts censored at the timeout value. A timeout that had already seen its
  first token keeps that measured TTFT (only its latency is censored); a timeout with no first
  token is censored at the timeout value for TTFT too. A percentile that falls in the censored
  tail is a lower bound (``e2e_is_censored_lower_bound`` for any reported end-to-end percentile
  (p50, p95, p99) with ``p99_is_censored_lower_bound`` for p99 alone, ``ttft_p95_is_censored_lower_bound``,
  and ``ttft_is_censored_lower_bound`` for any reported TTFT percentile). The alternative,
  ``completed_only``, takes ``ok`` requests only. The name is echoed in the summary as
  ``percentile_population``.
- **Which TTFT binds.** The SLO term binds to first-token TTFT. The reasoning and visible
  variants are reported beside it, never in its place.
- **Window.** A request belongs to the measurement window by its send time, so a request
  sent inside the window that finishes during the drain still counts.
- **Tokens.** The primary good-token rate counts every generated token (the engine's
  ``usage.completion_tokens`` when present, else the client count) of good requests. The
  visible-only rate is secondary: ``usage.completion_tokens - usage reasoning tokens`` when both
  exist, else the client's visible count. The client count is one per streamed delta, an estimate
  that undercounts under MTP, so each summary reports ``good_requests_without_usage`` and
  ``good_requests_token_estimated`` and adds a ``token_basis_note`` when either is non-zero.
  The two counts are equal for every record the parser builds (no usage count means
  ``usage_missing``). They differ only for a hand-built or legacy record that has a usage count
  but is flagged ``usage_missing``: it is counted without usage, not as estimated.
- **Level pass.** A level passes only if TTFT p95, e2e p99, success rate and goodput all
  meet the SLO. The ceiling is the highest contiguous pass; the best-cost point is the
  cheapest passing level and need not be contiguous.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from typing import Any, Protocol

from .protocol import Outcome
from .slo import Slo

POPULATION_DEFAULT = "ok_plus_censored_timeouts"
POPULATION_COMPLETED_ONLY = "completed_only"
POPULATIONS = (POPULATION_DEFAULT, POPULATION_COMPLETED_ONLY)
TOKEN_BASES = ("all", "visible")

_OUTCOME_VALUES = tuple(o.value for o in Outcome)


class StreamResultLike(Protocol):
    """The attributes of the protocol's ``StreamResult`` that a record copies.

    Duck-typed so this module does not import the parser's result class.
    """

    @property
    def outcome(self) -> str: ...
    @property
    def http_status(self) -> int: ...
    @property
    def ttft_first_s(self) -> float | None: ...
    @property
    def ttft_reasoning_s(self) -> float | None: ...
    @property
    def ttft_visible_s(self) -> float | None: ...
    @property
    def e2e_s(self) -> float | None: ...
    @property
    def inter_chunk_s(self) -> Sequence[float]: ...
    @property
    def itl_samples_s(self) -> Sequence[float]: ...
    @property
    def reasoning_tokens(self) -> int: ...
    @property
    def visible_tokens(self) -> int: ...
    @property
    def client_tokens(self) -> int: ...
    @property
    def usage_completion_tokens(self) -> int | None: ...
    @property
    def usage_missing(self) -> bool: ...
    @property
    def usage_reasoning_tokens(self) -> int | None: ...
    @property
    def finish_reason(self) -> str | None: ...
    @property
    def error_type(self) -> str | None: ...
    @property
    def saw_done(self) -> bool: ...
    @property
    def continuous_usage(self) -> bool: ...


def _derive_outcome(status: int, success: bool, shed: bool) -> str:
    """The outcome of a legacy record that carries only status, success and shed."""
    if shed or status == 429:
        return Outcome.SHED.value
    if success:
        return Outcome.OK.value
    return Outcome.ERROR.value  # a 5xx, a transport failure (status 0) or an empty stream


@dataclass
class RequestRecord:
    """One request's measured outcome.

    ``outcome`` is the one source of truth. ``success`` and ``shed`` are kept for old call
    sites and old JSONL, and are made consistent with it on construction: ``success`` is
    True exactly when the outcome is ``ok``, and ``shed`` is True exactly when it is
    ``shed``. When ``outcome`` is left empty it is derived from status, success and shed.
    """

    ttft_s: float | None  # first-token TTFT; None if no token ever arrived
    e2e_s: float | None  # None if the request failed before completing
    output_tokens: int  # tokens the client counted
    status: int  # HTTP status, or 0 for a transport failure
    success: bool = False  # derived from outcome (see the class docstring)
    shed: bool = False  # derived from outcome
    itl_samples: list[float] = field(default_factory=list)
    outcome: str = ""
    ttft_reasoning_s: float | None = None
    ttft_visible_s: float | None = None
    inter_chunk_s: list[float] = field(default_factory=list)
    visible_tokens: int = 0
    reasoning_tokens: int = 0
    usage_completion_tokens: int | None = None
    usage_missing: bool = False
    sent_at: float | None = None  # seconds on the run clock, for the measurement window
    # What explains a failure (L-34: stop reasons and truncation per request). Omitted from the
    # JSON when at their defaults.
    finish_reason: str | None = None
    error_type: str | None = None
    saw_done: bool = False
    continuous_usage: bool = False
    usage_reasoning_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.outcome:
            self.outcome = Outcome(self.outcome).value  # unknown names raise ValueError
        else:
            self.outcome = _derive_outcome(self.status, self.success, self.shed)
        self.success = self.outcome == Outcome.OK.value
        self.shed = self.outcome == Outcome.SHED.value

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        # Keep the JSONL small: drop empty lists and unset optional fields.
        for key in ("itl_samples", "inter_chunk_s"):
            if not d[key]:
                del d[key]
        for key in (
            "ttft_reasoning_s",
            "ttft_visible_s",
            "usage_completion_tokens",
            "sent_at",
            "finish_reason",
            "error_type",
            "usage_reasoning_tokens",
        ):
            if d[key] is None:
                del d[key]
        for key in ("visible_tokens", "reasoning_tokens"):
            if d[key] == 0:
                del d[key]
        for key in ("usage_missing", "saw_done", "continuous_usage"):
            if not d[key]:
                del d[key]
        return d

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> RequestRecord:
        """Read a record written by ``to_json``, in the old or the new field names."""
        return cls(
            ttft_s=d.get("ttft_s"),
            e2e_s=d.get("e2e_s"),
            output_tokens=int(d.get("output_tokens", 0)),
            status=int(d.get("status", 0)),
            success=bool(d.get("success")),
            shed=bool(d.get("shed")),
            itl_samples=list(d.get("itl_samples", [])),
            outcome=str(d.get("outcome") or ""),  # null or missing: derive from the legacy fields
            ttft_reasoning_s=d.get("ttft_reasoning_s"),
            ttft_visible_s=d.get("ttft_visible_s"),
            inter_chunk_s=list(d.get("inter_chunk_s", [])),
            visible_tokens=int(d.get("visible_tokens", 0)),
            reasoning_tokens=int(d.get("reasoning_tokens", 0)),
            usage_completion_tokens=d.get("usage_completion_tokens"),
            usage_missing=bool(d.get("usage_missing")),
            sent_at=d.get("sent_at"),
            finish_reason=d.get("finish_reason"),
            error_type=d.get("error_type"),
            saw_done=bool(d.get("saw_done")),
            continuous_usage=bool(d.get("continuous_usage")),
            usage_reasoning_tokens=d.get("usage_reasoning_tokens"),
        )

    @classmethod
    def from_stream_result(cls, result: StreamResultLike, *, sent_at: float) -> RequestRecord:
        """Build a record from a parsed stream (duck-typed; see ``StreamResultLike``)."""
        return cls(
            ttft_s=result.ttft_first_s,
            e2e_s=result.e2e_s,
            output_tokens=result.client_tokens,
            status=result.http_status,
            itl_samples=list(result.itl_samples_s),
            outcome=str(Outcome(result.outcome).value),
            ttft_reasoning_s=result.ttft_reasoning_s,
            ttft_visible_s=result.ttft_visible_s,
            inter_chunk_s=list(result.inter_chunk_s),
            visible_tokens=result.visible_tokens,
            reasoning_tokens=result.reasoning_tokens,
            usage_completion_tokens=result.usage_completion_tokens,
            usage_missing=result.usage_missing,
            sent_at=sent_at,
            finish_reason=result.finish_reason,
            error_type=result.error_type,
            saw_done=result.saw_done,
            continuous_usage=result.continuous_usage,
            usage_reasoning_tokens=result.usage_reasoning_tokens,
        )


def percentile(values: Sequence[float | None], p: float) -> float | None:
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


def _generated_tokens(r: RequestRecord) -> int:
    """Every generated token: the engine's usage count when present, else the client's.

    The client count is one per streamed delta: an estimate that undercounts under MTP. Callers
    that price tokens report how many records fell back to it (see ``_without_usage``).
    """
    if r.usage_completion_tokens is not None:
        return r.usage_completion_tokens
    return r.output_tokens


def _visible_tokens(r: RequestRecord) -> int:
    """Visible answer tokens.

    The engine's completion count minus its reasoning count when it reports both; else the
    client's visible count. A legacy record that separated nothing counts all as visible.
    """
    if r.usage_completion_tokens is not None and r.usage_reasoning_tokens is not None:
        return max(r.usage_completion_tokens - r.usage_reasoning_tokens, 0)
    if r.visible_tokens or r.reasoning_tokens:
        return r.visible_tokens
    return r.output_tokens


def _slo_checks(
    ttft_p95_s: float | None,
    e2e_p99_s: float | None,
    success_rate: float | None,
    goodput_fraction: float | None,
    slo: Slo,
) -> dict[str, bool]:
    """The four SLO terms on unrounded values. A missing value fails its term."""
    return {
        "ttft_p95": ttft_p95_s is not None and ttft_p95_s <= slo.ttft_bound_s,
        "e2e_p99": e2e_p99_s is not None and e2e_p99_s <= slo.e2e_p99_s,
        "success_rate": success_rate is not None and success_rate >= slo.success_rate,
        "goodput": goodput_fraction is not None and goodput_fraction >= slo.goodput_fraction,
    }


def _rank_is_censored(uncensored: Sequence[float], censored: Sequence[float], p: float) -> bool:
    """Whether the rank of percentile ``p`` lands on an imputed (censored) value.

    A percentile at such a rank is a lower bound, not a measurement. On a tie between a measured
    and an imputed value the imputed one sorts last, which keeps the flag conservative.
    """
    if not censored:
        return False
    n = len(uncensored) + len(censored)
    rank = (p / 100.0) * (n - 1)
    low = int(rank)
    index = low if rank == low else low + 1  # the upper interpolation point has weight
    pop = sorted([(v, 0) for v in uncensored] + [(v, 1) for v in censored])
    return pop[index][1] == 1


def summarize(
    records: Sequence[RequestRecord],
    slo: Slo,
    duration_s: float,
    *,
    timeout_s: float | None = None,
    window: tuple[float, float] | None = None,
    population: str = POPULATION_DEFAULT,
) -> dict[str, Any]:
    """Aggregate a level's records into the numbers a surface reports.

    ``duration_s`` is the wall-clock length of the level, used for the throughput
    rates. All latency figures are in seconds unless the key says ``_ms``.

    ``window`` is ``(start, end)`` on the run clock: a record is in when
    ``start <= sent_at < end``; records without ``sent_at`` are always in. ``timeout_s`` is
    the whole-request deadline timeouts are censored at; it is required when the default
    population meets a timeout record, and never guessed.

    Pass or fail is decided on the unrounded values in ``raw``; the other numbers are
    rounded for display.
    """
    if population not in POPULATIONS:
        raise ValueError(f"unknown percentile population {population!r}; use one of {POPULATIONS}")

    if window is not None:
        start, end = window
        inside = [r for r in records if r.sent_at is None or start <= r.sent_at < end]
    else:
        inside = list(records)
    excluded_by_window = len(records) - len(inside)

    counts = dict.fromkeys(_OUTCOME_VALUES, 0)
    for r in inside:
        counts[r.outcome] += 1

    offered = len(inside)
    ok = [r for r in inside if r.success]
    good = [r for r in inside if is_good(r, slo)]
    n_timeout = counts[Outcome.TIMEOUT.value]
    n_shed = counts[Outcome.SHED.value]
    n_rate_limited = counts[Outcome.RATE_LIMITED.value]
    admitted = offered - n_shed - n_rate_limited

    censor = population == POPULATION_DEFAULT
    censored: list[float] = []  # one imputed latency per timeout
    ttft_censored: list[float] = []  # imputed only for timeouts that never saw a first token
    ttft_observed: list[float] = []  # a timeout's measured TTFT stays measured
    if censor and n_timeout:
        if timeout_s is None:
            raise ValueError(
                "timeout_s is required: a timeout record exists and the "
                f"{POPULATION_DEFAULT!r} population censors it at the timeout value"
            )
        censored = [timeout_s] * n_timeout
        for r in inside:
            if r.outcome == Outcome.TIMEOUT.value:
                if r.ttft_s is None:
                    ttft_censored.append(timeout_s)
                else:
                    ttft_observed.append(r.ttft_s)

    ttft_uncensored = [r.ttft_s for r in ok if r.ttft_s is not None] + ttft_observed
    ttfts = ttft_uncensored + ttft_censored
    e2e_ok = [r.e2e_s for r in ok if r.e2e_s is not None]
    e2es = e2e_ok + censored
    itls: list[float] = []
    chunks: list[float] = []
    for r in ok:
        itls.extend(r.itl_samples)
        chunks.extend(r.inter_chunk_s)
    ttft_reasoning = [r.ttft_reasoning_s for r in ok if r.ttft_reasoning_s is not None]
    ttft_visible = [r.ttft_visible_s for r in ok if r.ttft_visible_s is not None]

    def rate(n: float) -> float:
        return n / duration_s if duration_s > 0 else 0.0

    total_tokens = sum(_generated_tokens(r) for r in ok)
    good_tokens = sum(_generated_tokens(r) for r in good)
    good_visible = sum(_visible_tokens(r) for r in good)

    estimated = sum(1 for r in good if r.usage_completion_tokens is None)
    without_usage = sum(1 for r in good if r.usage_completion_tokens is None or r.usage_missing)
    ttft_flags = [_rank_is_censored(ttft_uncensored, ttft_censored, p) for p in (50, 95, 99)]
    e2e_flag = any(_rank_is_censored(e2e_ok, censored, p) for p in (50, 95, 99))

    ttft_p95_s = percentile(ttfts, 95)
    e2e_p99_s = percentile(e2es, 99)
    success_rate = len(ok) / offered if offered else 0.0
    goodput_fraction = len(good) / offered if offered else 0.0
    checks = _slo_checks(ttft_p95_s, e2e_p99_s, success_rate, goodput_fraction, slo)

    summary: dict[str, Any] = {
        "offered": offered,
        "completed": len(ok),
        "good": len(good),
        "shed": n_shed,
        "duration_s": round(duration_s, 4),
        "success_rate": round(success_rate, 4),
        "success_among_admitted": round(len(ok) / admitted, 4) if admitted else None,
        "goodput_fraction": round(goodput_fraction, 4),
        "n_ok": counts[Outcome.OK.value],
        "n_length_truncated": counts[Outcome.LENGTH_TRUNCATED.value],
        "n_upstream_truncated": counts[Outcome.UPSTREAM_TRUNCATED.value],
        "n_empty_visible_answer": counts[Outcome.EMPTY_VISIBLE_ANSWER.value],
        "n_error": counts[Outcome.ERROR.value],
        "n_timeout": n_timeout,
        "n_shed": n_shed,
        "n_rate_limited": n_rate_limited,
        "excluded_by_window": excluded_by_window,
        "requests_per_s": round(rate(len(ok)), 3),
        "output_tokens_per_s": round(rate(total_tokens), 2),
        "good_output_tokens_per_s": round(rate(good_tokens), 2),
        "good_visible_tokens_per_s": round(rate(good_visible), 2),
        "good_requests_without_usage": without_usage,
        "good_requests_token_estimated": estimated,
        "percentile_population": population,
        "p99_is_censored_lower_bound": _rank_is_censored(e2e_ok, censored, 99),
        "e2e_is_censored_lower_bound": e2e_flag,
        "ttft_p95_is_censored_lower_bound": ttft_flags[1],
        "ttft_is_censored_lower_bound": any(ttft_flags),
        "ttft_p50_ms": _ms(percentile(ttfts, 50)),
        "ttft_p95_ms": _ms(ttft_p95_s),
        "ttft_p99_ms": _ms(percentile(ttfts, 99)),
        "ttft_reasoning_p50_ms": _ms(percentile(ttft_reasoning, 50)),
        "ttft_reasoning_p95_ms": _ms(percentile(ttft_reasoning, 95)),
        "ttft_visible_p50_ms": _ms(percentile(ttft_visible, 50)),
        "ttft_visible_p95_ms": _ms(percentile(ttft_visible, 95)),
        "e2e_p50_s": _round(percentile(e2es, 50)),
        "e2e_p95_s": _round(percentile(e2es, 95)),
        "e2e_p99_s": _round(e2e_p99_s),
        "itl_p50_ms": _ms(percentile(itls, 50)),
        "itl_p95_ms": _ms(percentile(itls, 95)),
        "inter_chunk_p50_ms": _ms(percentile(chunks, 50)),
        "inter_chunk_p95_ms": _ms(percentile(chunks, 95)),
        "slo_checks": checks,
        "slo_met": all(checks.values()),
        "raw": {
            "ttft_p95_s": ttft_p95_s,
            "e2e_p99_s": e2e_p99_s,
            "success_rate": success_rate,
            "goodput_fraction": goodput_fraction,
            "good_output_tokens_per_s": rate(good_tokens),
            "good_visible_tokens_per_s": rate(good_visible),
        },
    }
    if without_usage or estimated:
        summary["token_basis_note"] = (
            f"{estimated} of {len(good)} good requests use the client's token estimate and "
            f"{without_usage} lack an engine usage count, so the primary cost token count "
            "includes estimates (one token per streamed delta, which undercounts under MTP and "
            "so overstates cost)"
        )
    return summary


def level_passes(level: Mapping[str, Any], slo: Slo) -> tuple[bool, list[str]]:
    """Whether a level summary passes every SLO term, and which terms failed.

    Reads each term from the level's ``raw`` (unrounded) values when present, else from the
    display values. A level missing a term, or with a ``None`` percentile, fails that term.
    """
    raw: Mapping[str, Any] = level.get("raw") or {}

    def pick(raw_key: str, display_key: str, scale: float = 1.0) -> float | None:
        if raw.get(raw_key) is not None:
            return float(raw[raw_key])
        shown = level.get(display_key)
        return None if shown is None else float(shown) * scale

    checks = _slo_checks(
        pick("ttft_p95_s", "ttft_p95_ms", 0.001),
        pick("e2e_p99_s", "e2e_p99_s"),
        pick("success_rate", "success_rate"),
        pick("goodput_fraction", "goodput_fraction"),
        slo,
    )
    failed = [term for term, passed in checks.items() if not passed]
    return (not failed, failed)


def _by_load(levels: Sequence[Mapping[str, Any]], load_key: str) -> list[Mapping[str, Any]]:
    """Levels sorted by ``load_key``; a repeated load value is refused.

    Two levels at the same load would make the answer depend on their order in the input.
    """
    ordered = sorted(levels, key=lambda lv: lv[load_key])
    for a, b in pairwise(ordered):
        if a[load_key] == b[load_key]:
            raise ValueError(
                f"duplicate {load_key} value {a[load_key]!r}: each load level may appear once"
            )
    return ordered


def find_ceiling(
    levels: Sequence[Mapping[str, Any]],
    slo: Slo,
    *,
    load_key: str = "offered_concurrency",
) -> dict[str, Any]:
    """The full-SLO ceiling: the highest contiguous pass.

    ``levels`` is the per-level summary list, each carrying ``load_key`` and the SLO terms
    (see :func:`level_passes`). A level passes only if TTFT p95, e2e p99, success rate and
    goodput all meet the SLO. The ceiling is the last level before the first failure; a
    pass above a failing level is ignored. If every level passes, the ceiling is at or
    beyond the top level tested (say so, do not extrapolate). If none does, the ceiling is
    below the smallest level tested.

    The result has ``ceiling``, ``first_failing``, ``failed_terms`` (of the first failing
    level), ``target_goodput``, ``load_key`` and ``note``. When ``load_key`` is
    ``offered_concurrency`` it also carries ``ceiling_concurrency`` and
    ``first_failing_concurrency`` for older callers.
    """
    ordered = _by_load(levels, load_key)
    target = slo.goodput_fraction

    last_good: Any = None
    first_bad: Any = None
    failed_terms: list[str] = []
    for lv in ordered:
        passed, terms = level_passes(lv, slo)
        if passed:
            last_good = lv[load_key]
        else:
            first_bad = lv[load_key]
            failed_terms = terms
            break

    if first_bad is None and last_good is None:
        note = "no levels to evaluate"
    elif last_good is None:
        note = f"the full SLO was not met even at the smallest load tested; the ceiling is below it ({', '.join(failed_terms)} failed)"
    elif first_bad is None:
        note = "the full SLO held at every load tested; the ceiling is at or above the top level"
    else:
        note = (
            f"the full SLO held up to {last_good} and failed at {first_bad} "
            f"({', '.join(failed_terms)} failed); a pass above {first_bad} would not count"
        )

    result: dict[str, Any] = {
        "load_key": load_key,
        "ceiling": last_good,
        "first_failing": first_bad,
        "failed_terms": failed_terms,
        "target_goodput": target,
        "note": note,
    }
    if load_key == "offered_concurrency":
        result["ceiling_concurrency"] = last_good
        result["first_failing_concurrency"] = first_bad
    return result


def cost_per_million(usd_per_hour: float, tokens_per_s: float | None) -> float | None:
    """Dollars per million tokens at a steady token rate; None when there is no finite cost."""
    if tokens_per_s is None or not math.isfinite(tokens_per_s) or tokens_per_s <= 0:
        return None
    return usd_per_hour / (tokens_per_s * 3600.0 / 1_000_000.0)


def best_cost_point(
    levels: Sequence[Mapping[str, Any]],
    slo: Slo,
    usd_per_hour: float,
    *,
    load_key: str = "offered_concurrency",
    token_basis: str = "all",
) -> dict[str, Any] | None:
    """The passing level with the lowest cost per million SLO-compliant output tokens.

    Every SLO term must pass at the level; contiguity with the ceiling is not required, so
    the point can sit above the first failing level. ``token_basis`` is ``"all"`` (every
    generated token of good requests, the primary metric) or ``"visible"``. Returns None
    when no level passes or the good-token rate is zero or missing.
    """
    if token_basis not in TOKEN_BASES:
        raise ValueError(f"unknown token_basis {token_basis!r}; use one of {TOKEN_BASES}")
    key = "good_output_tokens_per_s" if token_basis == "all" else "good_visible_tokens_per_s"

    best: dict[str, Any] | None = None
    for lv in _by_load(levels, load_key):
        if not level_passes(lv, slo)[0]:
            continue
        raw: Mapping[str, Any] = lv.get("raw") or {}
        tokens_per_s = raw.get(key)
        if tokens_per_s is None:
            tokens_per_s = lv.get(key)
        cost = cost_per_million(usd_per_hour, tokens_per_s)
        if cost is None or tokens_per_s is None:
            continue
        if best is None or cost < best["cost_usd_per_million_tokens"]:
            best = {
                load_key: lv[load_key],
                "cost_usd_per_million_tokens": cost,
                "token_basis": token_basis,
                "good_tokens_per_s": float(tokens_per_s),
            }
    return best


def _ms(value: float | None) -> float | None:
    return round(value * 1000.0, 1) if value is not None else None


def _round(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None
