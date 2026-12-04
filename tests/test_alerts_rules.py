"""SuccessRateBelowSLO counts every outcome except the two exclusions (WP-04 step 11).

``promtool test rules observability/tests/alerts_test.yaml`` is the authoritative check and
runs here when the binary is installed. Without it, a small evaluator re-computes the alert
ratio in Python from the *same* input series and from the matchers parsed out of the real
``alerts.yaml`` expression, so the intent (truncated, shed, error and pool_timeout count
against the success rate; unauthorized and rate_limited do not) is still tested.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
ALERTS = ROOT / "observability" / "alerts.yaml"
RULE_TESTS = ROOT / "observability" / "tests" / "alerts_test.yaml"

NUMERATOR = 'sum(rate(gateway_requests_total{outcome="ok"}[5m]))'
# No ok series is an EMPTY vector, not 0; `or vector(0)` makes it 0 so a total outage still pages.
WRAPPED_NUMERATOR = f"({NUMERATOR} or vector(0))"
DENOMINATOR = 'sum(rate(gateway_requests_total{outcome!~"unauthorized|rate_limited"}[5m]))'
MIN_VOLUME = 0.1  # requests per second below which the ratio is not judged
ALERT = "SuccessRateBelowSLO"


def _success_rule() -> dict[str, Any]:
    groups = yaml.safe_load(ALERTS.read_text())["groups"]
    rules = [r for g in groups for r in g["rules"] if r.get("alert") == ALERT]
    assert len(rules) == 1
    rule: dict[str, Any] = rules[0]
    return rule


def _norm(expr: str) -> str:
    return " ".join(expr.split())


# --- the rule text ---------------------------------------------------------------------


def test_success_rate_expr_is_exactly_ok_over_everything_but_the_two_exclusions() -> None:
    expr = _norm(_success_rule()["expr"])
    assert expr == (f"{WRAPPED_NUMERATOR} / {DENOMINATOR} < 0.99 and {DENOMINATOR} > {MIN_VOLUME}")
    assert NUMERATOR in expr  # the ok selector is still the numerator
    # The denominator is NOT wrapped: with no traffic at all the alert must stay silent.
    assert f"({DENOMINATOR} or" not in expr and f"{DENOMINATOR} or vector" not in expr


def test_success_rate_expr_has_no_clamp() -> None:
    """clamp_min(denominator, 1) made the ratio equal the ok rate below 1 req/s (issue #66)."""
    assert "clamp_min" not in _success_rule()["expr"]


def test_dashboard_success_panel_uses_the_same_unclamped_ratio() -> None:
    dashboard = json.loads((ROOT / "observability" / "dashboards" / "goodput.json").read_text())
    exprs = [
        target["expr"]
        for panel in dashboard["panels"]
        for target in panel.get("targets", [])
        if NUMERATOR in target["expr"]
    ]
    assert exprs, "the success-rate panel is gone"
    for expr in exprs:
        assert DENOMINATOR in expr and "clamp_min" not in expr


def test_success_rate_rule_keeps_its_severity_and_hold_time() -> None:
    rule = _success_rule()
    assert rule["for"] == "5m"
    assert rule["labels"] == {"severity": "critical"}


def test_description_no_longer_claims_shedding_is_excluded() -> None:
    desc = _success_rule()["annotations"]["description"]
    assert "not clean 429 shedding" not in desc
    assert "shed" in desc and "truncated" in desc and "by design" in desc


# --- a tiny evaluator for the rule ------------------------------------------------------

_SERIES = re.compile(r"^(?P<name>\w+)\{(?P<labels>.*)\}$")
_LABEL = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
_VALUES = re.compile(r"^(?P<start>[\d.]+)\+(?P<step>[\d.]+)x(?P<n>\d+)$")
_MINUTES = re.compile(r"^(\d+)m$")


def _parse_series(entry: dict[str, str], interval_s: float) -> tuple[dict[str, str], list[float]]:
    match = _SERIES.match(entry["series"])
    assert match, entry["series"]
    labels = dict(_LABEL.findall(match.group("labels")))
    values = _VALUES.match(entry["values"])
    assert values, f"only the start+stepxN notation is supported: {entry['values']}"
    start, step, n = float(values["start"]), float(values["step"]), int(values["n"])
    assert interval_s > 0
    return labels, [start + step * i for i in range(n + 1)]


def _rate(samples: list[float], interval_s: float, at_s: float, window_s: float = 300.0) -> float:
    """Counter rate over ``window_s`` ending at ``at_s``, for a steady series."""
    hi = int(at_s // interval_s)
    lo = int((at_s - window_s) // interval_s)
    return (samples[hi] - samples[lo]) / ((hi - lo) * interval_s)


def _matchers(expr: str) -> tuple[str, re.Pattern[str]]:
    """The numerator's exact outcome and the denominator's excluded-outcome regex, from the rule."""
    ok = re.search(r'outcome="(\w+)"', expr)
    excluded = re.search(r'outcome!~"([^"]+)"', expr)
    assert ok and excluded, expr
    return ok.group(1), re.compile(excluded.group(1))  # Prometheus anchors: use fullmatch


def _threshold(expr: str) -> float:
    match = re.search(r"<\s*([\d.]+)\s+and\b", _norm(expr))
    assert match, expr
    return float(match.group(1))


def _min_volume(expr: str) -> float:
    """The `... > N` guard after `and`: the denominator rate below which nothing fires."""
    match = re.search(r"\band\s+.*\}\[\d+m\]\)\)\s*>\s*([\d.]+)\s*$", _norm(expr))
    assert match, expr
    return float(match.group(1))


def _evaluate(
    numerator: float | None,
    denominator: float | None,
    *,
    wrapped: bool,
    threshold: float,
    min_volume: float,
) -> tuple[bool, float]:
    """PromQL semantics of ``(num [or vector(0)]) / den < threshold and den > min_volume``.

    ``None`` is an EMPTY vector (no series matched the selector). An empty operand makes a
    binary operation empty, so nothing fires, unless ``or vector(0)`` replaced an empty
    numerator with 0. 0 / 0 is NaN and ``NaN < x`` is false (the sample is dropped).
    """
    if numerator is None and wrapped:
        numerator = 0.0
    if numerator is None or denominator is None:
        return False, float("nan")
    if denominator == 0:
        ratio = float("nan") if numerator == 0 else float("inf")
    else:
        ratio = numerator / denominator
    return (ratio < threshold) and (denominator > min_volume), ratio


def _ratio_fires(test: dict[str, Any], eval_s: float) -> tuple[bool, float]:
    expr = _success_rule()["expr"]
    ok_label, excluded = _matchers(expr)
    interval_s = _to_seconds(test["interval"])
    ok_rates: list[float] = []
    den_rates: list[float] = []
    for entry in test["input_series"]:
        labels, samples = _parse_series(entry, interval_s)
        rate = _rate(samples, interval_s, eval_s)
        outcome = labels["outcome"]
        if outcome == ok_label:
            ok_rates.append(rate)
        if not excluded.fullmatch(outcome):  # outcome!~"..." keeps everything else
            den_rates.append(rate)
    # sum() over zero matching series is an empty vector, over some series a number.
    return _evaluate(
        sum(ok_rates) if ok_rates else None,
        sum(den_rates) if den_rates else None,
        wrapped="or vector(0)" in _norm(expr),
        threshold=_threshold(expr),
        min_volume=_min_volume(expr),
    )


def _to_seconds(duration: str) -> float:
    match = _MINUTES.match(duration)
    assert match, duration
    return int(match.group(1)) * 60.0


def _cases() -> list[Any]:
    tests = yaml.safe_load(RULE_TESTS.read_text())["tests"]
    cases = []
    for i, test in enumerate(tests):
        for check in test["alert_rule_test"]:
            if check["alertname"] == ALERT and check["eval_time"] != "3m":
                cases.append(pytest.param(test, check, id=f"test{i}@{check['eval_time']}"))
    return cases


@pytest.mark.parametrize(("test", "check"), _cases())
def test_rule_test_inputs_fire_or_stay_quiet_as_the_file_expects(
    test: dict[str, Any], check: dict[str, Any]
) -> None:
    eval_s = _to_seconds(check["eval_time"])
    fires, ratio = _ratio_fires(test, eval_s)
    expected = bool(check["exp_alerts"])
    assert fires == expected, f"ratio {ratio:.4f}"


def test_the_rule_test_file_covers_the_required_scenarios() -> None:
    tests = yaml.safe_load(RULE_TESTS.read_text())["tests"]
    by_outcomes = [{_parse_series(e, 60.0)[0]["outcome"] for e in t["input_series"]} for t in tests]
    fired = [bool(t["alert_rule_test"][-1]["exp_alerts"]) for t in tests]
    # Mixed ok + shed + truncated fires; ok + the two exclusions only does not.
    assert {"ok", "shed", "truncated"} <= by_outcomes[0] and fired[0]
    negative = by_outcomes.index({"ok", "unauthorized", "rate_limited"})
    assert not fired[negative]
    # A later label counts without a rule change.
    assert any(
        "pool_timeout" in outcomes and f for outcomes, f in zip(by_outcomes, fired, strict=True)
    )


def test_expected_annotations_match_alerts_yaml() -> None:
    """promtool compares annotations exactly; a drifted description would fail only in CI."""
    want = _success_rule()["annotations"]
    tests = yaml.safe_load(RULE_TESTS.read_text())["tests"]
    for t in tests:
        for check in t["alert_rule_test"]:
            for alert in check["exp_alerts"]:
                assert alert["exp_annotations"] == want
                assert alert["exp_labels"] == _success_rule()["labels"]


def test_old_denominator_would_have_stayed_green_on_a_truncated_stream() -> None:
    """Regression: with `ok|error` as the denominator the truncated-only case never paged."""
    tests = yaml.safe_load(RULE_TESTS.read_text())["tests"]
    truncated_only = tests[1]
    interval_s = _to_seconds(truncated_only["interval"])
    rates = {
        _parse_series(e, interval_s)[0]["outcome"]: _rate(
            _parse_series(e, interval_s)[1], interval_s, 900.0
        )
        for e in truncated_only["input_series"]
    }
    old_ratio = rates["ok"] / (rates["ok"] + rates.get("error", 0.0))
    assert old_ratio >= 0.99  # silently green before WP-04
    assert _ratio_fires(truncated_only, 900.0)[0]  # pages now


# --- the real promtool, when present ----------------------------------------------------


@pytest.mark.skipif(shutil.which("promtool") is None, reason="promtool is not installed")
def test_promtool_test_rules_passes() -> None:
    result = subprocess.run(
        ["promtool", "test", "rules", str(RULE_TESTS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_rule_test_file_covers_low_traffic_and_idle() -> None:
    """Regression for issue #66: low-volume healthy traffic and an idle gateway stay quiet."""
    tests = yaml.safe_load(RULE_TESTS.read_text())["tests"]

    def total_rate(test: dict[str, Any]) -> float:
        interval_s = _to_seconds(test["interval"])
        return sum(
            _rate(_parse_series(e, interval_s)[1], interval_s, 900.0) for e in test["input_series"]
        )

    quiet = [t for t in tests if not t["alert_rule_test"][-1]["exp_alerts"]]
    assert any(0.1 < total_rate(t) < 1 and _ratio_fires(t, 900.0)[0] is False for t in quiet), (
        "need a healthy sub-1 req/s case that stays quiet"
    )
    assert any(total_rate(t) == 0 for t in quiet), "need an all-zero idle case that stays quiet"
    # The sub-1 req/s failing case fires: the guard is a volume floor, not a rate cap.
    assert any(0.1 < total_rate(t) < 1 and t["alert_rule_test"][-1]["exp_alerts"] for t in tests)


def test_old_clamp_would_have_paged_on_healthy_low_traffic_and_idle() -> None:
    """Pin the defect: with clamp_min(denominator, 1) both quiet cases evaluate below 0.99."""
    tests = yaml.safe_load(RULE_TESTS.read_text())["tests"]
    for t in tests:
        interval_s = _to_seconds(t["interval"])
        rates = [
            _rate(_parse_series(e, interval_s)[1], interval_s, 900.0) for e in t["input_series"]
        ]
        labels = [_parse_series(e, interval_s)[0]["outcome"] for e in t["input_series"]]
        ok = sum(r for r, o in zip(rates, labels, strict=True) if o == "ok")
        den = sum(rates)
        if den < 1 and not t["alert_rule_test"][-1]["exp_alerts"] and ok / max(den, 1.0) < 0.99:
            return
    raise AssertionError("no quiet case that the old clamp would have paged")


# --- the evaluator models empty vectors the way PromQL does ----------------------------------


def test_empty_numerator_with_the_or_vector_wrapper_is_zero_and_fires() -> None:
    fires, ratio = _evaluate(None, 10.0, wrapped=True, threshold=0.99, min_volume=0.1)
    assert fires and ratio == 0.0


def test_empty_numerator_without_the_wrapper_is_an_empty_ratio_and_cannot_fire() -> None:
    fires, ratio = _evaluate(None, 10.0, wrapped=False, threshold=0.99, min_volume=0.1)
    assert not fires and ratio != ratio  # NaN stands for "no sample"


def test_empty_denominator_never_fires_even_with_the_wrapper() -> None:
    assert not _evaluate(None, None, wrapped=True, threshold=0.99, min_volume=0.1)[0]
    assert not _evaluate(0.0, None, wrapped=True, threshold=0.99, min_volume=0.1)[0]


def test_zero_over_zero_is_nan_and_does_not_fire() -> None:
    fires, ratio = _evaluate(0.0, 0.0, wrapped=True, threshold=0.99, min_volume=0.1)
    assert not fires and ratio != ratio


def test_volume_guard_is_strictly_greater_than() -> None:
    assert not _evaluate(0.0, 0.1, wrapped=True, threshold=0.99, min_volume=0.1)[0]
    assert _evaluate(0.0, 0.11, wrapped=True, threshold=0.99, min_volume=0.1)[0]


def test_rule_test_file_has_a_failing_stream_with_no_ok_series_that_fires() -> None:
    tests = yaml.safe_load(RULE_TESTS.read_text())["tests"]
    hits = [
        t
        for t in tests
        if t["alert_rule_test"][-1]["exp_alerts"]
        and "ok" not in {_parse_series(e, 60.0)[0]["outcome"] for e in t["input_series"]}
    ]
    assert hits, "need a no-ok-series outage case that pages"
    for t in hits:
        fires, ratio = _ratio_fires(t, 900.0)
        assert fires and ratio == 0.0


def test_rule_test_file_exercises_the_volume_guard_with_a_low_ratio() -> None:
    """A case whose ratio is below the threshold but whose volume is under the guard, paired
    with one of the same ratio above the guard that fires."""
    tests = yaml.safe_load(RULE_TESTS.read_text())["tests"]
    expr = _success_rule()["expr"]
    below, above = [], []
    for t in tests:
        interval_s = _to_seconds(t["interval"])
        rates = {}
        for e in t["input_series"]:
            labels, samples = _parse_series(e, interval_s)
            rates[labels["outcome"]] = _rate(samples, interval_s, 900.0)
        total = sum(rates.values())
        ratio = rates.get("ok", 0.0) / total if total else 1.0
        if 0 < total <= _min_volume(expr) and ratio < _threshold(expr):
            below.append(round(ratio, 6))
            assert not t["alert_rule_test"][-1]["exp_alerts"]
        fired = bool(t["alert_rule_test"][-1]["exp_alerts"])
        if total > _min_volume(expr) and ratio < _threshold(expr) and "ok" in rates and fired:
            above.append(round(ratio, 6))
    assert below, "need a low-ratio case under the volume guard"
    assert set(below) & set(above), "need the same ratio above the guard that fires"
