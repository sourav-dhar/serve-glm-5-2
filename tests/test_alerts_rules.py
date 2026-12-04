"""SuccessRateBelowSLO counts every outcome except the two exclusions (WP-04 step 11).

``promtool test rules observability/tests/alerts_test.yaml`` is the authoritative check and
runs here when the binary is installed. Without it, a small evaluator re-computes the alert
ratio in Python from the *same* input series and from the matchers parsed out of the real
``alerts.yaml`` expression, so the intent (truncated, shed, error and pool_timeout count
against the success rate; unauthorized and rate_limited do not) is still tested.
"""

from __future__ import annotations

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
DENOMINATOR = (
    'clamp_min(sum(rate(gateway_requests_total{outcome!~"unauthorized|rate_limited"}[5m])), 1)'
)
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
    assert expr == f"{NUMERATOR} / {DENOMINATOR} < 0.99"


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
    match = re.search(r"<\s*([\d.]+)\s*$", _norm(expr))
    assert match
    return float(match.group(1))


def _ratio_fires(test: dict[str, Any], eval_s: float) -> tuple[bool, float]:
    expr = _success_rule()["expr"]
    ok_label, excluded = _matchers(expr)
    interval_s = _to_seconds(test["interval"])
    numerator = denominator = 0.0
    for entry in test["input_series"]:
        labels, samples = _parse_series(entry, interval_s)
        rate = _rate(samples, interval_s, eval_s)
        outcome = labels["outcome"]
        if outcome == ok_label:
            numerator += rate
        if not excluded.fullmatch(outcome):  # outcome!~"..." keeps everything else
            denominator += rate
    ratio = numerator / max(denominator, 1.0)  # clamp_min(..., 1)
    return ratio < _threshold(expr), ratio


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
    assert by_outcomes[-1] == {"ok", "unauthorized", "rate_limited"} and not fired[-1]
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
    old_ratio = rates["ok"] / max(rates["ok"] + rates.get("error", 0.0), 1.0)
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
