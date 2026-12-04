# Mutation testing: harness/metrics.py

Tool: mutmut 3.x, configured in `[tool.mutmut]` in `pyproject.toml`. Reproduce with
`uv run mutmut run` then `uv run mutmut results` (macOS or Linux; not native Windows).
Tests run against the mutants: `tests/test_metrics_full_slo.py`, `tests/test_metrics_property.py`,
`tests/test_slo_parser.py`.

## Result

| Run | Mutants | Killed | Survived |
|---|---|---|---|
| First, with the initial tests | 859 | 759 | 100 |
| Final | 822 | 822 | 0 |

Score: 100% (822 of 822 killed). No survivor needs a justification.

## What changed between the runs

- **Killed by new tests (94 of the 100).** Exact-rank checks on every reported percentile (a 101-record
  ramp), display-rounding digits, short but positive durations, the p99 censored-lower-bound rank
  arithmetic (exact boundaries at 100, 101 and 200 records, and the tie rule), the exact note texts,
  raw-over-display decisions for e2e p99 and success rate, `best_cost_point` fallbacks and tie
  break, `is_good` with a failed record that carries latencies, and `from_json` defaults.
- **Removed as equivalent (6 of the 100, by simplifying the code).** `bool(d.get(key, None))` and
  `bool(d.get(key, ))` behave exactly like `bool(d.get(key, False))`, so those mutants cannot be
  told apart. The explicit `False` default was dropped (`bool(d.get(key))`).
- **Removed as dead code.** A `min(low + 1, n - 1)` clamp in the p99 rank could never trigger
  for rank 0.99, and an early-return guard duplicated the empty-list case; both were deleted
  rather than justified.
- `success=False` passed by `from_stream_result` was an equivalent mutant (`__post_init__`
  overwrites it); `success` now has a default and the argument is gone.
