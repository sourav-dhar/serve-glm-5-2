# Mutation testing: harness/metrics.py

Tool: mutmut 3.x, configured in `[tool.mutmut]` in `pyproject.toml`. Reproduce with
`uv run mutmut run` then `uv run mutmut results` (macOS or Linux; not native Windows).
Tests run against the mutants: `tests/test_metrics_full_slo.py`, `tests/test_metrics_property.py`,
`tests/test_slo_parser.py`.

## Result

| Run | Mutants | Killed | Survived |
|---|---|---|---|
| First, with the initial tests | 859 | 759 | 100 |
| Final (initial WP-04 work) | 822 | 822 | 0 |
| After the review fixes (below) | 933 | 933 | 0 |
| After the second review (below) | 944 | 944 | 0 |

Score: 100% (944 of 944 killed). No survivor needs a justification. Reproduce with
`uv run mutmut run` then `uv run mutmut results` (one run covers this file and
`harness/protocol.py`: 1873 mutants, 1843 killed, 1 timeout, 29 survived, all 29 in
`protocol.py` and justified in `docs/mutation/protocol.md`).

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

## After the review fixes (S6, S8, S9 and the duplicate-load check)

The review fixes added code to `metrics.py` (TTFT censoring for timeouts without a first token and
its two flags, the failure fields on `RequestRecord`, the estimate counts and note, usage-based
visible tokens, the duplicate-load check, the non-finite rate check). The first run over the new
code had 11 survivors in this file; the second has none.

- **Killed by new tests (9 of the 11).** `saw_done` copied by `from_stream_result` (asserted
  on the default and on an explicit value); each TTFT flag rank on its own (96 measured plus 4
  censored for p95, 100 plus 1 for p99, and a record set whose measured TTFT sorts after the
  imputed ones for the median); the note appearing for either count (`or`, not `and`) and its exact
  text.
- **Removed as equivalent (2 of the 11, by simplifying the code).** `zip(..., strict=False)` in the
  duplicate-load check became `itertools.pairwise`, which has no `strict` argument to mutate.

## After the second review (the end-to-end censoring flag, null outcomes)

The second review added `e2e_is_censored_lower_bound` (true when any of the end-to-end p50, p95
and p99 ranks lands on a censored timeout), the `null`-outcome handling in `RequestRecord.from_json`
and the documented difference between `good_requests_without_usage` and
`good_requests_token_estimated`. The first run over the new code had 2 survivors in this file; the
second has none.

- **Killed by new tests (2 of 2).** The two survivors changed the percentile list of the new flag
  (`50` to `51`, `95` to `96`). They were killed by
  `test_e2e_flag_follows_each_reported_percentile_on_its_own`: it places a timeout exactly on the
  median rank (11 records) and exactly on the p95 rank (21 records), with measured requests slower
  than the deadline on the other ranks, so each percentile is the only reason for the flag in turn.
  The simpler tests (6 ok and 4 timeouts, where the p95 is the deadline) could not tell them apart,
  because a censored tail sorted last makes every higher percentile censored too.
