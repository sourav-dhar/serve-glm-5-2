# Mutation testing: harness/protocol.py

Tool: mutmut 3.x, configured in `[tool.mutmut]` in `pyproject.toml` (one run covers
`harness/metrics.py` and `harness/protocol.py`). Reproduce with `uv run mutmut run` then
`uv run mutmut results` (macOS or Linux; not native Windows). A run takes under a minute. The
tests run against the mutants are `tests/test_protocol.py` and `tests/test_protocol_property.py`
(for `protocol.py`), plus the metrics tests listed in `docs/mutation/metrics.md`. The generated
`mutants/` directory is git-ignored and deleted after a run.

## Result

| Run | Mutants | Killed | Survived | Timeout |
|---|---|---|---|---|
| First, with the tests as they stood | 890 | 760 | 129 | 1 |
| Final (initial WP-04 work) | 874 | 844 | 29 | 1 |
| After the review fixes (below) | 926 | 896 | 29 | 1 |
| After the second review (below) | 929 | 899 | 29 | 1 |

Score: 899 of 929 killed (96.8%). The 1 timeout is an infinite loop (see below), which the run
detects, so 900 of 929 are detected (96.9%). All 29 survivors are equivalent mutants, justified
below, so no survivor stands for a behaviour that is untested. The metrics half of the same run
is 944 of 944 killed (`docs/mutation/metrics.md`); the run as a whole is 1873 mutants, 1843
killed, 1 timeout, 29 survived. Reproduce with `uv run mutmut run`, then
`uv run mutmut results` (about 50 seconds).

## What changed between the runs

- **Killed by new tests (91 of the 129).** Each new test is in `tests/test_protocol.py`, under
  "mutation-killing tests", with its expected value worked out from the module docstring, not
  copied from the parser's output. They pin: the exact keys and the plain-string outcome of
  `to_dict`; a junk entry in `choices` being skipped, not ending the search; `text` being read
  only when the choice has no `delta` key; a non-string or empty error `type`; data after
  `[DONE]` not moving the clock; empty feeds not erasing the "some bytes arrived" fact (which
  separates a transport error from a cut stream); an unterminated last line counting at the
  finish time measured from the send time; the deadline being measured from a non-zero send time;
  invalid UTF-8 being replaced, not rejected, in stream frames and in HTTP error bodies; every
  malformed frame being counted; `eof` passing through `parse_stream` and `replay`; the exact
  `(start, end, next_start)` triples of `_iter_lines`; event splitting around multi-line events and
  the empty body; replay cuts that must advance and may end exactly at the body end; exact (not
  approximate) replay times with the default send time and gap; `parse_http_response` on a body
  that contains a blank line and on a status that is not on the first line; the full text of
  `format_result`; the `--help` text, the required `--replay`, the `.timing.json` and
  `.expected.json` sidecar names, UTF-8 sidecar reads, sidecar params versus flags, and the JSON
  indent. The CLI string mutants (help text, `prog`, `description`) are killed by asserting the
  exact help output.
- **Removed as dead code or unobservable initial values (9 of the 129, by simplifying the code;
  behaviour is unchanged).**
  - `_cur_rel` and `_error_type` were given initial values that are never read: `feed` and
    `finish` set `_cur_rel` before every drain, and `_error_type` is read only after `_has_error`
    has been set together with it. They are now annotated without a value.
  - `start = n` at the end of the final drain assigned a variable that is never read again
    (the buffer is not used after `finish`).
  - `value[1:] if value.startswith(b" ") else value` in `_line` was dead: `_data` strips the
    payload anyway, so the optional space after the colon needs no special case.
  - `http_status=200` in `_build` repeated the field's default.
  - `bool(params.get("expect_length_stop", False))` became `bool(params.get("expect_length_stop"))`
    (a `None` default and a `False` default are the same to `bool`), as was done for metrics.

## Surviving mutants and why each is equivalent (29, numbering of the final run)

| Mutants (as listed by `mutmut results`) | Mutation | Why no test can tell it apart |
|---|---|---|
| `__init__` 10, 14, 19 | `_skipping`, `_timed_out`, `_has_error` start as `None` instead of `False` | All three are only read in boolean tests, where `None` and `False` act the same. |
| `feed` 7, 8 | the latch `_timed_out = True` becomes `None` or `False` | The latch caches a predicate that cannot go back: time is clamped so it never decreases, and the deadline is fixed, so `_deadline_hit` stays true. A later `feed` re-detects the timeout and discards its data; `finish` re-detects it and sets the flag. The outcome and every field are the same. |
| `feed` 2 | `A or B or C` in the guard becomes `(A and B) or C` | The only case that differs is a `feed` after `finish` (result already built, frozen tuples). The extra work changes nothing anyone can read. The guard stays as a cheap, explicit statement that a finished parser ignores input. |
| `feed` 10 | `_bytes_seen += n` becomes `-= n` | `_bytes_seen` is only compared with 0. A sum of non-negative lengths is zero exactly when a sum of non-positive ones is. |
| `feed` 15 | `_drain(final=False)` becomes `final=None` | `final` is only tested for truth. |
| `_drain` 10 | `search(buf, scan)` becomes `search(buf, )` | The search restarts at 0 on every call and never advances past a line ending, an infinite loop on any buffer with one. mutmut reports it as a timeout: it is detected (the protocol tests hang and are stopped), not survived. |
| `_data` 15 | codec name `"UTF-8"` for `"utf-8"` | Python treats them as the same codec. |
| `_build` 9, 12, 13 | `zip(chunks, counts, strict=True)` becomes `None`, absent or `False` | `counts` has one entry per chunk by construction, so the lengths always match and `strict` never raises. Ruff requires the explicit argument (B905), so it stays. |
| `_build` 25, 28 | `zip(times, times[1:], strict=False)` becomes `None` or absent | `None` and the default behave exactly like `False`. (`strict=False` is intended: the slice is one shorter.) |
| `_build` 34, 37, 39 | `zip(gaps, counts[1:], strict=True)` becomes `None`, absent or `False` | `gaps` and `counts[1:]` both have `len(chunks) - 1` entries, so the lengths always match. |
| `classify_http_error` 9 | `"UTF-8"` for `"utf-8"` | Same codec alias as above. |
| `classify_http_error` 12 | `parsed = None` becomes `parsed = ""` | The next test is `isinstance(parsed, dict)`; neither value is a dict. |
| `_split_events` 4, 6, 15 | `seen`, `closing` set to `None` instead of `False` | Boolean tests only. |
| `build_replay` 50, 53, 54 | `zip(times, events, strict=True)` becomes `None`, absent or `False` | The branch above it raises when the lengths differ, and the default times have the right length, so `strict` never raises. |
| `parse_http_response` 10, 11 | `if i >= 0` becomes `i > 0` or `i >= 1` | A separator at offset 0 means an empty head, which is rejected as "not an HTTP response" whether the separator is used or not. |
| `parse_http_response` 27, 30 | `split(b"\n", 1)` becomes `split(b"\n", )` or `split(b"\n", 2)` | Only element `[0]`, the first line, is used, and it is the same for any `maxsplit` of 1 or more (or the default). |

## After the review fixes (B2, the line cap, error-frame shapes, a declared timeout)

The review fixes changed `protocol.py`: the fixed-length classification of a normal finish, the
error-frame rule (non-empty string or object, vLLM's unwrapped error object), the scan offset and the
1 MiB pending-line cap in `_drain`, and `finish(timed_out=True)`. The first run over the new code
(metrics and protocol together: 1872 mutants) left 36 survivors and 1 timeout in this file; 29
survive after the fixes, the same 29 equivalent mutants as above (renumbered).

- **The 36 survivors were the 29 equivalent ones above plus 7 new.** Two of the 7 were killed by new
  tests: a stream starting with a blank line (the scan offset starting at 1), and the flag that
  marks an over-long line being skipped, asserted to be exactly `False` once the line ends.
- **The other 5 were removed by simplifying `_drain`.** It ended with `line_start = len(buf)` in
  three branches, each followed by `del buf[:line_start]`, so `line_start = None` (which deletes
  everything too) could not be told apart; those branches now call `buf.clear()`. The final
  branch's `rest > 0` guard was redundant (`_line(b"")` returns at once), so it is `elif final:`
  and the two boundary mutants on it are gone. A dead branch (a final unterminated line over the
  cap) was deleted: the cap is enforced in `feed`, so what remains at `finish` is never over it.
  A test for a one-byte unterminated last line (counted as malformed) pins the behaviour anyway.

## After the second review (the fixed-length table, `error: true`, a deterministic cap test)

The second review changed `protocol.py` in two places: a normal finish at or above the requested
count now needs a visible answer under `expect_length_stop` (FACTS section 5), and a frame with
`"error": true` is an error, as in the gateway. The classification is now pinned by a parametrised
test of the whole table (4 finish reasons x 7 token shapes x usage present or absent x requested
count known or unknown, 112 cells), whose expected values come from the FACTS wording.

- **`_drain` mutant 17 is not equivalent, and is now killed by a deterministic test.** It turns
  `self._malformed += 1` into `= 1` in the branch where an over-long line ends inside one `feed`.
  It differs from the original whenever a malformed frame was already counted, so it is a real
  behaviour (the count must accumulate). Before this review only a hypothesis test killed it, by
  luck of the generated input. `test_an_over_long_line_completed_within_one_feed_adds_to_the_malformed_count`
  feeds two malformed lines and then an over-cap line in one chunk and expects 3 (and the same for
  5-byte chunks). Checked by hand: applying the mutation makes that test fail.
- **The 29 survivors are unchanged** (same list, same justifications as in the table above). No
  new survivor appeared in this file.

## What this score does and does not say

Mutation testing here checks that the tests would notice a change to the parser's logic. It does
not show the parser reads a real engine correctly: every fixture is SYNTHETIC (hand-built, no
engine involved), and real transcripts stamped with an image digest arrive in WP-09
(`tests/fixtures/sse/real/`).
