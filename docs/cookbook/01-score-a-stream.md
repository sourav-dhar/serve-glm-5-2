# Recipe 01: score a stream and read the ceiling

You will replay saved streaming responses through the harness's SSE parser, read how it scores
them, and then run the ceiling analysis on a small summary. Every number on this page is
**SYNTHETIC**: the stream bodies are hand-built fixtures (`tests/fixtures/sse/synthetic/`) and the
summary is built from invented request records. **No engine was involved**, no GPU ran, and nothing
here is a GLM-5.3 measurement or a proxy measurement. The recipe teaches how to read the output;
real transcripts (stamped with an image digest) arrive in WP-09.

Every command block below is run by CI (`tests/test_cookbook.py`). Each documented output line must
appear in the real output: the check is by membership, so extra lines are allowed and a documented
line that is missing or has changed fails the run. That keeps this page from drifting from the code.

## 1. A reasoning model: three TTFTs

<!-- ci:run -->
```bash
uv run python -m harness.protocol --replay tests/fixtures/sse/synthetic/reasoning_then_answer.sse
```

<!-- ci:expect -->
```text
outcome: ok
finish_reason: stop
http_status: 200
error_type: None
ttft_first_s: 0.0200
ttft_reasoning_s: 0.0200
ttft_visible_s: 0.0400
e2e_s: 0.0500
tokens: client=4 reasoning=2 visible=2 usage=4 usage_reasoning=2 discrepancy=0
usage_missing: False
chunks: n=7 token_chunks=4 malformed=0 saw_done=True continuous_usage=False
inter_chunk_s: n=3 mean=0.0100 p50=0.0100 max=0.0100
itl_samples_s: n=0
```

What the fields mean (SYNTHETIC times, in seconds after the request was sent):

- `outcome` is exactly one of `ok`, `length_truncated`, `upstream_truncated`,
  `empty_visible_answer`, `error`, `timeout`, `shed`, `rate_limited`. Only `ok` counts toward
  goodput. This stream ended with `[DONE]` and a normal `finish_reason`, with visible text, so it
  is `ok`.
- There are **three TTFTs**, because a thinking model streams reasoning before the answer.
  `ttft_first_s` is the first token of any kind (the one the SLO is bound to). `ttft_reasoning_s`
  is the first reasoning token. `ttft_visible_s` is the first token of the answer. Here the model
  starts reasoning at 0.02 and starts answering at 0.04, so the visible TTFT is later than the
  first-token TTFT. A role-only frame at the start is not a token and does not start any clock.
- `tokens` reconciles two counts. `client` is what the parser counted from the stream;
  `usage` is the engine's own `usage.completion_tokens`; `discrepancy` is usage minus client
  (zero here). `reasoning` plus `visible` equals `client`.
- `continuous_usage=False`: this fixture carries only a final usage block, so the parser could not
  see per-chunk token counts and fell back to one token per delta. That is an estimate, and it is
  why `itl_samples_s` is empty (`n=0`): no per-token latency without per-chunk counts.
- `inter_chunk_s` is the gap between consecutive token-carrying chunks (here three gaps of 0.01).

## 2. Multi-token prediction: one chunk, several tokens

<!-- ci:run -->
```bash
uv run python -m harness.protocol --replay tests/fixtures/sse/synthetic/mtp_grouped_continuous_usage.sse
```

<!-- ci:expect -->
```text
outcome: ok
ttft_first_s: 0.1000
ttft_reasoning_s: none
ttft_visible_s: 0.1000
e2e_s: 0.2200
tokens: client=9 reasoning=0 visible=9 usage=9 usage_reasoning=None discrepancy=0
chunks: n=6 token_chunks=3 malformed=0 saw_done=True continuous_usage=True
inter_chunk_s: n=2 mean=0.0600 p50=0.0600 max=0.0800
itl_samples_s: n=6 mean=0.0200 p50=0.0200 max=0.0200
```

Here the fixture carries a cumulative `usage.completion_tokens` on every frame (the engine's
`continuous_usage_stats` option), and the three content chunks carry 3, 2 and 4 tokens (cumulative
3, 5, 9). Compare the last two lines:

- **Inter-chunk latency** (`inter_chunk_s`) is the gap between arrivals: 0.04 s and 0.08 s, mean
  0.06. It measures how the stream is delivered.
- **Inter-token latency** (`itl_samples_s`) divides each gap by the number of tokens in the chunk
  that ended it and repeats the quotient once per token: 0.04 / 2 twice, then 0.08 / 4 four times.
  That gives six samples (9 tokens minus the 3 in the first chunk), all 0.02 s. The two differ by a
  factor of three on this stream, which is why a harness that treats one delta as one token reports
  the wrong inter-token latency under MTP. `continuous_usage=True` says these samples are counted,
  not estimated.
- `ttft_reasoning_s: none` is correct: this stream has no reasoning phase. The role-only frame
  at 0.01 did not count, so the first token is at 0.10.
- `usage_reasoning=None` means the engine did not report a reasoning count; it is not zero.

## 3. A request that never became a stream: HTTP 429

A response that is an HTTP error is scored from its status and body. `--json` prints every field of
the result.

<!-- ci:run -->
```bash
uv run python -m harness.protocol --replay tests/fixtures/sse/synthetic/http_429_shed.http --json
```

<!-- ci:expect -->
```text
  "outcome": "shed",
  "http_status": 429,
  "error_type": "service_overloaded",
  "client_tokens": 0,
  "usage_missing": true,
  "saw_done": false,
```

The gateway's `service_overloaded` error type makes a 429 `shed`; `rate_limit_exceeded` would make
it `rate_limited`. Any other 429 is also scored `shed`, on purpose, so an unlabelled 429 cannot hide
from the availability alert. A shed request is a failed request in the offered denominator: it
lowers goodput and success rate. There are no latencies, so the TTFT and e2e fields are `null`.

## 4. The ceiling versus the best-cost point

`analysis.ceiling` reads a summary of load levels (one entry per offered concurrency, each with the
numbers `harness.metrics.summarize` produces). It judges every level under the SLO recorded in the
report itself (`meta.slo`), the one the run was scored under; pass `--slo <file>` only to check that
a file agrees with it (a different target is refused, naming the targets that differ). The summary
used here,
`docs/cookbook/fixtures/01-summary.json`, is **SYNTHETIC**: 200 invented requests per level, written
by a throwaway script, with an illustrative node price of 4.99 dollars per hour that is not a Modal
rate. Nothing in it was run on an engine.

<!-- ci:run -->
```bash
uv run python -m analysis.ceiling --report docs/cookbook/fixtures/01-summary.json --usd-per-hour 4.99
```

<!-- ci:expect -->
```text
goodput target: 95%
scored under the SLO recorded in the report (meta.slo)
percentile population: ok_plus_censored_timeouts
 concurrency   goodput   success  ttft_p95_ms  e2e_p99_s  full SLO
           4    100.0%    100.0%        334.0       7.95  PASS
           8    100.0%    100.0%        350.0       9.95  PASS
          16    100.0%    100.0%        382.0      12.95  PASS
          32     96.0%    100.0%        446.0     23.505  FAIL (e2e_p99)
          48    100.0%    100.0%        510.0      16.95  PASS
contiguous full-SLO ceiling: 16
the full SLO held up to 16 and failed at 32 (e2e_p99 failed); a pass above 32 would not count
best-cost point: 48 concurrent, $1.22 per 1M SLO-compliant output tokens at $4.99/hour
token basis: all generated tokens (visible plus reasoning) of good requests (1137.8 tokens/s)
The ceiling and the best-cost point differ: the ceiling needs every level up to it to pass, while the best-cost point needs only its own level to pass and takes the cheapest per token. Report them separately; do not read one as the other.
```

How to read it (SYNTHETIC numbers):

- Level 32 shows why goodput alone is not enough. Its goodput is 96.0%, above the 95% target, and
  its success rate is 100%. A check on goodput alone would pass it. But its e2e p99 is 23.505 s,
  above the 20 s bound in `loadtest/slo.yaml`, so the level **fails** on `e2e_p99`. The full SLO
  needs all four terms (TTFT p95, e2e p99, success rate, goodput).
- The **contiguous full-SLO ceiling** is 16: the last level before the first failure. Level 48
  passes again in this fixture (a noisy level, which real runs also produce), but a pass above a
  failing level does not count toward the ceiling.
- The **best-cost point** is 48: the passing level with the lowest cost per million SLO-compliant
  output tokens, which needs only its own level to pass. The two answer different questions. The
  ceiling is the load you can operate below with every lower level also healthy. The best-cost
  point is the cheapest passing level observed. Report them separately.
- Cost is a calculation (price divided by good tokens per second), not a measurement, and the price
  is an input you supply: the tool has no default.

## Try it on your own run

`make loadtest` writes `loadtest/report/summary.json`; run `uv run python -m analysis.ceiling` with
no `--report` to read it, and pass `--usd-per-hour` with your node's real hourly price. Replace the
fixture replays with your own saved bodies: `--replay` takes any `.sse` body or `.http` response,
and `--deadline`, `--max-tokens` and `--expect-length-stop` set the request's parameters.
