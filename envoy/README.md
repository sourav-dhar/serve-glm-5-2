# Envoy or the FastAPI gateway?

Both sit in the same spot: in front of the vLLM engines, owning auth, rate limits,
retries, fallback, and shedding. They are two answers to the same job, and this repo
ships both so you can pick per deployment. You do not run both at once.

## Use the FastAPI gateway (`gateway/`) when

- The policy is request-aware. Per-model admission control, a token bucket keyed by a
  decoded identity, or SSE-aware idempotency (no mid-stream replay) are a few lines of
  Python here and awkward in proxy config.
- You want the shedding decision (`gateway/shed.py`) to read application state, not
  just connection counts.
- The team is comfortable owning a small service and its tests.

## Use Envoy (`envoy.yaml`) when

- You want these policies declarative and out of a Python request path, handled by a
  proxy the rest of the platform already runs.
- Rate limiting should be global across many gateway replicas, backed by Envoy's
  external rate-limit service rather than an in-process bucket.
- Fallback should be automatic outlier ejection (drop a pool after N consecutive
  5xx) rather than an explicit ordered list.

## What stays the same either way

- **Streaming is unbuffered.** Both pass SSE through token by token; Envoy sets
  `stream_idle_timeout: 0s` and the route `timeout: 0s` so a long generation is not
  cut off.
- **Retries do not replay a started response.** Envoy applies retries only before
  response headers are sent, which is the same rule the FastAPI gateway enforces in
  `retries.py`: once the first token is out, the request is committed.
- **The engine is untouched.** Both forward the OpenAI-compatible request to the same
  vLLM pools. Swapping proxies changes nothing about the model tier.

## The trade-off in one line

The FastAPI gateway trades a little operational surface for policy you can express in
code and unit-test; Envoy trades that flexibility for a proxy the platform already
trusts and operates. Neither owns the model math; both own the behaviour around it.
