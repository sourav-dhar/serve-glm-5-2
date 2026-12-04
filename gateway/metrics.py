"""Prometheus metrics for the gateway.

These are the numbers the autoscaler and the load test read. The gateway records
what it can see from the edge: time to first token, inter-token latency, end-to-end
latency, in-flight count, and counters for shed (429), retries, and fallbacks. The
engine exposes its own deeper metrics (queue depth, KV-cache usage) on vLLM's
``/metrics``; the two are scraped together and joined on the dashboards.

Histogram buckets are chosen around the SLO in FACTS §5.1 (p95 TTFT 2 s, p99 e2e
20 s) so the percentile a panel reads off Prometheus lands on a real bucket edge
rather than being interpolated across a coarse one.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# Time to first token, seconds. Buckets cluster below and around the 2 s TTFT SLO.
TTFT = Histogram(
    "gateway_ttft_seconds",
    "Time from request received to first token streamed to the client.",
    labelnames=("identity", "model"),
    buckets=(0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0),
)

# Inter-token latency, seconds. Sub-second buckets: decode should feel smooth.
ITL = Histogram(
    "gateway_itl_seconds",
    "Gap between successive streamed tokens during decode.",
    labelnames=("identity", "model"),
    buckets=(0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.25, 0.5),
)

# End-to-end latency, seconds. Buckets span up to and past the 20 s e2e SLO.
E2E = Histogram(
    "gateway_e2e_seconds",
    "Time from request received to last token streamed.",
    labelnames=("identity", "model"),
    buckets=(0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 60.0, 120.0),
)

REQUESTS = Counter(
    "gateway_requests_total",
    "Requests received, by outcome.",
    # outcome: ok | truncated | shed | rate_limited | error | pool_timeout | unauthorized
    #   ok            stream completed with [DONE], no in-stream error frame and a clean
    #                 choice-0 finish_reason (stop, length, tool_calls, function_call), or
    #                 a unary 200. `length` is ok here on purpose: the gateway cannot know
    #                 whether the client expected a length stop; the harness decides that.
    #                 Likewise `[DONE]` with no finish_reason at all is ok here (the harness
    #                 scores that stream upstream_truncated). The gateway's line cap is
    #                 64 KiB, the harness parser's 1 MiB: a larger error frame is judged by
    #                 the harness only.
    #   truncated     a committed stream that did not complete cleanly: it ended without
    #                 [DONE], was cut mid-flight (including any transport error), carried an
    #                 in-stream error frame, or finished with a non-clean finish_reason
    #                 such as abort or content_filter
    #   shed          admission control refused (429 service_overloaded)
    #   rate_limited  per-identity quota refused (429 rate_limit_exceeded)
    #   error         failed before any byte was streamed or before a unary response could
    #                 be built (502 upstream_error, 400 bad body, 500 internal_error)
    #   pool_timeout  the gateway's own httpx pool was exhausted (503 gateway_saturated)
    #   unauthorized  bad or missing API key (401)
    # A client disconnect records nothing: the client left, the service did not fail.
    labelnames=("identity", "outcome"),
)

FALLBACKS = Counter(
    "gateway_fallbacks_total",
    "Times the gateway failed over from one upstream to the next.",
    labelnames=("from_pool", "to_pool"),
)

RETRIES = Counter(
    "gateway_retries_total",
    "Upstream attempts retried before any byte was streamed.",
    labelnames=("pool",),
)

INFLIGHT = Gauge(
    "gateway_inflight_requests",
    "Requests currently admitted and being served.",
)

WAITING = Gauge(
    "gateway_waiting_requests",
    "Requests waiting in the bounded admission queue for a slot.",
)


def record_outcome(identity: str, outcome: str) -> None:
    REQUESTS.labels(identity=identity, outcome=outcome).inc()
