# Runbook: on-call for an inference service

What to do when the graphs go the wrong way. Each section names the signal you will
see first, the likely cause, and the action. The dashboards referenced are in
`observability/dashboards/`; the alerts that page you are in `observability/alerts.yaml`.

The single rule that governs all of it: protect the requests already admitted. A
service that sheds new work to keep its promise to in-flight work is healthy. A
service that accepts everything and misses the SLO for everyone is failing, even if
its error count is still zero.

## The concurrency ceiling is hit

**You see:** p95 TTFT and p99 latency climbing toward the SLO lines; shed rate rising;
the engine dashboard shows `num_requests_waiting` high and KV usage near 1.0.

**What it means:** offered load has reached the ceiling the load test found. The
service is doing the right thing by shedding, but demand is above what the current
engines can serve within the SLO.

**Do:**
1. Confirm shedding is active (shed rate > 0). If the queue is near its cap and shed
   is near zero, that is the cascade-risk alert; jump to "queue full but not shedding".
2. Check whether KEDA is scaling: `kubectl -n glm-serving get scaledobject,hpa`. If
   the engine replica count is climbing, a new engine is loading (minutes). Shedding
   holds the line until it is ready.
3. If this load is the new normal, raise `maxReplicaCount` (KEDA) and confirm the
   quota in `namespace.yaml` allows the extra GPUs.
4. Do not raise `GATEWAY_MAX_INFLIGHT` to "accept more". That trades shedding for a
   latency cascade. The ceiling is a property of the hardware, not the gateway.

## The success-rate alert fires

**You see:** `SuccessRateBelowSLO`. Success rate is `ok` over every outcome except
`unauthorized` and `rate_limited`, so shed (429), `truncated`, `pool_timeout` (503
`gateway_saturated`) and `error` all count against it. Sustained shedding pages by
design: it is an SLO miss, not a healthy hold-the-line.
The alert only judges a ratio when the offered rate is above 0.1 requests per second;
an idle or near-idle gateway stays quiet. A total outage still pages even if no `ok`
request has ever been counted since the gateway started: the numerator falls back to 0
(`or vector(0)`), so the ratio is 0 rather than empty.

**Do:** open the "Success rate, outcomes, and fallbacks" panel and see which outcome
is climbing.
- `shed` is the concurrency-ceiling case above.
- `truncated` means a committed stream did not complete cleanly: it ended without
  `[DONE]`, was cut mid-flight, carried an in-stream `error` frame, or finished with a
  non-clean `finish_reason` such as `abort` or `content_filter`. (`finish_reason=length`
  is counted `ok` at the gateway, which cannot know whether the client expected it; the
  harness judges that. Likewise `[DONE]` with no `finish_reason` at all is `ok` at the
  gateway, though the harness scores it `upstream_truncated`.) Treat it like "a pool dies"
  below. The gateway judges an error frame only up to 64 KiB per line (the harness, 1 MiB),
  and adds no `upstream_truncated` frame after `[DONE]`, since clients stop reading there.
  **A mid-stream cut is outcome `truncated`, not `error`, so the `NoHealthyUpstream`
  alert, which watches `error` together with fallbacks, does not see it.** `truncated`
  shows up only in this success-rate alert.
- `pool_timeout` means the gateway's own connection pool is full, not an upstream.
  Check that `GATEWAY_MAX_CONNECTIONS` (or the derived default) covers
  `GATEWAY_MAX_INFLIGHT`; it never fails over to another pool.
- `error` is a failure before the first token; see "a pool dies".

## A pool dies

**You see:** the `NoHealthyUpstream` alert; fallback rate > 0 and error rate > 0
together.

**What it means:** the primary pool is failing and traffic is falling back. If errors
persist, more than one upstream is unhealthy.

**Do:**
1. `kubectl -n glm-serving get pods -l app=vllm` and look at the failing pool's logs.
   A common cause is an out-of-memory kill during a KV spike, or a node with a bad
   GPU.
2. Verify the secondary pool is healthy and absorbing traffic (its running-requests
   graph should rise). If the hosted fallback is configured, confirm it is engaging
   for the overflow.
3. Restart or replace the dead pool. Readiness will hold it out of rotation until the
   weights have loaded, so it will not take traffic before it can serve.
4. Once the primary is back, watch the fallback rate return to zero.

## KV pressure spikes

**You see:** `EngineKVCacheSaturated` alert; KV usage pinned near 1.0; TTFT climbing
even though request count has not.

**What it means:** the cache is full, usually because a few very long requests are
each holding a large KV slice, so fewer requests fit at once.

**Do:**
1. Check for long-context traffic. A burst of large prompts is the usual cause.
2. Confirm `--enable-chunked-prefill` is on so a long prefill is not blocking the
   batch (`engine/engine_args.md`).
3. If long context is a steady part of the workload, lower `--max-model-len` for the
   general pool and route long-context traffic to a separate pool with its own SLO
   (`loadtest/scenarios.md`, shape 2), or enable `--kv-cache-dtype fp8` to enlarge the
   effective budget after checking quality.

## Queue full but not shedding

**You see:** the `CascadeRisk` alert; `gateway_waiting_requests` at its cap while shed
rate is near zero.

**What it means:** work is piling up instead of being refused. This is the exact
start of a cascade.

**Do:**
1. Check the gateway logs for an exception in the admission path. A bug that swallows
   the `Shed` signal turns the queue unbounded.
2. Verify `GATEWAY_MAX_INFLIGHT` and `GATEWAY_MAX_QUEUE` are set to sane finite
   values in the ConfigMap.
3. If a gateway replica is wedged, roll it: `kubectl -n glm-serving rollout restart
   deploy/gateway`. The other replicas keep serving.

## After any incident

Re-run the sweep (`make loadtest`) once the service is stable and compare the ceiling
to the last known-good run. A ceiling that dropped means the incident left the service
degraded (a slower node, a smaller KV budget). The number you compare against is the
one the harness measured, never a remembered figure.

The harness scores each request into exactly one outcome: `ok`, `length_truncated`,
`upstream_truncated`, `empty_visible_answer`, `error`, `timeout`, `shed` or `rate_limited`.
Only `ok` can be good. Run it with `--warmup-requests` (at least the concurrency of the
highest level, and below `--requests-per-level`) so the cold start does not enter the
percentiles. The drain at the end of a level is not yet excluded (issue #67). The records
file keeps the finish reason and error type per request, so a failure's cause can be read
back. Against the mock engine, which always stops
at the token cap, run `make loadtest LOADTEST_FLAGS=--expect-length-stop`; against a real
engine leave the flag off, so a stream cut by the cap is not counted as a success.
