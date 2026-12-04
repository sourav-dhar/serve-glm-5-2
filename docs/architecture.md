# Architecture: the request path

The service is three tiers: a gateway, a pool of vLLM engines, and an autoscaler loop
that watches the engines. A request travels through them in order, and every tier has
one job. This document follows a single request from the client to the last token,
then explains the loop that resizes the engine tier underneath it.

## The path of one request

```
client
  │  POST /v1/chat/completions  (OpenAI-compatible, stream=true)
  ▼
gateway  (gateway/app.py)
  │  1. authenticate            reject an unknown key with 401           (auth.py)
  │  2. rate-limit per identity  refuse a greedy tenant with 429         (ratelimit.py)
  │  3. admit or shed           over capacity → clean 429, never queue   (shed.py)
  │                              unbounded
  │  4. forward with retries    bounded retries, then fail over          (retries.py,
  │     and fallback            primary → secondary → hosted             fallback.py)
  │  5. stream SSE back         measure TTFT, ITL, e2e                    (metrics.py)
  ▼
vLLM engine pool  (engine/serve_vllm.sh)
     tensor-parallel across the GPUs of a node; PagedAttention for the KV
     cache; continuous batching; speculative decoding via GLM-5.2's MTP layer
  ▲
  │  scrape /metrics: num_requests_waiting, KV-cache usage
autoscaler loop  (deploy/keda-scaledobject.yaml → HPA)
     KEDA reads queue depth and KV pressure from Prometheus, drives the HPA
     for 1→N, and handles 0→1 activation a plain HPA cannot
```

## Why the gateway owns shedding, not the engine

The engine's job is to run the model as fast as the hardware allows. It should be
kept busy, not asked to also decide who to turn away. If the engine tried to shed, it
would be making an admission decision with only its own local view, mid-batch, where
a refusal is expensive. The gateway sits at the edge with the whole picture: how many
requests are in flight, which identity each belongs to, and how deep the queue is. It
can refuse a request in microseconds, before any GPU work starts, which is exactly
when refusing is cheap. So admission control lives in `gateway/shed.py`, and the
engine is left to do nothing but decode.

## Why queue depth, not CPU, is the scale signal

An LLM engine is GPU-bound. It can be at its concurrency limit, with requests waiting
for a decode slot, while its CPU sits nearly idle. Scaling on CPU would miss the
overload entirely. The signal that actually predicts a goodput collapse is the number
of requests waiting in the engine's own queue (`vllm:num_requests_waiting`) and how
full the KV cache is (`vllm:gpu_cache_usage_perc`). KEDA scales the engine tier on
those. The gateway tier, which is stateless and CPU-bound, scales on ordinary CPU via
the HPA (`deploy/hpa.yaml`). Two tiers, two signals, because they bottleneck on
different things.

## Two speeds of scaling, and the gap the gateway covers

Adding a gateway replica takes seconds. Adding an engine replica takes minutes,
because a new engine must download and load about 753 GB of weights before it can
serve a token (FACTS §3). That gap is why the gateway sheds. When a burst arrives, the
gateway holds the line, admitting what the current engines can serve within the SLO
and shedding the rest with clean 429s, while KEDA brings up another engine in the
background. Without shedding, the burst would cascade through the engines long before
the new replica was ready. The load test's 3× spike is exactly this scenario, run on
purpose.

## Fallback without amplifying an outage

The gateway forwards to an ordered list of upstreams: the primary vLLM pool, a
secondary pool, then an optional hosted API of last resort. It moves to the next only
when the current one fails before the client has seen a token, and it bounds the work
it does per upstream so a struggling pool is not hit by a retry storm. Once a token
has streamed, the response is committed: a later failure is surfaced as a truncated
stream, never replayed onto another pool, because splicing two generations together
would be worse than a short answer. This is enforced in `retries.can_retry` and
`fallback.stream_chat`.
