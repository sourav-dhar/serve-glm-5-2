# SPEC.md — Serve GLM-5.2 like a company would

The blueprint for the four surfaces: the repo, the website, the slide deck, and the companion
book. Every value cited downstream comes from `FACTS.md`. Where a serving number would appear,
the surface shows the reproduce command instead, per the honesty rule.

The capstone the student ships: GLM-5.2 running on multi-GPU vLLM (tensor-parallel), behind a
gateway that authenticates, rate-limits, streams over SSE, retries, and fails over across
engines; on Kubernetes that autoscales on queue depth and KV pressure; with a load test that
drives it past capacity to a stated SLO and shows it queueing and shedding instead of cascading.
The graded outcome is a goodput-vs-throughput curve and the named concurrency ceiling.

---

## 1. Repo file tree

```
serve-glm-5-2/
├── README.md                         One-screen orientation: what you build, the SLO, the reproduce commands
├── FACTS.md                          Pinned source of truth (this project's numbers and citations)
├── SPEC.md                           This blueprint
├── LICENSE                           MIT (matches the served weights)
├── .env.example                      Every secret named, none valued (HF_TOKEN, GATEWAY_API_KEYS, ...)
├── requirements.txt                  Pinned Python deps (vllm, guidellm, fastapi, prometheus-client, ...)
├── Makefile                          One-word targets: make serve / gateway / loadtest / spike / dashboards
│
├── engine/                           The vLLM inference tier
│   ├── serve_vllm.sh                 Launch GLM-5.2 with --tensor-parallel-size; reads model+dtype from env
│   ├── engine_args.md                Every vLLM flag we set and why (TP size, gpu-memory-utilization, max-model-len)
│   ├── quantization_notes.md         FP8 vs w4: the §3 CALC fit table, which node needs which precision
│   └── healthcheck.py                Liveness/readiness probes hitting /health and a 1-token generate
│
├── gateway/                          The inference gateway in front of the engine(s)
│   ├── app.py                        FastAPI app: OpenAI-compatible /v1/chat/completions, SSE streaming
│   ├── auth.py                       API-key auth (keys from env), per-key identity for rate limiting
│   ├── ratelimit.py                  Token-bucket limiter; returns clean 429 with Retry-After when over budget
│   ├── retries.py                    Bounded retries with backoff; idempotency guard on streamed requests
│   ├── fallback.py                   Cross-engine fallback: primary vLLM pool → secondary pool → hosted API
│   ├── shed.py                       Admission control: shed (429) at queue-depth threshold, never queue unbounded
│   ├── metrics.py                    Prometheus counters/histograms: TTFT, ITL, latency, 429s, fallbacks
│   └── config.py                     Timeouts, pool URLs, limits; all overridable by env
│
├── envoy/                            Optional Envoy front-proxy variant of the gateway
│   ├── envoy.yaml                    Listener, rate-limit filter, retry policy, outlier detection for fallback
│   └── README.md                     When to use Envoy over the FastAPI gateway, and the trade-off
│
├── deploy/                           Kubernetes manifests
│   ├── namespace.yaml                Isolated namespace + resource quota
│   ├── kserve-llmisvc.yaml           KServe LLMInferenceService for GLM-5.2 (OpenAI API, streaming, canary)
│   ├── vllm-deployment.yaml          Raw vLLM Deployment variant (for clusters without KServe)
│   ├── gateway-deployment.yaml       Gateway Deployment + Service
│   ├── hpa.yaml                      HorizontalPodAutoscaler on a custom metric
│   ├── keda-scaledobject.yaml        KEDA ScaledObject: Prometheus scaler on queue depth / KV-cache usage
│   ├── servicemonitor.yaml           Prometheus scrape config for vLLM /metrics and the gateway
│   └── ray-serve/                    Ray Serve alternative to KServe (same engine, different orchestrator)
│       └── serve_config.yaml         Multi-replica deployment graph with autoscaling
│
├── loadtest/                         Driving it past capacity
│   ├── guidellm_sweep.sh             GuideLLM sweep: goodput vs offered load, finds the concurrency ceiling
│   ├── guidellm_spike.sh             The 3× spike test: shows queue/shed, not cascade failure
│   ├── slo.yaml                      The SLO in one file: p95 TTFT, p99 latency, success rate, goodput target
│   ├── scenarios.md                  Traffic shapes (chat 512/256, long-context, bursty) and why each
│   └── report/                       Where GuideLLM writes its JSON + the rendered goodput curve
│
├── observability/
│   ├── dashboards/goodput.json       Grafana panel: goodput vs throughput, SLO attainment, ceiling marker
│   ├── dashboards/engine.json        vLLM panel: queue depth, KV-cache usage, tokens/sec, running vs waiting
│   └── alerts.yaml                   Alert when SLO attainment or success rate drops below target under load
│
├── analysis/
│   ├── goodput_curve.py              Reads loadtest/report → renders the goodput-vs-throughput figure
│   ├── ceiling.py                    Computes the concurrency ceiling (attainment crosses target) from the sweep
│   └── cost_per_goodput.py           Self-hosted goodput-per-dollar vs the hosted API price (§1.2), after a run
│
├── docs/
│   ├── architecture.md               Request path: client → gateway → engine pool → autoscaler loop
│   ├── runbook.md                    On-call: what to do when the ceiling is hit, a pool dies, KV pressure spikes
│   └── figures/                      The hand-drawn figure set (shared with the deck and the book)
│
├── website/
│   └── index.html                    Single-file static site (the deep site)
│
└── tests/
    ├── test_gateway.py               Auth rejects bad keys; 429 shape; SSE frames well-formed; fallback path taken
    ├── test_shed.py                  Over threshold, admission control sheds with 429 rather than queueing forever
    └── test_slo_parser.py            slo.yaml parses; goodput/ceiling math matches a fixed fixture
```

One-line purpose sits next to each file above. The three sequential barriers hold: engine
before gateway, gateway before load test, a real run before any cost-per-goodput claim.

---

## 2. Website content spine (single-file `website/index.html`)

Same aesthetic as the reference deep site (Inter + JetBrains Mono, `:root` tokens, stat cards,
two-column figure sections, dark code blocks, callouts). Each section carries an `.eyebrow`
label. The results section obeys the honesty rule literally: REF numbers are cited, MEASURE
rows carry a command and no value.

1. **Hero.** Title "Serve GLM-5.2 like a company would." One-line tagline: a 753B-parameter
   open-weight model, served so it queues and sheds under a 3× spike instead of cascading.
   Buttons: Reproduce, Code (GitHub subtree), the companion book, the deck.
2. **The whole idea.** Raw throughput is the wrong headline. The service is judged on goodput,
   the share of requests that finish inside the SLO, and on the concurrency ceiling where
   attainment collapses.
3. **What you are serving (REF).** GLM-5.2 specs from FACTS §1 with citations: 753B total /
   ~40B active, 1M context, MIT weights. Quality benchmarks shown as context, cited, clearly
   labelled "model quality, not our serving performance."
4. **Method.** The request path as a two-column figure: client → gateway (auth, rate limit,
   SSE, retries, fallback, admission control) → vLLM tensor-parallel pool → autoscaler loop on
   queue depth and KV pressure. The tensor-parallel and quantization choices tie back to the
   §3 CALC fit table.
5. **The autoscaling loop.** KEDA drives the HPA on `vllm:num_requests_waiting` and KV-cache
   usage; 0→1 by KEDA, 1→N by HPA. Why queue depth beats CPU as the scale signal.
6. **Results, with honest caveats.** A table split into REF and MEASURE. REF: model and
   hardware facts. MEASURE: p95 TTFT, p99 latency, success rate, goodput, concurrency ceiling,
   each with its GuideLLM command and a blank value the reader fills by running it. The
   goodput-vs-throughput curve is described as the figure the harness produces on your cluster,
   not a screenshot of numbers we invented.
7. **The 3× spike.** Plainly stated required behaviour: queue and shed with clean 429s, keep
   goodput for admitted requests, no cascade. The command that drives it (`loadtest/guidellm_spike.sh`).
8. **Honest scope.** What this does not do: it does not print serving numbers from a laptop; KV
   budget and the ceiling are hardware-specific; MoE means all 753B params are resident even
   though only ~40B are active per token.
9. **Reproduce.** Dark code block with the exact sequence: serve, gateway, sweep, spike,
   render the curve. Env-only secrets. `make` targets.
10. **Citations.** The FACTS §7 source list, verbatim, as links.

---

## 3. Slide deck arc (Slidev, the "paper" aesthetic, reusing `docs/figures/`)

- **§0 · Cover.** Serve GLM-5.2 like a company would. One line: goodput, not throughput.
- **§1 · The failure we are preventing.** A cascade under load: latency for every in-flight
  request blows past the SLO, success rate collapses. The capstone exists to avoid this.
- **§2 · What you are serving.** GLM-5.2 at a glance (REF, cited): 753B/40B MoE, 1M context,
  MIT. Why an open-weight frontier model changes the build-vs-buy math.
- **§3 · The memory wall.** The §3 CALC fit table: FP8 weights ~753 GB, so 8×H100 does not fit
  but 8×H200 does. All experts resident. Tensor parallelism as the answer.
- **§4 · The engine.** vLLM: PagedAttention, continuous batching, `--tensor-parallel-size`,
  speculative decoding via GLM-5.2's MTP layer.
- **§5 · The gateway.** Auth, rate limits, SSE streaming, bounded retries, cross-engine
  fallback, admission control. Why the gateway, not the engine, owns shedding.
- **§6 · Autoscaling on the right signal.** Queue depth and KV pressure over CPU; KEDA →
  HPA; 0→1 and 1→N; scale-to-zero for idle pools.
- **§7 · Measuring it honestly.** Definitions: TTFT, ITL, p95/p99, success rate, goodput,
  concurrency ceiling. The SLO as a committed target, not a result.
- **§8 · The load test.** GuideLLM sweep and the 3× spike. Live: the goodput-vs-throughput
  curve and the ceiling marker (rendered from the student's own run).
- **§9 · Goodput vs throughput.** The one takeaway slide: throughput can rise while goodput
  falls. Name your ceiling; operate below it.
- **§10 · Cost.** Self-hosted goodput-per-dollar vs the hosted API price (REF range), combined
  only after a real run.
- **§11 · Runbook.** What on-call does when the ceiling is hit or a pool dies.
- **§12 · Reproduce and ship.** The `make` sequence, the repo, the book.

---

## 4. Companion book — chapter list (titles only)

1. Throughput is the wrong headline
2. What a 753B open-weight model actually is
3. The memory wall: why weights, not tokens, decide your GPU count
4. Tensor parallelism, in plain terms
5. Inside vLLM: paged attention and continuous batching
6. Speculative decoding and the MTP layer
7. The gateway: auth, rate limits, and SSE streaming
8. Retries, timeouts, and idempotency without making things worse
9. Cross-engine fallback that does not amplify an outage
10. Admission control: how a service sheds instead of drowning
11. Autoscaling on queue depth and KV pressure, not CPU
12. KEDA, the HPA, and the 0→1 problem
13. Serving on Kubernetes with KServe and vLLM
14. Ray Serve and llm-d: the other shape of the same idea
15. TTFT, ITL, and the latencies a user actually feels
16. Goodput: counting only the requests that met the deadline
17. Writing an SLO you can be held to
18. Load testing with GuideLLM: sweep and spike
19. Finding the concurrency ceiling
20. The 3× spike: queue and shed, do not cascade
21. Reading the goodput-versus-throughput curve
22. Cost per goodput versus a hosted endpoint
23. The runbook: on-call for an inference service
24. What we measured, what we cited, and what we left to your cluster

---

*All four surfaces are bound to `FACTS.md`. A serving number never appears without its
reproduce command; a model or hardware number never appears without its citation.*
