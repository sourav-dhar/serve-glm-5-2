# SPEC.md: Serve GLM-5.3 like a company would

The blueprint for the four public surfaces: the repo, the website, the slide deck and the
companion book. Every value cited downstream comes from `FACTS.md` or from a run manifest. A
published result number is rendered from a manifest, never typed by hand; where a number does
not exist yet, the surface shows the reproduce command instead, per the honesty rule (FACTS §0).

What the project delivers: a reproducible study of serving GLM-5.3 on vLLM on Modal, plus the
production-style stack around it.

- **The Modal path is primary.** Cheap proxies (GLM-4.7-Flash, Qwen3.6-35B-A3B-FP8) carry the
  studies; one hard-capped GLM-5.3 anchor session on 8×H200 checks what transfers. Every paid run
  follows the gates in `CLAUDE.md` and the design in `docs/research-plan.md`.
- **The serving stack is the instrument.** A gateway that authenticates, rate-limits, streams
  over SSE, retries and fails over across engines, with SLO-aware admission control; a harness
  that drives it past capacity and reports goodput against a declared SLO.
- **Kubernetes, KEDA, KServe and Ray Serve are validated reference designs, not the measured
  path.** The manifests are checked in CI by kubeconform and promtool as far as `docs/ci.md`
  says; they are run on kind later (WP-27). Nothing in the study depends on a cluster.
- **The two research questions** (`docs/research-plan.md`): RQ-1, at what Poisson offered rate
  multi-token prediction (MTP) stops improving cost per million SLO-compliant output tokens;
  RQ-2, whether prompt length, prefix reuse or weight precision move that crossover. The headline
  metric is goodput against offered load and the contiguous full-SLO ceiling, with a separate
  best-cost point (FACTS §5).

Honesty labels used on every surface (FACTS §0): REF (cited source), MEASURE (carries a run ID),
CALC (arithmetic), MODEL (simulator output with its validation error), PROXY (measured on a
stand-in model, never presented as GLM-5.3).

---

## 1. Repo file tree

Entries marked *(new, WP-NN)* do not exist yet and are created by that work package; entries
marked *(WP-NN)* exist today and are rewritten by it; the rest exist today as they are. One-line
purpose sits next to each entry.

```
serve-glm-5-2/
├── README.md                         One-screen orientation: the study, the SLO, the reproduce commands (WP-26)
├── FACTS.md                          Pinned, cited facts and the honesty rule; the only source of numbers
├── SPEC.md                           This blueprint
├── CLAUDE.md                         Project rules: session protocol, paid-run gates, definition of done
├── LICENSE                           MIT, for the starter code (the upstream notice is unchanged and a modifications line was added; the model's licence is in FACTS §1)
├── .env.example                      Every secret named, none valued (HF_TOKEN, GATEWAY_API_KEYS, ...)
├── requirements.txt                  Version-bounded Python deps (fastapi, httpx, prometheus-client, ...); guidellm is an optional, commented-out install, pinned in the lock file in WP-14 (FACTS §4)
├── Makefile                          One-word targets: make serve / gateway / loadtest / spike / test / lint
│
├── .github/                          CI workflows, PR and issue templates, the path labeler (major-PR rule)
│
├── modal_app/                        The primary path: Modal functions for staging, bounded paid runs, load client (new, WP-08)
├── studies/                          One YAML per study: factor levels, matched control, seeds, run order (new, WP-06)
│
├── engine/                           The vLLM inference tier
│   ├── config.py                     Typed EngineConfig mapped to vLLM argv; shared with serve_vllm.sh (new, WP-08)
│   ├── serve_vllm.sh                 Launch the engine with --tensor-parallel-size; reads model and dtype from env
│   ├── engine_args.md                Every vLLM flag we set and why (TP size, gpu-memory-utilization, max-model-len)
│   ├── quantization_notes.md         FP8 vs NVFP4 vs BF16: the FACTS §3 CALC fit table, which node needs which precision
│   └── healthcheck.py                Liveness/readiness probes hitting /health and a 1-token generate
│
├── gateway/                          The inference gateway in front of the engine(s)
│   ├── app.py                        FastAPI app: OpenAI-compatible /v1/chat/completions, SSE streaming
│   ├── auth.py                       API-key auth (keys from env), per-key identity for rate limiting
│   ├── ratelimit.py                  Token-bucket limiter; returns a clean 429 with Retry-After when over budget
│   ├── retries.py                    Bounded retries with backoff; idempotency guard on streamed requests
│   ├── fallback.py                   Cross-engine fallback: primary vLLM pool, then secondary pool, then hosted API
│   ├── shed.py                       Admission control: shed (429) at a queue threshold, never queue unbounded
│   ├── metrics.py                    Prometheus counters/histograms: TTFT, ITL, latency, 429s, fallbacks
│   └── config.py                     Timeouts, pool URLs, limits; all overridable by env
│
├── harness/                          The load-test harness: measures an endpoint, never invents a value
│   ├── protocol.py                   SSE state machine and outcome taxonomy; `python -m harness.protocol --replay` scores a saved stream (new, WP-04)
│   ├── metrics.py                    Percentiles, goodput and the concurrency ceiling (pure arithmetic)
│   ├── slo.py                        Loads loadtest/slo.yaml
│   ├── load_client.py                Async streaming client with per-request timing
│   ├── run_harness.py                Sweep driver that writes loadtest/report/
│   └── mock_engine.py                OpenAI-compatible streaming stub for wiring tests on a laptop; not a benchmark
│
├── envoy/                            Optional Envoy front-proxy variant of the gateway
│   ├── envoy.yaml                    Listener, rate-limit filter, retry policy, outlier detection for fallback
│   └── README.md                     When to use Envoy over the FastAPI gateway, and the trade-off
│
├── deploy/                           Kubernetes reference designs, validated in CI, run on kind in WP-27
│   ├── namespace.yaml                Isolated namespace + resource quota
│   ├── kserve-llmisvc.yaml           KServe LLMInferenceService reference (OpenAI API, streaming, canary)
│   ├── vllm-deployment.yaml          Raw vLLM Deployment variant (for clusters without KServe)
│   ├── gateway-deployment.yaml       Gateway Deployment + Service
│   ├── hpa.yaml                      HorizontalPodAutoscaler on a custom metric
│   ├── keda-scaledobject.yaml        KEDA ScaledObject: Prometheus scaler on queue depth / KV-cache usage
│   ├── servicemonitor.yaml           Prometheus scrape config for vLLM /metrics and the gateway
│   └── ray-serve/                    Ray Serve alternative to KServe (same engine, different orchestrator)
│       └── serve_config.yaml         Multi-replica deployment graph with autoscaling
│
├── loadtest/                         Driving it past capacity
│   ├── guidellm_sweep.sh             GuideLLM sweep: goodput vs offered load, finds the ceiling
│   ├── guidellm_spike.sh             A constant 3× request rate for SPIKE_SECONDS, no baseline or recovery phase, not Poisson; the Poisson arrival-rate burst with recovery is built in WP-06
│   ├── slo.yaml                      The SLO in one file: p95 TTFT, p99 latency, success rate, goodput target
│   ├── scenarios.md                  Traffic shapes (chat 512/256, long-context, bursty) and why each
│   └── report/                       Where the harness writes its JSON; created by a run, git-ignored
│
├── observability/
│   ├── dashboards/goodput.json       Grafana panel: goodput vs throughput, SLO attainment, ceiling marker
│   ├── dashboards/engine.json        vLLM panel: queue depth, KV-cache usage, tokens/sec, running vs waiting
│   └── alerts.yaml                   Alert when SLO attainment or success rate drops below target under load
│
├── analysis/
│   ├── goodput_curve.py              Reads loadtest/report and renders the goodput-vs-throughput figure
│   ├── ceiling.py                    Computes the contiguous full-SLO ceiling and the best-cost point from the sweep
│   └── cost_per_goodput.py           Self-hosted cost per million SLO-compliant tokens vs the hosted price (FACTS §1.2)
│
├── data/
│   └── hosted_prices.json            Hosted-API prices with source, retrieval date and input/output mix (FACTS §1.2)
│
├── tools/                            CI tools: name guard, mypy and coverage ratchets, review-record check, PR-text scan
│
├── book/                             Companion book source, 28 chapters per the map in section 4 (new, WP-31)
├── website/
│   └── index.html                    Single-file static site (the deep site), numbers rendered from manifests (WP-29)
│
├── docs/
│   ├── ROADMAP.md                    The approved master plan, the work-package list and the status table
│   ├── research-plan.md              The public study design: RQ-1, RQ-2, tiers, controls, replication unit
│   ├── lab-coverage.md               Matrix mapping every requirement of the reference study plan to its WP and status
│   ├── innovations.md                The project's own contributions, one entry each, with owner and evidence label
│   ├── ci.md                         What each CI job checks and how to reproduce it locally
│   ├── architecture.md               Request path: client, gateway, engine pool, autoscaler loop (rewritten in WP-28)
│   ├── runbook.md                    On-call: ceiling hit, pool dies, KV pressure spikes (rewritten in WP-28)
│   ├── cookbook/                     One copy-paste recipe per user-visible capability; CI executes the commands (new, WP-04 onward; indexed in WP-26)
│   ├── wp/                           One brief per work package: goal, inputs, files, acceptance, review, cost
│   ├── prereg/                       TEMPLATE.md and one frozen preregistration per study; its SHA-256 goes in the manifest
│   ├── budget/                       ledger.csv: every dollar spent, per Modal account and month (new, WP-07)
│   ├── parked.md                     GLM-scale work not run, each with a ready command and a cost estimate (new, WP-32)
│   ├── sessions/                     Dated handoff notes, one per work-package session
│   └── media/                        Curated figures and SVGs shared by README, website, deck and book
│       └── generated/                Charts rendered from run manifests; PNGs are git-ignored and rebuilt by command
│
└── tests/
    ├── sse_fixtures.py               Loader for tests/fixtures/sse/synthetic/ (hand-built, WP-04) and sse/real/ (engine captures stamped with the image digest, WP-09)
    ├── fixtures/                     Test data: SSE transcripts, real-engine ones in sse/real/ stamped with the image digest (created in WP-03 with the AST hashes; SSE transcripts: WP-04 synthetic, WP-09 real)
    ├── test_gateway.py               Auth rejects bad keys; 429 shape; SSE frames well-formed; fallback path taken
    ├── test_shed.py                  Over threshold, admission control sheds with 429 rather than queueing forever
    ├── test_slo_parser.py            slo.yaml parses; goodput/ceiling math matches a fixed fixture
    └── test_docs_contract.py         FACTS, SPEC, research plan and the 429 wording match their contract
```

All curated figures and SVGs live in one place, `docs/media/`, and generated charts in
`docs/media/generated/`. There is no separate `docs/figures/`.

The sequential barriers hold: engine before gateway, gateway before load test, a rehearsal on a
cheaper tier before a paid run, a frozen preregistration before its paid run, and a real run
before any cost claim.

---

## 2. Website content spine (single-file `website/index.html`)

Cite these as "SPEC §2, item N". Same aesthetic as the reference deep site (Inter + JetBrains
Mono, `:root` tokens, stat cards, two-column figure sections, dark code blocks, callouts). Each
section carries an `.eyebrow` label. The results section obeys the honesty rule literally: every
number carries its label, and every MEASURE carries a run ID.

1. **Hero.** Title "Serve GLM-5.3 like a company would." One-line tagline: a 753B-parameter
   open-weight model, studied on Modal so you can see where speculative decoding stops paying and
   how the service queues and sheds under a 3× burst instead of cascading. Buttons: Reproduce,
   Code (GitHub subtree), the companion book, the deck.
2. **The whole idea.** Raw throughput is the wrong headline. The service is judged on goodput,
   the share of requests that finish inside the SLO, on the contiguous full-SLO ceiling where
   attainment first fails, and on cost per million SLO-compliant output tokens.
3. **What you are serving (REF).** GLM-5.3 specs from FACTS §1 with citations: total parameters,
   natively FP8 weights, context window, and the licence, worded as FACTS §1 words it: an
   MIT-like licence with a security-review clause for very large model-as-a-service operators;
   it does not restrict publishing benchmarks. Quality benchmarks are shown as context, cited,
   clearly labelled "model quality, not our serving performance"; any 5.2 row is labelled as 5.2.
4. **Method.** The request path as a two-column figure: client, gateway (auth, rate limit, SSE,
   retries, fallback, admission control), vLLM pool on Modal, with the matched-control design
   beside it (same seed, same workload hash, same engine build, randomized order, fresh engine
   process per replicate). The tensor-parallel and precision choices tie back to the FACTS §3
   CALC fit table. Proxy versus anchor: which tier answers which question, and the transfer
   domain (short contexts only).
5. **The autoscaling loop (reference design).** KEDA drives the HPA on
   `vllm:num_requests_waiting` and KV-cache usage; 0→1 by KEDA, 1→N by HPA. Why queue depth beats
   CPU as the scale signal. Labelled a validated reference design, run on kind with a mock engine,
   not a measured GLM-5.3 deployment.
6. **Results, with honest caveats.** Results come from run manifests: the page renders them,
   no result number is typed by hand, and a test checks that the page matches the manifests. A
   table split by label. REF: model and hardware facts. PROXY: capacity curve, MTP crossover
   and ablation outcomes measured on GLM-4.7-Flash or Qwen3.6, each with its run ID and
   regeneration command, never presented as GLM-5.3. MEASURE: GLM-5.3 anchor runs, and runs on a
   model studied in its own right (for example WP-23e), each with its run ID. MODEL: simulator output with its
   validation error. Failed or inconclusive runs are listed too. The goodput-vs-throughput
   figures are rendered from manifests, never drawn by hand.
7. **The 3× spike.** Plainly stated required behaviour, with the criteria predeclared as in
   FACTS §5.2: a 3× arrival-rate burst plus recovery, judged on admitted p99, 429 fraction, time
   to recover, and no 5xx. Today `loadtest/guidellm_spike.sh` holds a constant 3× request rate
   for `SPIKE_SECONDS` with no baseline or recovery phase and is not Poisson, so it shows shedding
   but not recovery; the Poisson burst with recovery is built in WP-06, and the page names
   whichever command produced the numbers it shows.
8. **Honest scope.** What this does not do: it does not print GLM-5.3 serving numbers that were
   not measured; proxy results transfer only at short contexts; KV budget and the ceiling are
   hardware-specific; MoE means all parameters are resident even though only a fraction is active
   per token; the anchor is one capped session, so GLM-scale ablations are parked.
9. **Reproduce.** Dark code block with the exact sequence: preflight, run, render, with an
   explicit Modal profile per command, plus the laptop-only mock stack. Env-only secrets.
   `make` targets.
10. **Citations.** The FACTS §8 source list, verbatim, as links.

---

## 3. Slide deck arc (Slidev, the "paper" aesthetic, reusing `docs/media/`)

- **§0 · Cover.** Serve GLM-5.3 like a company would. One line: goodput, not throughput.
- **§1 · The failure we are preventing.** A cascade under load: latency for every in-flight
  request blows past the SLO, success rate collapses. The study exists to find where that
  starts, and what an admission policy buys.
- **§2 · What you are serving.** GLM-5.3 at a glance (REF, cited): a large MoE, natively FP8,
  with the licence worded as in FACTS §1 (an MIT-like licence with a security-review clause for
  very large model-as-a-service operators; it does not restrict publishing benchmarks). Why an
  open-weight frontier model changes the build-vs-buy math.
- **§3 · The memory wall.** The FACTS §3 CALC fit table: FP8, NVFP4 and BF16 weights against
  8×H200, 8×B200 and 8×B300 nodes. All experts resident. Tensor parallelism as the answer, and
  why a cheap proxy is needed for everything else.
- **§4 · The engine.** vLLM: PagedAttention, continuous batching, `--tensor-parallel-size`,
  speculative decoding via GLM-5.3's MTP layer.
- **§5 · The gateway.** Auth, rate limits, SSE streaming, bounded retries, cross-engine
  fallback, SLO-aware admission control. Why the gateway, not the engine, owns shedding.
- **§6 · Autoscaling on the right signal.** Queue depth and KV pressure over CPU; KEDA then HPA;
  0→1 and 1→N. A validated reference design, labelled as such.
- **§7 · Measuring it honestly.** Definitions: TTFT variants, inter-chunk versus inter-token
  latency, p95/p99 with a predeclared population, success rate, goodput, the contiguous
  full-SLO ceiling. The 429 rule. The SLO as a committed target, not a result. The honesty
  labels.
- **§8 · The study design.** Matched controls, preregistration, fresh-process replicates, the
  tiers and the budget gates. Why the studies run on proxies and the anchor checks transfer.
- **§9 · The load test.** Sweep, Poisson offered rate, and the 3× burst. The goodput-vs-throughput
  curve and the ceiling marker, rendered from run manifests.
- **§10 · Goodput vs throughput.** The one takeaway slide: throughput can rise while goodput
  falls. Name your ceiling; operate below it.
- **§11 · The MTP crossover and the ablations.** RQ-1 and RQ-2, with each optimisation shown
  against its control, including the ones that lose.
- **§12 · Cost.** Cost per million SLO-compliant output tokens on Modal against the hosted API
  price (REF), combined only after a real run.
- **§13 · Runbook.** What on-call does when the ceiling is hit or a pool dies.
- **§14 · Reproduce and ship.** The preflight-and-run sequence, the repo, the book.

---

## 4. Book chapter map (companion book)

28 chapters, built in `book/` by WP-31; each study WP drafts its own chapter as it goes. Chapters
1 to 23 are the original chapter list adapted to GLM-5.3 and the Modal path; chapters 24 to 27 are
the four study chapters; chapter 28 is the closing chapter (the original chapter 24).

Columns: **WP** is the comma-separated list of work packages (bare ids, as in the status table of
`docs/ROADMAP.md`) that produce the chapter's evidence; **Evidence** starts with the kind of
evidence the chapter draws on: manifest (a run manifest), fixture (a test fixture or real-engine
transcript), CALC, REF, MODEL or PROXY, followed by detail. No chapter states a number that is not
in `FACTS.md` or a run manifest.

| Chapter | Title | WP | Evidence |
|---|---|---|---|
| 1 | Throughput is the wrong headline | 04, 11, 14 | manifest: capacity curve showing goodput separating from throughput |
| 2 | What a 753B open-weight model actually is | 03, 24, 25 | REF: model card and licence in FACTS §1; anchor identity in the anchor manifest |
| 3 | The memory wall: why weights, not tokens, decide your GPU count | 03, 24, 25 | CALC: FACTS §3 fit table, cross-checked against the engine log in the anchor manifest |
| 4 | Tensor parallelism, in plain terms | 08, 23d | manifest: TP versus EP on 2×H200 with the proxy |
| 5 | Inside vLLM: paged attention and continuous batching | 08, 09, 23a | fixture: real `/metrics` snapshot and SSE transcripts; manifest for vLLM versus SGLang |
| 6 | Speculative decoding and the MTP layer | 15, 25 | manifest: acceptance per draft position, proxy and anchor |
| 7 | The gateway: auth, rate limits, and SSE streaming | 04, 13 | fixture: SSE transcripts for every outcome in the taxonomy |
| 8 | Retries, timeouts, and idempotency without making things worse | 12, 13 | fixture: fault-injection runs against mock engine v2 |
| 9 | Cross-engine fallback that does not amplify an outage | 12, 13 | fixture: fallback and retry behaviour under injected faults |
| 10 | Admission control: how a service sheds instead of drowning | 13, 16 | manifest: fixed versus SLO-aware admission under bursts |
| 11 | Autoscaling on queue depth and KV pressure, not CPU | 12, 13, 27 | fixture: queue-depth scale-up trace on kind with mock engine v2 |
| 12 | KEDA, the HPA, and the 0→1 problem | 27 | fixture: kind scale-up trace; manifests validated by kubeconform |
| 13 | Serving on Kubernetes with KServe and vLLM | 27, 28 | REF: KServe and KEDA documentation; schema-validated reference design |
| 14 | Ray Serve and llm-d: the other shape of the same idea | 13, 27 | REF: Ray Serve and llm-d documentation; schema-validated reference design |
| 15 | TTFT, ITL, and the latencies a user actually feels | 04, 09, 17, 24, 25 | fixture: real SSE transcripts from the Python and Rust frontends; manifest for the reasoning-effort token accounting |
| 16 | Goodput: counting only the requests that met the deadline | 04, 11 | fixture: full-SLO accounting cases, including the failed-p99 regression |
| 17 | Writing an SLO you can be held to | 03, 04, 05 | CALC: the SLO file and its predeclared percentile population |
| 18 | Load testing with GuideLLM: sweep and spike | 05, 06, 14 | manifest: capacity curve and the independent GuideLLM reproduction |
| 19 | Finding the concurrency ceiling | 04, 14 | manifest: contiguous full-SLO ceiling and the separate best-cost point |
| 20 | The 3× spike: queue and shed, do not cascade | 06, 14, 16 | manifest: burst-plus-recovery runs against the predeclared criteria |
| 21 | Reading the goodput-versus-throughput curve | 11, 14 | manifest: curves with confidence intervals rendered by the figure pipeline |
| 22 | Cost per goodput versus a hosted endpoint | 07, 14 | manifest: run billing and goodput from a run manifest, set against the hosted price (REF, FACTS §1.2), which FACTS §6 allows only with a run ID |
| 23 | The runbook: on-call for an inference service | 23b, 28 | manifest: soak-test drift and retained failure runs |
| 24 | The MTP crossover: where speculative decoding stops paying | 10, 15, 22, 25 | manifest: RQ-1 runs on the proxy and the anchor, with the quality check |
| 25 | Ablations: prefill, prompt length, prefix reuse, KV and weight precision | 10, 18, 19, 20, 21, 22, 23c | manifest: paired studies, each with its control and quality check, losses included |
| 26 | Cost accounting on Modal | 07, 09, 14, 25 | CALC: ledger, per-second rates and the max-bill rule, tied to run manifests |
| 27 | Proxy transfer: what a small model tells you about GLM-5.3 | 14, 15, 23, 23e, 25 | MODEL: simulator calibrated on the proxy, with its validation error against the anchor manifest |
| 28 | What we measured, what we cited, and what we modelled | 03, 32 | manifest: the findings table linking each serving choice to its experiment and operating range |

Rationale for the non-obvious rows:

- Chapters 8 and 9 rest on mock engine v2 fault injection (WP-12) as well as gateway hardening
  (WP-13), because real failures are not injected on paid runs.
- Chapters 2 and 3 list WP-25 because the anchor manifest and the engine log (per-rank HBM, KV
  blocks) are produced by the anchor session; WP-24 stages and verifies the checkpoint beforehand.
- Chapter 11 lists WP-12 and WP-27: the scale-up trace is run on kind (WP-27) against mock engine
  v2 (WP-12), and WP-13 supplies the metrics the scaler reads.
- Chapter 15 lists WP-24 and WP-25 for the `reasoning_effort` token accounting (reasoning against
  visible tokens), measured on GLM-5.3 in the hosted calls and the anchor probes, and WP-17 for the
  proxy's `enable_thinking` arm. Both are manifests, not fixtures.
- Chapter 22 is a manifest chapter, not CALC: FACTS §6 allows the hosted-price comparison only
  against a self-hosted cost that has a run ID.
- Chapter 24 lists WP-10 because the quality suite supplies the check each MTP run reports.
- Chapter 27 lists WP-14 and WP-15 because the simulator is calibrated on their counters.
- Chapter 17 lists WP-05 because the workload builder fixes the request shape the SLO is stated
  for; chapter 5 lists WP-09 because the L4 rehearsal produces the real transcripts and metrics.
- Chapter 25 lists WP-10 because the quality suite is the check every ablation reports, WP-18
  for prefill interference, WP-22 for the prompt-length cells and WP-23c because the
  own-quantization and AWQ arm is a weight-precision ablation. WP-17 (reasoning budget and
  tool-call parser) is a GLM-specific study, not an ablation, so it sits in chapter 15.
- Chapter 27 pairs the simulator (WP-23, MODEL) with the anchor (WP-25) because the transfer test
  is the simulator checked against the anchor; WP-23e supplies the cross-family contrast.
- Chapter 28 is the original closing chapter, kept last so the study chapters come before the
  summary of what was measured, cited and modelled.

---

*All four surfaces are bound to `FACTS.md`. A result number is rendered from a run manifest and
never typed by hand; a model or hardware number never appears without its citation; a proxy
result is never presented as a GLM-5.3 result.*
