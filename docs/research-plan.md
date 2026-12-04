# Serving GLM-5.3 on Modal: study design

This is the design of the study, not an exercise. It fixes the research questions, the hardware tiers, the budget gates, the proxy policy, the matched control for every comparison and the rules a paid run must satisfy before it starts. Every later work package (WP) is held to it. The work packages and their status are in [the ROADMAP](ROADMAP.md); pinned facts are in [FACTS.md](../FACTS.md); the surfaces that carry the results are in [SPEC.md](../SPEC.md).

The target model is GLM-5.3 (`zai-org/GLM-5.3`). Checkpoints, recipes and benchmark rows are pinned for it in [FACTS.md](../FACTS.md), each with an honesty label and a source.

## Research questions

* **RQ-1.** At what **offered request rate** (Poisson arrivals) does multi-token prediction (MTP) stop improving the **cost per million SLO-compliant output tokens** for GLM-5.3?
* **RQ-2.** Do prompt length, prefix reuse or weight precision **move** that crossover?

A reproducible negative result is a valid outcome and is reported. Where a result exists only on a proxy model, it is labelled PROXY and is never presented as a GLM-5.3 result.

**What each label can deliver for RQ-1.** The proxy (GLM-4.7-Flash, T2) answers RQ-1 directly, as PROXY results with run IDs, on Poisson offered rates. The GLM-5.3 anchor session (WP-25) measures closed-loop concurrency 1, 8 and 32 only, so it cannot locate a crossover on an offered rate. The GLM-5.3 answer to RQ-1 is therefore a MODEL: the proxy-calibrated simulator (WP-23), validated against the anchor points and shown with its validation error. It is never presented as a GLM-5.3 MEASURE, and a failed validation is published as a result.

**Cost metric and the tokens it counts.** The cost metric counts the output tokens of requests that meet the SLO. All generated output tokens count, reasoning and visible together, as reported by the engine's usage; the visible-only count is a secondary metric reported alongside, and every output names which tokens it counts (decided 2026-12-04, #61).

### Honesty labels

Every number on every surface carries one label, defined in [FACTS.md](../FACTS.md), which is the source of numbers for the study. A number that is not in FACTS.md or in a run manifest goes on no public surface. This plan adds no result numbers.

| Label | Meaning |
| --- | --- |
| REF | A cited external source. |
| MEASURE | Carries a run ID. |
| CALC | Arithmetic from other labelled numbers. |
| MODEL | Simulator output, shown with its validation error. |
| PROXY | Measured on a stand-in model; never presented as GLM-5.3. |

Published result numbers are rendered from run manifests, never typed by hand, and a test checks that the documents match the manifests.

## Starting point

This repository is derived from MIT-licensed starter code (see [LICENSE](../LICENSE)). The original copyright notice stays in `LICENSE`, and each PR describes the specific adaptation it makes. The contribution of this project starts with the measurement contract, the Modal deployment, controlled comparisons, and the resulting engineering decisions. The table below summarizes what the starter code does today and what each part implies for the study.

| Area | Existing behavior | Implication for this project |
| --- | --- | --- |
| `gateway/` | FastAPI checks identity and rate limits, admits requests into bounded capacity, selects an upstream, retries before streaming, and emits Prometheus metrics. Admission and rate state live in the process. | Compare direct engine and gateway on the same replay. One gateway process is enough for the first comparison. Inspect cancellation, truncated streams, and slot release before scaling out. |
| `engine/` | Shell launcher, live/readiness probes, parallelism and quantization notes. The launcher defaults to the base model ID, requests FP8 quantization, and always enables three draft tokens. | Select the published native-FP8 checkpoint explicitly. Give MTP its own switch. Record effective engine configuration and one successful decode. |
| `harness/`, `loadtest/` | Async streaming client, local mock, SLO YAML, fixed-concurrency sweeps and GuideLLM arrival-rate scripts. The Python spike triples concurrency. | Keep closed-loop concurrency and open-loop arrival rate as separate axes. Fixed-concurrency traffic slows its own arrivals when the service saturates. |
| `analysis/` | Computes a concurrency ceiling, goodput plots, and cost per million good output tokens. The ceiling and cost scripts select operating points differently. | Report the highest contiguous full-SLO passing load and separately the best measured cost among passing settings. Name both in outputs. |
| `deploy/`, `envoy/` | Kubernetes workloads, KEDA/HPA, KServe, Ray Serve and an alternate proxy. Ray references a `glm_serve:build_app` entry point absent from the snapshot. | Keep these as reference designs. The first production path has one orchestrator, Modal. |
| `observability/`, root Compose and Docker files | Prometheus rules, Grafana dashboard JSON, and a CPU mock stack. Compose mounts the scrape configuration. The supplied scrape configuration lacks a rule file declaration. | Verify an actual scrape and alert evaluation before treating dashboards or alerts as evidence. |
| `tests/`, `docs/`, `website/`, root specs | CPU checks exercise gateway, shedding and SLO arithmetic. The architecture notes, runbook and public-facing documents describe the design. | Label mock results as protocol checks. Link public claims to a raw experiment and commit. |

## Tiers

Tiers are defined here, once. The `tier:*` issue labels, the ROADMAP and `CLAUDE.md` use only the names T0 to T3.

| Tier | Hardware | Purpose | Work packages |
| --- | --- | --- | --- |
| **T0** | No GPU (CPU only) | Code, tests, simulator, documents and surfaces. Includes the CPU-only Modal kill-path test and CPU weight staging. | WP-01 to WP-08 (the WP-08 kill-path test runs on a Modal CPU function), WP-10 to WP-13, WP-23, WP-26 to WP-32 |
| **T1** | 1×L4 | Rehearsal of the full pipeline on a small model, and the long soak test. A run is rehearsed here before it may use a dearer tier. | WP-09, WP-23b |
| **T2** | Proxy tier: 1×H200, 1×B200 and small multi-GPU such as 2×H200 | Every study, in full, on the proxy models. 1×H200 is the default. 1×B200 is used where NVFP4 is needed. 2×H200 is used for tensor against expert parallelism and for the two-GPU comparison models. | WP-14 to WP-22, WP-23a, WP-23c, WP-23d, WP-23e |
| **T3** | GLM-5.3 anchor on 8×H200 | One hard-capped session on GLM-5.3 itself, as an anchor and transfer test. | WP-24 (preparation; staging and verification run on CPU), WP-25 |

### Monthly budget gates

* At most **$30 per Modal account per month**, and about **$100 in total** over about two months, from free credit only. The ROADMAP's month-by-month budget table assigns each WP to an account and a month; the overflow of a month moves to the next month and nothing is dropped.
* The user sets a hard $30 Workspace budget in each account before the first paid run. That budget is a backstop, not the gate: the gate is `make preflight`, which refuses a run whose maximum bill exceeds the remaining credit entered for that account.
* Every spend is recorded in `docs/budget/ledger.csv`. A month that is on course to exceed its gate stops paid work and opens a decision issue instead.
* Modal rates are not copied into this plan. They are pinned, dated and cited in [FACTS.md](../FACTS.md) and are re-checked on run day.

## Paid runs

Nothing that bills a GPU starts unless all five conditions hold. They are taken from `CLAUDE.md`; condition 4 below spells out the two reviews, and only the first is a precondition.

1. **Preflight.** `make preflight` passes. It checks the live price, the asserted Modal workspace and profile, the quota, a maximum bill no larger than the remaining credit, the Modal-side `timeout` and the stop conditions.
2. **Rehearsed.** The run has been rehearsed on a cheaper tier.
3. **Frozen preregistration.** The study's preregistration under `docs/prereg/` is frozen, and the SHA-256 of the committed file at the freeze commit is recorded in the manifest (see [Freezing and hashes](#freezing-and-hashes)).
4. **Independent review before the spend.** The run script has had an independent review (a fresh Opus agent at extra-high effort) before the run starts. This is the precondition. A second review, after the spend, when the reviewer re-runs the regeneration command, is part of the paid-work process but is **not** a precondition of starting a run; the study PR is not merged without it.
5. **The user's explicit go.** The user has said "go" in this session. Approval does not carry over between sessions.

Each paid run also passes `MODAL_PROFILE=<profile>` explicitly, never changes the global active profile, uses a bounded `@app.function(gpu=..., timeout=...)` rather than an autoscaled server, and keeps failed or aborted runs with their manifests and raw records.

### Freezing and hashes

The hash that freezes a document is **not written inside that document**: a hash stored in the file would change the file and so change the hash. The rule is:

* The SHA-256 is computed over the bytes of the committed file **at the freeze commit**. It is recorded in the run manifest and in the freeze commit message, and optionally in a sidecar file `docs/prereg/<id>.sha256`. The file itself carries no hash field.
* Preflight recomputes the SHA-256 of the file as it is at the frozen commit and compares it with the independent record of the freeze (the hash in the freeze commit message, or in the sidecar `docs/prereg/<id>.sha256`). The manifest is the run's own record of which hash it used: it must carry the hash, and preflight refuses a run whose manifest has no hash or whose hash differs from the freeze record.
* An amendment is a new dated section appended to the file in a new commit. Its hash is the hash of the file at that commit, recorded the same way, and each run's manifest names which amendment (or the original freeze) the run used.

### Frozen run plans for paid runs that are not studies

Condition 3 asks for a preregistration, but three paid runs are not studies and have no hypothesis to preregister: the WP-08 kill-path test, the WP-09 rehearsal and WP-24 anchor preparation. For those runs a **frozen run plan** replaces the preregistration. A frozen run plan is a committed document at `docs/prereg/run-plans/<wp>.md` that states the script, the settings, the stop conditions and the cost cap, and it is committed before the run. It is frozen by the rule above (hash of the committed file at the freeze commit, kept outside the file) and the hash is recorded in the run manifest **in the same field as a preregistration hash**, so one manifest check serves both. Studies still use a preregistration, from [the template](prereg/TEMPLATE.md). The anchor session itself (WP-25) is a paid run with a predeclared minute-by-minute script; it is frozen the same way and its transfer test is preregistered.

This reading of condition 3 is the working rule of this plan. The wording of `CLAUDE.md` does not mention run plans, so `CLAUDE.md` gate 3 was amended to say so (decided 2026-12-04, #60).

## Proxy policy and transfer domain

GLM-5.3 is natively FP8 and needs a full 8×H200 node for as long as it runs, so its own numbers cannot be repeated at full rigor inside the budget. The study therefore runs every study in full on cheap proxies and spends one hard-capped session on GLM-5.3 itself.

| Role | Model | Why |
| --- | --- | --- |
| Primary proxy | `zai-org/GLM-4.7-Flash` | Identical `tokenizer.json` to GLM-5.3 (the chat template differs) and the same `glm47` tool-call parser; its card uses the `glm45` reasoning parser, so reasoning-parser behaviour is checked, not assumed (FACTS §1), an MTP head, and it fits on 1×H200. It exists only in BF16, so it is a BF16-weight analogue of the native-FP8 control (PROXY). |
| Secondary proxy | `Qwen/Qwen3.6-35B-A3B-FP8`, with the NVFP4 variant for the weight-precision study | Used only for the weight-precision study and a second capacity curve. Its NVFP4 checkpoint is mixed precision with a BF16 parent, and its hybrid linear attention behaves differently for prefix caching and KV. |
| Target | `zai-org/GLM-5.3` | Anchor session only (T3). |

**Why `zai-org/GLM-5.3-Flash` is not the proxy.** A smaller sibling of the target exists: `zai-org/GLM-5.3-Flash` (MIT, native FP8, model type `glm5_next`; its size is in [FACTS.md](../FACTS.md) §1). Its weights exceed the memory of one H200, so it cannot serve as the 1-GPU proxy that the budget requires, and every study would need a multi-GPU tier at several times the cost. It stays a candidate for a later, parked comparison, not a proxy for this study.

**Transfer domain.** Results transfer from the proxy to GLM-5.3 only at **short contexts, 2k tokens or fewer**. At the first workload, GLM-5.3's sparse attention selects over every token, so a short-context result can plausibly transfer. **Long-context and long-prompt findings stay proxy-only** and are labelled PROXY on every surface. A transfer claim needs the anchor session (WP-25) or a MODEL row with its validation error; otherwise it is a hypothesis.

## Architecture and first deployment

The target deployment is one fixed Modal replica on one 8×H200 node, tensor parallelism 8 and one vLLM endpoint, with the native FP8 weights and FP8 KV recipe, MTP off, prefix caching off and an initial 8,192-token context cap. This is the control for GLM-5.3 and is run only at the anchor session. The proxy studies use the same structure on 1×H200 (or the tier named in the study). Pin the engine image digest, checkpoint and tokenizer revisions before launch. The vLLM recipe for GLM-5.3 needs the `glm5_next` tokenizer mode, the Rust frontend and an image of v0.34.0 or later, the first release containing PR #62424, which added native GLM-5.3 chat rendering for the Rust frontend (see [FACTS.md](../FACTS.md) for the cited details). Confirm that the chosen image and attention backend accept each flag and record the effective settings. Memory fit on Modal is checked by a smoke test, not assumed. [GLM-5.3 checkpoint](https://huggingface.co/zai-org/GLM-5.3) · [Modal GPU types](https://modal.com/docs/guide/gpu)

1. **CPU preparation.** Check shard bytes from the checkpoint index, image compatibility, quota and the maximum bill at the current rate. Stage the immutable checkpoint on a persistent Modal Volume. Record cold fetch, cached load and first decode separately. Require a run budget and wall-time limit before allocating GPUs.
2. **Engine control.** Run the load generator from an independent CPU client in a recorded location. Send streaming requests directly to an authenticated engine endpoint, protected by vLLM's own `--api-key`, supplied from a Modal Secret and never committed; clients send it as a bearer token (decided 2026-12-04, #51). Limit the replica count to one. Paid runs use a bounded function with a hard Modal-side timeout in place of idle scale-down. The hard timeout on the bounded function counts as the idle scale-down control for paid runs (decided 2026-12-04, #50). Log per-rank free HBM after load, allocated cache blocks, actual GPU SKU and count, startup time and model identity. Stop on an incorrect response, OOM, missing usage telemetry, or budget expiry.
3. **Gateway treatment.** Route the same seeded arrivals through one CPU gateway in front of the same warm engine. Measure client-side latency and stream integrity as well as gateway queue time. Keep engine batching independent of gateway admission. Validate disconnect propagation, bounded queueing and recovery after a burst. Add orchestration complexity only when a measured bottleneck motivates a separate issue.

## Measurement contract

The first workload uses tokenizer-verified 512-token inputs and a 256-token generation budget. Record actual generated lengths, reasoning settings, stop reasons and truncation. For a fixed-length throughput trial, explicitly enforce and verify the length in both arms. For task-quality evaluation, allow natural completion. Start with distinct prompts and record prefix-cache state. Use separate SLOs for long prompts. GLM-5.3 always thinks, so `reasoning_effort` (low, high or max) is a factor of GLM-5.3 itself: it is recorded per request on GLM-5.3 (hosted calls in WP-24 and the anchor probes in WP-25) and the reasoning-token rules are part of the workload. The primary proxy has no `reasoning_effort` (its chat template exposes `enable_thinking` instead, so the parameter would be silently ignored); on the proxy the recorded thinking setting is `enable_thinking`, and it is named as that different factor (WP-17).

* **Latency.** Score TTFT at the first generated token, tracking first reasoning token and first visible answer separately where applicable. Preserve role frames, terminal signals, usage and upstream error events in protocol fixtures. Time between SSE chunks measures inter-chunk latency. Use token-level engine instrumentation for true inter-token latency or label the approximation. Obtain token counts from final engine usage and reconcile against client records, including the treatment of reasoning tokens.
* **SLO and the 429 rule.** For the short workload, the provisional targets are: p95 TTFT ≤ 2 s, p99 end-to-end ≤ 20 s, valid completions/offered ≥ 99%, and per-request goodput/offered ≥ 95%. A good request completes correctly within both latency bounds. A 429 response (shed or rate-limited) counts in the offered denominator as a failed request; success among admitted requests is reported alongside it. Report shed, errored, timed out and truncated separately. Use unrounded values for pass/fail. The percentile population is predeclared, and a timed-out request is kept in it at the timeout value, which is a lower-bound imputation of its true latency, not a censored-data estimate. Each SLO term binds to a named TTFT variant (first-token TTFT is the default; see [FACTS.md](../FACTS.md) §5), and the preregistration states which. The first failing full-SLO load bounds the contiguous sustainable range; the best measured cost among passing settings is a separate, named quantity.
* **Cost.** Useful tokens/s is generated tokens from good requests divided by measured wall time. All generated tokens count (reasoning and visible, from engine usage), with visible-only as a secondary metric reported alongside; every output names the choice (decided 2026-12-04, #61). Cost per million is attributed dollars × 1,000,000 / useful tokens. Report warm steady-state cost and total billed experiment cost including startup and idle time. Zero useful tokens yields no finite cost. Persist the input/output mix for any hosted-price comparison.
* **Load shapes.** First run a closed-loop sweep at concurrency 1, 2, 4, 8 and upward until failure. Then replay fixed or seeded Poisson arrivals around the observed knee, and run a 3× arrival-rate burst followed by recovery. Record intended send time, actual send time, arrival lag and outstanding work so client saturation is visible.
* **Statistics.** Predeclare prompts, quality thresholds, warm-up, measurement interval, seeds and stopping rule in the study's preregistration. Randomize treatment order within each replicate.
  * **Every reported cell has three independent paired replicates**, each on a fresh engine process, with per-run values and uncertainty reported.
  * **Hard floor of 1,000 completed observations** per configuration for every confirmed cell near the boundary. Above the floor, runs extend adaptively toward 2,000 until the p99 order-statistic confidence interval clears the bound. Tail uncertainty is reported with contiguous time blocks. The floor is not lowered to save budget: a cell that cannot reach it before the cap is reported as inconclusive.
  * **Screening cells** may use a smaller n, of at least 299 completed observations (about 300 requests, the smallest n for which the sample maximum is a one-sided 95% upper bound on the p99). **One-replicate screens** (MTP draft tokens k in {0, 1, 3, 5}) exist only to choose which k to confirm. A screen result is never reported as a finding. Using one replicate for screens is a recorded deviation from the reference plan's "three replicates from the start" (decided 2026-12-04, #62).
  * Report the uncertainty around the offered rate where a change begins to help or hurt.
* **Manifests.** Each run gets an immutable ID, Git SHA, image digest, model and tokenizer revision, full flags, hardware and topology, price timestamp, workload hash, the SHA-256 of the preregistration (or frozen run plan) at its freeze commit and the amendment used, the hash of each arm's rendered prompt, raw request records and engine counters. Redact credentials and use redistributable prompts. Attach raw artifacts with checksums and commit a small manifest plus a regeneration command. Retain failures.

### Replication unit

A replicate is a **fresh engine process, restarted in-container**, so that start-up state, JIT warm-up and cache contents are redrawn. Repeats within one boot are not replicates: they share one engine state and one start-up draw, so they are reported as repeated measurements inside a single replicate and are never counted toward the number of replicates. Every boot logs its cold start and first-request JIT. Cold starts are kept separate from warm runs.

### Inconclusive results

If the time or cost cap intervenes before the stopping rule is met, the result is marked **inconclusive**: it is published with its raw records, the cell that stopped, the n reached and the reason, and it is never rounded into a win or a loss. The study's preregistration states the cap in advance.

## Matched control for every comparison

Every comparison is paired. All arms of a comparison use **the same seed, the same workload hash and the same engine build** (image digest, flags except the factor under test, attention backend, tensor parallelism and node), and the **order of arms is randomized** within each replicate. A comparison with no stated control is not run. The table names the control for each study; the preregistration repeats it in full.

| Study | Factor changed | Matched control | Workload and seed rule | Tier |
| --- | --- | --- | --- | --- |
| WP-14 Proxy bring-up and capacity curve | Offered load (closed-loop concurrency, then Poisson rate) | An independent GuideLLM replay of a near-knee point on the same engine build. The short Qwen3.6 curve is a cross-model contrast, not a control. | Short workload; one seed for the sweep and one workload hash for both load generators. | T2 |
| WP-15 MTP × offered rate (RQ-1) | MTP draft tokens k (off, 1, 3, 5), then {off, best k} | MTP off, same weights, KV dtype, tensor parallelism and node. Model: GLM-4.7-Flash (BF16). | Short interactive and decode-heavy cohorts; the same Poisson trace per rate across k; fresh engine process per replicate. The k screen uses one replicate and only chooses which k to confirm (decided 2026-12-04, #62); every confirmed cell has three replicates and at least 1,000 completed observations near the boundary. | T2 |
| WP-16 Admission under bursts | Direct engine against gateway; admission limit in isolation; fixed against SLO-aware admission | Direct engine on the same warm replica, then the gateway with a fixed limit. Engine batching limits fixed and the rate limiter off. | One seeded burst trace (3× arrival rate, then recovery) replayed in every arm. | T2 |
| WP-17 GLM-specific issues | On the proxy: `enable_thinking` on or off (a different factor from `reasoning_effort`, which the proxy's chat template does not have). Concurrency and MTP for the `glm47` tool-call parser. The `glm45` against `glm47` reasoning-parser check on proxy output (FACTS §7). `reasoning_effort` low, high or max is measured on GLM-5.3 only, in the hosted calls of WP-24 (required for this arm, our own MEASURE runs with run IDs, not provider REF) and the anchor probes of WP-25 (decided 2026-12-04, #64); if the hosted calls are skipped the arm falls back to the WP-25 probes only. | The baseline thinking setting named in the preregistration (for the proxy arm, `enable_thinking` on), and MTP off at concurrency 1 for the parser. | The same prompts and 256-token budget in every arm; same seed; tool-call prompts from one fixed set. A hash of each arm's rendered prompt is recorded in the manifest, so a factor that changes nothing is detected. | T2 |
| WP-18 Prefill interference | Chunked-prefill token budget | The engine default budget, recorded as a number from the engine log at start-up, with scheduler limits fixed. | Short chats interleaved with 4k prompts on one arrival trace replayed in every arm. | T2 |
| WP-19 Prefix reuse | Prefix cache off or on, at 0, 50 and 90% shared prefix | Cache off at each shared fraction; distinct prompts (0% shared) as the zero-reuse control; warm state reset with `/reset_prefix_cache`. | The same cohort file and seed per fraction; hit-rate counters recorded. | T2 |
| WP-20 KV precision | KV cache dtype (FP8 against BF16); the weights are not varied | The engine-default KV dtype, `auto`, which is BF16 for the BF16 proxy, with the same weights, backend and GPU. An unsupported pairing is a compatibility result. | One workload hash; retrieval items at fixed depths and lengths, same seed. | T2 |
| WP-21 Weight precision | Weights: Qwen3.6 FP8 against NVFP4 | Qwen3.6 FP8 rerun on the same B200 at equal tensor parallelism, KV dtype and context. The BF16 parent is not run; the quantized modules and the parent checkpoint are recorded. | One workload hash; the quality suite on identical prompts; same seed. | T2 |
| WP-22 RQ-2 interaction cells | MTP off against best k, crossed with prompt length (512, 4k), prefix reuse (0, 90% with cache on) and, in a separate cell, weight precision. Models per cell: **prompt-length and prefix-reuse cells** on GLM-4.7-Flash (BF16), the WP-15 model, with the WP-15 crossover as comparator. **Weight-precision cell** on GLM-4.7-Flash BF16 against the project's own NVFP4 of it (WP-23c), so WP-23c's checkpoint must exist before WP-22 runs. The NVFP4 arm runs on 1×B200 while the WP-15 crossover is on 1×H200, so hardware would be confounded with precision: the BF16 crossover is **re-run on the same GPU as the NVFP4 arm (1×B200)**, and that re-run, not the WP-15 H200 crossover, is the comparator. The extra cost of the re-run is re-estimated when WP-22 is sized (decided 2026-12-04, #63). **Fallback** if that checkpoint cannot be made or fails its quality check: Qwen3.6 FP8 against its NVFP4 variant, with Qwen3.6's own MTP-off crossover as the baseline. Decided 2026-12-04, #63. | MTP off in each cell, with every other setting of that cell identical. | Cell workloads built once per cell, hash recorded; the two rates around the knee; same seed per cell; the same replicate and sample-size rules as WP-15 for every confirmed cell. | T2 |
| WP-23a vLLM against SGLang | Serving engine | vLLM at the same SLO, model, GPU and workload. MTP acceptance is measured, not simulated. | Same workload hash and Poisson trace; each engine at its own recorded build. | T2 |
| WP-23b Soak test | Elapsed time on a long run | The early window of the same run, against which host RSS and p99 drift are measured. One run is one replicate: randomised arm order and replication do not apply. The preregistration fixes the early-window length and the drift threshold. | One steady seeded arrival trace, fixed for the whole run. | T1 |
| WP-23c Own NVFP4 quantization and AWQ arm | Weights: own NVFP4 of GLM-4.7-Flash; community AWQ artifact | The BF16 parent GLM-4.7-Flash on the same B200 with equal settings. | One workload hash and quality suite; calibration data, excluded modules and conversion code recorded. | T2 |
| WP-23d TP against EP | Parallelism: expert against tensor | Tensor parallelism on the same 2×H200 node. | Same workload hash and seeded trace; same engine build. | T2 |
| WP-23e Extra open-model families | Model family (DeepSeek-V4-Flash, gpt-oss-120b, Qwen3.6) and speculative decoding | For speculative decoding, the matched control is the same model with it off. The cross-family capacity curves are a contrast, not a matched comparison: the tokenizers differ and DeepSeek-V4-Flash runs on 2×H200 against 1×H200 for the others, so they are compared per GPU-hour cost under one harness and one SLO. | One workload definition rendered per tokenizer and template, hash recorded per model; same seed. | T2 |

## Ablations in dependency order

| Study | What the paired comparison establishes | What would change the decision |
| --- | --- | --- |
| MTP and load (WP-15) | Useful tokens per dollar against offered rate for off and for k = 1, 3 and 5, on short interactive and decode-heavy traffic. The k screen (one replicate) only picks which k to confirm; the reported comparison is {off, best k} with three replicates per cell. | Record accepted tokens per draft step and position, TTFT and decode time. Keep MTP only where its benefit survives contention and the quality check. |
| Admission under bursts (WP-16) | Goodput over all offered requests, admitted p99, 429 fraction and time to recover, for direct engine, fixed limit and SLO-aware admission. | Select by those four quantities together. It is run second because it is cheap and independent of the others; whether that order is accepted, against the reference plan's last place, was decided 2026-12-04 (#52). |
| Prefill interference (WP-18) | Chunked-prefill budget against short-request p99 and long-request completion. | Pick a budget only if both workload classes meet their targets. |
| Prefix reuse (WP-19) | Hit rate, prefill time and useful tokens per dollar by cohort. | Distinct prompts are the zero-reuse control, which isolates the gain hidden by the starter harness's repeated filler. |
| KV precision (WP-20) | Cache capacity, maximum passing load, retrieval accuracy by context length and peak HBM. | An unsupported pairing is a compatibility result. |
| Weight precision (WP-21) | Speed, memory and quality deltas published together, on identical prompts, against a paired quality loss set before the run. | Held-out exact-answer tasks, long-context retrieval and reasoning-output validity. |
| RQ-2 cells (WP-22) | Whether the crossover from WP-15 moves with prompt length, prefix reuse or precision. | Report the move with its uncertainty, including when it is zero. |

BF16 is a candidate for a short quality-reference run when memory fit and budget allow. GLM-5.3 in BF16 is about 1.5 TB and fits on 8×B300 but not on an H200 or B200 node, so it is a parked GLM-scale item; on the proxies only WP-23c has a BF16-weight reference (GLM-4.7-Flash against its own NVFP4). WP-20 varies the KV dtype, not the weight precision, and WP-21's control is Qwen3.6 FP8: it does not run the BF16 parent. If a run needs another topology, record that comparison separately. AWQ and GPTQ need an architecture-compatible artifact or a reproducible calibration recipe and a verified fused MoE kernel; passing a quantization flag alone cannot establish a comparison (WP-23c). A published quantization (NVFP4) is evaluated as published; a custom quantizer needs its own calibration data, excluded modules and conversion code, which WP-23c records.

## GLM-scale work that is parked

Only work that exists solely at GLM scale is parked: full-repetition GLM-5.3 ablations, GLM-5.3 in NVFP4, GLM-5.3 in BF16 on 8×B300, and the larger comparison models. Each item is recorded with a ready command and a cost estimate in `docs/parked.md`, which is created in WP-32. Every study is still done in full at small scale. The coverage matrix in [lab-coverage.md](lab-coverage.md) shows which rows end as proxy-done and which are parked.

## GitHub delivery

Open one issue per engineering decision, tie each branch and PR to its issue, and include a reproduction command, expected behavior, actual evidence, and limitations. Squash-merge focused changes after applicable checks pass. Use draft PRs for incomplete experiments. Each study is its own PR, with the hypothesis, control, cost, quality check and decision, even when the optimisation loses. Major PRs carry an independent review record. When working solo, record self-review and test evidence, and preserve the record of the actual reviewer.

| Issue / PR | Acceptance evidence |
| --- | --- |
| Establish study design | Review this plan, agree on the first workload and budget gates, and verify that each planned comparison has a matched control. |
| Define streaming correctness and full-SLO accounting | CPU CI passes fixtures for role-only, reasoning-only, grouped deltas, terminal usage, truncated streams and 429s. A synthetic level with 96% goodput and failed p99 must fail the full-SLO ceiling. |
| Bring up the Modal FP8 baseline | Reproducible manifest, cached checkpoint, one valid streamed decode, peak memory, shutdown and billed warm and cold duration. |
| Establish the capacity curve | Release raw measurements plus a one-command figure. Independently reproduce a point near the knee and report uncertainty. |
| Evaluate MTP, scheduling, cache and precision | One study per PR. Include the hypothesis, control, cost, quality check and decision even when an optimization loses. |
| Add gateway overload behavior and publish findings | Demonstrate recovery on a fixed trace. Publish a table mapping each final serving choice to its experiment and operating range. |

Start implementation with the streaming and SLO issue. Its fixtures can catch false wins before the first billable benchmark.
