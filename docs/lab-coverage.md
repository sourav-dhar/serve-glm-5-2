# Lab coverage matrix

Purpose: map every requirement of the private reference study plan to the work package (WP) that delivers it, so nothing is dropped silently. The private plan itself is never quoted or linked here; requirements are paraphrased. This file is the checklist for the close-out in WP-32: every row must be done, proxy-done with a GLM anchor check, or parked with a command and a cost in `docs/parked.md`.

Model difference (labelled): the private plan names the model GLM-5.2. This project uses GLM-5.3 by decision (see `docs/ROADMAP.md`). Rows below carry the requirement over with GLM-5.3 as the target; checkpoint names and recipe links are reconciled in WP-03.

## Status legend

| Status | Meaning |
|---|---|
| todo | Not started. |
| in-progress | A WP is delivering it now. |
| done | Delivered and merged, with evidence in the PR. |
| proxy-done | Delivered on a proxy model (PROXY label); the GLM-5.3 check or repeat is still open. |
| parked | Exists only at GLM scale; recorded in `docs/parked.md` with a command and cost estimate. |
| blocked | Cannot proceed; the blocker is stated in the row or in an issue. |

Columns: ID, requirement (paraphrased), WP number(s) from `docs/ROADMAP.md`, planned end state (from the ROADMAP lab-coverage summary), current status.

## How to update

At the end of every WP session, in the same PR: set the status of each row the WP touched, never delete or merge a row, and add a row if the WP uncovers a new requirement. If a requirement moves to another WP, change the WP column and say why in the session note. Recompute the counts at the bottom. A row becomes `done` only when its evidence (test, manifest or run ID) is in the merged PR. The final WP-01 commit flips L-97 and the WP-01 row in `docs/ROADMAP.md` together, so the two never disagree.

## Part 1: requirements from the private reference plan (L-)


### Research question

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-01 | Find the offered load at which MTP stops improving cost per million SLO-compliant output tokens. | 15, 22, 23, 25 | Proxy: measured; GLM: anchor + MODEL, labelled | in-progress |
| L-02 | Measure whether prompt length, prefix reuse or expert/weight precision moves that crossover. | 22, 23, 25 | Proxy: measured; GLM: anchor + MODEL, labelled. The model carrying the weight-precision cell is open (Gap 13) | in-progress |
| L-03 | Treat a reproducible negative result as a valid outcome and report it. | 15, 22, 32 | Proxy: measured; GLM: anchor + MODEL, labelled | in-progress |
| L-04 | Compare on cost per million output tokens from requests that finish correctly and meet their latency targets, not on raw throughput. | 03, 04, 07 | Done | in-progress |

### Architecture and first deployment

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-05 | First deployment is one fixed Modal replica on one 8xH200 node, TP 8, one vLLM endpoint. | 08, 14, 25 | Proxy on 1xH200 (WP-14); GLM-5.3 at anchor only | todo |
| L-06 | Control uses native FP8 weights and FP8 KV, MTP off, prefix caching off, and an 8,192-token context cap. | 08, 25 | Proxy: BF16-weight analogue (PROXY); native-FP8 control at the anchor (WP-25). See Gap 9 | todo |
| L-07 | Pin the engine image digest and the checkpoint and tokenizer revisions before launch. | 08, 24 | Done | todo |
| L-08 | Confirm the image and attention backend accept each flag, and record the effective settings. | 08, 09 | Done | todo |
| L-09 | Smoke-test Modal account capacity and memory fit for the deployment before relying on it. | 09, 24, 25 | Done | todo |
| L-10 | Read the upstream recipe for the flags the chosen engine version supports (do not assume flags). | 08, 24 | Done | todo |

### Stage 1: CPU preparation

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-11 | Check shard bytes from the checkpoint index. | 08, 24 | Done | todo |
| L-12 | Check engine image compatibility before any GPU is allocated. | 08, 24 | Done | todo |
| L-13 | Check quota. | 07 | Done | todo |
| L-14 | Check the maximum bill at the current rate. | 07 | Done | todo |
| L-15 | Stage the immutable checkpoint on a persistent Modal Volume. | 08, 24 | Done | todo |
| L-16 | Record cold fetch, cached load and first decode separately, and keep cold starts separate from warm runs. | 08, 24, 25 | Done | todo |
| L-17 | Require a run budget and a wall-time limit before allocating GPUs. | 07, 08 | Done | todo |

### Stage 2: engine control

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-18 | Run the load generator from an independent CPU client in a recorded location. | 06, 08 | Done | todo |
| L-19 | Send streaming requests directly to an authenticated engine endpoint. | 08, 14 | Decided 2026-12-04 (Gap 2, #51) | todo |
| L-20 | Limit the replica count to one and configure idle scale-down. | 08 | Decided 2026-12-04 (Gap 1, #50) | todo |
| L-21 | Log per-rank free HBM after model load. | 08, 25 | Done | todo |
| L-22 | Log allocated KV cache blocks. | 08, 09, 25 | Done | todo |
| L-23 | Log actual GPU SKU and count, startup time and model identity. | 08, 25 | Done | todo |
| L-24 | Stop the run on an incorrect response, OOM, missing usage telemetry, or budget expiry. | 06 | Done | todo |

### Stage 3: gateway treatment

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-25 | Route the same workload (same seeded arrivals) through one CPU gateway in front of the same warm engine, with model, GPU count and engine config fixed. | 13, 16 | Done on proxy; GLM parked | todo |
| L-26 | Measure client-side latency and stream integrity as well as gateway queue time. | 13, 16 | Done on proxy; GLM parked | todo |
| L-27 | Keep engine batching independent of gateway admission. | 16 | Done on proxy; GLM parked | todo |
| L-28 | Validate disconnect propagation. | 09, 13 | Done on proxy; GLM parked | todo |
| L-29 | Validate bounded queueing. | 13 | Done on proxy; GLM parked | todo |
| L-30 | Validate recovery after a burst. | 13, 16 | Done on proxy; GLM parked | todo |
| L-31 | Add orchestration complexity only when a measured bottleneck motivates a separate issue. | 01, 27 | Done | todo |

### Measurement contract: workload

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-32 | First workload uses tokenizer-verified 512-token inputs. | 05 | Done | todo |
| L-33 | First workload uses a 256-token generation budget. | 05 | Done | todo |
| L-34 | Record actual generated lengths, reasoning settings, stop reasons and truncation per request. | 04, 05, 06 | Done; the reasoning-setting part is split between `enable_thinking` on the proxy and `reasoning_effort` on GLM-5.3 (Gap 12) | todo |
| L-35 | For a fixed-length throughput trial, enforce and verify the length in both arms. | 05 | Done | todo |
| L-36 | For task-quality evaluation, allow natural completion. | 10 | Done | todo |
| L-37 | Start with distinct prompts and record prefix-cache state. | 05, 06 | Done | todo |
| L-38 | Use separate SLOs for long prompts. | 05 | Done | todo |

### Measurement contract: protocol and latency

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-39 | Score TTFT at the first generated token. | 04 | Done | todo |
| L-40 | Track TTFT at first reasoning token and first visible answer token separately where applicable. | 04 | Done | todo |
| L-41 | Preserve role frames, terminal signals, usage and upstream error events in protocol fixtures. | 04, 09 | Done | todo |
| L-42 | Label time between SSE chunks as inter-chunk latency, not inter-token latency. | 04 | Done | todo |
| L-43 | Use token-level engine instrumentation for true inter-token latency, or label the approximation. | 04, 14 | Done | todo |
| L-44 | Take token counts from final engine usage and reconcile against client records, including reasoning tokens. | 04 | Done; which tokens count, reasoning or visible, is a decision (Gap 14) | todo |

### Measurement contract: SLO and accounting

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-45 | Pass target: p95 TTFT at or below 2 s (provisional, short workload). | 03, 04 | Done | in-progress |
| L-46 | Pass target: p99 end-to-end latency at or below 20 s (provisional, short workload). | 03, 04 | Done | in-progress |
| L-47 | Pass target: valid completions / offered requests at or above 99%. | 03, 04 | Done | in-progress |
| L-48 | Pass target: good requests / offered requests at or above 95%. | 03, 04 | Done | in-progress |
| L-49 | A good request completes correctly within both latency bounds. | 04 | Done | todo |
| L-50 | Count 429s in the offered denominator. | 03, 04 | Done | in-progress |
| L-51 | Report shed, errored, timed-out and truncated requests separately, plus success among admitted requests. | 04 | Done | todo |
| L-52 | Use unrounded values for pass/fail decisions. | 04 | Done | todo |
| L-53 | The first failing full-SLO load bounds the contiguous sustainable range. | 04 | Done | todo |

### Measurement contract: cost

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-54 | Useful tokens/s is generated tokens from good requests divided by measured wall time. | 04 | Done | todo |
| L-55 | Cost per million = attributed dollars x 1,000,000 / useful tokens. | 04, 07 | Done | todo |
| L-56 | Report warm steady-state cost and total billed experiment cost including startup and idle time. | 07, 11 | Done | todo |
| L-57 | Zero useful tokens yields no finite cost. | 04 | Done | todo |
| L-58 | Persist the input/output token mix for any hosted-price comparison. | 03, 07 | Done | in-progress |

### Measurement contract: load shapes

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-59 | Run a closed-loop concurrency sweep at 1, 2, 4, 8 and upward until failure. | 06, 14 | Done | todo |
| L-60 | Replay fixed-rate or seeded Poisson arrivals around the observed knee. | 06, 14 | Done | todo |
| L-61 | Run a 3x arrival-rate burst followed by recovery. | 06, 14, 16 | Done | todo |
| L-62 | Record intended send time, actual send time, arrival lag and outstanding work so client saturation is visible. | 06 | Done | todo |

### Measurement contract: statistics and preregistration

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-63 | Predeclare prompts, quality thresholds, warm-up, measurement interval, seeds and stopping rule. | 03, 06 | Done; the frozen run plan for non-study paid runs is a decision (Gap 15) | in-progress |
| L-64 | Randomize treatment order within each replicate, and pair seeds and prompts across arms. | 06 | Done | todo |
| L-65 | Start with three independent paired repetitions and report per-run values and uncertainty. | 06, 11, 15 | Done on confirmed cells; screens are an accepted deviation (Gap 11, #62) | todo |
| L-66 | Near the boundary, extend runs until the p99 has at least 1,000 completed observations per configuration. | 11 | Done on confirmed cells; screens are an accepted deviation (Gap 11, #62) | todo |
| L-67 | Report tail uncertainty using contiguous time blocks. | 11 | Done | todo |
| L-68 | Mark results inconclusive if the time or cost cap intervenes. | 06, 11 | Done | todo |
| L-69 | Report uncertainty around the load where a change begins to help or hurt. | 11 | Done | todo |

### Measurement contract: manifests and artifacts

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-70 | Give each run an immutable ID, Git SHA, image digest, model/tokenizer SHA, full flags, hardware/topology, price timestamp and workload hash. | 06, 07 | Done | todo |
| L-71 | Store raw request records and engine counters for each run. | 06 | Done | todo |
| L-72 | Redact credentials and use redistributable prompts. | 05, 06 | Done | todo |
| L-73 | Attach raw artifacts with checksums and commit a small manifest plus a regeneration command. | 06 | Done | todo |
| L-74 | Retain failed and aborted runs and report them. | 06 | Done | todo |
| L-75 | Make every published number traceable to a run and its bill; each experiment PR carries the repro command, revisions, workload hash and artifact link. | 06, 07, 11 | Done | todo |

### Ablations

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-76 | Ablation order: MTP, prefill interference, prefix reuse, KV precision, weight precision, admission under bursts (dependency order). | 14, 15, 16, 18, 19, 20, 21 | Proxy: done; GLM-scale: parked; order decided 2026-12-04 (Gap 3, #52) | todo |
| L-77 | MTP: compare off vs 1, 3 and 5 draft tokens with identical weights, cache dtype, workload, TP and node. | 15, 25 | Proxy: BF16-weight analogue (PROXY), MTP off vs 1, 3 and 5; native-FP8 comparison at the anchor only (WP-25, MTP off vs 5); full GLM-scale set parked. See Gap 9 | todo |
| L-78 | MTP: sweep short interactive and decode-heavy traffic. | 15 | Proxy: done; GLM-scale: parked | todo |
| L-79 | MTP: plot useful tokens per dollar against offered rate. | 11, 15 | Proxy: done; GLM-scale: parked | todo |
| L-80 | MTP: record accepted tokens per draft step, TTFT and decode time. | 15, 25 | Proxy: done; GLM-scale: parked | todo |
| L-81 | MTP decision rule: keep MTP only where its benefit survives contention and quality checks. | 10, 15 | Proxy: done; GLM-scale: parked | todo |
| L-82 | Prefill: sweep the chunked-prefill token budget at fixed scheduler limits, interleaving short chats with 4k prompts on the same arrival trace. | 05, 18 | Proxy: done; GLM-scale: parked | todo |
| L-83 | Prefill decision rule: compare short-request p99 and long-request completion, and pick a budget only if both classes meet targets. | 18 | Proxy: done; GLM-scale: parked | todo |
| L-84 | Prefix reuse: cache off/on across 0%, 50% and 90% shared-prefix traffic, controlling warm state. | 19 | Proxy: done; GLM-scale: parked | todo |
| L-85 | Prefix reuse reporting: hit rate, prefill time and useful tokens/$ by cohort, with distinct prompts as the zero-reuse control. | 19 | Proxy: done; GLM-scale: parked | todo |
| L-86 | KV precision: with FP8 weights fixed, compare FP8 KV against a verified higher-precision KV path on the same GPU and backend, if supported. | 20 | Proxy: BF16-weight analogue (PROXY), FP8 vs BF16 KV; the FP8-weights version on the primary proxy does not exist; the secondary proxy (Qwen3.6 FP8, hybrid linear attention) is not representative for KV results, and the GLM-scale version is parked. See Gap 9 | todo |
| L-87 | KV precision measures: cache capacity, max passing load, retrieval accuracy by context length and peak HBM; an unsupported pairing is a compatibility result. | 20 | Proxy: done; GLM-scale: parked | todo |
| L-88 | Weight precision: rerun FP8 as control on the same B200 node and compare expert-only NVFP4 at equal TP, KV dtype and context, recording quantized modules and the parent checkpoint. | 21 | Proxy: Qwen FP8 vs mixed-precision NVFP4 with a BF16 parent (PROXY), not expert-only NVFP4 against a native-FP8 parent; GLM-scale parked. See Gap 9 | todo |
| L-89 | Weight precision quality: held-out exact-answer tasks, long-context retrieval and reasoning-output validity on identical prompts. | 10, 21 | Proxy-done (Qwen); GLM-scale parked | todo |
| L-90 | Weight precision decision rule: set the acceptable paired quality loss before the run and publish speed/memory and quality deltas together. | 03, 10, 21 | Proxy-done (Qwen); GLM-scale parked | in-progress |
| L-91 | Admission under bursts: direct engine vs gateway, then change the admission limit in isolation, one replica throughout. | 16 | Proxy: done; GLM-scale: parked | todo |
| L-92 | Admission decision rule: select by goodput over all offered requests, admitted p99, 429 fraction and time to recover. | 16 | Proxy: done; GLM-scale: parked | todo |

### Reference precision, AWQ/GPTQ and custom quantizer notes

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-93 | BF16 is a candidate for a short quality-reference run when memory and budget allow; a different topology is recorded as a separate comparison. | 03, 23c | Done on proxy; GLM BF16 parked | in-progress |
| L-94 | AWQ/GPTQ need an architecture-compatible artifact or reproducible calibration recipe and a verified fused MoE kernel; passing a quantization flag alone is not a comparison. | 23c | Done on proxy | todo |
| L-95 | A custom quantizer needs its own calibration data, excluded modules and conversion code; the NVFP4 study evaluates a published quantization only. | 23c | Done on proxy | todo |

### GitHub delivery: process rules

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-96 | Open one issue per engineering decision and tie each branch and PR to its issue. | 01, 02 | Done | done |
| L-97 | The six planned issues exist with the planned titles (see rows below); labels, milestones and WP sub-issues are created by WP-01. | 01 | Done | done |
| L-98 | Each PR includes a reproduction command, expected behavior, actual evidence and limitations. | 02 | Done | done |
| L-99 | Squash-merge focused changes after applicable checks pass. | 02 | Done | done |
| L-100 | Use draft PRs for incomplete experiments. | 02 | Done | todo |
| L-101 | When working solo, record self-review and test evidence, and preserve the record of the actual reviewer. | 02 | Done | done |

### GitHub delivery: issue acceptance evidence

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-102 | Issue 'Establish study design': plan reviewed, first workload and budget gates agreed, every comparison has a matched control. | 03 | Done | done |
| L-103 | Issue 'Define streaming correctness and full-SLO accounting': CI passes fixtures for role-only, reasoning-only, grouped deltas, terminal usage, truncated streams and 429s. | 04 | Done | todo |
| L-104 | Same issue: a synthetic level with 96% goodput and a failed p99 must fail the full-SLO ceiling. | 04 | Done | todo |
| L-105 | Issue 'Bring up the Modal FP8 baseline': reproducible manifest, cached checkpoint, one valid streamed decode, peak memory, shutdown, and billed warm/cold duration. | 08, 09, 25 | Done | todo |
| L-106 | Issue 'Establish the capacity curve': release raw measurements plus a one-command figure. | 11, 14 | Done | todo |
| L-107 | Same issue: independently reproduce a point near the knee and report uncertainty. | 14 | Done | todo |
| L-108 | Issue 'Evaluate MTP, scheduling, cache and precision': one study per PR with hypothesis, control, cost, quality check and decision, even when the optimization loses. | 15, 18, 19, 20, 21, 22 | Proxy: done; GLM-scale: parked | todo |
| L-109 | Issue 'Add gateway overload behavior and publish findings': demonstrate recovery on a fixed trace. | 13, 16 | Done on proxy; GLM parked | todo |
| L-110 | Same issue: publish a table mapping each final serving choice to its experiment and operating range. | 32 | Done | todo |
| L-111 | Start implementation with the streaming and SLO issue, so fixtures catch false wins before the first billable benchmark. | 04 | Done (order checked, not a deviation; Gap 4) | todo |

### Public example

| ID | Requirement | WP(s) | End state | Status |
|---|---|---|---|---|
| L-112 | The public README keeps a runnable stdlib metric example (96% good, p99 22 s, fails) consistent with the real metric code. | 04, 26 | Done | todo |

## Part 2: starter-code defects (D-)

Source: the findings in the 'Starting point' table of `docs/research-plan.md`, split into one row per defect, with the file references given in `docs/ROADMAP.md`. D-24 to D-28 were added after an independent review: they are defects named in the research plan or the WP-04 brief that had no row, and their line numbers were checked against the code. Line numbers are from the starter snapshot and may shift.

| ID | Defect | WP(s) | Status |
|---|---|---|---|
| D-01 | Gateway admission and rate-limit state live in one process; cancellation, truncated streams and slot release are not yet inspected. | 13 | todo |
| D-02 | Gateway relay does not record a stream that closes without [DONE] as truncated (gateway/app.py:189-210). | 04 | todo |
| D-03 | httpx connection-pool limits are too low in the gateway (gateway/app.py:60) and the load client (harness/load_client.py:163). | 04 | todo |
| D-04 | PoolTimeout is treated as an upstream failure by the fallback logic (gateway/fallback.py:74). | 04 | todo |
| D-05 | Client disconnects are not verified to propagate to the engine and release the slot. | 09, 13 | todo |
| D-06 | Engine launcher defaults to the base model ID and requests FP8 quantization instead of selecting the native-FP8 checkpoint explicitly. | 08 | todo |
| D-07 | Engine launcher always enables three draft tokens; MTP has no switch. | 08 | todo |
| D-08 | Effective engine configuration and one successful decode are not recorded. | 08, 09 | todo |
| D-09 | Load client scores a truncated stream as success (harness/load_client.py:122-135). | 04 | todo |
| D-10 | Spike test triples concurrency (closed loop) instead of arrival rate, so traffic slows itself when the service saturates. | 06 | todo |
| D-11 | Closed-loop concurrency and open-loop arrival rate are mixed in the sweep scripts; they must be separate axes. | 06, 14 | todo |
| D-12 | find_ceiling() ignores p99 (harness/metrics.py:129-170), so a level with a failed p99 can pass. | 04 | todo |
| D-13 | Timeouts are excluded from the percentile population (harness/metrics.py:82-83); they must count as censored at the timeout value. | 04 | todo |
| D-14 | The ceiling and cost scripts select operating points by different rules; outputs do not name which one they report (analysis/cost_per_goodput.py:41-51). | 04 | todo |
| D-15 | Hosted-price inputs are hard-coded (analysis/cost_per_goodput.py:37-38) and the input/output mix is not persisted. | 03, 07 | in-progress |
| D-16 | 429 handling wording in loadtest/slo.yaml and the harness/metrics.py docstring does not match the 429-in-denominator rule. | 03, 04 | in-progress |
| D-17 | Ray Serve config references a glm_serve:build_app entry point that is absent from the snapshot (deploy/ray-serve/serve_config.yaml). | 13 | todo |
| D-18 | Kubernetes, KEDA/HPA, KServe, Ray and Envoy manifests are not validated, so they remain reference designs only. | 02, 13, 27 | in-progress |
| D-19 | Prometheus scrape configuration has no rule_files declaration, so alert rules are never loaded. | 13 | todo |
| D-20 | No verified real scrape and alert evaluation (promtool tests, compose test) backs the dashboards and alerts. | 02, 13 | in-progress |
| D-21 | Metric names are unverified against a real vLLM /metrics snapshot (gpu_cache_usage_perc vs kv_cache_usage_perc across dashboards, KEDA, alerts and docs). | 09 | todo |
| D-22 | Mock-engine results are not labelled as protocol checks, so they could be read as performance evidence. | 03, 12 | in-progress |
| D-23 | Docs, website and portfolio claims are not linked to a raw experiment and commit. | 03, 26, 29 | in-progress |
| D-24 | Every prompt is built from the same repeated filler sentence (harness/load_client.py:32-49), so prefix-cache results are confounded (every request shares one prefix) and there is no distinct-prompt control. | 05, 19 | todo |
| D-25 | Prompt length is approximated at 0.75 words per token (harness/load_client.py:45), not verified with the model's tokenizer and chat template. | 05 | todo |
| D-26 | Values are rounded before the pass/fail check (harness/metrics.py:100-101 feed _slo_met at lines 118-126), so 0.9499 can pass as 0.95. | 04 | todo |
| D-27 | Output tokens are counted as one per SSE delta (harness/load_client.py:115), which is wrong when one chunk carries several tokens (MTP). | 04 | todo |
| D-28 | The gateway success-rate alert leaves truncated and 429 outcomes out of its denominator (observability/alerts.yaml:30 counts only `ok\|error`). | 04, 13 | todo |

## Part 3: planned work beyond the private plan (X-)

The ROADMAP lists these as lab extras, but the private plan has no matching requirement. They are tracked here so they are not lost or mistaken for plan requirements.

| ID | Item | WP(s) | End state | Status |
|---|---|---|---|---|
| X-01 | TP vs EP comparison on 2xH200 with the proxy. | 23d | Done at small scale | todo |
| X-02 | vLLM vs SGLang at the same SLO, with real MTP acceptance. | 23a | Done at small scale | todo |
| X-03 | Soak test on 1xL4 with a small model (about 4 h): host RSS, p99 drift, leaks. | 23b | Done at small scale | todo |
| X-04 | Extra open-model families (DeepSeek-V4-Flash, gpt-oss-120b, Qwen3.6 secondary): capacity curve plus MTP/spec-decode screen. | 23e | Done at small scale | todo |
| X-05 | GLM-specific issues: reasoning-effort budget and glm47 tool-call parser reliability under concurrency and MTP. | 17, 24, 25 | Done on proxy; split into reasoning_effort on GLM-5.3 and enable_thinking on the proxy (Gap 12) | todo |

## Gaps to resolve

No requirement was left without a WP. The items below need a decision or have a mapping that is only the nearest fit. Gap 4 was checked and is not a deviation; its number stays so references remain stable.

1. **Idle scale-down (Stage 2).** The private plan asks for one replica with idle scale-down. The ROADMAP uses a bounded, non-autoscaled paid-run function with a hard Modal-side timeout instead. Decided 2026-12-04 (`#50`): the hard timeout counts as the idle scale-down control for paid runs (rows on Stage 2, WP-08).
2. **Authenticated engine endpoint (Stage 2).** WP-08 exposes vLLM via `modal.forward`; Decided 2026-12-04 (`#51`): the endpoint is protected by vLLM's own `--api-key`, supplied from a Modal Secret and never committed, and clients send it as a bearer token; the T1 rehearsal (WP-09) tests that a keyless request is rejected. Mapped to WP-08 and WP-14.
3. **Ablation order.** The private plan lists admission under bursts last; the ROADMAP runs it second (WP-16) because it is cheap and independent. Decided 2026-12-04 (`#52`): the deviation is accepted and admission under bursts stays second.
4. **Study-design ordering (checked, not a deviation).** The private plan lists 'Establish study design' as its first issue and only says to start implementation with the streaming and SLO issue. The ROADMAP does that: WP-02 is tooling and WP-03 is design and wording (no behaviour change), so WP-04 is the first implementation WP. No decision is needed.
5. **'Add orchestration only when a bottleneck motivates it'.** This is a process rule with no testable WP. Mapped to WP-01 (decision label and issues) and WP-27 (reference designs are not promoted without a measured bottleneck).
6. **Mock-engine labelling (D-22).** The ROADMAP lists 'mock labelling' as a starter defect but names no WP for it. Mapped to WP-03 (honesty labels in FACTS) and WP-12 (mock v2).
7. **GLM-scale repeats.** Weight precision at GLM scale (NVFP4 on B200), BF16 on 8xB300 and full-repetition GLM ablations are parked by the ROADMAP decision. Their rows show proxy or anchor coverage only; the GLM-scale part appears in `docs/parked.md` (created in WP-32).
8. **Part 3 rows.** The ROADMAP's 'Extras' line has no counterpart in the private plan, so those items are X rows, not L rows. Confirm this reading.
9. **Native-FP8 requirements on a BF16 proxy.** L-06 (native-FP8 control), L-77 (MTP with the same native FP8 weights), L-86 (KV precision with FP8 weights fixed) and L-88 (expert-only NVFP4 against a native-FP8 parent) cannot be met by the primary proxy, because GLM-4.7-Flash exists only in BF16 (ROADMAP). The secondary proxy's NVFP4 checkpoint is mixed precision with a BF16 parent (expert weights NVFP4 weight-only, attention FP8, `lm_head` also NVFP4, per its config.json; FACTS section 1). These rows therefore end as a BF16-weight analogue (PROXY) plus, where the anchor session covers it, a native-FP8 check at the anchor (WP-25). L-77 gets only MTP off vs 5 at the anchor, and L-86 has no anchor coverage, so both stay parked at GLM scale. Do not mark these rows `done`; the best they reach is `proxy-done` with the stated gap.
10. **Study Modal accounts.** Three Modal profiles are configured and the ROADMAP needs two of them confirmed as the study accounts before WP-07. Until then the account-to-tier mapping is open.

11. **One-replicate screens in the MTP study.** The private plan asks for three independent paired repetitions from the start and at least 1,000 completed observations near the boundary. The ROADMAP's WP-15 screens k with one replicate per cell to save credit, then confirms {off, best k} with three replicates and adaptive n. Screen results select k and are not reported as findings. Decided 2026-12-04 (`#62`): L-65 and L-66 end as "Done on confirmed cells; screens are an accepted deviation (Gap 11, #62)". The plan restores a hard floor of 1,000 completed observations per confirmed cell near the boundary (L-66).
12. **`reasoning_effort` is not a factor on the proxy.** GLM-5.3's chat template has `reasoning_effort` (low, high or max); GLM-4.7-Flash's has `enable_thinking` and no `reasoning_effort`, so the parameter would be silently ignored on the proxy and a proxy `reasoning_effort` arm would be null by construction. WP-17 therefore splits into `reasoning_effort` on GLM-5.3 (hosted calls in WP-24, probes in WP-25) and `enable_thinking` on the proxy, named as that different factor, with each arm's rendered-prompt hash in the manifest. This reading applies to X-05 and to the reasoning-setting rows (L-34). Decided 2026-12-04, `#64`.
13. **Model for the weight-precision cell of WP-22.** The crossover in WP-15 is measured on GLM-4.7-Flash, which exists only in BF16, while FP8 against NVFP4 exists for Qwen3.6 (WP-21) and for the project's own NVFP4 of GLM-4.7-Flash (WP-23c, a later month). Either the cell compares GLM-4.7-Flash BF16 with its own NVFP4, so WP-23c must run before WP-22 and the BF16 crossover re-run on the same 1×B200 as the NVFP4 arm (not the WP-15 H200 crossover) is the comparator, or it uses Qwen3.6 FP8 against NVFP4 with its own MTP-off crossover as the baseline. The research plan writes the first with the second as fallback. It affects L-02 and L-88. Decided 2026-12-04, `#63`.
14. **Which tokens count (reasoning or visible).** GLM-5.3 always thinks, so with a 256-token budget most generated tokens can be reasoning tokens, and the choice moves the headline in L-54 and L-55. The working default is that the primary cost metric counts all generated output tokens of good requests (visible plus reasoning, from engine usage) and a secondary metric counts visible tokens only, with both reported; a request with no visible answer is not good, except on fixed-length workloads. L-44 reconciles usage including reasoning tokens but does not itself fix which tokens count. Decided 2026-12-04, `#61`.
15. **Gate 3 for runs that are not studies.** `CLAUDE.md` requires a frozen preregistration for every paid run, but the kill-path test, the rehearsal (WP-09) and anchor preparation (WP-24) are not studies. The research plan substitutes a frozen run plan (script, settings, stop conditions, cost cap, committed before the run) whose SHA-256 goes in the same manifest field as a preregistration hash. `CLAUDE.md` gate 3 was amended to say so. Decided 2026-12-04, `#60`.

Decision issues are tracked on GitHub; `#50`, `#51`, `#52` and `#60` to `#64` are decided (2026-12-04) and recorded here, and `#53` is still open. Gap 1 idle scale-down `#50`, gap 2 endpoint authentication `#51`, gap 3 ablation order `#52`, which two Modal profiles are the study accounts `#53`, gap 11 one-replicate screens `#62`, gap 12 reasoning controls on the proxy `#64`, gap 13 model for the weight-precision cell `#63`, gap 14 which tokens count `#61`, and gap 15 the gate 3 frozen run plan against `CLAUDE.md` `#60`.

## Counts

| Part | Rows | todo | in-progress | done | proxy-done | parked | blocked |
|---|---:|---:|---:|---:|---:|---:|---:|
| L (private plan) | 112 | 93 | 13 | 6 | 0 | 0 | 0 |
| D (starter defects) | 28 | 22 | 6 | 0 | 0 | 0 | 0 |
| X (beyond plan) | 5 | 5 | 0 | 0 | 0 | 0 | 0 |
| Total | 145 | 120 | 19 | 6 | 0 | 0 | 0 |
