# Preregistration: `<study title>`

Copy this file to `docs/prereg/<WP-id>-<slug>.md`, fill every section, and freeze it (see [Freeze](#freeze)) before any paid run of the study. Replace every `<...>` placeholder. A section that does not apply says "not applicable" and why; it is never deleted. This template carries no result numbers, and neither may a preregistration: it is written before the data exist. The design it implements is in [the research plan](../research-plan.md).

| Field | Value |
| --- | --- |
| Work package | `<WP-NN>` |
| Study issue | `<issue link>` |
| Author and date | `<name, YYYY-MM-DD>` |
| Tier | `<T0, T1, T2 or T3>` |
| Honesty label of the results | `<MEASURE, or PROXY when the model is a stand-in>` |

## Hypothesis

State one falsifiable hypothesis in one or two sentences, with its direction. Name the research question it serves (RQ-1 or RQ-2), the model, and whether the result is PROXY.

> `<Under which offered rates, and for which workload, does the factor improve or worsen the primary outcome?>`

## Control

Name the matched control for this comparison, as listed in the research plan. All arms share the same seed, the same workload hash and the same engine build (image digest, flags except the factor under test, attention backend, tensor parallelism, node). The order of arms is randomized within each replicate.

* Control arm: `<arm and its full settings>`
* What is held identical across arms: `<list>`
* Randomization of arm order: `<method and seed>`

## Factor levels

| Factor | Levels | Notes |
| --- | --- | --- |
| `<factor>` | `<level 1, level 2, ...>` | `<why these levels; which is the control>` |

## Workload (with hash)

* Workload definition: `<path to the workload spec, cohorts, prompt and output lengths, thinking setting>`. The thinking setting is `reasoning_effort` on GLM-5.3 and `enable_thinking` on GLM-4.7-Flash, which has no `reasoning_effort`; name which factor the study varies.
* Rendered-prompt hash per arm: the manifest records the SHA-256 of each arm's rendered prompt, and the analysis checks that arms differing in a prompt-level factor have different hashes, so a factor that changes nothing is detected. State here which arms must differ: `<arms>`
* Workload hash (SHA-256): `<hash>`
* Tokenizer and chat template used to build it: `<model, revision>`
* Prefix-cache state and how it is controlled: `<state, reset method>`
* Length enforcement: `<method, and how it is verified in both arms>`

## SLO file (with hash)

* SLO file: `<path, for example loadtest/slo.yaml, or a long-prompt SLO file>`
* SLO file hash (SHA-256): `<hash>`
* TTFT variant: each SLO term binds to one named TTFT variant, `<first-token, first reasoning token or first visible answer, for each term>`. First-token TTFT is the default (FACTS §5).
* The SLO is a target, not a measurement. The 429 rule applies: a 429 counts in the offered denominator as a failed request, and success among admitted requests is reported alongside it.

## Percentile population

State which requests enter each percentile before any data are seen.

* Population: `<all offered requests, or admitted requests only, and why>`
* Timeouts: kept in the population at the timeout value `<timeout setting>`, a lower-bound imputation, not censored estimation
* Excluded from the measurement window: `<warm-up and drain, how they are delimited>`
* Pass/fail uses unrounded values.

## Arrival process and seeds

* Arrival process: `<closed-loop concurrency, fixed rate, seeded Poisson, or burst followed by recovery>`
* Offered rates or concurrency levels: `<list, and how they relate to the observed knee>`
* Seeds: `<seed for arrivals, seed for prompt sampling, seed for arm order>`
* Client calibration: the arrival lag bound for this rate is `<bound>`, measured against the mock engine; a run that exceeds it is invalid.
* Warm-up: `<definition>`. Measurement interval: `<definition>`.

## Replicate plan

A replicate is a fresh engine process, restarted in-container. Repeats within one boot are not replicates.

* Replicates per arm: three independent paired replicates for every reported cell, each a fresh engine process. A different count is not allowed without a recorded deviation: `<decision issue, for example #62 for one-replicate screens, decided 2026-12-04>`.
* Screening stage: `<which cells run with one replicate>`. A screen exists only to choose which levels to confirm, and a screen result is never reported as a finding.
* Confirmation stage: `<which cells are confirmed, with three replicates each>`
* Boot logging: cold start and first-request JIT recorded for every boot.

## Stopping rule (n and adaptive extension)

* Screening cells: at least 299 completed observations (about 300 requests). Screening results are not reported as findings.
* Confirmed cells near the boundary: a **hard floor of 1,000 completed observations per configuration**. The floor is not lowered to save budget.
* Adaptive extension: above the floor, continue toward `<upper n, 2,000 unless stated>` until the p99 order-statistic confidence interval clears the bound `<bound>`, in blocks of `<block size>`.
* Uncertainty for tail statistics: contiguous time-block bootstrap with `<block length>`.
* If the time or cost cap intervenes before a confirmed cell reaches the floor or before the interval clears the bound, the cell is reported as inconclusive, with the n reached and the reason.

## Primary and secondary outcomes

* Primary outcome: `<cost per million SLO-compliant output tokens, or another single quantity>`, with its estimator and interval method `<method>`.
* Tokens counted: `<reasoning and visible tokens, or visible only>` (decided 2026-12-04, #61); the other count is reported alongside.
* Secondary outcomes: `<accepted tokens per draft step, hit rate, admitted p99, 429 fraction, time to recover, peak memory, and so on>`
* For burst studies, the four burst criteria and their bounds, set before the run: admitted p99 `<bound>`, 429 fraction `<bound>`, time to recover `<bound>`, and no 5xx responses. Not applicable to other studies.
* Both operating points are named in every output: the highest contiguous full-SLO load and, separately, the best-cost point.

## Quality check (with threshold)

* Quality suite and items: `<suite, item count, held-out status>`
* Paired comparison on identical prompts: `<method>`
* Acceptable paired quality loss: `<threshold, set before the run>`
* Canary: an exact-answer canary is run at the start and during the run; a wrong answer stops the run.

## Stop conditions

The run stops, keeps its manifest and raw records, and is reported as failed or aborted if any of these occurs.

* A canary exact-answer is wrong.
* Out-of-memory appears in the engine log.
* Usage telemetry is missing from a response.
* The time cap `<wall-clock cap>` or the cost cap below is reached.
* `<study-specific condition>`

## Cost cap and tier

* Tier and hardware: `<T-level, GPU type and count>`
* Maximum bill for this run: `<dollars>`, no larger than the remaining credit of the account `<account label>` this month.
* Modal-side `timeout`: `<seconds>`
* Rehearsed on: `<cheaper tier and run ID of the rehearsal>`
* Price used and its retrieval date: `<price source, date>`

## Decision rule (including what counts as a loss)

State the decision before the data exist, for each outcome.

* Smallest effect of interest: `<the smallest difference in the primary outcome that would change the serving choice, and why>`. A difference smaller than this is reported as no effect even if the interval excludes zero.
* Multiple comparisons: `<how the k × rate cells are handled, for example a correction over the family of cells, or one pre-declared primary contrast with the others labelled exploratory>`.
* The optimisation **wins** if: `<condition on the primary outcome, quality check and SLO>`
* The optimisation **loses** if: `<condition>`. A loss counts as a result: it is reported, with the same prominence as a win, and the study PR is still merged with its record. Typical losses are a higher cost per million SLO-compliant output tokens at the rates of interest, a failed quality check, or a failed SLO term.
* The result is **inconclusive** if: `<condition, including the cap rule>`
* The decision this changes: `<serving choice and the operating range it applies to>`

## Analysis command

The command that regenerates every number and figure of this study from the run manifests and raw records:

```bash
<one command, with its arguments>
```

The report renders results from the manifests; none is typed by hand.

## Freeze

The preregistration is frozen before the first paid run of the study.

* **Hash.** At freeze time the SHA-256 of the committed file's bytes at the freeze commit is computed. It is recorded in the run manifest and in the freeze commit message, and optionally in a sidecar file `docs/prereg/<id>.sha256`. **This file carries no hash field**: writing a hash into the file would change the file and so change the hash. The preflight check recomputes the SHA-256 of the file at the frozen commit and compares it with the manifest; it refuses a paid run whose manifest has no hash or whose hash does not match.
* **Amendments.** After freezing, the body above is not edited. A change is made by appending a dated `Amendment` section at the end of this file in a new commit, stating what changed, why, and whether any data had been seen. The amended file's hash is the hash of the file at that commit, recorded the same way (manifest and commit message), and the manifest of every later run names which amendment, or the original freeze, it ran under. An amendment never overwrites a frozen section.
* **Paid runs that are not studies.** The kill-path test, the rehearsal and anchor preparation have no hypothesis to preregister. For those, a **frozen run plan** replaces this file: the script, settings, stop conditions and cost cap, committed before the run at `docs/prereg/run-plans/<wp>.md`, frozen by the same rule (SHA-256 of the committed file at the freeze commit, kept outside the file), with the hash recorded in the run manifest in the same field as a preregistration hash. The wording of the paid-run gate was decided 2026-12-04 (#60).

### Amendments

`<none at freeze. Each later amendment is appended here: date, what changed, why, whether data had been seen. Its hash is not written here; it is in the commit message and the manifests.>`
