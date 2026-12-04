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

* Workload definition: `<path to the workload spec, cohorts, prompt and output lengths, reasoning effort>`
* Workload hash (SHA-256): `<hash>`
* Tokenizer and chat template used to build it: `<model, revision>`
* Prefix-cache state and how it is controlled: `<state, reset method>`
* Length enforcement: `<method, and how it is verified in both arms>`

## SLO file (with hash)

* SLO file: `<path, for example loadtest/slo.yaml, or a long-prompt SLO file>`
* SLO file hash (SHA-256): `<hash>`
* The SLO is a target, not a measurement. The 429 rule applies: a 429 counts in the offered denominator as a failed request, and success among admitted requests is reported alongside it.

## Percentile population

State which requests enter each percentile before any data are seen.

* Population: `<all offered requests, or admitted requests only, and why>`
* Timeouts: counted as censored at the timeout value `<timeout setting>`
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

* Replicates per arm: `<count>`, each a fresh engine process.
* Screening and confirmation stages: `<what runs with one replicate, what is confirmed with more>`
* Boot logging: cold start and first-request JIT recorded for every boot.

## Stopping rule (n and adaptive extension)

* Minimum completed observations per cell: `<n>`
* Adaptive extension: continue toward `<upper n>` until the p99 order-statistic confidence interval clears the bound `<bound>`, in blocks of `<block size>`.
* Uncertainty for tail statistics: contiguous time-block bootstrap with `<block length>`.
* If the time or cost cap intervenes first, the cell is reported as inconclusive, with the n reached and the reason.

## Primary and secondary outcomes

* Primary outcome: `<cost per million SLO-compliant output tokens, or another single quantity>`, with its estimator and interval method `<method>`.
* Secondary outcomes: `<accepted tokens per draft step, hit rate, admitted p99, 429 fraction, time to recover, peak memory, and so on>`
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

* **Hash.** At freeze time the file's SHA-256 is computed and recorded in the run manifest. The preflight check refuses a paid run whose manifest has no hash, or whose hash does not match the committed file.
* **Frozen hash:** `<SHA-256, filled in at freeze, in the commit that freezes the file>`
* **Amendments.** After freezing, the body above is not edited. A change is made by adding a dated `Amendment` section at the end of this file, stating what changed, why, and whether any data had been seen. The amended file gets a new hash, and the manifest of every later run records the hash it ran under. An amendment never overwrites a frozen section.
* **Paid runs that are not studies.** The kill-path test, the rehearsal and anchor preparation have no hypothesis to preregister. For those, a **frozen run plan** replaces this file: the script, settings, stop conditions and cost cap, committed before the run, with its SHA-256 recorded in the run manifest in the same field as a preregistration hash.

### Amendments

`<none at freeze. Each later amendment: date, what changed, why, new hash.>`
