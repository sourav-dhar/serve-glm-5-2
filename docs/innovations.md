# Innovations

The ROADMAP labels only SLO-aware admission an "innovation". The other entries in this list were chosen in WP-03, not named by the ROADMAP, and they are open to challenge in review: any of them can be dropped, merged or replaced if a reviewer shows it is ordinary practice or does not earn its place.

Each entry gives what it is, why it matters, the owning work package, its status (planned or done) and the honesty label of the evidence that will back it. No entry carries a result number; results are rendered from run manifests, and the label names where the evidence comes from.

## SLO-aware admission

* **What it is.** A gateway admission policy that decides whether to admit a request from the state of the service against the SLO (queue depth and the latency budget the request can still meet), instead of from a fixed concurrency limit. Rejected requests get a 429, which counts as a failed request in the offered denominator.
* **Why it matters.** A fixed limit either wastes capacity or lets the tail miss its target during a burst. Admission that protects the SLO is the serving-side lever for goodput over all offered requests, admitted p99, 429 fraction and time to recover.
* **Owning WP.** WP-13 (implementation); WP-16 (the comparison against the fixed limit and the direct engine).
* **Status.** planned
* **Evidence.** MEASURE for the burst study on the proxy (PROXY label, run IDs in the manifests); MODEL for any GLM-scale extrapolation, with its validation error.

## Contiguous full-SLO ceiling with a separate best-cost point

* **What it is.** The ceiling is the highest load at which every SLO term passes and every lower load also passes. The best-cost point, the cheapest measured passing setting, is a separate quantity. Every output names which of the two it reports.
* **Why it matters.** The starter code selected the ceiling and the cost-optimal point by different rules and ignored the p99 in the ceiling, so a level with a failed tail could pass. Keeping the two quantities apart, and defining the ceiling as contiguous, removes a way to report a false win.
* **Owning WP.** WP-04
* **Status.** planned
* **Evidence.** fixture tests, including the regression where a level with high goodput and a failed p99 must fail; MEASURE on the published capacity curve (run IDs).

## Censored-percentile accounting

* **What it is.** Requests that time out are kept in the percentile population, counted as censored at the timeout value, and the population is declared before the data are seen. Shed and rate-limited requests are counted in the offered denominator.
* **Why it matters.** Dropping timeouts from the percentile population makes a saturated service look faster. Censoring at the timeout keeps the tail honest and makes the percentile a statement about every request that was offered.
* **Owning WP.** WP-04 (accounting); WP-11 (uncertainty for censored tails).
* **Status.** planned
* **Evidence.** fixture and property tests (CALC for the rule); MEASURE where a run contains timeouts (run IDs).

## Preregistration hash in every manifest

* **What it is.** Each study freezes a preregistration before its paid run, and the SHA-256 of that file (or, for a paid run that is not a study, of its frozen run plan) is written into the run manifest in one field. Preflight refuses a paid run whose manifest has no matching hash.
* **Why it matters.** It makes the stopping rule, the control, the decision rule and the quality threshold checkable after the fact, and it makes post-hoc changes visible as dated amendments rather than silent edits.
* **Owning WP.** WP-06 (manifest field and the check); WP-03 (the template and the freeze rule).
* **Status.** planned
* **Evidence.** CALC (hash comparison in CI) and the manifests of every paid run (MEASURE, run IDs).

## Adaptive stopping on the p99 order-statistic CI

* **What it is.** A run keeps collecting observations in blocks, from a predeclared minimum, until the confidence interval of the p99 (from its order statistics, with block resampling in time) clears the SLO bound, or until the time or cost cap intervenes, in which case the cell is marked inconclusive.
* **Why it matters.** A p99 from a few hundred requests is mostly noise. Stopping when the interval is decisive spends the budget where the answer is close to the bound, and the cap rule keeps the stopping rule honest instead of hopeful.
* **Owning WP.** WP-11
* **Status.** planned
* **Evidence.** property tests and a nightly check that the intervals reach their stated coverage (CALC); MEASURE on the confirmation runs of WP-15 (run IDs).

## Proxy-calibrated simulator checked against the anchor

* **What it is.** A serving simulator calibrated on the proxy counters from the capacity curve and the MTP study, validated on held-out proxy points, and then checked against the one GLM-5.3 anchor session. Its output is always shown with its validation error.
* **Why it matters.** GLM-5.3 cannot be repeated at full rigor inside the budget. A simulator whose error is measured, on held-out points and then at the anchor, is the honest bridge from the proxy to GLM-5.3, and a failed transfer test is itself a published result.
* **Owning WP.** WP-23 (the simulator); WP-25 (the transfer test at the anchor).
* **Status.** planned
* **Evidence.** MODEL with its validation error; the anchor comparison is MEASURE (run IDs); proxy inputs are PROXY.

## Real-engine SSE fixtures stamped with the image digest

* **What it is.** Server-sent-event transcripts captured from the real engine, from both the Python and the Rust frontends, and stored with the engine image digest they came from. A test fails when the pinned digest changes, which forces a re-capture.
* **Why it matters.** The streaming parser is where false wins come from: role-only frames, reasoning deltas, grouped deltas under MTP and a missing terminal event. A parser tested only against a hand-written mock can pass while the real engine disagrees.
* **Owning WP.** WP-09 (capture); WP-04 (the parser the fixtures protect).
* **Status.** planned
* **Evidence.** fixture, each stamped with the image digest; MEASURE for the capture run (run ID).
