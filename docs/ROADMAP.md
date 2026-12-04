# ROADMAP: serve-glm-5-2

This is the single source of truth for the plan and progress. One work package (WP) is done per session; the session protocol is in `CLAUDE.md`. Update the status table at the end of every session.

**Status values:** todo · in-progress · in-review · done · proxy-done · parked · blocked

**Tiers** (`tier:*` labels) are defined once, in [the research plan](research-plan.md#tiers).

**Next up:** WP-05 (WP-04 is in review, PR #69). Then work through the phases in order. $0 WPs can run in parallel with paid ones.

## Status

| WP | Title | Phase | Est. cost | Status | Issue / PR | Session note |
|---|---|---|---|---|---|---|
| WP-01 | Provenance, scrub, governance files | A | $0 | done | #8 / PR #54 | `docs/sessions/2026-12-04-WP-01.md` |
| WP-02 | CI and mechanical gates | A | $0 | done | #9 / PR #55 | `docs/sessions/2026-12-04-WP-02.md` |
| WP-03 | Study design v2, FACTS and SPEC reconciliation | A | $0 | done | #10 / PR #59 | `docs/sessions/2026-12-04-WP-03.md` |
| WP-04 | Streaming correctness and full-SLO accounting | A | $0 | in-review | #11 / PR #69 | `docs/sessions/2026-12-04-WP-04.md` |
| WP-05 | Workload builder | A | $0 | todo | #12 | |
| WP-06 | Load generator, runner, manifests, stop conditions | A | $0 | todo | #13 | |
| WP-07 | Cost, budget and preflight core | A | $0 | todo | #14 | |
| WP-08 | Modal app | B | $0.01 | todo | #15 | |
| WP-09 | T1 rehearsal on 1×L4 | B | ≈$2 | todo | #16 | |
| WP-10 | Quality suite | B | $0 | todo | #17 | |
| WP-11 | Statistics and figures | B | $0 | todo | #18 | |
| WP-12 | Mock engine v2 | B | $0 | todo | #19 | |
| WP-13 | Gateway hardening | B | $0 | todo | #20 | |
| WP-14 | Proxy bring-up and capacity curve | C | ≈$5.5 | todo | #21 | |
| WP-15 | MTP × offered rate (RQ-1) | C | ≈$8.5 | todo | #22 | |
| WP-16 | Admission under bursts | C | ≈$2 | todo | #23 | |
| WP-17 | GLM-specific issues (reasoning budget, tool-call parser) | C | ≈$2 | todo | #24 | |
| WP-18 | Prefill interference | C | ≈$2.5 | todo | #25 | |
| WP-19 | Prefix reuse | C | ≈$2.5 | todo | #26 | |
| WP-20 | KV precision | C | ≈$2.5 | todo | #27 | |
| WP-21 | Weight precision (NVFP4) on 1×B200 | C | ≈$5 | todo | #28 | |
| WP-22 | RQ-2 interaction cells | C | ≈$4 | todo | #29 | |
| WP-23 | Serving simulator (MODEL) | C | $0 | todo | #30 | |
| WP-23a | vLLM vs SGLang | C | ≈$3 | todo | #31 | |
| WP-23b | Soak test | C | ≈$3 | todo | #32 | |
| WP-23c | Own NVFP4 quantization + AWQ arm | C | ≈$10 | todo | #33 | |
| WP-23d | TP vs EP | C | ≈$5 | todo | #34 | |
| WP-23e | Extra open-model families | C | ≈$15 | todo | #35 | |
| WP-24 | GLM-5.3 anchor prep | D | ≈$1–3 | todo | #36 | |
| WP-25 | GLM-5.3 anchor session | D | ≈$17–20 | todo | #37 | |
| WP-26 | README v2 (visual overhaul + cookbook) | E | $0 | todo | #38 | |
| WP-27 | K8s reference designs on kind | E | $0 | todo | #39 | |
| WP-28 | Architecture and runbook docs | E | $0 | todo | #40 | |
| WP-29 | Website | E | $0 | todo | #41 | |
| WP-30 | Slide deck | E | $0 | todo | #42 | |
| WP-31 | Companion book (2–3 sessions) | E | $0 | todo | #43 | |
| WP-32 | Findings and close-out | E | $0 | todo | #44 | |

## Spend so far

See `docs/budget/ledger.csv` (created in WP-07). Total to date: $0.

---

# Master plan: GLM-5.3 serving study (lab-complete, ≈ $100 of monthly free GPU credit)

## Context (as of plan approval, before WP-01)

- **Where the repo stands.**
  - `main` holds the public README and `docs/research-plan.md`.
  - The starter serving code (gateway, harness, analysis, deploy, `SPEC.md`, `FACTS.md`) is **untracked**. It is MIT-licensed. Its 16 CPU tests pass.
  - Two defects are reproduced:
    - a truncated stream is scored as success (`harness/load_client.py:122-135`);
    - `find_ceiling()` ignores p99 (`harness/metrics.py:129-170`).
  - There is no Modal code, no measurements, and no GitHub issues.
- **The reference.** A private reference study plan (location in the git-ignored `CLAUDE.local.md`) is authoritative. Every item in it must be delivered. `SPEC.md` (repo, website, deck, book) and `FACTS.md` (the honesty rule) are also in scope. On top of those come our own innovations, real GLM serving issues, and extra open models.
- **User decisions.**
  - Keep the starter code and its LICENSE notice. Scrub the upstream name everywhere else, going forward; history stays as it is.
  - Primary model is **GLM-5.3** (the lab text says 5.2).
  - **GPU budget ≈ $100**, from the two existing Modal accounts' free Starter credit ($30 per account per month, refreshing) used over about two months. That gives about $120 of credit with ≤ $30 per account per month and no out-of-pocket spend.
  - **Include everything; park only work that exists solely at GLM scale.**
  - Comparison models get a plan and are parked if costly.
  - Keep all four SPEC surfaces.
  - Never publish the private reference folder.
- **Why this shape.** 8×H200 costs ≈ $40/h on Modal; the full lab plan on a 753B model would cost ≈ $1.5k–3.8k.
  - So we implement the **entire protocol**.
  - We run the lab studies on a **cheap 1×H200 proxy**.
  - We spend one hard-capped session on **GLM-5.3 itself** as an anchor and transfer test.
  - We **park only GLM-scale repeats**, each with a ready command and a cost estimate. Every study is done in full at small scale. The lab allows this: "Mark results inconclusive if the time or cost cap intervenes."
- **Independent review.** An Opus review at extra-high effort of the draft found 5 blocking issues and many gaps; all are folded in below.

## Verified facts this plan rests on (re-check on run day; full citations go into FACTS.md in WP-03)

- **Modal rates (Dec 2026):**

  | Resource | Rate |
  |---|---|
  | H200 | $0.001386 /GPU-s ($4.99/h) |
  | B200 | $7.49/h |
  | B300 | $8.99/h |
  | L40S | $1.99/h |
  | L4 | $0.74/h |
  | CPU | $0.047 per core-hour |
  | RAM | $0.008 per GiB-hour |

  - CPU and RAM are billed on max(request, usage).
  - Starter plan: $30/month credit (it refreshes), 10 concurrent GPUs, 1-day log retention, 1 TiB of Volume storage free.
- **GLM-5.3** (`zai-org/GLM-5.3`, natively FP8, 753B, `glm_moe_dsa`, ≈ 704 GiB of weights).
  - The licence is MIT-like with a security-review clause for very large model-as-a-service operators. It does not restrict publishing benchmarks.
  - Thinking is **always on**: only `reasoning_effort` low, high or max.
  - The vLLM recipe needs `--tokenizer-mode glm5_next`, `VLLM_USE_RUST_FRONTEND=1` and a build containing PR #62424. Use v0.34.0 or later (the first release containing PR #62424).
  - NVFP4: the NVIDIA checkpoint is SGLang-only per its model card (FACTS §4); vLLM uses `Inferact/GLM-5.3-NVFP4`.
- **Proxies.**
  - `zai-org/GLM-4.7-Flash`: BF16 only (58 GiB), MIT, MTP. It has the **identical `tokenizer.json` and the same `glm47` tool-call parser as GLM-5.3** (its reasoning parser is `glm45`; see FACTS §1) and fits on 1×H200. It is the **primary proxy**.
  - `Qwen/Qwen3.6-35B-A3B-FP8` plus `nvidia/Qwen3.6-35B-A3B-NVFP4`: the NVFP4 is mixed precision with a BF16 parent. Use it **only** for the weight-precision study and a secondary capacity curve. Its linear-attention hybrid behaves differently for prefix caching and KV.
- **Why H200 for the proxy.** It gives ≈ 2.2× more memory bandwidth per dollar than L40S, which is what decode needs. It is the same SKU and uses the same kernels as the anchor.
- **Transfer domain.** At 512 + 256 tokens, GLM-5.3's top-2048 sparse attention covers every token. Short-workload results can plausibly transfer from the proxy. Long-prompt and long-context findings stay **proxy-only**.

## Budget: month by month (≈ $100 total, ≤ $30 per account per month, free credit only)

**Why GLM-scale repetition costs ≈ $1.5k–3.8k while everything else fits in ≈ $100.**
- GLM-5.3's weights are 704 GiB, so the model needs a full 8×H200 node at ≈ $40/h for as long as it runs, whether it serves 1 request or 1,000.
- Each boot reads 704 GiB from storage: 5–13 minutes, or ≈ $5–9 before any measurement.
- The lab's rigor multiplies runs. The MTP study alone is 4 settings × 3 load levels × 3 independent repetitions, with fresh engine restarts, and ≥ 1,000 requests per cell near the boundary. That is ≈ 3 node-hours, ≈ $130.
- Six ablations plus NVFP4 on 8×B200 ($60/h) plus capacity curves plus debugging comes to ≈ $1.5k–3.8k.
- The same protocol on a 1×H200 proxy ($5–6/h, with 1–2-minute in-container restarts) costs ≈ 1/8 as much per hour and far less per boot.
- So $100 buys **every study in full on proxies, plus one GLM-5.3 check session**. It cannot buy GLM-5.3's own numbers at full rigor.

| Month | Account A | Account B |
|---|---|---|
| 1 | T1 rehearsal $2 · capacity curve $5.5 · MTP × rate $8.5 · admission $2 · GLM-issue studies $2 · vLLM vs SGLang $3 · soak test on L4 $3 → **≈ $26** | Anchor prep $3 · GLM-5.3 anchor session $17–20 → **≈ $23** (+ reserve for one retry) |
| 2 | Prefill $2.5 · prefix $2.5 · KV $2.5 · NVFP4 (Qwen) on 1×B200 $5 · MTP interaction cells $4 · own NVFP4 quantization of the GLM-family proxy plus AWQ arm $10 → **≈ $27** | TP vs EP on 2×H200 $5 · extra open-model families (2–3 capacity curves plus MTP screen) $15 → **≈ $20** (+ reserve) |

- **Ordering note:** in month 2, WP-23c (own NVFP4) must precede WP-22, because WP-22 uses that NVFP4 artifact.
- **Total ≈ $95–105 of the ≈ $120 available.** Estimates include CPU/RAM; the ledger tracks the real figure. If a month runs over, the overflow moves to month 3; nothing is dropped.
- **Parked: only work that exists solely at GLM scale.** Each item has a command and a dollar estimate in `docs/parked.md`:
  - full-repetition GLM ablations;
  - GLM-5.3 NVFP4 (4–8×B200);
  - GLM BF16 on 8×B300;
  - the GLM-specific v0.28 sparse-decode OOM reproduction;
  - full-scale Qwen3.5-397B, Kimi-K2.6 and DeepSeek-V4-Pro.
- **Small-scale relatives of the big comparison models are included:** DeepSeek-V4-Flash on 2×H200, gpt-oss-120b, and Qwen3.6.
- **About extra free accounts:** most providers' terms forbid opening extra free accounts just to get more credit. A suspended account would also lose its Volumes and data. This plan uses the two accounts you have, spread over months. Check Modal's terms before adding any.
- **Your one-time manual steps:**
  - In each Modal account, set a hard Workspace budget of $30 under `/settings/usage`.
  - Confirm which 2 of the 3 configured Modal profiles to use.
  - Optionally, authorize the Kaggle MCP so we can use free T4 GPUs for SSE-fixture capture.
- **Hard rule for any paid run.**
  - `make preflight` passes. It checks the live price, the asserted workspace and profile, the GPU-concurrency and Volume quota, a max bill no larger than your entered remaining credit, the Modal-side timeout, and the stop conditions.
  - The run has been rehearsed on a cheaper tier.
  - The study's preregistration is frozen and its hash is in the manifest.
  - The independent review of the run script is done.
  - **Your explicit go-ahead in that session.**

## Governance (every work package)

- **Hygiene.**
  - `.gitignore`: `CLAUDE.local.md` and `.env` (verified untracked). The private reference folder is excluded locally through `.git/info/exclude` on each machine, because its name must not appear in public files; a guard test enforces that.
  - Add `.gitattributes` with `eol=lf`.
  - CI fails if any tracked file other than `LICENSE` contains the upstream publisher's name (names stored only as SHA-256 digests).
  - `LICENSE` keeps the upstream notice and adds `Copyright (c) 2026 Sourav Dhar (modifications)`.
  - One neutral provenance line in the README: "derived from MIT-licensed starter code, see LICENSE".
  - Rewrite the "capstone" and "student" framing.
  - Never use `add_local_dir(".")` in Modal images. Run gitleaks in CI.
- **Instruction files.**
  - `CLAUDE.md` (committed): rules, session protocol, gates, honesty labels, budget rule, delegation.
  - `CLAUDE.local.md` (ignored): private-reference pointer, Modal profile names, account-to-tier map. A committed `CLAUDE.local.md.example` documents its shape.
- **Continuity: memory doesn't follow you between the Windows laptop and the Mac, so it lives in the repo.**
  - `docs/ROADMAP.md`: status per work package.
  - `docs/wp/WP-NN.md`: a self-contained brief per work package, with goal, inputs, files, acceptance, tests, review, cost and a start prompt.
  - `docs/sessions/YYYY-MM-DD-WP-NN.md`: handoff notes.
  - `docs/lab-coverage.md`: the lab-item → WP → status matrix.
  - Claude memory is updated as well, but it is secondary.
  - Task entry points run via `uv run` as well as `make`, so Windows works without make. CI includes a Windows runner.
- **Session protocol: one work package per session.**
  - **Start:** read ROADMAP and the WP brief, then claim the GitHub issue. Branch name `wp-NN-slug`.
  - **End:** PR from the template (repro command, expected, evidence, limitations, test evidence, review record). Use a **draft PR** while an experiment is incomplete. Squash-merge on green CI. Update ROADMAP, coverage, the handoff note and memory.
- **Issues.**
  - The 6 lab issues, with their exact titles, are parent issues. WP issues are sub-issues, with labels `tier:*`, `cost:*`, `needs-go` and `major`, and phase milestones.
  - Decision issues (proxy choice, best k, eager vs graphs) are opened when the decision arises.
- **Tests (definition of done).**
  - **TDD:** a failing test comes first.
  - **Unit tests** for every function.
  - **A regression fixture for every bug.** Real-engine SSE transcripts are stamped with the image digest; tests fail when the pinned digest changes, forcing a re-capture.
  - **Integration tests** against mock v2 in-process, plus docker-compose in CI.
  - **Property tests** (hypothesis) on parsers and statistics.
  - **Mutation tests** (mutmut) on metrics and statistics.
  - A nightly **simulation check that confidence intervals hit their stated coverage**.
  - **JSON-schema checks** on manifests.
  - A **metric-name check** against a real `/metrics` snapshot.
  - **Cookbook commands executed in CI.**
- **Coverage.**
  - diff-cover ≥ 90% on changed lines.
  - Per-package floors ratchet up from today's baseline, reaching 90% for `harness/` and `analysis/` as each is rewritten.
  - mypy strict on new modules.
- **Independent review: mechanical, not discretionary.**
  - A path labeler marks a PR `major` if it touches `harness/protocol.py`, `harness/metrics.py`, `analysis/**`, `modal_app/**`, `engine/config.py`, `studies/**`, a public surface, or adds a dependency.
  - A required check verifies that the PR body has a filled "Independent review" section.
  - The reviewer is a fresh Opus agent at extra-high effort, given the diff and the spec, not our conclusions. `/code-review` also runs at high effort.
  - For paid work, review happens **before** spend (run script and prereg) and **after** (the reviewer re-runs the regeneration command).
  - Branch protection requires all checks to pass.
- **Delegation:** the main session orchestrates, Sonnet-high subagents implement, Opus-xhigh agents review and plan.
- **Honesty labels.**
  - **REF:** cited.
  - **MEASURE:** carries a run ID.
  - **CALC:** arithmetic.
  - **MODEL:** simulator output, shown with its validation error.
  - **PROXY:** never presented as GLM-5.3.
  - All published result numbers are **rendered from manifests**, and a test checks the docs against the manifests.
- **Raw artifacts** live in a Hugging Face Datasets repo under your account (created in WP-06 with your OK), with checksums. A small manifest plus the regeneration command are committed.

## Work packages (one session each, in execution order; $0 WPs may run in parallel with paid ones)

### Phase A: Foundation ($0)

- **WP-01 Provenance, scrub, governance files.**
  - Add the starter snapshot in one scrubbed commit via a PR.
  - Scrub upstream mentions from `README.md`, `docs/research-plan.md` ("Starting point" section rewritten neutrally), `pyproject.toml`, `website/index.html` and `deploy/gateway-deployment.yaml`.
  - Add the guard test, `.gitattributes`, the LICENSE line, `CLAUDE.md`, `CLAUDE.local.md(.example)`, `ROADMAP.md`, `lab-coverage.md` and the first WP briefs.
  - Create labels, milestones, the 6 parent issues and the WP sub-issues on GitHub.
  - Save memory.
- **WP-02 CI and mechanical gates.**
  - GitHub Actions jobs: ruff, mypy ratchet, pytest, diff-cover, gitleaks, scrub guard, Windows job, compose smoke, `promtool`, kubeconform (`-ignore-missing-schemas`), link check.
  - PR and issue templates, the path labeler, the review-record check, and branch protection.
- **WP-03 Study design v2, FACTS and SPEC reconciliation** (lab issue "Establish study design"). Review: Opus.
  - Rewrite `docs/research-plan.md` for GLM-5.3, the tiers, the budget gates, the proxy policy and transfer domain, and **a matched control for every comparison**.
  - Research questions:
    - **RQ-1:** the MTP crossover on **Poisson offered rate**.
    - **RQ-2:** whether prompt length, prefix reuse or precision **move** that crossover.
  - Define the replication unit: a fresh engine process, restarted in-container. Repeats within one boot are not replicates.
  - Add `docs/prereg/TEMPLATE.md`. Each study's preregistration is frozen before its paid run.
  - **FACTS.md, section by section** (every row keeps its label and source):
    - **§0:** "MEASURE" means "carries a run ID". Add MODEL and PROXY.
    - **§1:** GLM-5.3 facts and licence. Keep the 5.2 rows, labelled.
    - **§1.2:** hosted prices move to a data file read by the analysis (replacing `analysis/cost_per_goodput.py:37-38`). Persist the input/output mix.
    - **§2:** add L4, L40S, B300 and RTX PRO 6000. Keep the dense-vs-sparse caveat.
    - **§3 CALC:**
      - 5.3 in FP8 is 704 GiB; NVFP4 is ≈ 433 GiB.
      - BF16 is ≈ 1.5 TB: it fits on 8×B300, not on H200 or B200 nodes.
      - KV bytes per token: 576 × 78 layers, plus the indexer, with a MEASURE cross-check.
    - **§4:** pin the versions actually used.
    - **§5:** adopt the lab's 429 rule (429s count in the valid/offered denominator), with success among admitted reported alongside. Add inter-chunk vs inter-token latency, TTFT-visible vs TTFT-reasoning, and contiguous full-SLO ceiling semantics.
    - **§5.2:** the spike becomes a 3× **arrival-rate** burst plus recovery. The burst success criteria are predeclared separately: admitted p99, 429 fraction, time to recover, no 5xx.
    - **§6, §7:** update for the new labels and sources.
    - Update the 429 wording in `loadtest/slo.yaml` and in the `harness/metrics.py` docstring.
  - **SPEC.md.**
    - The Modal path becomes primary; K8s/KEDA/KServe/Ray become validated reference designs.
    - Fix "MIT weights".
    - Results come from manifests (SPEC §2, item 6). Spike criteria as above (SPEC §2, item 7).
    - Add new tree entries: `modal_app/`, `studies/`, `book/`, `docs/cookbook/`, `docs/wp/`, `docs/prereg/`, `docs/budget/`, `tests/fixtures/`.
    - Add a **book chapter → WP → evidence map**: the 24 SPEC chapters adapted, plus 4 study chapters (MTP crossover, ablations, cost accounting on Modal, proxy transfer).
    - Unify `docs/figures/` and `docs/media/`.
  - New `docs/innovations.md`.
- **WP-04 Streaming correctness and full-SLO accounting** (lab issue #2). Review: Opus.
  - New `harness/protocol.py`, an SSE state machine. It handles:
    - role-only frames;
    - `reasoning_content`;
    - grouped deltas;
    - `stream_options.include_usage` and `continuous_usage_stats` (per-chunk token counts under MTP);
    - `finish_reason`, error events, a missing `[DONE]` counted as truncated, and timeouts;
    - Rust-frontend frame variants.
  - Outcome taxonomy: ok, length-truncated, upstream-truncated, empty-visible-answer, error, timeout, shed, rate-limited.
  - Latency: TTFT for first token, first reasoning token and first visible token. Inter-chunk latency is labelled as such. Usage is reconciled, including reasoning tokens.
  - Metrics:
    - **The percentile population is predeclared.** Timeouts count as censored at the timeout value, fixing `harness/metrics.py:82-83`.
    - Unrounded pass/fail; 429s in the denominator; shed, errored, timed out and truncated separately; success among admitted.
    - The measurement window excludes warm-up and drain.
    - Zero useful tokens gives no finite cost.
  - `find_ceiling` becomes the **highest contiguous full-SLO pass**. A separate `best_cost_point` replaces `analysis/cost_per_goodput.py:41-51`, and `ceiling.py` names both.
  - Gateway relay (`gateway/app.py:189-210`): a close without `[DONE]` is recorded as truncated. Raise the httpx pool limits in the gateway (`gateway/app.py:60`) and the client (`harness/load_client.py:163`). Stop treating `PoolTimeout` as an upstream failure (`gateway/fallback.py:74`).
  - Fixtures for every lab case, including the "96% goodput with a failed p99 must fail" regression.
- **WP-05 Workload builder.**
  - Tokenizer-exact prompts **per model and template**. GLM-4.7-Flash and GLM-5.3 share the same `tokenizer.json` but have different templates; Qwen differs again. The template overhead is verified.
  - A procedurally generated, redistributable corpus.
  - Cohorts: distinct; shared prefix 0, 50 and 90%; short chats mixed with 4k prompts; decode-heavy; a long-prompt SLO file.
  - Length enforcement via `ignore_eos` and `min_tokens`, with reasoning-token rules. `reasoning_effort` and `chat_template_kwargs` are recorded per request.
  - The workload hash goes in the manifest.
- **WP-06 Load generator, runner, manifests, stop conditions.**
  - Arrival processes: closed-loop concurrency, fixed rate, seeded Poisson, and a 3× burst followed by recovery. Records intended vs actual send time, arrival lag and outstanding work.
  - **Client calibration:** a lag bound measured against mock v2 at the target rate.
  - Study runner: `studies/*.yaml`, randomized order, paired replicates (fresh engine process).
  - Manifest, validated by JSON schema:
    - IDs: run ID, git SHA, image digest plus Modal image ID, model and tokenizer revision, prereg hash;
    - settings: flags, attention backend, hardware, client and engine region, price timestamp, workspace/profile;
    - data: raw JSONL with SHA-256, plus engine `/metrics` scraped before, during and after (prefix-cache counters, `spec_decode_num_accepted_tokens_per_pos`).
  - **Lab stop conditions** as a tested circuit breaker: canary exact-answer wrong, OOM in the log, missing usage telemetry, budget or time expiry. Credentials redacted; failures retained.
  - The Hugging Face Datasets artifact host is set up here.
- **WP-07 Cost, budget and preflight core.**
  - Price data file, max-bill math, `docs/budget/ledger.csv`.
  - Workspace and profile assertion through `MODAL_PROFILE` per command, never a global activate.
  - Quota checks.
  - Remaining credit entered manually, since the billing API may be limited on Starter. Show `modal billing report` with evidence or fall back to in-container timestamps, labelled as CALC.

### Phase B: Modal path and rehearsal

- **WP-08 Modal app ($0, plus a $0.01 kill-path test).** Review: Opus.
  - `engine/config.py`: a typed EngineConfig mapped to vLLM argv. Checkpoint chosen explicitly, **MTP switch**, 8,192 context cap, `--no-enable-prefix-caching` by default, `reasoning_effort`, recorded KV dtype string. Shared with `engine/serve_vllm.sh`.
  - `modal_app/`:
    - a weight-staging CPU function: pinned revision, shard bytes vs index, checksums, timing;
    - a **bounded paid-run function**, `@app.function(gpu=..., timeout=...)`, with vLLM as a subprocess exposed via `modal.forward`. No autoscaled server for paid runs.
    - in-container engine restarts between configs;
    - startup logs (backend, KV blocks, per-rank HBM, effective config) streamed to a Volume, because logs are kept for only one day;
    - image pinned as `vllm/vllm-openai@sha256:…` (one digest across L4, H200 and B200), with uv-locked dependencies;
    - the load client as a Modal CPU function in a recorded region;
    - a **kill-path test** on a CPU-only Modal function.
    - the engine endpoint is protected by vLLM's own `--api-key`, supplied from a Modal Secret and never committed; clients send it as a bearer token (decided 2026-12-04, #51).
- **WP-09 T1 rehearsal on 1×L4 (≈ $1–2, account A, needs your go).**
  - Full pipeline with a small FP8 model: staging, boot phases, valid decode, short sweep, Poisson, burst, stop conditions.
  - **Real SSE fixtures from both the Python and Rust frontends** (absorbs the frontend-comparison idea).
  - A real `/metrics` snapshot to fix metric names, including `gpu_cache_usage_perc` vs `kv_cache_usage_perc` across the dashboards, KEDA, alerts and docs.
  - Disconnect propagation checked on real vLLM.
  - A request without the API key is rejected by the engine endpoint (#51).
  - Single-GPU memory-snapshot boot test.
- **WP-10 Quality suite ($0).**
  - Procedurally generated, held-out, redistributable exact-answer tasks.
  - Needle retrieval at controlled depth and length.
  - A reasoning-validity checker.
  - Paired sample-size calculation: ≈ 1,200 items for a 2-point loss, ≈ 250 for a 5-point loss.
- **WP-11 Statistics and figures ($0).**
  - Paired bootstrap; block bootstrap for p99.
  - **Adaptive stopping:** screening cells n ≥ 299; every confirmed cell near the boundary has a hard floor of 1,000 completed observations, extended adaptively toward 2,000 until the p99 order-statistic CI clears the bound.
  - Crossover estimation on offered rate, with a CI. Inconclusive marking.
  - One-command figures; a results renderer plus the docs-match test.
- **WP-12 Mock engine v2 ($0).**
  - Capacity model: prefill throughput, decode step time vs batch, KV capacity, MTP acceptance, reasoning emission.
  - Fault injection: truncation, stalls, 5xx, disconnects.
- **WP-13 Gateway hardening ($0).**
  - Disconnect propagation, bounded queue, queue-time metric, recovery after a burst.
  - **SLO-aware admission** (innovation).
  - Validate fallback and retries through fault injection.
  - `rule_files`, `promtool` tests, and a compose test proving a real scrape and an alert evaluation.
  - `envoy --mode validate`.
  - Fix or remove the Ray entry point `glm_serve:build_app`.

### Phase C: Proxy studies on 1×H200 (account A)

Every study runs on paired seeds in randomized order, with replicates as fresh engine processes, a quality canary and a frozen prereg. Every boot also logs cold start and first-request JIT. Each study is its own PR, as the lab requires.

| WP | Study | Cost |
|---|---|---|
| WP-14 | **Proxy bring-up and capacity curve.** Sweep 1, 2, 4, 8 … to failure; Poisson ×3 around the knee at 1,000 requests; 3× burst plus recovery; **independent GuideLLM reproduction of a near-knee point**; a short secondary Qwen3.6 curve (the cross-model contrast). | ≈ $5.5 |
| WP-15 | **MTP × offered rate (RQ-1).** Screen k ∈ {0,1,3,5}, 1 replicate, 3 Poisson rates × 300 requests, plus decode-heavy. Confirm {0, best k} × 3 replicates × 2 rates around the crossover with adaptive n. Measure acceptance per draft position and run the quality check. | ≈ $8.5 |
| WP-16 | **Admission under bursts.** Direct vs gateway (gateway on a Modal CPU container), admission limit isolated, fixed vs SLO-aware admission. Engine `max_num_seqs` and `max_num_batched_tokens` fixed; rate limiter off. | ≈ $2 |
| WP-17 | **GLM-specific issues.** The proxy has no `reasoning_effort`, so the proxy arm varies `enable_thinking` on or off against the 256-token budget (empty-visible-answer rate, token accounting) and `reasoning_effort` is measured on GLM-5.3 in the hosted calls of WP-24 (required for this arm) and the WP-25 probes (decided 2026-12-04, #64). `glm47` tool-call parser reliability vs concurrency and MTP (vllm#49248, #49981), plus the `glm45` vs `glm47` reasoning-parser check. | ≈ $2 |
| WP-18 | **Prefill interference.** Chunked-prefill budget at fixed scheduler limits; short chats interleaved with 4k prompts on the same trace. | ≈ $2.5 |
| WP-19 | **Prefix reuse.** Off/on × 0/50/90% shared prefix; warm state controlled via `/reset_prefix_cache`; hit-rate counters. | ≈ $2.5 |
| WP-20 | **KV precision.** FP8 vs BF16 KV; backend recorded; retrieval accuracy by context length; capacity; peak HBM; max passing load. An unsupported pairing becomes a compatibility result. | ≈ $2.5 |
| WP-21 | **Weight precision on 1×B200.** Qwen3.6 FP8 vs NVFP4 at equal settings. Record the quantized modules and the BF16 parent. Paired quality suite of ≈ 1,200 items against a predeclared loss threshold. The GLM-scale version is parked. | ≈ $5 |
| WP-22 | **RQ-2 interaction cells.** MTP off vs best k × {512, 4k prompts}, {0, 90% prefix with cache on}, and {BF16, NVFP4 (own, WP-23c)}, at the 2 rates around the knee, after WP-23c. | ≈ $4 |
| WP-23 | **Serving simulator (MODEL), $0.** Calibrated on WP-14 and WP-15 counters; validated on held-out points. | $0 |
| WP-23a | **vLLM vs SGLang** on the proxy at the same SLO, with real (not simulated) MTP acceptance. | ≈ $3 |
| WP-23b | **Soak test** on 1×L4 with a small model, ~4 h: host RSS, p99 drift, leaks. | ≈ $3 |
| WP-23c | **Own quantization of the GLM-family proxy** (lab's custom-quantizer clause). ModelOpt NVFP4 of GLM-4.7-Flash with recorded calibration data, excluded modules and conversion code. Paired quality suite on 1×B200. Plus an AWQ arm using a community artifact, with a fused-MoE kernel check. | ≈ $10 |
| WP-23d | **TP vs EP** on 2×H200 with the proxy. | ≈ $5 |
| WP-23e | **Extra open-model families.** DeepSeek-V4-Flash (2×H200), gpt-oss-120b (1×H200) and the Qwen3.6 secondary: capacity curve plus MTP/spec-decode screen with the same harness. | ≈ $15 |

### Phase D: GLM-5.3 anchor (account B)

- **WP-24 Anchor prep ($1–3).**
  - Verify the recipe build and pin its digest.
  - CPU-only Volume-read benchmark.
  - Stage 704 GiB on a CPU container into a v2 Volume, then verify checksums.
  - Configuration dry-run.
  - $1–3 of hosted GLM-5.3 API calls to capture `reasoning_content` and tool-call frames and a quality baseline. These are our own measurements (labelled MEASURE with a run ID, not provider REF), and they are **required** for the WP-17 `reasoning_effort` arm (decided 2026-12-04, #64); if they are skipped, that arm falls back to the WP-25 probes only.
  - A predeclared minute-by-minute script. Review: Opus.
- **WP-25 Anchor session (≈ $17–20, needs your go).**
  - One `@app.function(gpu="H200:8", timeout=25*60)`.
  - **Abort if not healthy by T+12 minutes.**
  - With MTP off: validity probes at `reasoning_effort` low, high and max, then concurrency 1, 8 and 32. Record boot phases, first-request JIT, per-rank HBM and KV blocks.
  - **Only if T < 15 minutes:** in-container restart with MTP 5, the same points, and acceptance per position.
  - Then the **transfer test** against the proxy-calibrated simulator. Failures are retained and published.

### Phase E: Surfaces and synthesis ($0)

- **WP-26 README v2.** It can run any time after WP-09; it is refreshed again in WP-32.
  - Self-hosted animated SVGs (CSS/SMIL inside `<img>`) as **light/dark `<picture>` pairs**: hero, request-flow animation, tail-latency explainer, tech-stack logo strip, and generated result charts (static pairs).
  - System-font stack. Reduced-motion respected. `<title>`/`<desc>` for accessibility.
  - Logos from the Simple Icons (CC0) and shields.io paths or official press kits, unmodified, with `docs/media/logos/ATTRIBUTION.md`.
  - Mermaid diagrams, badges, and a collapsible copy-paste **cookbook**.
  - `docs/cookbook/NN-*.md`: **each WP adds its own recipe as part of its definition of done**, and the commands are executed in CI.
  - Verification: Playwright on the pushed PR branch, logged out, light, dark and reduced-motion, screenshots at t = 0 and 2 s. Plus `gh api markdown` to catch stripped tags. Review: Opus.
- **WP-27 K8s reference designs on kind.** kubeconform; kind running gateway, mock v2, Prometheus and KEDA, showing queue-depth scale-up on a burst. KServe and Ray stay schema-validated references.
- **WP-28 Architecture and runbook docs** rewritten for the Modal path, with K8s as the reference.
- **WP-29 Website.** Single file, SPEC §2 spine, numbers rendered from manifests. Hosting: Vercel config exists, GitHub Pages is the alternative; decided in-session.
- **WP-30 Slide deck.** Slidev, SPEC §3 arc, shared figures.
- **WP-31 Companion book.** 28 chapters per the WP-03 map, built in `book/`, 2–3 sessions. Study WPs draft their own chapters as they go.
- **WP-32 Findings and close-out** (lab issue #6).
  - A table mapping each serving choice to its experiment and operating range.
  - Limitations, including that per-run billing can't be traced on Starter.
  - `docs/parked.md`, ordered by cost.
  - Final refresh of the README and website.

## Lab-coverage summary (full matrix in `docs/lab-coverage.md`)

| Lab item | Work packages | End state |
|---|---|---|
| RQ: MTP crossover vs load; moved by prompt length, prefix reuse, precision | 15, 22, 23, 25 | Proxy: measured. GLM: anchor + MODEL, labelled |
| Stage 1 CPU prep (shard bytes, image, quota, max bill, Volume, cold/cached/first decode, budget + wall limit) | 07, 08, 24, 25 | Done |
| Stage 2 engine control (independent client and region, replica 1, HBM per rank, cache blocks, identity, stop conditions) | 06, 08, 09, 14, 25 | Done |
| Stage 3 gateway treatment (same trace, queue time, stream integrity, disconnect propagation, burst recovery, batching independent) | 13, 16 | Done on proxy. GLM parked |
| Measurement contract (workload, protocol and TTFT variants, SLO and 429s, cost, arrivals, prereg, n ≥ 1,000 tail, manifests, redistributable prompts, retained failures) | 03–07, 10, 11 | Done |
| Six ablations, each with a quality check | 14–22 | Proxy: done. GLM-scale: parked |
| BF16 reference; AWQ/GPTQ; custom quantizer | 03 (CALC: 8×B300), 20 (proxy BF16 KV only), 23c (BF16 parent control, own NVFP4 + AWQ on proxy) | Done on proxy. GLM BF16 parked |
| Extras (TP vs EP, vLLM vs SGLang, soak, extra open models) | 23a–23e | Done at small scale |
| GitHub delivery (6 parent issues, drafts, evidence, review records, shutdown proof, choice → experiment table) | 01, 02, 08, 32 | Done |
| Starter defects (launcher, ceiling vs cost, Ray, Prometheus rules, metric names, httpx pools, mock labelling) | 04, 08, 09, 13 | Done |

## Verification

- **After WP-01/02:**
  - CI is green on Linux and Windows.
  - the private reference folder is excluded locally (`.git/info/exclude`); the scrub guard and gitleaks pass.
  - `gh issue list` shows the 6 parents plus their sub-issues.
- **Each WP:** acceptance evidence in the PR, required checks green, review record present.
- **Each paid WP:** a preflight receipt, the billed amount (billing report or CALC), a ledger row, and shutdown proof.
- **End:** every row of `docs/lab-coverage.md` is Done, or Proxy-done plus GLM-anchor-checked. Only GLM-scale repeats are Parked (with command and cost). The ledger shows ≈ $100 or less, and never more than $30 per account per month.
