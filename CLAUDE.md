# CLAUDE.md: serve-glm-5-2

This is a reproducible study of serving **GLM-5.3** on vLLM on Modal. Two questions drive it:

- **RQ-1:** At what offered request rate does multi-token prediction (MTP) stop improving the **cost per million SLO-compliant output tokens**?
- **RQ-2:** Do prompt length, prefix reuse or weight precision move that crossover?

The same codebase is also a production-style serving stack (gateway, admission control, autoscaling reference designs). It also feeds four public surfaces: README, website, slide deck and companion book.

## Sources of truth (read before working)

| File | What it holds |
|---|---|
| `docs/ROADMAP.md` | The approved master plan, the work-package (WP) list and the **status table**. Start every session here. |
| `docs/wp/WP-NN.md` | Brief for one work package. If it is missing, write it from the ROADMAP entry before starting. |
| `docs/lab-coverage.md` | Matrix mapping each requirement of the reference study plan to its WP and status. Nothing may be dropped silently. |
| `docs/research-plan.md` | The public study design. Rewritten in WP-03. |
| `FACTS.md` | Pinned, cited facts and the honesty rule. A number not in FACTS.md or in a run manifest does not go on any public surface. |
| `SPEC.md` | The four public surfaces: repo tree, website spine, deck arc, book chapters. |
| `CLAUDE.local.md` | Git-ignored, machine-local. Points to the private reference plan, and maps Modal profiles to accounts and tiers. If it is missing on this machine, ask the user to recreate it from `CLAUDE.local.md.example`. |

## Session protocol (one work package per session)

1. **Start.**
   - Read `docs/ROADMAP.md`, the WP brief, the latest note in `docs/sessions/`, and `docs/lab-coverage.md`.
   - Claim the WP's GitHub issue and branch off `main` as `wp-NN-short-slug`.
2. **Work.**
   - Follow TDD (below). Delegate implementation to subagents: **Sonnet at high effort** for execution and reading (`model: "sonnet"`, `effort: "high"`), **Opus at extra-high effort** for review and planning (`model: "opus"`, `effort: "xhigh"`).
   - Keep the change scoped to the WP. Out-of-scope findings go into a new issue, not this PR.
3. **End.**
   - Open a PR from the template. A **draft PR** while an experiment is incomplete.
   - Update the ROADMAP status table and `docs/lab-coverage.md`.
   - Write `docs/sessions/YYYY-MM-DD-WP-NN.md` covering what was done, what is left, the decisions taken and the next step.
   - Update Claude memory.
   - Squash-merge only after required checks are green and the review record is present.

Continuity must live in the repo, because the user works on both a Mac and a Windows laptop, and Claude memory does not travel between them.

## Hard rules

- **Never commit the private reference plan folder or `CLAUDE.local.md`.** `CLAUDE.local.md` is in `.gitignore`. The folder is excluded per machine via `.git/info/exclude`, never the tracked `.gitignore`, because its name must not appear in public files. Never quote its location or name in public files; `tests/test_no_upstream_name.py` enforces this.
- **Never write the starter code's original publisher's name anywhere except `LICENSE`.** That applies to code, docs, comments, commit messages, PR text, issues and the website.
  - A CI guard enforces this (`tests/test_no_upstream_name.py`). It stores the names only as SHA-256 digests, so no file spells them, and a failure prints label, path and line, never the text.
  - Scope: the guard checks files in the working tree. Older commits on `main` still contain the name and the starter's repository URL; history is deliberately not rewritten (ROADMAP, user decisions). Do not extend the guard to history or rewrite `main`.
  - The `LICENSE` copyright notice must stay **unchanged**, because MIT requires it.
  - Refer to the origin only as "MIT-licensed starter code (see LICENSE)".
- **Secrets.**
  - `.env` holds live tokens and is git-ignored. Never read it into output, commit it, or bake it into an image.
  - Never call `add_local_dir(".")` or similar on the working tree in Modal images.
  - Pass secrets via Modal Secrets or environment variables. gitleaks runs in CI.
- **Paid GPU runs.** Nothing that bills a GPU starts unless all five hold:
  1. `make preflight` passes. It checks the live price, the asserted Modal workspace and profile, the quota, a max bill no larger than the remaining credit, the Modal-side `timeout`, and the stop conditions.
  2. The run has been rehearsed on a cheaper tier.
  3. The study's preregistration under `docs/prereg/` is frozen and its hash is recorded in the manifest. A paid run that is not a study (the kill-path test, the rehearsal, anchor preparation) has no hypothesis to preregister: a frozen run plan under `docs/prereg/run-plans/` (script, settings, stop conditions, cost cap, committed before the run) takes its place, with its SHA-256 recorded in the same manifest field (decided 2026-12-04).
  4. The run script has had an independent review.
  5. **The user has said "go" in this session.** Approval does not carry over between sessions.
  - Budget is **at most $30 per Modal account per month**, about $100 in total (see ROADMAP).
  - Always pass `MODAL_PROFILE=<profile>` per command. Never change the global active profile.
  - Record every spend in `docs/budget/ledger.csv`.
- **Honesty labels** apply on every surface:
  - **REF**: cited source.
  - **MEASURE**: carries a run ID.
  - **CALC**: arithmetic.
  - **MODEL**: simulator output, with its validation error.
  - **PROXY**: measured on a stand-in model. Never present proxy results as GLM-5.3 results.
  - Published result numbers are **rendered from run manifests, never typed by hand**. A test checks that docs match manifests.
- **Retain failures.** Failed or aborted runs keep their manifest and raw records, and are reported.

## Definition of done (every WP)

- **Tests first (TDD).** Write a failing test, then make it pass.
- **Unit tests** for every new function.
- **A regression test or fixture for every bug found.** Real-engine SSE transcripts go in `tests/fixtures/sse/real/`, stamped with the image digest.
- **Integration tests** for anything that does I/O: mock engine in-process, and docker-compose in CI.
- **Property tests** (hypothesis) for parsers and statistics. Mutation tests (mutmut) for metrics and statistics code.
- **Coverage.** At least 90% on changed lines (diff-cover). Package floors ratchet upward and never drop. mypy is strict on new modules.
- **Cookbook.** Add a recipe to `docs/cookbook/` for any user-visible capability. CI executes cookbook commands.
- Update the README, FACTS, SPEC and the docs the WP touches.

## Independent review (mechanical, not optional)

- **When.** A PR is **major** if it touches:
  - `harness/protocol.py`, `harness/metrics.py`, `analysis/**`, `modal_app/**`, `engine/config.py` or `studies/**`;
  - any public surface (README, website, deck, book);
  - the CI gates and what they run on: `.github/**`, `tools/**`, `.coverage-floors.json`, `.mypy-baseline.json`, `.gitleaks.toml`, `.lychee.toml`, `Dockerfile`, `docker-compose.yml` (a PR is judged by its own copy of these, so it must not change them unreviewed);
  - or adds a dependency.
  - A path labeler applies the `major` label.
- **Who.** Major PRs need a review from a **fresh Opus subagent at extra-high effort** (`model: "opus"`, `effort: "xhigh"`). Give it the diff and the spec, not our conclusions. Also run `/code-review`.
- **Record.** Put findings and their resolutions in the PR's "Independent review" section. A required check verifies that section is filled.
- **Paid work** is reviewed twice: **before** spend (run script plus prereg) and **after** (the reviewer re-runs the regeneration command).

## GitHub workflow

- **Issues.**
  - The six study issues are parents: study design; streaming correctness and full-SLO accounting; Modal baseline; capacity curve; MTP, scheduling, cache and precision studies; gateway overload and findings.
  - WP issues are sub-issues with labels `tier:*`, `cost:*`, `needs-go`, `major`.
  - Open decision issues when a decision arises.
- **PRs.**
  - A PR body contains: linked issue, reproduction command, expected behaviour, actual evidence, limitations, test evidence and the independent-review record.
  - Each study gets its own PR, including the hypothesis, control, cost, quality check and decision, **even when the optimisation loses**.
  - Squash-merge.
- Commit or push only as part of the WP flow, or when the user asks.

## Commands

```bash
# Setup (any OS; Python 3.12 recommended)
uv venv --python 3.12 .venv
uv pip install -r requirements.txt

# Tests
uv run python -m pytest -q

# Local CPU stack (mock engine + gateway + Prometheus + Grafana)
docker compose up --build

# Modal: always explicit profile, never a global activate
MODAL_PROFILE=<profile> modal run ...
```

`make` targets mirror these commands. On Windows, use `uv run ...` directly or WSL. Line endings are LF (`.gitattributes`).

## Stack notes

- **Primary model.** `zai-org/GLM-5.3`: natively FP8, 753B MoE, ~704 GiB of weights, needs 8×H200.
  - Thinking is always on, so use `reasoning_effort` (low, high or max).
  - The vLLM recipe needs `--tokenizer-mode glm5_next`, `VLLM_USE_RUST_FRONTEND=1`, and an image of v0.34.0 or later (the first release containing PR #62424). Pin the image by digest.
- **Primary proxy.** `zai-org/GLM-4.7-Flash`: BF16, about 58 GiB, 1×H200. It shares GLM-5.3's `tokenizer.json` and `glm47` tool-call parser; its reasoning parser is `glm45` (FACTS §1).
- **Secondary proxy.** `Qwen/Qwen3.6-35B-A3B-FP8`, used for the NVFP4 study and a second capacity curve.
- **Transfer domain.** Proxy results transfer to GLM-5.3 only for short contexts (2k tokens or fewer). Long-context findings stay proxy-only.
- **Paid runs** use a bounded `@app.function(gpu=..., timeout=...)` with vLLM as a subprocess exposed via `modal.forward`. Do not use an autoscaled server for paid runs.
