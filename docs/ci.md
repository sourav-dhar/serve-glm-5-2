# CI and mechanical gates

Every gate below runs in GitHub Actions on each pull request, and the core jobs also run on pushes to `main`. Each has a local command, so a failure can be reproduced before pushing. The workflows are in `.github/workflows/`. Job names are the branch-protection contexts: renaming a job means updating the protection payload in this file.

**Windows:** use `uv run`, not `make`. The `make` targets mirror the commands here, but `make` is not installed on a stock Windows machine. Line endings are LF everywhere (`.gitattributes`).

Set up once, from the repository root:

```bash
uv sync --extra dev --extra gateway --extra harness
```

## Jobs

| Job | What it enforces | Local command | CLAUDE.md rule it backs |
|---|---|---|---|
| `ruff` | Lint and formatting (`ruff check`, `ruff format --check`). | `uv run ruff check . && uv run ruff format --check .` | Hygiene from the WP-02 brief (not a named CLAUDE.md rule); keeps the tests-first definition of done readable. |
| `mypy` | Type-error counts may not rise per module; a module absent from `.mypy-baseline.json` must have zero errors. mypy is strict globally (`[tool.mypy] strict = true`), so a new module in a path listed in mypy `files` is held to strict from its first commit. On pull requests a second step checks that the PR did not loosen the baseline file itself (see "Ratchet files cannot be loosened"). | `uv run python tools/mypy_ratchet.py` (`--update` rewrites the baseline); `uv run python tools/mypy_ratchet.py --against origin/main` | Definition of done: "mypy is strict on new modules". |
| `pytest` | The full suite on Ubuntu, Python 3.12, with coverage; then each measured package must stay at or above its floor in `.coverage-floors.json`. The measured packages are defined once, in `[tool.coverage.run] source` of `pyproject.toml` (`gateway`, `harness`, `analysis`, `engine`, `tools`); every command uses a plain `--cov`. On pull requests a second step checks that the PR did not lower a floor (see "Ratchet files cannot be loosened"). | `uv run python -m pytest -q --cov --cov-report=json --cov-report=xml` then `uv run python tools/coverage_ratchet.py`; `uv run python tools/coverage_ratchet.py --against origin/main` | Definition of done: tests first, unit tests for every function, "package floors ratchet upward and never drop". |
| `diff-cover` | At least 90% coverage on the lines a PR changes against `origin/main` (pull requests only). | `uv run python -m pytest -q --cov --cov-report=xml` then `uv run diff-cover coverage.xml --compare-branch=origin/main --fail-under=90` | Definition of done: "at least 90% on changed lines (diff-cover)". |
| `gitleaks` | No secret in the full git history. Default rules plus an allowance for the documented demo keys `sk-local` and `sk-test` (`.gitleaks.toml`). | `gitleaks git --redact --verbose .` | Hard rule "Secrets": gitleaks runs in CI; `.env` is never committed. |
| `scrub-guard` | No tracked file other than `LICENSE` contains either banned name (matcher stores digests only). Invokes the WP-01 test; holds no logic of its own. | `uv run python -m pytest -q tests/test_no_upstream_name.py` | Hard rule "Never write the starter code's original publisher's name"; hard rule on the private reference folder. |
| `pr-text-scan` | The PR title, PR body and every commit message in the PR range contain neither banned name. Reports never print the matched text. Reruns when the title or body is edited. In CI the title and body are read from the event payload file, not from `env:` (see "Safety rules"). Issue text is not scanned by CI; it is covered only by review. | `PR_TITLE='...' PR_BODY='...' uv run python tools/scan_pr_text.py --range origin/main..HEAD` | The same two hard rules, for commit messages and PR text (issues are covered by review only). |
| `windows` | The suite passes on `windows-latest` with plain `uv run`, no `make`. | `uv run python -m pytest -q` | Commands section: works on Windows without `make`; continuity across the Mac and Windows laptops. |
| `compose-smoke` | The local stack builds and starts; the gateway answers `/health` and `/ready`, rejects a missing key with 401, and streams a `/v1/chat/completions` through the mock engine to `[DONE]`; Prometheus is ready. Uses the dummy key `sk-local` (workflow-level env, not a repo secret). | `docker compose -f docker-compose.yml -f .github/compose.ci.yml up --build --wait`, then `curl` the endpoints (see `compose-smoke` in `ci.yml`), then `docker compose down -v` | Definition of done: integration tests for anything that does I/O, "docker-compose in CI"; Secrets rule (no live key in CI). |
| `promtool` | `observability/alerts.yaml` is valid alerting rules; `observability/prometheus.yml` is a valid config. `prometheus.yml` has no `rule_files` entry yet, so the rules file is checked directly; WP-13 wires `rule_files`. The alert unit tests in `observability/tests/alerts_test.yaml` run with `promtool test rules` (WP-04). | `promtool check rules observability/alerts.yaml && promtool test rules observability/tests/alerts_test.yaml && promtool check config observability/prometheus.yml` | Definition of done: update the docs and artifacts a WP touches; production-style serving stack. |
| `kubeconform` | `deploy/*.yaml` pass `kubeconform -strict` against Kubernetes 1.31 schemas; KServe, KEDA and Prometheus Operator CRDs have no bundled schemas and are skipped (`-ignore-missing-schemas`). `deploy/ray-serve/serve_config.yaml` is not a Kubernetes manifest and is only parsed as YAML. | `kubeconform -strict -ignore-missing-schemas -kubernetes-version 1.31.0 -summary deploy/*.yaml` | Production-style serving stack (deploy manifests stay valid); not a named rule. |
| `link-check` | Links in `README.md` and `docs/**/*.md` resolve. Not required yet, and a red run is informational only: external hosts are flaky. Excluded patterns, each with its reason, are in `.lychee.toml`. | `lychee --config .lychee.toml README.md 'docs/**/*.md'` | Public surfaces (README) stay accurate; not a named rule. |
| `review-record` | A PR labelled `major` has a filled "Independent review" section: not empty, not the template comment, not a bare TODO, and it must name the reviewer model (the word "Opus") and effort ("xhigh" or "extra-high"), so a "pending, will update" note fails. Headings inside code fences do not count (a fence closes only on the same character at least as long as its opener), and an unclosed `<!--` hides the rest of the body, as on GitHub. A non-major PR may say "not required (not a major PR)". Reruns on body edits and label changes. The `major` label is applied automatically from `.github/labeler.yml` (see below). | `PR_BODY="$(cat body.md)" PR_LABELS=major uv run python tools/check_review_record.py` | "Independent review (mechanical, not optional)": major PRs need a fresh Opus-xhigh review recorded in the PR. |
| `pytest-py310` | The suite on Python 3.10, the floor in `pyproject.toml`. Not required: a red run is informational only. | `uv run --isolated --python 3.10 --extra dev --extra gateway --extra harness python -m pytest -q` | Supports the `requires-python` floor. |

Where each job lives: `ci.yml` has all of them except `pr-text-scan` (`pr-text-scan.yml`, which needs the `edited` event) and `review-record` (`review-record.yml`, which needs label events and runs the labeler first). The labeler is the reusable workflow `labeler.yml`: labels added with the workflow token do not trigger other workflows, so a standalone labeler would race the check. Fork PRs would not get labels (read-only token); this repo is solo.

### Ratchet files cannot be loosened

`.mypy-baseline.json` and `.coverage-floors.json` are ordinary files, so a PR could edit them to make its own change pass. On pull requests the `mypy` and `pytest` jobs therefore run a second step that compares the file with the same file at `origin/main` (`git show origin/main:<path>`; both jobs check out with `fetch-depth: 0` so the ref exists):

- `uv run python tools/mypy_ratchet.py --against origin/main` fails if any module's error count is above the base's, or a module with errors appears that the base baseline did not list (a zero entry for a new module is fine).
- `uv run python tools/coverage_ratchet.py --against origin/main` fails if any floor is lower than the base's or a package's floor was dropped (a new package at any floor is fine).

If the file does not exist at the base (the PR that first introduces it) the check prints "no base file, skipped" and passes; an unknown ref fails. `--against` compares the files only: it does not run mypy or need a coverage report. It is not run on pushes to `main`, where the base is the commit itself. Because main may have moved, an out-of-date PR is compared with the current tip; branch protection already requires branches to be up to date.

### One definition of scope

`pyproject.toml` defines what is checked, once: mypy `files` (`gateway`, `harness`, `analysis`, `engine`, `tools`, `tests`) and `[tool.coverage.run] source` (all of those except `tests`). `tools/coverage_ratchet.py` reads its package list from that `source`, and the workflows, the Makefile and the commands above use a plain `--cov`. `tests/test_scope_config.py` fails if a top-level directory with tracked Python files is missing from either list, so a new package such as `modal_app` cannot escape the type ratchet and the coverage floors.

### The `major` label

`.github/labeler.yml` applies `major` when a PR touches any of: `harness/protocol.py`, `harness/metrics.py`, `analysis/**`, `modal_app/**`, `studies/**`, `engine/config.py`, `README.md`, `website/**`, `deck/**`, `book/**`, `pyproject.toml`, `requirements.txt`, `uv.lock`. `deck/**` is the planned slide-deck directory (WP-30); update it, `CLAUDE.md` and `tests/test_labeler_config.py` together if the deck is named differently. A label is never removed automatically.

### Pinned third-party code

Every action is pinned by full commit SHA with the release tag in a trailing comment. Downloaded binaries (gitleaks, kubeconform, promtool) are pinned to a version and verified against a SHA-256 checksum recorded in the workflow. uv itself is pinned in `setup-uv`. `UV_LOCKED=1` makes CI use exactly `uv.lock` and fail if `pyproject.toml` and the lock disagree (`UV_FROZEN=1` would silently use a stale lock).

| Pin | Version |
|---|---|
| `actions/checkout` | v7.0.1 |
| `astral-sh/setup-uv` | v10.4.2 (uv 0.13.9) |
| `actions/labeler` | v7.0.0 |
| `lycheeverse/lychee-action` | v2.9.0 (lychee v0.24.2) |
| gitleaks | 8.30.1 |
| kubeconform | 0.8.0 |
| promtool (Prometheus) | 3.16.0 |

### Safety rules the workflows follow

- Trigger on `pull_request`, never `pull_request_target`. Workflow-level `permissions: contents: read`; only the labeler job gets `pull-requests: write`.
- PR titles, bodies and branch names are attacker-controlled text. They are never interpolated into a `run:` block. They are also not passed through `env:`: the runner prints `env:` values into the public job log, which would copy the text into the log. `tools/scan_pr_text.py` and `tools/check_review_record.py` read `pull_request.title` and `pull_request.body` from the event payload file at `$GITHUB_EVENT_PATH` (`tools/pr_event.py`); the `PR_TITLE` / `PR_BODY` environment variables are only the local and test fallback. A null body counts as empty, and an unreadable event file fails the check (exit 2) instead of passing it.
- **If a banned name ever lands in a PR title or body, delete that PR's run logs too** (`gh run delete <run-id>`, for every run of the PR) in addition to editing the text. The check cannot stop GitHub from storing event payload text, and a failing run's payload and logs keep it.
- The dummy test key `TARGET_API_KEY: sk-local` is set in workflow `env`. No repo secret is used.
- Concurrency groups cancel superseded runs on the same ref; every job has a `timeout-minutes`.

## Branch protection (applied 2026-12-04 with the owner's approval)

**APPLIED on 2026-12-04**, after the owner approved the settings (including `enforce_admins: true`), before PR #55 merged. The JSON below is exactly what was sent; the API confirmed 12 required contexts, `strict`, admins enforced, linear history, no force pushes and no deletions. To change a setting, edit this section in the same PR that changes the repository.

Settings for `main`: a PR is required (no direct pushes) but no approving review is, because the repo is solo; the twelve required checks below must pass and the branch must be up to date; linear history; no force pushes or deletions. `link-check` and `pytest-py310` are not required; add `link-check` after it has been stable for a week. `enforce_admins` is true (owner decision, 2026-12-04): the rules bind the owner and any agent using the owner's token, so they hold by mechanism and not by convention. There is no lock-out risk, because no approving review is required and an admin can still edit or remove protection deliberately.

```bash
gh api -X PUT repos/sourav-dhar/serve-glm-5-2/branches/main/protection --input - <<'JSON'
{
  "required_status_checks": {
    "strict": true,
    "contexts": [
      "ruff",
      "mypy",
      "pytest",
      "diff-cover",
      "gitleaks",
      "scrub-guard",
      "pr-text-scan",
      "windows",
      "compose-smoke",
      "promtool",
      "kubeconform",
      "review-record"
    ]
  },
  "enforce_admins": true,
  "required_pull_request_reviews": {
    "required_approving_review_count": 0,
    "dismiss_stale_reviews": false,
    "require_code_owner_reviews": false
  },
  "restrictions": null,
  "required_linear_history": true,
  "allow_force_pushes": false,
  "allow_deletions": false
}
JSON
```

Caveat: `diff-cover` runs on pull requests only. A required check that is skipped counts as passing, which is correct for a push to `main`, where the diff against `main` is empty.

Repository settings for squash-merge only (applied 2026-12-04; confirmed by the API: squash on, merge commits and rebase off, branches deleted after merge):

```bash
gh api -X PATCH repos/sourav-dhar/serve-glm-5-2 \
  -F allow_squash_merge=true \
  -F allow_merge_commit=false \
  -F allow_rebase_merge=false \
  -F delete_branch_on_merge=true
```

## How each gate was proven to fail

Each gate is shown to fail on one planted defect on a throwaway draft PR, closed unmerged. The real banned names are never planted on a public PR (GitHub keeps PR refs and commit objects after a branch is deleted). For `scrub-guard` and `pr-text-scan` the proof is the meta-tests (the guard fails on a name planted in a `tmp_path`; `tools/scan_pr_text.py` has unit tests for a name in a title, body and commit message) or one run with the fake sentinel: set the repository variable `SCRUB_EXTRA_SENTINEL` to a made-up string such as `SCRUB_SENTINEL_TEST`, plant that string in the PR, show the job fail, then delete the variable.

Proved on a throwaway draft PR (#56, closed unmerged, branch deleted) on 2026-12-04. The name-based gates used a sentinel string injected through a temporary repository variable (since deleted); the real banned names were never put on a public PR.

| Job | Planted defect | Failing run |
|---|---|---|
| `ruff` | unused imports and an unsorted import block in a new tool module | [failing run](https://github.com/sourav-dhar/serve-glm-5-2/actions/runs/47287962352/job/144889137258) |
| `mypy` | a type error in a new module (`tools/_planted.py`): "a module that is not in the baseline" | [failing run](https://github.com/sourav-dhar/serve-glm-5-2/actions/runs/47287962352/job/144889137763) |
| `pytest` | an untested file pulled `gateway` below its coverage floor (78.88% < 80.1%); no failing unit test was planted | [failing run](https://github.com/sourav-dhar/serve-glm-5-2/actions/runs/47287962352/job/144889137703) |
| `diff-cover` | seven changed lines with no test (0% on the planted file) | [failing run](https://github.com/sourav-dhar/serve-glm-5-2/actions/runs/47287962352/job/144889137786) |
| `gitleaks` | a fake API key in a test file (rule `generic-api-key`) | [failing run](https://github.com/sourav-dhar/serve-glm-5-2/actions/runs/47287962352/job/144889137507) |
| `scrub-guard` | the sentinel variable plus a planted sentinel string in a doc | [failing run](https://github.com/sourav-dhar/serve-glm-5-2/actions/runs/47287962352/job/144889137615) |
| `pr-text-scan` | the sentinel in the PR title (`FAIL title: banned name 'sentinel'`, no text echoed) | [failing run](https://github.com/sourav-dhar/serve-glm-5-2/actions/runs/47287962319/job/144889137288) |
| `windows` | not planted: it passed on the proof run; a Windows-only failure has not been provoked |  |
| `compose-smoke` | not planted: it passed on the proof run; a broken route has not been provoked |  |
| `promtool` | a parse error in an alert expression | [failing run](https://github.com/sourav-dhar/serve-glm-5-2/actions/runs/47287962352/job/144889137677) |
| `kubeconform` | an unknown field (`replicaz`) in a Deployment under `-strict` | [failing run](https://github.com/sourav-dhar/serve-glm-5-2/actions/runs/47287962352/job/144889137672) |
| `link-check` | not planted: informational and non-blocking by design |  |
| `review-record` | an empty "Independent review" section on a `major` PR | [failing run](https://github.com/sourav-dhar/serve-glm-5-2/actions/runs/47287962422/job/144889185957) |

## Not in CI

Machine-checkable rules that are not in WP-02, and who owns each:

| Check | Owner |
|---|---|
| Running cookbook commands in CI (first test with the first recipe; general runner later) | WP-04, general runner WP-26 |
| A check that no Modal image uses `add_local_dir(".")` | WP-08, with the Modal code |
| Mutation testing (mutmut) of the metrics and statistics code | WP-11 (WP-04 runs it by hand first) |
| The `rule_files` wiring of `observability/alerts.yaml` into `prometheus.yml` | WP-13 |
