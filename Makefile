# Serve GLM-5.2 like a company would — one-word targets for the whole loop.
# Every target reads its configuration from the environment (see .env.example);
# no secret is baked into a rule. Load your env first:  set -a; . ./.env; set +a

SHELL := /bin/bash
PY ?= python3
TARGET_BASE_URL ?= http://localhost:8080/v1
# Extra harness flags. The mock engine always stops at the token cap, so against it run
#   make loadtest LOADTEST_FLAGS=--expect-length-stop
# (finish_reason=length is then the intended finish). Leave it empty against a real engine, so a
# stream cut by the cap is scored length_truncated, not ok.
LOADTEST_FLAGS ?=

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[1m%-16s\033[0m %s\n", $$1, $$2}'

# --- Install ------------------------------------------------------------------
.PHONY: install
install: ## Install the gateway + harness deps (laptop). Engine deps are GPU-only.
	$(PY) -m pip install -r requirements.txt

# --- Serve --------------------------------------------------------------------
.PHONY: serve
serve: ## Launch the vLLM engine with tensor parallelism (needs GPUs). Reads MODEL_ID, DTYPE, TENSOR_PARALLEL_SIZE.
	bash engine/serve_vllm.sh

.PHONY: mock-engine
mock-engine: ## Run a tiny OpenAI-compatible streaming stub so the gateway + harness run on a laptop. Not a benchmark.
	$(PY) -m harness.mock_engine --port 8000

# --- Gateway ------------------------------------------------------------------
.PHONY: gateway
gateway: ## Run the FastAPI gateway (auth, rate limit, SSE, retries, fallback, shedding) on :8080.
	uvicorn gateway.app:app --host 0.0.0.0 --port 8080 --workers 1

# --- Load test ----------------------------------------------------------------
.PHONY: loadtest
loadtest: ## Sweep offered load and find the concurrency ceiling (pure-Python harness). Writes loadtest/report/.
	$(PY) -m harness.run_harness --base-url $(TARGET_BASE_URL) --profile sweep --slo loadtest/slo.yaml --out loadtest/report $(LOADTEST_FLAGS)

.PHONY: sweep
sweep: ## GuideLLM sweep variant (needs guidellm installed). Same output dir.
	bash loadtest/guidellm_sweep.sh

.PHONY: spike
spike: ## The 3x spike test: drive past sustainable rate, show queue + shed, not cascade.
	bash loadtest/guidellm_spike.sh

# --- Analysis -----------------------------------------------------------------
.PHONY: curve
curve: ## Render the goodput-vs-throughput figure with the ceiling marked, from the last run.
	$(PY) -m analysis.goodput_curve --report loadtest/report/summary.json --out loadtest/report/goodput_curve.png

.PHONY: ceiling
ceiling: ## Print the concurrency ceiling (where goodput crosses the SLO target) from the last run.
	$(PY) -m analysis.ceiling --report loadtest/report/summary.json --slo loadtest/slo.yaml

.PHONY: cost
cost: ## Self-hosted cost per 1M good output tokens vs the hosted API price. Needs a real run + NODE_USD_PER_HOUR.
	$(PY) -m analysis.cost_per_goodput --report loadtest/report/summary.json

# --- Observability ------------------------------------------------------------
.PHONY: dashboards
dashboards: ## Print where the Grafana dashboards and alert rules live for import.
	@echo "Import these into Grafana / Prometheus:"
	@echo "  observability/dashboards/goodput.json"
	@echo "  observability/dashboards/engine.json"
	@echo "  observability/alerts.yaml"

# --- Local stack --------------------------------------------------------------
.PHONY: up
up: ## Bring up the local stack (gateway + mock engine + Prometheus + Grafana) with docker compose.
	docker compose up --build

.PHONY: down
down: ## Tear the local stack down.
	docker compose down -v

# --- Tests --------------------------------------------------------------------
.PHONY: test
test: ## Run the unit tests (gateway auth/429/SSE/fallback, admission control, SLO + goodput math).
	$(PY) -m pytest -q

# --- CI gates, run locally (same commands as .github/workflows/ci.yml; see docs/ci.md) -----
.PHONY: lint
lint: ## Ruff lint and format check (the `ruff` CI job).
	uv run ruff check .
	uv run ruff format --check .

.PHONY: typecheck
typecheck: ## mypy ratchet and strict check of tools/ (the `mypy` CI job; add --against origin/main on a PR).
	uv run python tools/mypy_ratchet.py
	uv run mypy --strict tools

.PHONY: cookbook
cookbook: ## Run every marked command in docs/cookbook/*.md and check its documented output.
	uv run python tools/run_cookbook.py docs/cookbook/*.md

.PHONY: cov
cov: ## Tests with coverage, then the per-package floors (the `pytest` CI job).
	uv run python -m pytest -q --cov --cov-report=json --cov-report=xml
	uv run python tools/coverage_ratchet.py

.PHONY: diff-cover
diff-cover: cov ## At least 90% coverage on changed lines vs origin/main (the `diff-cover` CI job).
	uv run diff-cover coverage.xml --compare-branch=origin/main --fail-under=90

.PHONY: ci-local
ci-local: lint typecheck cov ## The fast local subset of the CI gates.
