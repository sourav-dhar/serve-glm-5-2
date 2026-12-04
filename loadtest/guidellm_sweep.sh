#!/usr/bin/env bash
# GuideLLM sweep: drive offered load up in steps, record full TTFT / ITL / latency
# distributions at each step, and find where goodput crosses the SLO. GuideLLM is the
# reference load generator (FACTS §4); the pure-Python harness/ client measures the
# same thing with fewer dependencies. Use whichever you have installed.
#
# Every value is read from the environment (see .env.example). The target is the
# gateway, not the raw engine, so the sweep exercises auth, rate limits, and
# shedding the way real traffic does.
#
# Install: pip install guidellm

set -euo pipefail

TARGET="${TARGET_BASE_URL:-http://localhost:8080/v1}"
API_KEY="${TARGET_API_KEY:-}"
MODEL="${MODEL_ID:-zai-org/GLM-5.2}"
PROMPT_TOKENS="${PROMPT_TOKENS:-512}"
OUTPUT_TOKENS="${OUTPUT_TOKENS:-256}"
MAX_SECONDS="${MAX_SECONDS:-60}"
REPORT_DIR="${REPORT_DIR:-loadtest/report}"

mkdir -p "${REPORT_DIR}"

# GuideLLM reads the key from OPENAI_API_KEY / the target's auth header. We export it
# from the environment; it is never written into this file.
if [[ -n "${API_KEY}" ]]; then
  export OPENAI_API_KEY="${API_KEY}"
fi

echo "GuideLLM sweep -> ${TARGET}  (model ${MODEL})"
echo "  prompt=${PROMPT_TOKENS} output=${OUTPUT_TOKENS} max_seconds=${MAX_SECONDS}"

# The 'sweep' rate type ramps concurrency and reports goodput vs offered load.
# --data encodes the synthetic request shape. Adjust to a real dataset for a
# tokenizer-exact prompt (see scenarios.md).
guidellm benchmark \
  --target "${TARGET}" \
  --model "${MODEL}" \
  --rate-type sweep \
  --max-seconds "${MAX_SECONDS}" \
  --data "prompt_tokens=${PROMPT_TOKENS},output_tokens=${OUTPUT_TOKENS}" \
  --output-path "${REPORT_DIR}/guidellm_sweep.json"

echo "wrote ${REPORT_DIR}/guidellm_sweep.json"
echo "render the goodput curve with:  make curve"
