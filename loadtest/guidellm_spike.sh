#!/usr/bin/env bash
# The 3x spike test. Drive the service to three times its measured sustainable rate
# and watch what it does. The required behaviour: queue and shed with clean 429s
# while keeping goodput for admitted requests. The failure this test exists to catch:
# cascade, where latency for every in-flight request blows past the SLO and the
# success rate collapses.
#
# Run the sweep first (make sweep) to learn the sustainable rate, then set
# SUSTAINABLE_RPS to a value below the ceiling; the spike drives 3x that.
#
# Install: pip install guidellm

set -euo pipefail

TARGET="${TARGET_BASE_URL:-http://localhost:8080/v1}"
API_KEY="${TARGET_API_KEY:-}"
MODEL="${MODEL_ID:-zai-org/GLM-5.2}"
PROMPT_TOKENS="${PROMPT_TOKENS:-512}"
OUTPUT_TOKENS="${OUTPUT_TOKENS:-256}"
SUSTAINABLE_RPS="${SUSTAINABLE_RPS:-10}"
SPIKE_SECONDS="${SPIKE_SECONDS:-60}"
REPORT_DIR="${REPORT_DIR:-loadtest/report}"

SPIKE_RPS=$(awk "BEGIN{print ${SUSTAINABLE_RPS} * 3}")
mkdir -p "${REPORT_DIR}"

if [[ -n "${API_KEY}" ]]; then
  export OPENAI_API_KEY="${API_KEY}"
fi

echo "GuideLLM spike -> ${TARGET}"
echo "  sustainable=${SUSTAINABLE_RPS} rps, driving spike=${SPIKE_RPS} rps for ${SPIKE_SECONDS}s"
echo "  expected: clean 429 shedding, goodput held for admitted requests, no cascade"

# A constant arrival rate at 3x sustainable is the spike. GuideLLM records the 429
# rate and the latency of admitted requests, which is what you read to confirm the
# service shed rather than cascaded.
guidellm benchmark \
  --target "${TARGET}" \
  --model "${MODEL}" \
  --rate-type constant \
  --rate "${SPIKE_RPS}" \
  --max-seconds "${SPIKE_SECONDS}" \
  --data "prompt_tokens=${PROMPT_TOKENS},output_tokens=${OUTPUT_TOKENS}" \
  --output-path "${REPORT_DIR}/guidellm_spike.json"

echo "wrote ${REPORT_DIR}/guidellm_spike.json"
echo "confirm: 429 count > 0 (shedding) AND admitted-request p99 latency within the SLO"
