#!/usr/bin/env bash
# Launch GLM-5.2 on vLLM with tensor parallelism, OpenAI-compatible on :8000.
#
# Every setting is read from the environment (see .env.example); nothing here holds
# a secret. The model and dtype come from MODEL_ID / DTYPE, the GPU split from
# TENSOR_PARALLEL_SIZE / PIPELINE_PARALLEL_SIZE. Which dtype fits which node is
# worked out in engine/quantization_notes.md; the flags are explained one by one in
# engine/engine_args.md.
#
# This needs CUDA GPUs and the vLLM package. It does not run on a laptop. For local
# wiring of the gateway and the harness, use `make mock-engine` instead.

set -euo pipefail

MODEL_ID="${MODEL_ID:-zai-org/GLM-5.2}"
DTYPE="${DTYPE:-fp8}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-8}"
PIPELINE_PARALLEL_SIZE="${PIPELINE_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
PORT="${ENGINE_PORT:-8000}"

# A HF token is optional for a public MIT model, but avoids anonymous rate limits
# on a ~750 GB download. It is read from the environment, never written here.
if [[ -n "${HF_TOKEN:-}" ]]; then
  export HF_TOKEN
fi

echo "Serving ${MODEL_ID}"
echo "  dtype=${DTYPE}  tensor_parallel=${TENSOR_PARALLEL_SIZE}  pipeline_parallel=${PIPELINE_PARALLEL_SIZE}"
echo "  gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}  max_model_len=${MAX_MODEL_LEN}"

# --quantization is only passed for a 4-bit method; fp8 and bfloat16 are given via
# --dtype. GLM-5.2 ships an MTP layer, so speculative decoding is enabled with the
# model's own draft path (num_speculative_tokens is a starting point; tune it and
# re-measure acceptance length).
QUANT_ARGS=()
case "${DTYPE}" in
  awq|gptq)
    QUANT_ARGS=(--quantization "${DTYPE}" --dtype auto)
    ;;
  fp8)
    QUANT_ARGS=(--dtype auto --quantization fp8)
    ;;
  *)
    QUANT_ARGS=(--dtype "${DTYPE}")
    ;;
esac

exec vllm serve "${MODEL_ID}" \
  "${QUANT_ARGS[@]}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --pipeline-parallel-size "${PIPELINE_PARALLEL_SIZE}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --enable-chunked-prefill \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --served-model-name "${MODEL_ID}" \
  --host 0.0.0.0 \
  --port "${PORT}"
