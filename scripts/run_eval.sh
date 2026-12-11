#!/usr/bin/env bash
set -euo pipefail

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MODEL_PATH="${MODEL_PATH:-./weights/FMLR-8B-Full}"
MANIFEST_DIR="${MANIFEST_DIR:-./benchmarks}"
IMAGE_ROOT="${IMAGE_ROOT:-./benchmarks}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/eval_fmlr_8b_full}"

EVAL_PRESET="${EVAL_PRESET:-main_highres}"
DATASETS="${DATASETS:-}"

EXTRA_ARGS=()
if [[ -n "${DATASETS}" ]]; then
  EXTRA_ARGS+=(--datasets "${DATASETS}")
fi

torchrun --nproc_per_node="${NPROC_PER_NODE}" -m fmlr.evaluate \
  --model-path "${MODEL_PATH}" \
  --manifest-dir "${MANIFEST_DIR}" \
  --image-root "${IMAGE_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --mode eval \
  --eval-preset "${EVAL_PRESET}" \
  --min-latent-steps 1 \
  --max-latent-steps 8 \
  --max-answer-tokens 64 \
  "${EXTRA_ARGS[@]}"
