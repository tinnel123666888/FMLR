#!/usr/bin/env bash
set -euo pipefail

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
INIT_MODEL_DIR="${INIT_MODEL_DIR:-./outputs/qwen3vl_8b_latent_init}"
DATA_ROOT="${DATA_ROOT:-./datasets}"
TRAIN_JSONL="${TRAIN_JSONL:-${DATA_ROOT}/FMLR-Curated-Train/stage1_train_70k.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/fmlr_8b_stage1}"

if [ ! -f "${INIT_MODEL_DIR}/config.json" ]; then
  python -m fmlr.init_special_tokens \
    --base-model "${BASE_MODEL}" \
    --output-dir "${INIT_MODEL_DIR}"
fi

torchrun --nproc_per_node="${NPROC_PER_NODE}" -m fmlr.train_stage1 \
  --init-model "${INIT_MODEL_DIR}" \
  --train-jsonl "${TRAIN_JSONL}" \
  --image-root "${DATA_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --max-steps 480 \
  --save-steps 120 \
  --grad-accum 8 \
  --lr 8e-6 \
  --max-latent-steps 6 \
  --lambda-lat 0.15 \
  --cos-weight 0.25 \
  --lambda-stop 0.15 \
  --unfreeze-merger
