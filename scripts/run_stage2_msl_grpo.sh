#!/usr/bin/env bash
set -euo pipefail

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
STAGE1_MODEL="${STAGE1_MODEL:-./weights/FMLR-8B-Stage1}"
DATA_ROOT="${DATA_ROOT:-./datasets}"
TRAIN_JSONL="${TRAIN_JSONL:-${DATA_ROOT}/FMLR-Curated-Train/stage2_msl_grpo_20k.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/fmlr_8b_stage2_msl_grpo}"

torchrun --nproc_per_node="${NPROC_PER_NODE}" -m fmlr.train_stage2_msl_grpo \
  --base-model "${STAGE1_MODEL}" \
  --train-jsonl "${TRAIN_JSONL}" \
  --image-root "${DATA_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --max-steps 240 \
  --save-steps 60 \
  --grad-accum 2 \
  --num-generations 8 \
  --lora-rank 16 \
  --lora-alpha 32 \
  --lr 1e-5 \
  --beta-kl 0.01 \
  --clip-eps 0.2 \
  --sigma 0.5 \
  --tau-suf 0.70 \
  --lambda-suf 0.30 \
  --lambda-len 0.10 \
  --min-latent-steps 1 \
  --max-latent-steps 8 \
  --save-merged
