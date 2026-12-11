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
  --lora-rank 64 \
  --lora-alpha 128 \
  --lora-merger \
  --lr 2e-5 \
  --beta-kl 0.04 \
  --clip-eps 0.2 \
  --sigma 0.35 \
  --tau-suf 0.70 \
  --lambda-suf 0.30 \
  --lambda-len 0.05 \
  --false-abstain-penalty 0.40 \
  --pos-sft-weight 0.12 \
  --continue-logit-bias 3.82 \
  --min-latent-steps 1 \
  --max-latent-steps 8 \
  --save-merged
