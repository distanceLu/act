#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

CKPT_DIR="${BRUSH_CKPT_DIR:-/media/shugen/LcxDisk/checkpoint/brush_policy}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

python3 scripts/test_forward_brush.py \
  --task_name brush_tool_pose_2026_06_15 \
  --policy_class ACT \
  --kl_weight 10 \
  --chunk_size 30 \
  --hidden_dim 512 \
  --dim_feedforward 3200 \
  --ckpt "${CKPT_DIR}/policy_best.ckpt" \
  "$@"
