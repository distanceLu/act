#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# 权重软链接在 scripts/__pycache__/，真实 checkpoint 在外置硬盘
CKPT_DIR="${BRUSH_CKPT_DIR:-${SCRIPT_DIR}/__pycache__/brush_policy_3cam}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

python3 scripts/test_forward_brush.py \
  --task_name brush_tool_pose_2026_06_15 \
  --policy_class ACT \
  --kl_weight 10 \
  --chunk_size 15 \
  --hidden_dim 512 \
  --dim_feedforward 3200 \
  --ckpt "${CKPT_DIR}/policy_best.ckpt" \
  "$@"
