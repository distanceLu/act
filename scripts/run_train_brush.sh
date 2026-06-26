#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# 权重软链接在 scripts/__pycache__/，真实 checkpoint 在外置硬盘
CKPT_DIR="${BRUSH_CKPT_DIR:-${SCRIPT_DIR}/__pycache__/brush_policy_3cam}"
if [ ! -e "${CKPT_DIR}" ]; then
  echo "Checkpoint 路径不存在: ${CKPT_DIR}" >&2
  echo "可设置 BRUSH_CKPT_DIR 或创建软链接，例如:" >&2
  echo "  ln -sfn /media/shugen/LcxDisk/checkpoint/brush_policy_3cam ${SCRIPT_DIR}/__pycache__/brush_policy_3cam" >&2
  exit 1
fi
mkdir -p "${CKPT_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

CUDA_VISIBLE_DEVICES=0 python3 imitate_episodes.py \
  --task_name brush_tool_pose_2026_06_15 \
  --ckpt_dir "${CKPT_DIR}" \
  --policy_class ACT \
  --kl_weight 10 \
  --chunk_size 30 \
  --hidden_dim 512 \
  --batch_size 16 \
  --dim_feedforward 3200 \
  --num_epochs 2000 \
  --save_every 500 \
  --num_tasks 16 \
  --lr 1e-5 \
  --seed 0
