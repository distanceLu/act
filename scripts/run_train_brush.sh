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
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/brush_train_defaults.sh"

CUDA_VISIBLE_DEVICES=0 python3 imitate_episodes.py \
  --task_name brush_tool_pose_2026_06_15 \
  --ckpt_dir "${CKPT_DIR}" \
  --policy_class ACT \
  --kl_weight "${BRUSH_KL_WEIGHT}" \
  --chunk_size "${BRUSH_CHUNK_SIZE}" \
  --hidden_dim "${BRUSH_HIDDEN_DIM}" \
  --batch_size "${BRUSH_BATCH_SIZE}" \
  --dim_feedforward "${BRUSH_DIM_FEEDFORWARD}" \
  --num_epochs "${BRUSH_NUM_EPOCHS}" \
  --save_every "${BRUSH_SAVE_EVERY}" \
  --num_tasks "${BRUSH_NUM_TASKS}" \
  --lr "${BRUSH_LR}" \
  --seed 0
