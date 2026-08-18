#!/usr/bin/env bash
# B1: chunk_size=50 (~1s @50Hz), epoch=8000, batch=32, lr=2e-5
# 对照原始训练最忠实的调参建议版本：chunk size 对应 ~1s 真机运动
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha_ms

CKPT_DIR="/data/lcx_workspace/outputs/checkpoint/brush_policy_3cam_task0_46_discrete_b1"
mkdir -p "${CKPT_DIR}"

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

echo "=== B1: chunk=50, batch=32, lr=2e-5, epoch=8000 ==="
echo "CKPT_DIR=${CKPT_DIR}"

python3 imitate_episodes.py \
  --task_name brush_tool_pose_2026_06_15 \
  --ckpt_dir "${CKPT_DIR}" \
  --policy_class ACT \
  --action_type discrete \
  --num_action_bins 256 \
  --action_bin_min -3.0 \
  --action_bin_max 3.0 \
  --kl_weight 10 \
  --chunk_size 50 \
  --hidden_dim 512 \
  --dim_feedforward 3200 \
  --batch_size 32 \
  --num_epochs 8000 \
  --save_every 1000 \
  --num_tasks 16 \
  --lr 2e-5 \
  --seed 0
