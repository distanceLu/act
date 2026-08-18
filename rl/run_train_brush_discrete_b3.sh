#!/usr/bin/env bash
# B3: chunk_size=25 (~0.5s), batch=32, lr=2e-5, epoch=8000
# 中间档 chunk，适合真机动作偏快或 chunk=50 显存不够时使用
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha_ms

CKPT_DIR="/data/lcx_workspace/outputs/checkpoint/brush_policy_3cam_task0_46_discrete_b3"
mkdir -p "${CKPT_DIR}"

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

echo "=== B3: chunk=25, batch=32, lr=2e-5, epoch=8000 ==="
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
  --chunk_size 25 \
  --hidden_dim 512 \
  --dim_feedforward 3200 \
  --batch_size 32 \
  --num_epochs 8000 \
  --save_every 1000 \
  --num_tasks 16 \
  --lr 2e-5 \
  --seed 0
