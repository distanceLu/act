#!/usr/bin/env bash
# B2: chunk_size=50, batch=64, lr=5e-5, epoch=8000
# 大 batch + 大 lr 组合（ACT 作者建议：batch64/lr5e-5 vs batch8/lr1e-5）
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha_ms

CKPT_DIR="/data/lcx_workspace/outputs/checkpoint/brush_policy_3cam_task0_46_discrete_b2"
mkdir -p "${CKPT_DIR}"

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

echo "=== B2: chunk=50, batch=64, lr=5e-5, epoch=8000 ==="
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
  --batch_size 64 \
  --num_epochs 8000 \
  --save_every 1000 \
  --num_tasks 16 \
  --lr 5e-5 \
  --seed 0
