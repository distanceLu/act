#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

CUDA_VISIBLE_DEVICES=7 python3 imitate_episodes.py \
  --task_name brush_tool_pose_2026_06_15 \
  --ckpt_dir /mnt/data/lcx/act/ckpt/brush \
  --policy_class ACT \
  --kl_weight 10 \
  --chunk_size 30 \
  --hidden_dim 512 \
  --batch_size 16 \
  --dim_feedforward 3200 \
  --num_epochs 2000 \
  --save_every 500 \
  --lr 1e-5 \
  --seed 0
