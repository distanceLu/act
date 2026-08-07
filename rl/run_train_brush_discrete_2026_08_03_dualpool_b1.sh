#!/usr/bin/env bash
# Retrain discrete ACT on the 10 dual-pool sessions:
#   2026-08-04/15-28-14 .. 2026-08-04/15-52-41
# Uses act/imitate_episodes.py with --action_type discrete.
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha_ms

DATASET_DIR="/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-08-04_dualpool_task"
shopt -s nullglob
episodes=("${DATASET_DIR}"/episode_*.hdf5)
if [[ "${#episodes[@]}" -ne 10 ]]; then
  echo "HDF5 数量错误：期望 10，实际 ${#episodes[@]}，目录=${DATASET_DIR}" >&2
  exit 1
fi

CKPT_DIR="${BRUSH_CKPT_DIR:-/media/shugen/LcxDisk/checkpoint/brush_policy_4cam_2026_08_04_dualpool_discrete_b3}"
mkdir -p "${CKPT_DIR}"
if [[ -f "${CKPT_DIR}/policy_best.ckpt" && "${ALLOW_OVERWRITE:-0}" != "1" ]]; then
  echo "拒绝覆盖已有权重：${CKPT_DIR}/policy_best.ckpt" >&2
  echo "请指定新的 BRUSH_CKPT_DIR，或确认后设置 ALLOW_OVERWRITE=1。" >&2
  exit 1
fi

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

echo "=== discrete dual-pool 2026-08-04 B2: episodes=10, chunk=50, batch=32, lr=2e-5, epoch=100 ==="
echo "task=brush_tool_pose_2026_08_04_dualpool"
echo "DATASET_DIR=${DATASET_DIR}"
echo "CKPT_DIR=${CKPT_DIR}"

python3 imitate_episodes.py \
  --task_name brush_tool_pose_2026_08_04_dualpool \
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
  --num_epochs 100 \
  --save_every 50 \
  --num_tasks 1 \
  --lr 2e-5 \
  --seed 0
