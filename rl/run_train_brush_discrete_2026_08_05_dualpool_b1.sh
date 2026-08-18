#!/usr/bin/env bash
# Train discrete ACT on the 28 dual-pool sessions collected on 2026-08-05.
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha_ms

CKPT_DIR="${BRUSH_CKPT_DIR:-/data/lcx_workspace/outputs/checkpoint/brush_policy_4cam_2026_08_05_dualpool_discrete_b1}"
mkdir -p "${CKPT_DIR}"

if [[ -f "${CKPT_DIR}/policy_best.ckpt" && "${ALLOW_OVERWRITE:-0}" != "1" ]]; then
  echo "拒绝覆盖已有权重：${CKPT_DIR}/policy_best.ckpt" >&2
  echo "如需重训，请设置新的 BRUSH_CKPT_DIR。" >&2
  exit 1
fi

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

echo "=== 2026-08-05 discrete dual-pool B1 ==="
echo "task=brush_tool_pose_2026_08_05_dualpool"
echo "checkpoint=${CKPT_DIR}"
echo "bins=256, chunk=50, batch=32, lr=2e-5, epochs=4000, num_tasks=1"

python3 imitate_episodes.py \
  --task_name brush_tool_pose_2026_08_05_dualpool \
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
  --num_epochs 4000 \
  --save_every 500 \
  --num_tasks 1 \
  --lr 2e-5 \
  --seed 0
