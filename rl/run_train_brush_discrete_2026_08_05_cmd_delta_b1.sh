#!/usr/bin/env bash
# Train discrete ACT on 2026-08-05 command-delta HDF5.
# Physical per-dim bins, NO action normalization (same as RUN_BRUSH/03_train_discrete.sh).
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha_ms

CKPT_DIR="${BRUSH_CKPT_DIR:-/data/lcx_workspace/outputs/checkpoint/brush_policy_4cam_2026_08_05_cmd_delta_discrete_b1_perdim}"
ACTION_BIN_TABLE="${ACTION_BIN_TABLE:-}"
mkdir -p "${CKPT_DIR}"

if [[ -f "${CKPT_DIR}/policy_best.ckpt" && "${ALLOW_OVERWRITE:-0}" != "1" ]]; then
  echo "拒绝覆盖已有权重：${CKPT_DIR}/policy_best.ckpt" >&2
  echo "如需重训，请设置新的 BRUSH_CKPT_DIR。" >&2
  exit 1
fi
if [[ -n "${ACTION_BIN_TABLE}" && ! -f "${ACTION_BIN_TABLE}" ]]; then
  echo "找不到物理范围覆盖表：${ACTION_BIN_TABLE}" >&2
  exit 1
fi

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

USE_QPOS="${USE_QPOS:-0}"
NO_QPOS_ARGS=()
if [[ "${USE_QPOS}" != "1" ]]; then
  NO_QPOS_ARGS+=(--no_qpos)
fi

BIN_TABLE_ARGS=()
if [[ -n "${ACTION_BIN_TABLE}" ]]; then
  BIN_TABLE_ARGS+=(--action_bin_table "${ACTION_BIN_TABLE}")
fi

echo "=== discrete command-delta: physical bins, no action norm ==="
echo "checkpoint=${CKPT_DIR}"
echo "action_bin_table=${ACTION_BIN_TABLE:-auto -> ${CKPT_DIR}/action_bin_bounds.csv}"

python3 imitate_episodes.py \
  --task_name brush_tool_pose_2026_08_05_dualpool_cmd_delta \
  --ckpt_dir "${CKPT_DIR}" \
  --policy_class ACT \
  --action_type discrete \
  --num_action_bins 256 \
  "${BIN_TABLE_ARGS[@]}" \
  --kl_weight 10 \
  --chunk_size 50 \
  --hidden_dim 512 \
  --dim_feedforward 3200 \
  --batch_size 32 \
  --num_epochs 4000 \
  --save_every 500 \
  --num_tasks 1 \
  --lr 2e-5 \
  --seed 0 \
  "${NO_QPOS_ARGS[@]}"
