#!/usr/bin/env bash
# 2026-08-05 command-delta 离散 ACT 训练（仅新方案，不兼容旧归一化权重）。
# - 不做 action 归一化（物理 m/rad）
# - 训练时按维自动生成范围表，写入 {BRUSH_CKPT_DIR}/action_bin_bounds.csv
# 可选：ACTION_BIN_TABLE=物理单位 CSV 覆盖自动表
set -euo pipefail

ROOT="/home/shugen/yanjie"
ACT_ROOT="${ROOT}/act"

# ======================== 可直接修改的训练参数 ========================
CKPT_BASE="${BRUSH_CKPT_BASE:-/media/shugen/LcxDisk/checkpoint/brush_policy_4cam_2026_08_05_cmd_delta_discrete_b1_perdim}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
if [[ -z "${BRUSH_CKPT_DIR:-}" ]]; then
  export BRUSH_CKPT_DIR="${CKPT_BASE}_${RUN_STAMP}"
else
  export BRUSH_CKPT_DIR
fi
ACTION_BIN_TABLE="${ACTION_BIN_TABLE:-}"
# 0=不给网络喂 TCP/qpos（默认）；1=喂当前实际 TCP
export USE_QPOS="${USE_QPOS:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export ALLOW_OVERWRITE="${ALLOW_OVERWRITE:-0}"

TASK_NAME="brush_tool_pose_2026_08_05_dualpool_cmd_delta"
POLICY_CLASS="ACT"
ACTION_TYPE="discrete"
NUM_ACTION_BINS=256
KL_WEIGHT=10
CHUNK_SIZE=50
HIDDEN_DIM=512
DIM_FEEDFORWARD=3200
BATCH_SIZE=32
NUM_EPOCHS=5000
SAVE_EVERY=1000
NUM_TASKS=1
LR="2e-5"
SEED=0
CONDA_ENV="aloha_ms"
# ====================================================================

if [[ -f "${BRUSH_CKPT_DIR}/policy_best.ckpt" && "${ALLOW_OVERWRITE}" != "1" ]]; then
  echo "拒绝覆盖已有训练结果: ${BRUSH_CKPT_DIR}/policy_best.ckpt" >&2
  echo "请换目录，或 ALLOW_OVERWRITE=1 $0，或不设 BRUSH_CKPT_DIR 以自动带时间戳。" >&2
  exit 1
fi
if [[ -n "${ACTION_BIN_TABLE}" && ! -f "${ACTION_BIN_TABLE}" ]]; then
  echo "找不到物理范围覆盖表: ${ACTION_BIN_TABLE}" >&2
  exit 1
fi

NO_QPOS_ARGS=()
if [[ "${USE_QPOS}" != "1" ]]; then
  NO_QPOS_ARGS+=(--no_qpos)
fi

BIN_TABLE_ARGS=()
if [[ -n "${ACTION_BIN_TABLE}" ]]; then
  BIN_TABLE_ARGS+=(--action_bin_table "${ACTION_BIN_TABLE}")
fi

mkdir -p "${BRUSH_CKPT_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
cd "${ACT_ROOT}"

echo "=== 离散 ACT 训练：物理范围表 + 取消 action 归一化 ==="
echo "task=${TASK_NAME}"
echo "checkpoint=${BRUSH_CKPT_DIR}"
echo "action = command_tcp[t+1] - actual_tcp[t]  (raw m/rad, no normalize)"
if [[ -n "${ACTION_BIN_TABLE}" ]]; then
  echo "action_bin_table_override=${ACTION_BIN_TABLE}"
else
  echo "action_bin_table=auto -> ${BRUSH_CKPT_DIR}/action_bin_bounds.csv"
fi
echo "USE_QPOS=${USE_QPOS} (0=网络不喂 TCP/qpos)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "epochs=${NUM_EPOCHS} batch=${BATCH_SIZE} lr=${LR} chunk=${CHUNK_SIZE} bins=${NUM_ACTION_BINS}"

exec python3 imitate_episodes.py \
  --task_name "${TASK_NAME}" \
  --ckpt_dir "${BRUSH_CKPT_DIR}" \
  --policy_class "${POLICY_CLASS}" \
  --action_type "${ACTION_TYPE}" \
  --num_action_bins "${NUM_ACTION_BINS}" \
  "${BIN_TABLE_ARGS[@]}" \
  --kl_weight "${KL_WEIGHT}" \
  --chunk_size "${CHUNK_SIZE}" \
  --hidden_dim "${HIDDEN_DIM}" \
  --dim_feedforward "${DIM_FEEDFORWARD}" \
  --batch_size "${BATCH_SIZE}" \
  --num_epochs "${NUM_EPOCHS}" \
  --save_every "${SAVE_EVERY}" \
  --num_tasks "${NUM_TASKS}" \
  --lr "${LR}" \
  --seed "${SEED}" \
  "${NO_QPOS_ARGS[@]}"
