#!/usr/bin/env bash
# 三相机主线训练（pool+pool1+paper_aruco，无 scan_2d）
# command-delta 离散 ACT；数据集由下方 DATASET_DIR 指定
# - 不做 action 归一化（物理 m/rad）
# - 每次从 DATASET_DIR 按维生成范围表，写入 {BRUSH_CKPT_DIR}/action_bin_bounds.csv
# - 默认只训 dx/dy/dz（drx/dry/drz 的 CE loss 被 mask）
# - 默认从头训；可显式设置 INIT_CKPT 热启动（但不导入旧 bin 范围）
set -euo pipefail

ROOT="/data/lcx_workspace"
ACT_ROOT="${ROOT}/act"

# ======================== 可直接修改的训练参数 ========================
CKPT_BASE="${BRUSH_CKPT_BASE:-/data/lcx_workspace/outputs/checkpoint/brush_policy_3cam_2026_08_28_dualpool_paper_cmd_delta_discrete_b1_perdim}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
if [[ -z "${BRUSH_CKPT_DIR:-}" ]]; then
  export BRUSH_CKPT_DIR="${CKPT_BASE}_${RUN_STAMP}"
else
  export BRUSH_CKPT_DIR
fi
# 默认从头训；如需热启动，显式设置 INIT_CKPT=/path/to/policy_*.ckpt
INIT_CKPT=""
# 离散 bin 表每次都从 DATASET_DIR 的全部 action 重新统计
# 0=不给网络喂 TCP/qpos（默认）；1=喂当前实际 TCP
export USE_QPOS="${USE_QPOS:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export ALLOW_OVERWRITE="${ALLOW_OVERWRITE:-0}"
# 只对这些动作维算 CE/L1；空字符串=全维。须用空格分隔（勿用逗号）
ACTION_LOSS_DIMS="${ACTION_LOSS_DIMS:-dx dy dz}"
# XYZ 联合小动作过滤：任一轴达到各自阈值即保留；三轴全小才屏蔽。
# 三个值都设为 0 可运行不过滤的 A/B 对照组。
MIN_DELTA_X_MM="${MIN_DELTA_X_MM:-0.5}"
MIN_DELTA_Y_MM="${MIN_DELTA_Y_MM:-0.5}"
MIN_DELTA_Z_MM="${MIN_DELTA_Z_MM:-0.5}"

TASK_NAME="brush_tool_pose_2026_08_12_dualpool_paper_cmd_delta"
DATASET_DIR="${DATASET_DIR:-/data/lcx_workspace/outputs/hdf5/2026-08-19_20_dualpool_paper_cmd_delta_20260821_095857}"
POLICY_CLASS="ACT"
ACTION_TYPE="discrete"
NUM_ACTION_BINS=256
KL_WEIGHT=10
CHUNK_SIZE=50
HIDDEN_DIM=512
DIM_FEEDFORWARD=3200
BATCH_SIZE=32
NUM_EPOCHS=1000
SAVE_EVERY=200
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
if [[ -n "${INIT_CKPT}" && ! -f "${INIT_CKPT}" ]]; then
  echo "找不到热启动权重: ${INIT_CKPT}" >&2
  exit 1
fi
NO_QPOS_ARGS=()
if [[ "${USE_QPOS}" != "1" ]]; then
  NO_QPOS_ARGS+=(--no_qpos)
fi

LOSS_DIM_ARGS=()
if [[ -n "${ACTION_LOSS_DIMS}" ]]; then
  # shellcheck disable=SC2206
  LOSS_DIM_ARGS+=(--action_loss_dims ${ACTION_LOSS_DIMS})
fi

INIT_CKPT_ARGS=()
if [[ -n "${INIT_CKPT}" ]]; then
  INIT_CKPT_ARGS+=(--init_ckpt "${INIT_CKPT}")
fi

mkdir -p "${BRUSH_CKPT_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
cd "${ACT_ROOT}"

echo "=== 三相机离散 ACT 训练（无 scan_2d）==="
echo "task=${TASK_NAME}"
echo "cameras=pool pool1 paper_aruco"
echo "dataset=${DATASET_DIR}"
echo "checkpoint=${BRUSH_CKPT_DIR}"
echo "action = command_tcp[t+1] - actual_tcp[t]  (raw m/rad, no normalize)"
if [[ -n "${INIT_CKPT}" ]]; then
  echo "init_ckpt=${INIT_CKPT}"
else
  echo "init_ckpt=(none, train from scratch)"
fi
echo "action_bin_table=auto from ${DATASET_DIR} -> ${BRUSH_CKPT_DIR}/action_bin_bounds.csv"
if [[ -n "${ACTION_LOSS_DIMS}" ]]; then
  echo "action_loss_dims=${ACTION_LOSS_DIMS}  (dx dy dz drx dry drz; others masked)"
else
  echo "action_loss_dims=all"
fi
echo "USE_QPOS=${USE_QPOS} (0=网络不喂 TCP/qpos)"
echo "xyz_filter=keep if |dx|>=${MIN_DELTA_X_MM}mm OR |dy|>=${MIN_DELTA_Y_MM}mm OR |dz|>=${MIN_DELTA_Z_MM}mm"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "epochs=${NUM_EPOCHS} batch=${BATCH_SIZE} lr=${LR} chunk=${CHUNK_SIZE} bins=${NUM_ACTION_BINS}"

exec python3 imitate_episodes.py \
  --task_name "${TASK_NAME}" \
  --dataset_dir "${DATASET_DIR}" \
  --ckpt_dir "${BRUSH_CKPT_DIR}" \
  --policy_class "${POLICY_CLASS}" \
  --action_type "${ACTION_TYPE}" \
  --num_action_bins "${NUM_ACTION_BINS}" \
  --min_delta_x_mm "${MIN_DELTA_X_MM}" \
  --min_delta_y_mm "${MIN_DELTA_Y_MM}" \
  --min_delta_z_mm "${MIN_DELTA_Z_MM}" \
  "${LOSS_DIM_ARGS[@]}" \
  "${INIT_CKPT_ARGS[@]}" \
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
