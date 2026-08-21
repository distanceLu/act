#!/usr/bin/env bash
# Offline: convert one data_collect session to HDF5, then print GT delta vs pred + relative error %.
# No robot required.
# Matches current discrete training: physical bin table + normalize_action from ckpt stats.
# 每步输出 rel_xyz/rel_rot/rel_dim 百分比，最后输出各相对误差均值(%)。
#
# Override examples:
#   EVAL_RAW_SESSION=/path/to/YYYY-MM-DD/HH-MM-SS bash RUN_BRUSH/04_eval_offline.sh
#   EVAL_RECONVERT=1 bash RUN_BRUSH/04_eval_offline.sh
#   BRUSH_CKPT_NAME=policy_epoch_500_seed_0.ckpt bash RUN_BRUSH/04_eval_offline.sh
#   OFFLINE_EVAL_OUT=/tmp/my_eval bash RUN_BRUSH/04_eval_offline.sh
set -euo pipefail

ROOT="/data/lcx_workspace"
cd "${ROOT}/act"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha_ms

TASK_NAME="${BRUSH_TASK_NAME:-brush_tool_pose_2026_08_12_dualpool_paper_cmd_delta}"
CKPT_DIR="${BRUSH_CKPT_DIR:-/data/lcx_workspace/outputs/checkpoint/brush_policy_3cam_2026_08_12_dualpool_paper_cmd_delta_discrete_b1_perdim_20260820_115158/}"
CKPT_NAME="${BRUSH_CKPT_NAME:-policy_last.ckpt}"
EVAL_RAW_SESSION="${EVAL_RAW_SESSION:-/data/lcx_workspace/outputs/data_collect/2026-08-18/11-30-24}"
EVAL_HDF5_DIR="${EVAL_HDF5_DIR:-/data/lcx_workspace/outputs/hdf5/eval_2026-08-18_11-30-24}"
EVAL_RECONVERT="${EVAL_RECONVERT:-0}"
# 不要默认写到 /data/yanjie：当前用户通常无写权限。
OUT_DIR="${OFFLINE_EVAL_OUT:-/data/lcx_workspace/outputs/eval/offline_eval_2026-08-18_11-30-24}"
MAX_EPISODES="${MAX_EPISODES:-}"
EPISODE_IDS="${EPISODE_IDS:-}"
STRIDE="${STRIDE:-1}"
XYZ_AGREE_MM="${XYZ_AGREE_MM:-1.0}"
ROT_AGREE_RAD="${ROT_AGREE_RAD:-0.01}"
DECODE="${INFER_DISCRETE_DECODE:-argmax}"
EVAL_ALL="${EVAL_ALL:-0}"
SEED="${EVAL_SEED:-}"

# Default ckpt: policy_best if present, else latest policy_epoch_*_seed_0.ckpt
if [[ -z "${CKPT_NAME}" ]]; then
  if [[ -f "${CKPT_DIR}/policy_best.ckpt" ]]; then
    CKPT_NAME="policy_best.ckpt"
  else
    CKPT_NAME="$(basename "$(ls -1 "${CKPT_DIR}"/policy_epoch_*_seed_0.ckpt 2>/dev/null | sort -V | tail -n 1)")"
  fi
fi
if [[ -z "${CKPT_NAME}" || ! -f "${CKPT_DIR}/${CKPT_NAME}" ]]; then
  echo "找不到可用权重于 ${CKPT_DIR}（需要 policy_best.ckpt 或 policy_epoch_*_seed_0.ckpt）" >&2
  exit 1
fi
if [[ ! -f "${CKPT_DIR}/dataset_stats.pkl" ]]; then
  echo "找不到 dataset_stats.pkl: ${CKPT_DIR}/dataset_stats.pkl" >&2
  exit 1
fi
if [[ ! -f "${CKPT_DIR}/action_bin_bounds.csv" ]]; then
  echo "缺少物理范围表: ${CKPT_DIR}/action_bin_bounds.csv" >&2
  echo "请用 RUN_BRUSH/03_train_discrete.sh 训练（不兼容旧归一化权重）。" >&2
  exit 1
fi

python3 - <<PY
import pickle, sys
from pathlib import Path
stats = pickle.load((Path("${CKPT_DIR}") / "dataset_stats.pkl").open("rb"))
if stats.get("action_type") != "discrete" or stats.get("normalize_action", False) is True:
    print("ERROR: 需要 action_type=discrete 且 normalize_action=False", file=sys.stderr)
    sys.exit(1)
print("stats ok: discrete physical (normalize_action=False)")
PY

if [[ ! -d "${EVAL_RAW_SESSION}" ]]; then
  echo "找不到评估原始 session: ${EVAL_RAW_SESSION}" >&2
  exit 1
fi
if [[ ! -f "${EVAL_RAW_SESSION}/robot_state/robot_command_state.csv" ]]; then
  echo "session 缺少 command-delta 标注: ${EVAL_RAW_SESSION}/robot_state/robot_command_state.csv" >&2
  exit 1
fi

EVAL_SESSION_NAME="$(basename "${EVAL_RAW_SESSION}")"
EVAL_DAY_NAME="$(basename "$(dirname "${EVAL_RAW_SESSION}")")"
EVAL_RAW_ROOT="$(cd "$(dirname "${EVAL_RAW_SESSION}")/.." && pwd)"
EVAL_SESSION_KEY="${EVAL_DAY_NAME}/${EVAL_SESSION_NAME}"
mkdir -p "${EVAL_HDF5_DIR}"

if [[ "${EVAL_RECONVERT}" == "1" || ! -f "${EVAL_HDF5_DIR}/episode_0.hdf5" ]]; then
  echo "=== 转 HDF5: ${EVAL_SESSION_KEY} ==="
  python3 scripts/convert_brush_command_delta_to_act_hdf5.py \
    --raw_dir "${EVAL_RAW_ROOT}" \
    --out_dir "${EVAL_HDF5_DIR}" \
    --session_start "${EVAL_SESSION_KEY}" \
    --session_end "${EVAL_SESSION_KEY}" \
    --cameras pool pool1 paper_aruco \
    --overwrite
fi
if [[ ! -f "${EVAL_HDF5_DIR}/episode_0.hdf5" ]]; then
  echo "HDF5 转换后仍没有 episode_0.hdf5: ${EVAL_HDF5_DIR}" >&2
  exit 1
fi

extra=(--dataset_dir "${EVAL_HDF5_DIR}")
if [[ -n "${EPISODE_IDS}" ]]; then
  extra+=(--episode_ids "${EPISODE_IDS}")
  extra+=(--print_compare)
elif [[ "${EVAL_ALL}" == "1" ]]; then
  if [[ -n "${MAX_EPISODES}" ]]; then
    extra+=(--max_episodes "${MAX_EPISODES}")
  fi
else
  extra+=(--episode_ids 0 --print_compare)
  if [[ -n "${SEED}" ]]; then
    extra+=(--seed "${SEED}")
  fi
fi

echo "=== Offline traj vs GT ==="
echo "task=${TASK_NAME}"
echo "raw=${EVAL_RAW_SESSION}"
echo "hdf5=${EVAL_HDF5_DIR}"
echo "ckpt=${CKPT_DIR}/${CKPT_NAME}"
echo "bin 优先: ${CKPT_DIR}/action_bin_bounds.csv"
echo "out=${OUT_DIR}"

python3 scripts/eval_offline_traj_vs_gt.py \
  --task_name "${TASK_NAME}" \
  --ckpt_dir "${CKPT_DIR}" \
  --ckpt_name "${CKPT_NAME}" \
  --out_dir "${OUT_DIR}" \
  --stride "${STRIDE}" \
  --xyz_agree_mm "${XYZ_AGREE_MM}" \
  --rot_agree_rad "${ROT_AGREE_RAD}" \
  --discrete_decode "${DECODE}" \
  "${extra[@]}"
