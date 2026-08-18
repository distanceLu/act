#!/usr/bin/env bash
# Offline: randomly pick one HDF5 episode, print GT delta vs pred, report relative error %.
# No robot required.
# Matches current discrete training: physical bin table + normalize_action from ckpt stats.
# 每步输出 rel_xyz/rel_rot/rel_dim 百分比，最后输出各相对误差均值(%)。
#
# Override examples:
#   EPISODE_IDS=3 bash RUN_BRUSH/04_eval_offline.sh
#   EVAL_ALL=1 bash RUN_BRUSH/04_eval_offline.sh          # all episodes, no step print
#   BRUSH_CKPT_NAME=policy_epoch_500_seed_0.ckpt bash RUN_BRUSH/04_eval_offline.sh
#   OFFLINE_EVAL_OUT=/tmp/my_eval bash RUN_BRUSH/04_eval_offline.sh
set -euo pipefail

ROOT="/data/lcx_workspace"
cd "${ROOT}/act"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha_ms

TASK_NAME="${BRUSH_TASK_NAME:-brush_tool_pose_2026_08_12_dualpool_paper_cmd_delta}"
CKPT_DIR="${BRUSH_CKPT_DIR:-/data/yanjie/checkpoint/brush_policy_3cam_2026_08_12_dualpool_paper_cmd_delta_discrete_b1_perdim_20260812_161300}"
CKPT_NAME="${BRUSH_CKPT_NAME:-policy_best.ckpt}"
# 不要默认写到 /data/yanjie：当前用户通常无写权限。
OUT_DIR="${OFFLINE_EVAL_OUT:-/data/lcx_workspace/outputs/eval/offline_eval_cmd_delta_perdim}"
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

extra=()
if [[ -n "${EPISODE_IDS}" ]]; then
  extra+=(--episode_ids "${EPISODE_IDS}")
  extra+=(--print_compare)
elif [[ "${EVAL_ALL}" == "1" ]]; then
  if [[ -n "${MAX_EPISODES}" ]]; then
    extra+=(--max_episodes "${MAX_EPISODES}")
  fi
else
  # default: one random episode + print GT vs pred + relative error
  extra+=(--random_one --print_compare)
  if [[ -n "${SEED}" ]]; then
    extra+=(--seed "${SEED}")
  fi
fi

echo "=== Offline traj vs GT ==="
echo "task=${TASK_NAME}"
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
