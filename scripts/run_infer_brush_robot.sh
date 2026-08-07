#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# 权重软链接在 scripts/__pycache__/，真实 checkpoint 在外置硬盘
CKPT_DIR="${BRUSH_CKPT_DIR:-${SCRIPT_DIR}/__pycache__/brush_policy_3cam}"
TASK_NAME="${BRUSH_TASK_NAME:-brush_tool_pose_2026_06_15}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

PAPER_ARUCO_COLLECT="${PAPER_ARUCO_COLLECT:-1}"
PAPER_ARUCO_PID=""
PAPER_ARUCO_SESSION_DIR=""

cleanup() {
  if [ -n "${PAPER_ARUCO_PID}" ] && kill -0 "${PAPER_ARUCO_PID}" 2>/dev/null; then
    kill "${PAPER_ARUCO_PID}" 2>/dev/null || true
    wait "${PAPER_ARUCO_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if [ -f "/home/shugen/yanjie/ros2_ws/install/setup.bash" ]; then
  set +u
  source "/home/shugen/yanjie/ros2_ws/install/setup.bash"
  set -u
fi

if [ "${PAPER_ARUCO_COLLECT}" != "0" ]; then
  PAPER_ARUCO_DATE="${PAPER_ARUCO_DATE:-$(date +%F)}"
  PAPER_ARUCO_TIME="${PAPER_ARUCO_TIME:-$(date +%H-%M-%S)}"
  PAPER_ARUCO_SESSION_DIR="${PAPER_ARUCO_SESSION_DIR:-/home/shugen/yanjie/ros2_ws/data_collect/${PAPER_ARUCO_DATE}/${PAPER_ARUCO_TIME}}"
  PAPER_ARUCO_DEVICE="${PAPER_ARUCO_DEVICE:-/dev/video1}"
  PAPER_ARUCO_HZ="${PAPER_ARUCO_HZ:-2.0}"
  PAPER_ARUCO_WIDTH="${PAPER_ARUCO_WIDTH:-3840}"
  PAPER_ARUCO_HEIGHT="${PAPER_ARUCO_HEIGHT:-2160}"
  PAPER_ARUCO_WARMUP_FRAMES="${PAPER_ARUCO_WARMUP_FRAMES:-30}"

  mkdir -p "${PAPER_ARUCO_SESSION_DIR}"
  echo "启动纸张 ArUco 相机采集: ${PAPER_ARUCO_SESSION_DIR}"
  python3 /home/shugen/yanjie/ros2_ws/scripts/paper_aruco_localize.py \
    --collect \
    --session-dir "${PAPER_ARUCO_SESSION_DIR}" \
    --save-date "${PAPER_ARUCO_DATE}" \
    --device "${PAPER_ARUCO_DEVICE}" \
    --width "${PAPER_ARUCO_WIDTH}" \
    --height "${PAPER_ARUCO_HEIGHT}" \
    --warmup-frames "${PAPER_ARUCO_WARMUP_FRAMES}" \
    --collect-hz "${PAPER_ARUCO_HZ}" &
  PAPER_ARUCO_PID="$!"
  sleep 1
  if ! kill -0 "${PAPER_ARUCO_PID}" 2>/dev/null; then
    echo "纸张 ArUco 相机采集启动失败，请检查 ${PAPER_ARUCO_DEVICE}" >&2
    exit 1
  fi
fi

python3 scripts/infer_brush_robot.py \
  --task_name "${TASK_NAME}" \
  --ckpt_dir "${CKPT_DIR}" \
  --ckpt_name "${BRUSH_CKPT_NAME:-policy_best.ckpt}" \
  --policy_class ACT \
  --kl_weight "${INFER_KL_WEIGHT:-10}" \
  --hidden_dim 512 \
  --dim_feedforward 3200 \
  "$@"
