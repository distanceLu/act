#!/usr/bin/env bash
# 2026-08-05 command-delta 离散 ACT 推理（仅新方案，不兼容旧归一化权重）。
# 要求 ckpt_dir 同时具备:
#   - dataset_stats.pkl   (action_type=discrete, normalize_action=False)
#   - action_bin_bounds.csv  (物理 m/rad 按维范围表)
# decode 输出直接当物理 delta 使用，不做 action 反归一化。
set -euo pipefail

MODE="${1:-dry-run}"
ROOT="/data/lcx_workspace"
LAUNCHER="${ROOT}/ros2_ws/scripts/run_infer_dualpool_paper.sh"

# ======================== 可直接修改的推理参数 ========================
export SESSION="brush_infer_3cam_20260812_cmd_delta_perdim"
# 必须指向 03_train_discrete.sh 新训出的目录（三相机：pool+pool1+paper_aruco）
export BRUSH_CKPT_DIR="${BRUSH_CKPT_DIR:-/data/lcx_workspace/outputs/checkpoint/brush_policy_3cam_2026_09_03_dualpool_paper_transformer_lastlayer_20260903_170142/}"
export BRUSH_CKPT_NAME="${BRUSH_CKPT_NAME:-policy_epoch_600_seed_0.ckpt}"
export BRUSH_TASK_NAME="brush_tool_pose_2026_08_12_dualpool_paper_cmd_delta"
export INFER_TASK_ID="0"
export INFER_ACTION_TYPE="discrete"

export INFER_CAMERA_NAMES="pool pool1 paper_aruco"
export INFER_CHUNK_SIZE="50"
export INFER_MAX_TIMESTEPS="1000"
export INFER_SLEEP_SEC="0.05"
export INFER_DEVICE="cuda"

export INFER_DISCRETE_DECODE="sample"    # argmax | expectation | sample
export INFER_DISCRETE_TEMPERATURE="1.0"
export INFER_TARGET_DELTA_GAIN="1.0"
export INFER_MAX_AMPLIFIED_STEP="0.05"
export INFER_OBSERVATION_TIMEOUT_SEC="60"
# 0=不给网络喂 TCP/qpos（默认）；1=喂当前实际 TCP。须与训练一致。
export USE_QPOS="${USE_QPOS:-0}"

export SAFETY_MAX_STEP_M="${SAFETY_MAX_STEP_M:-0.005}"
# planes=已激活的新平面方案（当前默认）；legacy=旧 safety box 紧急回退。
export SAFETY_MODE="${SAFETY_MODE:-planes}"
case "${SAFETY_MODE}" in
  legacy)
    export SAFETY_WORKSPACE="${ROOT}/ros2_ws/scripts/workspace_limits.json"
    ;;
  planes)
    export SAFETY_WORKSPACE="${SAFETY_PLANES_FILE:-${ROOT}/ros2_ws/scripts/workspace_planes_active.json}"
    ;;
  *)
    echo "错误：SAFETY_MODE 只能是 legacy 或 planes，当前为 ${SAFETY_MODE}" >&2
    exit 2
    ;;
esac
export ROS_DOMAIN_ID="9"
export PAPER_CAMERA_DEVICE="/dev/v4l/by-id/usb-Image+_4K_HD_Camera_YL-001-video-index0"
export PAPER_CAMERA_HZ="20.0"
export PAPER_CAMERA_ZOOM="2.25"
export INFER_RECORD_IMAGES="1"
export INFER_RECORD_ROOT="${INFER_RECORD_ROOT:-/data/lcx_workspace/outputs/infer}"
export INFER_RECORD_SESSION_SUFFIX="${INFER_RECORD_SESSION_SUFFIX:-}"
export INFER_RECORD_CSV="/tmp/infer_3cam_20260812_cmd_delta_perdim.csv"

export INFER_AUTO_START="1"
# infer 窗口逐步打印 delta x/y/z/rx/ry/rz（不再打印绝对 target）
export INFER_PRINT_ACTION="delta"
# 循环：infer → Enter=抬笔+小XY reset / c+Enter=不reset继续 / q+Enter=退出
# 下一轮（Enter 或 c+Enter）都会在 INFER_RECORD_ROOT 下新建独立 session 目录
export INFER_AUTO_LOOP="1"
export INFER_RESET_LIFT_Z_MIN_M="${INFER_RESET_LIFT_Z_MIN_M:-0.10}"  # 抬笔 10cm
export INFER_RESET_LIFT_Z_MAX_M="${INFER_RESET_LIFT_Z_MAX_M:-0.10}"  # 与 min 相同=固定 10cm
export INFER_RESET_XY_JITTER_M="${INFER_RESET_XY_JITTER_M:-0.02}"    # XY≤2cm（硬上限）
export INFER_RESET_SETTLE_SEC="${INFER_RESET_SETTLE_SEC:-2}"
export INFER_KEYBOARD_STOP="1"   # infer 窗口按 q 急停本轮
# ====================================================================

case "${MODE}" in
  dry-run|run|attach|kill) ;;
  *)
    echo "用法: $0 dry-run|run|attach|kill" >&2
    exit 2
    ;;
esac

if [[ "${MODE}" == "dry-run" || "${MODE}" == "run" ]]; then
  if tmux has-session -t welding_collect 2>/dev/null; then
    echo "拒绝启动：welding_collect 仍在运行，会占用熔池、3D 和纸面相机。" >&2
    echo "请先正常结束并停止采集会话，再重新运行本脚本。" >&2
    exit 1
  fi
fi

if [[ ! -f "${BRUSH_CKPT_DIR}/${BRUSH_CKPT_NAME}" ]]; then
  if [[ "${BRUSH_CKPT_NAME}" == "policy_best.ckpt" ]]; then
    latest_epoch="$(ls -1 "${BRUSH_CKPT_DIR}"/policy_epoch_*_seed_0.ckpt 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -n "${latest_epoch}" ]]; then
      export BRUSH_CKPT_NAME="$(basename "${latest_epoch}")"
      echo "policy_best 尚未生成，改用 ${BRUSH_CKPT_NAME}"
    else
      echo "找不到权重：${BRUSH_CKPT_DIR}/policy_best.ckpt，且无 policy_epoch_*_seed_0.ckpt" >&2
      exit 1
    fi
  else
    echo "找不到权重：${BRUSH_CKPT_DIR}/${BRUSH_CKPT_NAME}" >&2
    exit 1
  fi
fi

if [[ ! -f "${BRUSH_CKPT_DIR}/dataset_stats.pkl" ]]; then
  echo "缺少 ${BRUSH_CKPT_DIR}/dataset_stats.pkl" >&2
  exit 1
fi
if [[ ! -f "${BRUSH_CKPT_DIR}/action_bin_bounds.csv" ]]; then
  echo "缺少物理范围表 ${BRUSH_CKPT_DIR}/action_bin_bounds.csv" >&2
  echo "请先用 RUN_BRUSH/03_train_discrete.sh 训练（不兼容旧归一化离散权重）。" >&2
  exit 1
fi

# 校验 stats：必须是离散 + 无 action 归一化
python3 - <<PY
import pickle, sys
from pathlib import Path
p = Path("${BRUSH_CKPT_DIR}") / "dataset_stats.pkl"
stats = pickle.load(p.open("rb"))
ok = True
if stats.get("action_type") != "discrete":
    print(f"ERROR: action_type={stats.get('action_type')!r}，需要 discrete", file=sys.stderr)
    ok = False
if stats.get("normalize_action", False) is True:
    print("ERROR: normalize_action=True，旧归一化权重不受支持", file=sys.stderr)
    ok = False
if not ok:
    sys.exit(1)
print(f"stats ok: action_type=discrete normalize_action=False bins={stats.get('num_action_bins')}")
print(f"bin table: ${BRUSH_CKPT_DIR}/action_bin_bounds.csv")
PY

echo "=== 离散 ACT 推理：物理范围表 + 无 action 反归一化 ==="
echo "mode=${MODE}"
echo "checkpoint=${BRUSH_CKPT_DIR}/${BRUSH_CKPT_NAME}"
echo "task=${BRUSH_TASK_NAME}, task_id=${INFER_TASK_ID}"
echo "cameras=${INFER_CAMERA_NAMES}"
echo "decode=${INFER_DISCRETE_DECODE}, temperature=${INFER_DISCRETE_TEMPERATURE}"
echo "USE_QPOS=${USE_QPOS} (0=网络不喂 TCP)"
echo "action_mode=delta: target = current_pose + predicted_physical_delta"
echo "print_action=${INFER_PRINT_ACTION}（infer 窗口逐步打印 dx/dy/dz 与 safety 是否过滤）"
echo "auto_loop=${INFER_AUTO_LOOP}：Enter=抬笔 ${INFER_RESET_LIFT_Z_MIN_M}~${INFER_RESET_LIFT_Z_MAX_M}m + XY≤${INFER_RESET_XY_JITTER_M}m；c+Enter=不reset继续；q+Enter=退出（下一轮新建 ${INFER_RECORD_ROOT}/日期/时刻_毫秒/）"
echo "keyboard_stop=${INFER_KEYBOARD_STOP}：推理中按 q 急停"
echo "无需网页输入：约 12 秒后自动开始推理"

exec "${LAUNCHER}" "${MODE}"
