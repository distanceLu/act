#!/usr/bin/env bash
# 真机离散 ACT 强化学习（PPO）一键脚本。
# - infer / reset：复用 02_infer_discrete.sh 的 ZMQ 推理与 infer-reset
# - PPO pipeline / loss：复用 rl/ppo_draw_triangle_discrete_replay.py
# - 三相机主线（pool+pool1+paper_aruco，无 scan_2d），对齐 03_train_discrete.sh
set -euo pipefail

MODE="${1:-dry-run}"
ROOT="/data/lcx_workspace"
LAUNCHER="${ROOT}/ros2_ws/scripts/run_infer_dualpool_paper.sh"
ACT_ROOT="${ROOT}/act"

if ! command -v conda >/dev/null 2>&1; then
  for conda_sh in \
    "${HOME}/miniconda3/etc/profile.d/conda.sh" \
    "${ROOT}/miniconda3/etc/profile.d/conda.sh"; do
    if [[ -f "${conda_sh}" ]]; then
      # shellcheck source=/dev/null
      source "${conda_sh}"
      break
    fi
  done
fi
if ! command -v conda >/dev/null 2>&1; then
  echo "找不到 conda，无法 activate aloha" >&2
  exit 1
fi
# shellcheck source=/dev/null
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

# 与 collect_data.sh 一致：优先使用图形窗口读取真实 KeyPress/KeyRelease。
if [[ -z "${DISPLAY:-}" ]]; then
  if [[ -S /tmp/.X11-unix/X0 ]]; then
    export DISPLAY=":0"
  elif [[ -S /tmp/.X11-unix/X1 ]]; then
    export DISPLAY=":1"
  fi
fi
if [[ -z "${XAUTHORITY:-}" && -f "${HOME}/.Xauthority" ]]; then
  export XAUTHORITY="${HOME}/.Xauthority"
fi

# ======================== 可直接修改的推理 / reset 参数 ========================
export SESSION="${SESSION:-brush_rl_3cam_20260813_cmd_delta_perdim}"
export BRUSH_CKPT_DIR="${BRUSH_CKPT_DIR:-/data/yanjie/checkpoint/brush_policy_3cam_2026_08_12_dualpool_paper_cmd_delta_discrete_b1_perdim_20260813_144735}"
export BRUSH_CKPT_NAME="${BRUSH_CKPT_NAME:-policy_last.ckpt}"
export BRUSH_TASK_NAME="brush_tool_pose_2026_08_12_dualpool_paper_cmd_delta"
export INFER_TASK_ID="0"
export INFER_ACTION_TYPE="discrete"

export INFER_CAMERA_NAMES="pool pool1 paper_aruco"
export INFER_CHUNK_SIZE="50"
export INFER_MAX_TIMESTEPS="100"
export INFER_SLEEP_SEC="0.18"
export INFER_DEVICE="cuda"

export INFER_DISCRETE_DECODE="sample"
export INFER_DISCRETE_TEMPERATURE="1.0"
export INFER_TARGET_DELTA_GAIN="1"
export INFER_MAX_AMPLIFIED_STEP="0.01"
export INFER_OBSERVATION_TIMEOUT_SEC="60"
export USE_QPOS="${USE_QPOS:-0}"

export SAFETY_MAX_STEP_M="0.25"
export ROS_DOMAIN_ID="9"
export PAPER_CAMERA_DEVICE="/dev/v4l/by-id/usb-Image+_4K_HD_Camera_YL-001-video-index0"
export PAPER_CAMERA_HZ="20.0"
export PAPER_CAMERA_ZOOM="2.25"
# PPO 自己按 episode 录三路帧/CSV/MP4；关闭 bridge 的跨 episode 混合录制。
export INFER_RECORD_IMAGES="0"
export INFER_RECORD_ROOT="${INFER_RECORD_ROOT:-/data/lcx_workspace/outputs/rl_data}"
export RL_EPISODE_RECORD_ROOT="${RL_EPISODE_RECORD_ROOT:-${INFER_RECORD_ROOT}}"
export INFER_RECORD_SESSION_SUFFIX="${INFER_RECORD_SESSION_SUFFIX:-}"
export INFER_RECORD_CSV="/tmp/ppo_brush_real_discrete.csv"

export INFER_AUTO_START="1"
export INFER_AUTO_LOOP="0"
export INFER_PRINT_ACTION="delta"
export INFER_RESET_LIFT_Z_MIN_M="${INFER_RESET_LIFT_Z_MIN_M:-0.03}"
export INFER_RESET_LIFT_Z_MAX_M="${INFER_RESET_LIFT_Z_MAX_M:-0.05}"
export INFER_RESET_XY_JITTER_M="${INFER_RESET_XY_JITTER_M:-0.02}"
export INFER_RESET_SETTLE_SEC="${INFER_RESET_SETTLE_SEC:-2}"
export INFER_KEYBOARD_STOP="1"

# ======================== PPO 超参（真机规模，可改） ========================
# 不要默认写到 BRUSH_CKPT_DIR/ppo_real：那是 yanjie 的 checkpoint 树，当前用户通常无写权限。
export RL_OUTPUT_DIR="${RL_OUTPUT_DIR:-/data/lcx_workspace/outputs/rl/${SESSION}/ppo_real}"
export RL_RECORD_WORLD_MODEL="${RL_RECORD_WORLD_MODEL:-1}"
# 一轮 300 内部步；k=1 时一轮最多 300 个宏步。4 轮 warmup 最坏 1200 条，总预算按 12 轮×300。
export RL_TOTAL_EPISODES="${RL_TOTAL_EPISODES:-30}"
export RL_TOTAL_TIMESTEPS="${RL_TOTAL_TIMESTEPS:-3600}"
export RL_REPLAY_BUFFER_SIZE="${RL_REPLAY_BUFFER_SIZE:-1200}"
export RL_REPLAY_WARMUP_EPISODES="${RL_REPLAY_WARMUP_EPISODES:-4}"
export RL_TRAIN_BATCH_SIZE="${RL_TRAIN_BATCH_SIZE:-512}"
export RL_TRAIN_STEPS_PER_CYCLE="${RL_TRAIN_STEPS_PER_CYCLE:-16}"
export RL_COLLECT_EPISODES_PER_CYCLE="${RL_COLLECT_EPISODES_PER_CYCLE:-1}"
export RL_LR="${RL_LR:-1e-5}"
export RL_TRAIN_MICROBATCH_SIZE="${RL_TRAIN_MICROBATCH_SIZE:-128}"
export RL_REPLAN_INTERVAL="${RL_REPLAN_INTERVAL:-0}"
export RL_PROMPT_RESET="${RL_PROMPT_RESET:-0}"
export RL_RESUME="${RL_RESUME:-}"
export RL_KEYBOARD_Z_STEP_M="${RL_KEYBOARD_Z_STEP_M:-0.005}"
export RL_KEYBOARD_PENALTY="${RL_KEYBOARD_PENALTY:--1.0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

export INFER_ONCE_CMD="bash '${ACT_ROOT}/rl/run_ppo_brush_real_discrete.sh'"
# ====================================================================

case "${MODE}" in
  dry-run|run|attach|kill) ;;
  *)
    echo "用法: $0 dry-run|run|attach|kill" >&2
    exit 2
    ;;
esac

if [[ "${MODE}" == "dry-run" ]]; then
  export RL_DRY_RUN=1
else
  export RL_DRY_RUN=0
fi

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

echo "=== 真机三相机离散 ACT PPO：infer+reset 同 02_infer_discrete，replay PPO 同 ppo_draw_triangle_discrete_replay ==="
echo "mode=${MODE}  RL_DRY_RUN=${RL_DRY_RUN}"
echo "checkpoint=${BRUSH_CKPT_DIR}/${BRUSH_CKPT_NAME}"
echo "output=${RL_OUTPUT_DIR}"
echo "task=${BRUSH_TASK_NAME}, task_id=${INFER_TASK_ID}"
echo "cameras=${INFER_CAMERA_NAMES}（pool=pool0，paper_aruco=paper）"
echo "decode=${INFER_DISCRETE_DECODE}, temperature=${INFER_DISCRETE_TEMPERATURE}"
echo "USE_QPOS=${USE_QPOS} (0=网络不喂 TCP)"
echo "episode max_timesteps=${INFER_MAX_TIMESTEPS}（约 $(python3 -c "print(round(${INFER_MAX_TIMESTEPS}*${INFER_SLEEP_SEC},1))")s）"
echo "episode_record=${RL_RECORD_WORLD_MODEL}（每个 episode 独立写入 ${RL_EPISODE_RECORD_ROOT}，含三路 MP4）"
echo "PPO: total_episodes=${RL_TOTAL_EPISODES} total_macros=${RL_TOTAL_TIMESTEPS} buffer=${RL_REPLAY_BUFFER_SIZE} warmup_episodes=${RL_REPLAY_WARMUP_EPISODES} logical_batch=${RL_TRAIN_BATCH_SIZE} microbatch=${RL_TRAIN_MICROBATCH_SIZE} train/cycle=${RL_TRAIN_STEPS_PER_CYCLE} collect_episodes/cycle=${RL_COLLECT_EPISODES_PER_CYCLE} lr=${RL_LR}"
echo "replan: RL_REPLAN_INTERVAL=${RL_REPLAN_INTERVAL}（0=新 chunk 一推理完就丢掉旧剩余，按已执行前缀算 A；GAE 在整轮 episode 结束时计算）"
echo "键盘干预：聚焦弹出的 PPO 键盘干预窗口，按住 ↑/w=+Z、↓/s=-Z；每个控制步 ${RL_KEYBOARD_Z_STEP_M}m（默认 5mm），松开即停止接管；干预步不发 policy 动作，reward=${RL_KEYBOARD_PENALTY}（q=急停）"
echo "auto_reset: Z∈[${INFER_RESET_LIFT_Z_MIN_M},${INFER_RESET_LIFT_Z_MAX_M}]m XY≤${INFER_RESET_XY_JITTER_M}m"
echo "prompt_reset=${RL_PROMPT_RESET}（1=每轮结束后 Enter/c/q，与 infer auto_loop 相同）"
echo "infer 窗口约 12 秒后自动开始 PPO 采集+更新"

exec "${LAUNCHER}" "${MODE}"
