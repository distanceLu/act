#!/usr/bin/env bash
# 真机离散 ACT 强化学习（PPO）一键脚本。
# - infer / reset：复用 02_infer_discrete.sh 的 ZMQ 推理与 infer-reset
# - PPO pipeline / loss：复用 rl/ppo_draw_triangle_discrete_replay.py
# - reward：episode 结束后调用 trajectory_rec，按 coverage/overflow 增量回填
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
export BRUSH_CKPT_DIR="${BRUSH_CKPT_DIR:-/data/lcx_workspace/outputs/checkpoint/brush_policy_3cam_2026-08-19_20_cmd_delta_discrete_sft_20260821_095857/}"
export BRUSH_CKPT_NAME="${BRUSH_CKPT_NAME:-policy_best.ckpt}"
export BRUSH_TASK_NAME="brush_tool_pose_2026_08_12_dualpool_paper_cmd_delta"
export INFER_TASK_ID="0"
export INFER_ACTION_TYPE="discrete"

export INFER_CAMERA_NAMES="pool pool1 paper_aruco"
export INFER_CHUNK_SIZE="50"
export INFER_MAX_TIMESTEPS="300"
export INFER_SLEEP_SEC="0.05"
export INFER_DEVICE="cuda"

export INFER_DISCRETE_DECODE="sample"
export INFER_DISCRETE_TEMPERATURE="1.0"
export INFER_TARGET_DELTA_GAIN="1"
export INFER_MAX_AMPLIFIED_STEP="0.05"
export INFER_OBSERVATION_TIMEOUT_SEC="60"
export USE_QPOS="${USE_QPOS:-0}"

export SAFETY_MAX_STEP_M="0.25"
# 与 02_infer_discrete.sh 一致，默认使用已激活的平面安全区。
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
# trajectory_rec 已在同一裁剪下的 1920x1080 图像验证；策略端仍会 resize 到 320x256。
export PAPER_OUTPUT_WIDTH="${PAPER_OUTPUT_WIDTH:-1920}"
export PAPER_OUTPUT_HEIGHT="${PAPER_OUTPUT_HEIGHT:-1080}"
# PPO 自己按 episode 录三路帧/CSV/MP4；关闭 bridge 的跨 episode 混合录制。
export INFER_RECORD_IMAGES="0"
export INFER_RECORD_ROOT="${INFER_RECORD_ROOT:-/data/lcx_workspace/outputs/rl_data}"
export RL_EPISODE_RECORD_ROOT="${RL_EPISODE_RECORD_ROOT:-${INFER_RECORD_ROOT}}"
export INFER_RECORD_SESSION_SUFFIX="${INFER_RECORD_SESSION_SUFFIX:-}"
export INFER_RECORD_CSV="/tmp/ppo_brush_real_discrete.csv"

export INFER_AUTO_START="1"
export INFER_AUTO_LOOP="0"
export INFER_PRINT_ACTION="delta"
export INFER_RESET_LIFT_Z_MIN_M="${INFER_RESET_LIFT_Z_MIN_M:-0.00}"
export INFER_RESET_LIFT_Z_MAX_M="${INFER_RESET_LIFT_Z_MAX_M:-0.00}"
export INFER_RESET_XY_JITTER_M="${INFER_RESET_XY_JITTER_M:-0.0}"
export INFER_RESET_SETTLE_SEC="${INFER_RESET_SETTLE_SEC:-2}"
export INFER_KEYBOARD_STOP="1"

# ======================== PPO 超参（真机规模，可改） ========================
# 不要默认写到 BRUSH_CKPT_DIR/ppo_real：那是 yanjie 的 checkpoint 树，当前用户通常无写权限。
export RL_OUTPUT_DIR="${RL_OUTPUT_DIR:-/data/lcx_workspace/outputs/rl/${SESSION}/ppo_real}"
# 视觉评分必须保留每个内部动作后的原始 paper_aruco 帧。
export RL_RECORD_WORLD_MODEL="1"
export RL_VISUAL_REWARD="1"
export RL_VISUAL_REWARD_ROI="${RL_VISUAL_REWARD_ROI:-250,180,1400,300}"
export RL_VISUAL_REFERENCE_FRAME="${RL_VISUAL_REFERENCE_FRAME:-1}"
export RL_VISUAL_MEDIAN_WINDOW="${RL_VISUAL_MEDIAN_WINDOW:-5}"
export RL_VISUAL_SEARCH_SAMPLES="${RL_VISUAL_SEARCH_SAMPLES:-12}"
# 与 ppo_draw_triangle_discrete.py 一致：score=coverage-coef*overflow，reward=Δscore。
export RL_VISUAL_OVERFLOW_COEF="${RL_VISUAL_OVERFLOW_COEF:-0.3}"
export RL_VISUAL_LATERAL_TOLERANCE_RATIO="${RL_VISUAL_LATERAL_TOLERANCE_RATIO:-0.5}"
export RL_VISUAL_CONTACT_RADIUS_RATIO="${RL_VISUAL_CONTACT_RADIUS_RATIO:-0.5}"
export RL_VISUAL_MAX_CONNECT_GAP_FRAMES="${RL_VISUAL_MAX_CONNECT_GAP_FRAMES:-3}"
# 二维 overflow：累计新增黑墨中位于 target pill 外的像素 / target pill 面积。
export RL_VISUAL_INK_MIN_DARKENING="${RL_VISUAL_INK_MIN_DARKENING:-35}"
export RL_VISUAL_INK_MAX_GRAY="${RL_VISUAL_INK_MAX_GRAY:-55}"
export RL_VISUAL_INK_PERSISTENCE_FRAMES="${RL_VISUAL_INK_PERSISTENCE_FRAMES:-2}"
export RL_VISUAL_OVERFLOW_MARGIN_RATIO="${RL_VISUAL_OVERFLOW_MARGIN_RATIO:-1.0}"
export RL_VISUAL_BRUSH_EXCLUSION_RADIUS_RATIO="${RL_VISUAL_BRUSH_EXCLUSION_RADIUS_RATIO:-2.0}"
export RL_VISUAL_TEMPLATE_REPORT="${RL_VISUAL_TEMPLATE_REPORT:-}"
# 每 300 内部步始终是一个 PPO episode 并计算 GAE；c/d 仅控制物理任务是否延续。
export RL_TOTAL_EPISODES="${RL_TOTAL_EPISODES:-30}"
export RL_TOTAL_TIMESTEPS="${RL_TOTAL_TIMESTEPS:-3600}"
export RL_REPLAY_BUFFER_SIZE="${RL_REPLAY_BUFFER_SIZE:-1200}"
export RL_REPLAY_WARMUP_EPISODES="${RL_REPLAY_WARMUP_EPISODES:-4}"
export RL_TRAIN_BATCH_SIZE="${RL_TRAIN_BATCH_SIZE:-16}"
export RL_TRAIN_STEPS_PER_CYCLE="${RL_TRAIN_STEPS_PER_CYCLE:-16}"
export RL_COLLECT_EPISODES_PER_CYCLE="${RL_COLLECT_EPISODES_PER_CYCLE:-1}"
export RL_LR="${RL_LR:-1e-5}"
export RL_TRAIN_MICROBATCH_SIZE="${RL_TRAIN_MICROBATCH_SIZE:-8}"
# 与 02 一致，完整执行 checkpoint 的 ACT chunk 后再推理；0 才启用自适应抢跑重规划。
export RL_REPLAN_INTERVAL="${RL_REPLAN_INTERVAL:-5}"
export RL_PROMPT_RESET="${RL_PROMPT_RESET:-0}"
export RL_TASK_BOUNDARY_PROMPT="${RL_TASK_BOUNDARY_PROMPT:-1}"
export RL_RESUME="${RL_RESUME:-}"
export RL_KEYBOARD_Z_STEP_M="0"
export RL_KEYBOARD_PENALTY="${RL_KEYBOARD_PENALTY:--1.0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# 参数既通过环境传递，也显式追加，避免 tmux 启动链遗漏后静默退回自动 reset。
export INFER_ONCE_CMD="bash '${ACT_ROOT}/rl/run_ppo_brush_real_discrete.sh' --task_boundary_prompt"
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
echo "PPO episode=${INFER_MAX_TIMESTEPS} 内部步（约 $(python3 -c "print(round(${INFER_MAX_TIMESTEPS}*${INFER_SLEEP_SEC},1))")s），每轮独立GAE；结束后阻塞等待输入c或者d"
echo "episode_record=${RL_RECORD_WORLD_MODEL}（每 ${INFER_MAX_TIMESTEPS} 步新建 ${RL_EPISODE_RECORD_ROOT} 下的独立目录并生成三路 MP4；c 仅延续视觉累计状态）"
echo "paper_reward_frame=${PAPER_OUTPUT_WIDTH}x${PAPER_OUTPUT_HEIGHT}（策略输入仍 resize 为 320x256）"
echo "visual_reward=trajectory_rec ROI=${RL_VISUAL_REWARD_ROI} formula=Δ(coverage-${RL_VISUAL_OVERFLOW_COEF}*overflow) overflow=target_pill外墨迹像素/target_pill面积"
echo "ink: darkening>${RL_VISUAL_INK_MIN_DARKENING} gray<${RL_VISUAL_INK_MAX_GRAY} persistence=${RL_VISUAL_INK_PERSISTENCE_FRAMES} margin=${RL_VISUAL_OVERFLOW_MARGIN_RATIO}*trace_width brush_exclusion=${RL_VISUAL_BRUSH_EXCLUSION_RADIUS_RATIO}*trace_width"
echo "PPO: total_episodes=${RL_TOTAL_EPISODES} total_macros=${RL_TOTAL_TIMESTEPS} buffer=${RL_REPLAY_BUFFER_SIZE} warmup_episodes=${RL_REPLAY_WARMUP_EPISODES} logical_batch=${RL_TRAIN_BATCH_SIZE} microbatch=${RL_TRAIN_MICROBATCH_SIZE} train/cycle=${RL_TRAIN_STEPS_PER_CYCLE} collect_episodes/cycle=${RL_COLLECT_EPISODES_PER_CYCLE} lr=${RL_LR}"
echo "replan: RL_REPLAN_INTERVAL=${RL_REPLAN_INTERVAL}（${INFER_CHUNK_SIZE}=与 02 一致完整执行 chunk；0=新 chunk 就绪即丢弃旧剩余）"
echo "人工方向键 reward/接管已关闭；视觉 reward 不变；INFER_KEYBOARD_STOP=${INFER_KEYBOARD_STOP}（infer 窗口 q 急停）。"
echo "initial_reset_only: Z∈[${INFER_RESET_LIFT_Z_MIN_M},${INFER_RESET_LIFT_Z_MAX_M}]m XY≤${INFER_RESET_XY_JITTER_M}m；c/d 均保持当前末端位姿"
echo "task_boundary_prompt=${RL_TASK_BOUNDARY_PROMPT}（c=同任务续写；d=新任务但保持当前末端位姿）"
echo "legacy prompt_reset=${RL_PROMPT_RESET}（task_boundary_prompt=1 时必须保持 0）"
echo "infer 窗口约 12 秒后自动开始 PPO 采集+更新"

exec "${LAUNCHER}" "${MODE}"
