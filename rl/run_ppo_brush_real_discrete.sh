#!/usr/bin/env bash
# 真机离散 ACT 的 PPO 更新入口（由 RUN_BRUSH/06_rl_real_discrete.sh 在 infer 窗口调用）。
# 观测/动作/reset 与 02_infer_discrete.sh 一致；PPO replay 与 ppo_draw_triangle_discrete_replay.py 一致。
# replan_interval=0：后台推理就绪即切换 chunk，只用已执行前缀算 PPO；GAE 在 episode 结束时计算。
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

CKPT_DIR="${BRUSH_CKPT_DIR:?BRUSH_CKPT_DIR is required}"
CKPT_NAME="${BRUSH_CKPT_NAME:-policy_last.ckpt}"
TASK_NAME="${BRUSH_TASK_NAME:-brush_tool_pose_2026_08_12_dualpool_paper_cmd_delta}"
OUTPUT_DIR="${RL_OUTPUT_DIR:-/data/lcx_workspace/outputs/rl/${SESSION:-ppo_brush_real}/ppo_real}"

CMD=(
  python3 rl/ppo_brush_real_discrete.py
  --ckpt_dir "${CKPT_DIR}"
  --ckpt_name "${CKPT_NAME}"
  --task_name "${TASK_NAME}"
  --output_dir "${OUTPUT_DIR}"
  --device "${INFER_DEVICE:-cuda}"
  --task_id "${INFER_TASK_ID:-0}"
  --chunk_size "${INFER_CHUNK_SIZE:-50}"
  --replan_interval "${RL_REPLAN_INTERVAL:-0}"
  --max_timesteps "${INFER_MAX_TIMESTEPS:-300}"
  --discrete_decode "${INFER_DISCRETE_DECODE:-sample}"
  --discrete_temperature "${INFER_DISCRETE_TEMPERATURE:-1.0}"
  --observation_timeout_sec "${INFER_OBSERVATION_TIMEOUT_SEC:-60}"
  --sleep_sec "${INFER_SLEEP_SEC:-0.18}"
  --target_delta_gain "${INFER_TARGET_DELTA_GAIN:-1}"
  --max_amplified_step_m "${INFER_MAX_AMPLIFIED_STEP:-0.01}"
  --print_action "${INFER_PRINT_ACTION:-delta}"
  --record_targets_csv "${INFER_RECORD_CSV:-/tmp/ppo_brush_real_discrete.csv}"
  --total_episodes "${RL_TOTAL_EPISODES:-12}"
  --total_timesteps "${RL_TOTAL_TIMESTEPS:-3600}"
  --replay_buffer_size "${RL_REPLAY_BUFFER_SIZE:-1200}"
  --replay_warmup_episodes "${RL_REPLAY_WARMUP_EPISODES:-4}"
  --train_batch_size "${RL_TRAIN_BATCH_SIZE:-12}"
  --train_microbatch_size "${RL_TRAIN_MICROBATCH_SIZE:-0}"
  --episode_record_root "${RL_EPISODE_RECORD_ROOT:-/data/lcx_workspace/outputs/rl_data}"
  --train_steps_per_cycle "${RL_TRAIN_STEPS_PER_CYCLE:-4}"
  --collect_episodes_per_cycle "${RL_COLLECT_EPISODES_PER_CYCLE:-1}"
  --learning_rate "${RL_LR:-1e-6}"
  --reset_lift_z_min_m "${INFER_RESET_LIFT_Z_MIN_M:-0.04}"
  --reset_lift_z_max_m "${INFER_RESET_LIFT_Z_MAX_M:-0.06}"
  --reset_xy_jitter_m "${INFER_RESET_XY_JITTER_M:-0.02}"
  --reset_settle_sec "${INFER_RESET_SETTLE_SEC:-2}"
  --keyboard_z_step_m "${RL_KEYBOARD_Z_STEP_M:-0.005}"
  --keyboard_penalty="${RL_KEYBOARD_PENALTY:--1.0}"
  --ros_domain_id "${ROS_DOMAIN_ID:-9}"
)

if [[ -n "${AUTO_WELDING_SETUP:-}" ]]; then
  CMD+=(--auto_welding_setup "${AUTO_WELDING_SETUP}")
fi

if [[ "${USE_QPOS:-0}" == "1" ]]; then
  CMD+=(--use_qpos)
else
  CMD+=(--no_qpos)
fi
if [[ "${RL_DRY_RUN:-0}" == "1" ]]; then
  CMD+=(--dry_run)
fi
if [[ "${RL_RECORD_WORLD_MODEL:-1}" == "1" ]]; then
  CMD+=(--record_world_model)
fi
if [[ "${RL_PROMPT_RESET:-0}" == "1" ]]; then
  CMD+=(--prompt_reset)
fi
if [[ -n "${RL_RESUME:-}" ]]; then
  CMD+=(--resume "${RL_RESUME}")
fi
if [[ "${INFER_KEYBOARD_STOP:-1}" != "1" ]]; then
  CMD+=(--no_keyboard_stop)
fi

CMD+=("$@")
exec "${CMD[@]}"
