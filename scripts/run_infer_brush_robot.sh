#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

if [ -f "/home/shugen/yanjie/ros2_ws/install/setup.bash" ]; then
  set +u
  source "/home/shugen/yanjie/ros2_ws/install/setup.bash"
  set -u
fi

python3 scripts/infer_brush_robot.py \
  --task_name brush_tool_pose_2026_06_15 \
  --ckpt_dir scripts/models/brush_policy \
  --policy_class ACT \
  --kl_weight 10 \
  --chunk_size 30 \
  --hidden_dim 512 \
  --dim_feedforward 3200 \
  --max_timesteps 200 \
  "$@"
