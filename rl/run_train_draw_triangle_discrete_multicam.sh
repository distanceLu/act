#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha_ms

CAMERA_NAMES="${CAMERA_NAMES:-base_camera,left_camera,right_camera}"
DATASET_DIR="${DATASET_DIR:-/mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning_act_hdf5_multicam}"
CKPT_DIR="${CKPT_DIR:-/data/lcx_workspace/outputs/checkpoint/draw_triangle_discrete_multicam}"

if [[ ! -f "${DATASET_DIR}/episode_0.hdf5" ]]; then
  cat >&2 <<EOF
Multi-camera ACT-format dataset not found:
  ${DATASET_DIR}/episode_0.hdf5

Create it first, for example:
  python3 rl/convert_draw_triangle_trajectory_to_act_hdf5.py \
    --out-dir ${DATASET_DIR} \
    --camera-names ${CAMERA_NAMES} \
    --overwrite
EOF
  exit 1
fi

NUM_EPISODES="$(python3 - <<PY
from pathlib import Path
dataset_dir = Path("${DATASET_DIR}")
count = 0
while (dataset_dir / f"episode_{count}.hdf5").exists():
    count += 1
print(count)
PY
)"
echo "Detected ${NUM_EPISODES} contiguous ACT episodes in ${DATASET_DIR}"
echo "Using cameras: ${CAMERA_NAMES}"

: "${CUDA_VISIBLE_DEVICES:=2}"
export CUDA_VISIBLE_DEVICES

python3 imitate_episodes.py \
  --task_name draw_triangle_motionplanning_multicam \
  --ckpt_dir "${CKPT_DIR}" \
  --policy_class ACT \
  --action_type discrete \
  --num_action_bins 256 \
  --action_bin_min -3.0 \
  --action_bin_max 3.0 \
  --kl_weight 10 \
  --chunk_size 100 \
  --hidden_dim 512 \
  --batch_size 16 \
  --dim_feedforward 3200 \
  --num_epochs 2000 \
  --save_every 500 \
  --lr 1e-5 \
  --seed 0
