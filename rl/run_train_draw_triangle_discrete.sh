#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha_ms

DATASET_DIR="/mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning_act_hdf5"
CKPT_DIR="/data/lcx_workspace/outputs/checkpoint/draw_triangle_discrete"

if [[ ! -f "${DATASET_DIR}/episode_0.hdf5" ]]; then
  cat >&2 <<EOF
ACT-format dataset not found:
  ${DATASET_DIR}/episode_0.hdf5

The raw ManiSkill demo is here:
  /mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning/trajectory.h5

Convert/replay it into ACT episode_*.hdf5 files first, then rerun this script.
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

: "${CUDA_VISIBLE_DEVICES:=2}"
export CUDA_VISIBLE_DEVICES

python3 imitate_episodes.py \
  --task_name draw_triangle_motionplanning \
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
