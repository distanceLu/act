#!/usr/bin/env bash
# Discrete ACT imitation learning on DrawTriangleRealCamera-v1 (pool/scan_2d/paper_aruco).
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha_ms

DATASET_DIR="${DATASET_DIR:-/media/shugen/LcxDisk/yanjie/act/draw_triangle_hdf5_realcam}"
CKPT_DIR="${CKPT_DIR:-/data/lcx_workspace/outputs/checkpoint/draw_triangle_discrete_realcam}"

if [[ ! -f "${DATASET_DIR}/episode_0.hdf5" ]]; then
  echo "Dataset not found: ${DATASET_DIR}/episode_0.hdf5" >&2
  echo "Run convert first:" >&2
  echo "  python3 rl/convert_draw_triangle_trajectory_to_act_hdf5.py \\" >&2
  echo "    --raw-dir /media/shugen/LcxDisk/yanjie/act/draw_triangle_raw/DrawTriangle-v1/motionplanning \\" >&2
  echo "    --out-dir ${DATASET_DIR} \\" >&2
  echo "    --camera-names pool,scan_2d,paper_aruco --camera-height 256 --overwrite" >&2
  exit 1
fi

NUM_EPISODES="$(python3 - <<PY
from pathlib import Path
d = Path("${DATASET_DIR}")
count = 0
while (d / f"episode_{count}.hdf5").exists():
    count += 1
print(count)
PY
)"
echo "Detected ${NUM_EPISODES} episodes in ${DATASET_DIR}"

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

python3 imitate_episodes.py \
  --task_name draw_triangle_motionplanning_realcam \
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
