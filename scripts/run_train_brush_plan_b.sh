#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

export BRUSH_HDF5_DATA_DIR="${BRUSH_HDF5_DATA_DIR:-/media/shugen/LcxDisk/yanjie/act/brush_hdf5/task0_only_plan_b_31}"
export BRUSH_CKPT_DIR="${BRUSH_CKPT_DIR:-/data/lcx_workspace/outputs/checkpoint/brush_policy_3cam_plan_b_task0_31_v2}"
export BRUSH_NUM_EPISODES="${BRUSH_NUM_EPISODES:-31}"

mkdir -p "${BRUSH_CKPT_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/brush_train_defaults.sh"

python3 - <<PY
from pathlib import Path
import re
path = Path("constants.py")
text = path.read_text()
text = re.sub(
    r"BRUSH_HDF5_DATA_DIR = '[^']*'",
    f"BRUSH_HDF5_DATA_DIR = '{Path('${BRUSH_HDF5_DATA_DIR}').as_posix()}'",
    text,
    count=1,
)
text = re.sub(
    r"'num_episodes': \\d+",
    f"'num_episodes': ${BRUSH_NUM_EPISODES}",
    text,
    count=1,
)
path.write_text(text)
print(f"constants.py -> dataset={Path('${BRUSH_HDF5_DATA_DIR}').as_posix()}, num_episodes=${BRUSH_NUM_EPISODES}")
PY

echo "Plan B 训练: dataset=${BRUSH_HDF5_DATA_DIR}, ckpt=${BRUSH_CKPT_DIR}"
echo "  chunk=${BRUSH_CHUNK_SIZE} kl=${BRUSH_KL_WEIGHT} batch=${BRUSH_BATCH_SIZE} lr=${BRUSH_LR} epochs=${BRUSH_NUM_EPOCHS}"
CUDA_VISIBLE_DEVICES=0 python3 imitate_episodes.py \
  --task_name brush_tool_pose_2026_06_15 \
  --ckpt_dir "${BRUSH_CKPT_DIR}" \
  --policy_class ACT \
  --kl_weight "${BRUSH_KL_WEIGHT}" \
  --chunk_size "${BRUSH_CHUNK_SIZE}" \
  --hidden_dim "${BRUSH_HIDDEN_DIM}" \
  --batch_size "${BRUSH_BATCH_SIZE}" \
  --dim_feedforward "${BRUSH_DIM_FEEDFORWARD}" \
  --num_epochs "${BRUSH_NUM_EPOCHS}" \
  --save_every "${BRUSH_SAVE_EVERY}" \
  --num_tasks "${BRUSH_NUM_TASKS}" \
  --lr "${BRUSH_LR}" \
  --seed 0
