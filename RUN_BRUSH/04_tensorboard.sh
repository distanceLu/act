#!/usr/bin/env bash
# Open TensorBoard for the current 2026-08-03 discrete ACT training.
set -euo pipefail

CKPT_DIR="${BRUSH_CKPT_DIR:-/media/shugen/LcxDisk/checkpoint/brush_policy_4cam_2026_08_03_dualpool_discrete_b1}"
PORT="${TENSORBOARD_PORT:-6006}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha_ms

echo "TensorBoard: http://127.0.0.1:${PORT}"
exec tensorboard --logdir "${CKPT_DIR}/tensorboard" --port "${PORT}"
