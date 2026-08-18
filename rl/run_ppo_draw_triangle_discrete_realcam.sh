#!/usr/bin/env bash
# PPO fine-tuning on DrawTriangleRealCamera-v1 (pool/scan_2d/paper_aruco).
# Requires a trained IL checkpoint from run_train_draw_triangle_discrete_realcam.sh.
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha_ms

CKPT_DIR="${CKPT_DIR:-/media/shugen/LcxDisk/checkpoint/draw_triangle_discrete_realcam}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/lcx_workspace/outputs/rl/draw_triangle_discrete_realcam}"
CKPT_NAME="${CKPT_NAME:-policy_best.ckpt}"

if [[ ! -f "${CKPT_DIR}/${CKPT_NAME}" ]]; then
  echo "IL checkpoint not found: ${CKPT_DIR}/${CKPT_NAME}" >&2
  echo "Run imitation learning first: bash rl/run_train_draw_triangle_discrete_realcam.sh" >&2
  exit 1
fi

: "${CUDA_VISIBLE_DEVICES:=0}"
export CUDA_VISIBLE_DEVICES

python3 rl/ppo_draw_triangle_discrete.py \
  --ckpt-dir "${CKPT_DIR}" \
  --ckpt-name "${CKPT_NAME}" \
  --camera-names pool,scan_2d,paper_aruco \
  --visual-reward-camera paper_aruco \
  --total-timesteps 200000 \
  --num-steps 256 \
  --num-minibatches 128 \
  --update-epochs 4 \
  --learning-rate 1e-6 \
  --output-dir "${OUTPUT_DIR}"
