#!/usr/bin/env bash
# Pack 2026-08-03 dual-pool raw sessions into ACT HDF5.
# Range: 2026-08-03/15-22-27 .. 2026-08-03/17-49-49 (26 sessions)
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

RAW_DIR="${BRUSH_RAW_DIR:-/home/shugen/yanjie/ros2_ws/data_collect}"
OUT_DIR="${BRUSH_HDF5_OUT:-/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-08-03_dualpool_task}"
SESSION_START="${SESSION_START:-2026-08-03/15-22-27}"
SESSION_END="${SESSION_END:-2026-08-03/17-49-49}"

mkdir -p "${OUT_DIR}"

echo "=== convert dual-pool HDF5 ==="
echo "raw=${RAW_DIR}"
echo "out=${OUT_DIR}"
echo "range=${SESSION_START} .. ${SESSION_END}"

python3 scripts/convert_brush_data_to_act_hdf5.py \
  --raw_dir "${RAW_DIR}" \
  --out_dir "${OUT_DIR}" \
  --session_start "${SESSION_START}" \
  --session_end "${SESSION_END}" \
  --overwrite \
  "$@"

echo "=== convert done: ${OUT_DIR} ==="
ls -1 "${OUT_DIR}"/episode_*.hdf5 2>/dev/null | wc -l | awk '{print "episodes="$1}'
