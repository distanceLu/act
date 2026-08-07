#!/usr/bin/env bash
# Pack the 28 complete 2026-08-05 dual-pool sessions into ACT HDF5.
# Minimal path: reuse convert_brush_data_to_act_hdf5.py (tool_pose -> next_tcp_pose).
# robot_command_state.csv is kept for later command-delta experiments and is not used here.
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

RAW_DIR="${BRUSH_RAW_DIR:-/home/shugen/yanjie/ros2_ws/data_collect}"
OUT_DIR="${BRUSH_HDF5_OUT:-/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-08-05_dualpool_task}"
SESSION_START="${SESSION_START:-2026-08-05/14-09-53}"
SESSION_END="${SESSION_END:-2026-08-05/14-40-19}"
EXPECTED_EPISODES="${EXPECTED_EPISODES:-28}"

mkdir -p "${OUT_DIR}"

echo "=== 2026-08-05 四相机数据转 HDF5 ==="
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

episode_count="$(find "${OUT_DIR}" -maxdepth 1 -type f -name 'episode_*.hdf5' | wc -l)"
if [[ "${episode_count}" -ne "${EXPECTED_EPISODES}" ]]; then
  echo "HDF5 数量错误：期望 ${EXPECTED_EPISODES}，实际 ${episode_count}" >&2
  exit 1
fi
echo "=== HDF5 打包完成：episodes=${episode_count} ==="
