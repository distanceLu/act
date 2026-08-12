#!/usr/bin/env bash
# Pack 2026-08-05 sessions into command-delta ACT HDF5.
# action[t] = command_tcp[next pool frame] - actual_tcp[current pool frame]
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

RAW_DIR="${BRUSH_RAW_DIR:-/home/shugen/yanjie/ros2_ws/data_collect}"
OUT_DIR="${BRUSH_HDF5_OUT:-/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-08-05_dualpool_cmd_delta}"
SESSION_START="${SESSION_START:-2026-08-05/14-09-53}"
SESSION_END="${SESSION_END:-2026-08-05/14-40-19}"
EXPECTED_EPISODES="${EXPECTED_EPISODES:-28}"

mkdir -p "${OUT_DIR}"

echo "=== 2026-08-05 command-delta 四相机转 HDF5 ==="
echo "raw=${RAW_DIR}"
echo "out=${OUT_DIR}"
echo "range=${SESSION_START} .. ${SESSION_END}"
echo "action = command_tcp[t+1] - actual_tcp[t]"

python3 scripts/convert_brush_command_delta_to_act_hdf5.py \
  --raw_dir "${RAW_DIR}" \
  --out_dir "${OUT_DIR}" \
  --session_start "${SESSION_START}" \
  --session_end "${SESSION_END}" \
  --cameras pool pool1 scan_2d paper_aruco \
  --overwrite \
  "$@"

episode_count="$(find "${OUT_DIR}" -maxdepth 1 -type f -name 'episode_*.hdf5' | wc -l)"
if [[ "${episode_count}" -ne "${EXPECTED_EPISODES}" ]]; then
  echo "HDF5 数量错误：期望 ${EXPECTED_EPISODES}，实际 ${episode_count}" >&2
  exit 1
fi
echo "=== command-delta HDF5 完成：episodes=${episode_count} ==="
echo "注意: 推理时必须用 target = current_pose + predicted_delta"
