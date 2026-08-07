#!/usr/bin/env bash
# Pack the 10 complete 2026-08-04 dual-pool sessions into ACT HDF5.
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

RAW_DIR="${BRUSH_RAW_DIR:-/home/shugen/yanjie/ros2_ws/data_collect}"
OUT_DIR="${BRUSH_HDF5_OUT:-/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-08-04_dualpool_task}"
SESSION_START="${SESSION_START:-2026-08-04/15-28-14}"
SESSION_END="${SESSION_END:-2026-08-04/15-52-41}"

mkdir -p "${OUT_DIR}"

echo "=== 2026-08-04 四相机数据转 HDF5 ==="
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
if [[ "${episode_count}" -ne 10 ]]; then
  echo "HDF5 数量错误：期望 10，实际 ${episode_count}" >&2
  exit 1
fi
echo "=== HDF5 打包完成：episodes=${episode_count} ==="
