#!/usr/bin/env bash
# Export pool-aligned command-delta CSV for 2026-08-05 sessions.
set -euo pipefail
cd "$(dirname "$0")/.."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

python3 scripts/export_brush_command_delta_csv.py \
  --raw_dir "${BRUSH_RAW_DIR:-/home/shugen/yanjie/ros2_ws/data_collect}" \
  --session_start "${SESSION_START:-2026-08-05/14-09-53}" \
  --session_end "${SESSION_END:-2026-08-05/14-40-19}" \
  --also_copy_to "${DELTA_CSV_OUT:-/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-08-05_dualpool_cmd_delta/delta_csv}" \
  "$@"
