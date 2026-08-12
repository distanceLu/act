#!/usr/bin/env bash
# Pack dualpool+paper (NO scan_2d) sessions into command-delta ACT HDF5.
# RAW default: /data/yanjie/data_collect
# action[t] = command_tcp[next pool frame] - actual_tcp[current pool frame]
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

RAW_DIR="${BRUSH_RAW_DIR:-/data/yanjie/data_collect}"
OUT_DIR="${BRUSH_HDF5_OUT:-/data/yanjie/act/brush_hdf5/2026-08-12_dualpool_paper_cmd_delta}"
SESSION_START="${SESSION_START:-2026-08-05/00-00-00}"
SESSION_END="${SESSION_END:-2099-12-31/23-59-59}"
# 若设置 EXPECTED_EPISODES，则校验数量；默认不强制（便于边采边转）
EXPECTED_EPISODES="${EXPECTED_EPISODES:-}"

mkdir -p "${OUT_DIR}"

echo "=== dualpool+paper command-delta 三相机转 HDF5（无 scan_2d）==="
echo "raw=${RAW_DIR}"
echo "out=${OUT_DIR}"
echo "range=${SESSION_START} .. ${SESSION_END}"
echo "cameras=pool pool1 paper_aruco"
echo "action = command_tcp[t+1] - actual_tcp[t]"

python3 scripts/convert_brush_command_delta_to_act_hdf5.py \
  --raw_dir "${RAW_DIR}" \
  --out_dir "${OUT_DIR}" \
  --session_start "${SESSION_START}" \
  --session_end "${SESSION_END}" \
  --cameras pool pool1 paper_aruco \
  --overwrite \
  "$@"

episode_count="$(find "${OUT_DIR}" -maxdepth 1 -type f -name 'episode_*.hdf5' | wc -l)"
if [[ -n "${EXPECTED_EPISODES}" && "${episode_count}" -ne "${EXPECTED_EPISODES}" ]]; then
  echo "HDF5 数量错误：期望 ${EXPECTED_EPISODES}，实际 ${episode_count}" >&2
  exit 1
fi
echo "=== command-delta HDF5 完成：episodes=${episode_count} ==="
echo "task 名: brush_tool_pose_2026_08_12_dualpool_paper_cmd_delta"
echo "注意: 推理时必须用 target = current_pose + predicted_delta"
