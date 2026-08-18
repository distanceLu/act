#!/usr/bin/env bash
# Pack dualpool+paper (NO scan_2d) sessions into command-delta ACT HDF5.
# RAW default: /data/yanjie/data_collect
# action[t] = command_tcp[next pool frame] - actual_tcp[current pool frame]
#
# 用法:
#   ./convert_brush_dualpool_paper_cmd_delta.sh              # 默认 overwrite 整库重转
#   ./convert_brush_dualpool_paper_cmd_delta.sh overwrite
#   ./convert_brush_dualpool_paper_cmd_delta.sh append       # 追加新 session，不覆盖已有 episode
#   CONVERT_MODE=append SESSION_START=2026-08-13/00-00-00 ./convert_brush_dualpool_paper_cmd_delta.sh
set -euo pipefail

cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

RAW_DIR="${BRUSH_RAW_DIR:-/data/yanjie/data_collect}"
OUT_DIR="${BRUSH_HDF5_OUT:-/data/lcx_workspace/outputs/hdf5/2026-08-12_dualpool_paper_cmd_delta}"
SESSION_START="${SESSION_START:-2026-08-13/00-00-00}"
SESSION_END="${SESSION_END:-2099-12-31/23-59-59}"
# 若设置 EXPECTED_EPISODES，则校验数量；默认不强制（便于边采边转）
EXPECTED_EPISODES="${EXPECTED_EPISODES:-}"

MODE="${CONVERT_MODE:-overwrite}"
if [[ "${1:-}" == "append" || "${1:-}" == "overwrite" ]]; then
  MODE="$1"
  shift
fi

case "${MODE}" in
  overwrite)
    MODE_FLAG=(--overwrite)
    ;;
  append)
    MODE_FLAG=(--append)
    ;;
  *)
    echo "用法: $0 [overwrite|append] [额外传给 python 的参数...]" >&2
    echo "或: CONVERT_MODE=append $0" >&2
    exit 2
    ;;
esac

mkdir -p "${OUT_DIR}"

echo "=== dualpool+paper command-delta 三相机转 HDF5（无 scan_2d）==="
echo "mode=${MODE}"
echo "raw=${RAW_DIR}"
echo "out=${OUT_DIR}"
echo "range=${SESSION_START} .. ${SESSION_END}"
echo "cameras=pool pool1 paper_aruco"
echo "action = command_tcp[t+1] - actual_tcp[t]"
if [[ "${MODE}" == "append" ]]; then
  echo "append: 跳过已在 dataset 中的 session，新 episode 从 max_id+1 接着写"
fi

python3 scripts/convert_brush_command_delta_to_act_hdf5.py \
  --raw_dir "${RAW_DIR}" \
  --out_dir "${OUT_DIR}" \
  --session_start "${SESSION_START}" \
  --session_end "${SESSION_END}" \
  --cameras pool pool1 paper_aruco \
  "${MODE_FLAG[@]}" \
  "$@"

episode_count="$(find "${OUT_DIR}" -maxdepth 1 -type f -name 'episode_*.hdf5' | wc -l)"
if [[ -n "${EXPECTED_EPISODES}" && "${episode_count}" -ne "${EXPECTED_EPISODES}" ]]; then
  echo "HDF5 数量错误：期望 ${EXPECTED_EPISODES}，实际 ${episode_count}" >&2
  exit 1
fi
echo "=== command-delta HDF5 完成：mode=${MODE} episodes=${episode_count} ==="
echo "task 名: brush_tool_pose_2026_08_12_dualpool_paper_cmd_delta"
echo "注意: 推理时必须用 target = current_pose + predicted_delta"
