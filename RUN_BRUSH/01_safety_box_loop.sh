#!/usr/bin/env bash
# Show Safety Box limits from the center: Y max/min, X max/min, then Z max/min.
set -euo pipefail

MODE="${1:-dry-run}"
INSET_MM="${INSET_MM:-20}"
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-9}"
ROOT="/data/lcx_workspace"
ROS_WS="${ROOT}/ros2_ws"
WORKSPACE="${ROS_WS}/scripts/workspace_limits.json"
LOOP_WAYPOINTS="${ROOT}/act/RUN_BRUSH/workspace_axis_cross.csv"
PYTHON="/usr/bin/python3"

case "${MODE}" in
  dry-run|run) ;;
  *)
    echo "用法: $0 dry-run|run" >&2
    exit 2
    ;;
esac

export ROS_DOMAIN_ID
if [[ -f /opt/ros/jazzy/setup.bash ]]; then
  set +u
  source /opt/ros/jazzy/setup.bash
  set -u
fi
if [[ -f "${ROS_WS}/install/local_setup.bash" ]]; then
  set +u
  source "${ROS_WS}/install/local_setup.bash"
  set -u
fi

cd "${ROS_WS}"

echo "=== Safety Box 中心十字巡检 ==="
echo "顺序: center → Y max/min → center → X max/min → center → Z max/min → center"
echo "mode=${MODE}, inset=${INSET_MM}mm（离边界内缩，z_min 不会贴死下限）"
"${PYTHON}" scripts/workspace_safety.py describe --workspace "${WORKSPACE}"

"${PYTHON}" scripts/workspace_safety.py export-inspection-csv \
  --workspace "${WORKSPACE}" \
  --out "${LOOP_WAYPOINTS}" \
  --inset-mm "${INSET_MM}" \
  --path axis-cross

args=(
  scripts/workspace_safety.py run-inspection
  --workspace "${WORKSPACE}"
  --waypoints "${LOOP_WAYPOINTS}"
  --keep-current-orientation
)
if [[ "${MODE}" == "run" ]]; then
  args+=(--execute)
fi

"${PYTHON}" "${args[@]}"
