#!/usr/bin/env bash
# Validate or execute one XY lap inside the current Safety Box.
set -euo pipefail

MODE="${1:-dry-run}"
INSET_MM="${INSET_MM:-20}"
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-9}"
ROOT="/home/shugen/yanjie"
ROS_WS="${ROOT}/ros2_ws"
WORKSPACE="${ROS_WS}/scripts/workspace_limits.json"
ALL_WAYPOINTS="${ROOT}/RUN_BRUSH/workspace_inspection_all.csv"
LOOP_WAYPOINTS="${ROOT}/RUN_BRUSH/workspace_xy_loop.csv"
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

echo "=== Safety Box XY 绕行 ==="
echo "mode=${MODE}, inset=${INSET_MM}mm"
"${PYTHON}" scripts/workspace_safety.py describe --workspace "${WORKSPACE}"

"${PYTHON}" scripts/workspace_safety.py export-inspection-csv \
  --workspace "${WORKSPACE}" \
  --out "${ALL_WAYPOINTS}" \
  --inset-mm "${INSET_MM}"

# Keep the four XY corners and append corner 1 again to close the loop.
"${PYTHON}" - "${ALL_WAYPOINTS}" "${LOOP_WAYPOINTS}" <<'PY'
import csv
import sys

source, output = sys.argv[1:3]
wanted = [f"xy_corner_{index}" for index in range(1, 5)]
with open(source, newline="", encoding="utf-8") as handle:
    rows = {row["label"]: row for row in csv.DictReader(handle)}
missing = [label for label in wanted if label not in rows]
if missing:
    raise RuntimeError(f"缺少巡检路点: {missing}")
ordered = [rows[label] for label in wanted]
ordered.append(dict(ordered[0], label="xy_corner_1_close"))
with open(output, "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=["label", "x", "y", "z", "rx", "ry", "rz"])
    writer.writeheader()
    writer.writerows(ordered)
print(f"已生成闭合 XY 路径: {output}")
PY

args=(
  scripts/workspace_safety.py run-inspection
  --workspace "${WORKSPACE}"
  --waypoints "${LOOP_WAYPOINTS}"
)
if [[ "${MODE}" == "run" ]]; then
  args+=(--execute)
fi

"${PYTHON}" "${args[@]}"
