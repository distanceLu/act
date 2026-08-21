#!/usr/bin/env bash
# Collect fixed table/wall planes from /tool_pos. This script never commands motion.
set -euo pipefail

ACTION="${1:-}"
PASSTHROUGH="0"
CONTACT_MODE=""
if [[ "${ACTION}" == "tcp" || "${ACTION}" == "tool-offset" ]]; then
  CONTACT_MODE="${ACTION}"
  shift
elif [[ "${ACTION}" == "repair" || "${ACTION}" == "exclude" || "${ACTION}" == "analyze" || "${ACTION}" == "activate" || "${ACTION}" == "self-test" ]]; then
  PASSTHROUGH="1"
else
  echo "用法:" >&2
  echo "  $0 tcp [额外参数]" >&2
  echo "  $0 tool-offset --contact-offset-m X Y Z [额外参数]" >&2
  echo "  $0 repair|exclude|analyze|activate [对应参数]" >&2
  echo "" >&2
  echo "tcp: 接触尖端就是控制器当前活动 TCP（推荐）。" >&2
  echo "tool-offset: 接触点不在 TCP 原点，XYZ 是 TCP 到接触点的工具坐标偏置，单位 m。" >&2
  exit 2
fi

ROOT="/data/lcx_workspace"
ROS_WS="${ROOT}/ros2_ws"
AUTO_WELDING_SETUP="${AUTO_WELDING_SETUP:-/home/shugen/Documents/auto_welding/install/local_setup.bash}"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${ROOT}/act/RUN_BRUSH/workspace_plane_capture/${STAMP}"
PYTHON="/usr/bin/python3"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-9}"

if [[ -f /opt/ros/jazzy/setup.bash ]]; then
  set +u
  source /opt/ros/jazzy/setup.bash
  set -u
fi
if [[ -f "${AUTO_WELDING_SETUP}" ]]; then
  set +u
  source "${AUTO_WELDING_SETUP}"
  set -u
else
  echo "错误：找不到提供 common_interface 的环境文件: ${AUTO_WELDING_SETUP}" >&2
  exit 1
fi
if [[ -f "${ROS_WS}/install/local_setup.bash" ]]; then
  set +u
  source "${ROS_WS}/install/local_setup.bash"
  set -u
fi

cd "${ROS_WS}"
if [[ "${PASSTHROUGH}" == "1" ]]; then
  exec "${PYTHON}" scripts/collect_workspace_planes.py "$@"
fi
echo "输出目录: ${OUT_DIR}"
echo "注意：采集器只读 /tool_pos，不会主动移动机械臂。"
"${PYTHON}" scripts/collect_workspace_planes.py collect \
  --contact-mode "${CONTACT_MODE}" \
  --out-dir "${OUT_DIR}" \
  "$@"
