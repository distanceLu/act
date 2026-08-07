#!/usr/bin/env bash
# One-click tmux pipeline: 2026-08-05 raw data -> HDF5 -> discrete ACT training.
set -euo pipefail

MODE="${1:-all}"
SESSION="${SESSION:-brush_pack_train_20260805}"
ROOT="/home/shugen/yanjie"
CONVERT="${ROOT}/act/scripts/convert_brush_2026_08_05_dualpool.sh"
TRAIN="${ROOT}/act/rl/run_train_brush_discrete_2026_08_05_dualpool_b1.sh"

case "${MODE}" in
  all)
    pipeline="cd ${ROOT}/act && bash ${CONVERT} && bash ${TRAIN}"
    ;;
  convert)
    pipeline="cd ${ROOT}/act && bash ${CONVERT}"
    ;;
  train)
    pipeline="cd ${ROOT}/act && bash ${TRAIN}"
    ;;
  status)
    if ! tmux has-session -t "${SESSION}" 2>/dev/null; then
      echo "会话不存在：${SESSION}"
      exit 1
    fi
    exec tmux capture-pane -t "${SESSION}:pipeline" -p -S -80
    ;;
  attach)
    exec tmux attach -t "${SESSION}"
    ;;
  kill)
    exec tmux kill-session -t "${SESSION}"
    ;;
  *)
    echo "用法: $0 all|convert|train|status|attach|kill" >&2
    exit 2
    ;;
esac

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "tmux 会话已存在：${SESSION}" >&2
  echo "查看：$0 status" >&2
  echo "进入：$0 attach" >&2
  exit 1
fi

pipeline="${pipeline}; rc=\$?; echo; echo PIPELINE_EXIT=\${rc}; if [[ \${rc} -eq 0 ]]; then echo '流水线完成'; else echo '流水线失败，请查看上方错误'; fi; exec bash"
printf -v quoted_pipeline '%q' "${pipeline}"

tmux new-session -d -s "${SESSION}" -n pipeline "bash -lc ${quoted_pipeline}"
tmux set-option -t "${SESSION}" history-limit 100000 >/dev/null

echo "已启动 tmux 流水线：${SESSION}"
echo "模式：${MODE}"
echo "查看进度：$0 status"
echo "进入会话：$0 attach"
