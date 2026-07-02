#!/usr/bin/env bash
# 准备方案 A / B 训练数据：
#   A: 71 条 0625 + 19 条新 task0 (0629/0701) = 90 条混合
#   B: 仅 task_id=0 = 12 条旧 + 19 条新 = 31 条
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TASK_MAP="${TASK_MAP:-/home/shugen/yanjie/ros2_ws/data_collect/task_map.json}"
BASE_HDF5="${BASE_HDF5:-/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-06-25_task}"
STAGING_ROOT="${STAGING_ROOT:-/media/shugen/LcxDisk/yanjie/act/brush_hdf5/_staging_0629_0701}"
PLAN_A_DIR="${PLAN_A_DIR:-/media/shugen/LcxDisk/yanjie/act/brush_hdf5/merged_plan_a_90}"
PLAN_B_DIR="${PLAN_B_DIR:-/media/shugen/LcxDisk/yanjie/act/brush_hdf5/task0_only_plan_b_31}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate aloha

cd "${ACT_ROOT}"

echo "=== [1/5] 转换 2026-06-29 / 2026-07-01 ==="
mkdir -p "${STAGING_ROOT}"

python3 scripts/convert_brush_data_to_act_hdf5.py \
  --raw_dir /home/shugen/yanjie/ros2_ws/data_collect/2026-06-29 \
  --out_dir "${STAGING_ROOT}/2026-06-29" \
  --task_map "${TASK_MAP}" \
  --overwrite

python3 scripts/convert_brush_data_to_act_hdf5.py \
  --raw_dir /home/shugen/yanjie/ros2_ws/data_collect/2026-07-01 \
  --out_dir "${STAGING_ROOT}/2026-07-01" \
  --task_map "${TASK_MAP}" \
  --overwrite

echo "=== [2/5] 合并方案 A: ${PLAN_A_DIR} ==="
rm -rf "${PLAN_A_DIR}"
mkdir -p "${PLAN_A_DIR}"

idx=0
for f in "${BASE_HDF5}"/episode_*.hdf5; do
  cp "${f}" "${PLAN_A_DIR}/episode_${idx}.hdf5"
  idx=$((idx + 1))
done
for subdir in "${STAGING_ROOT}/2026-06-29" "${STAGING_ROOT}/2026-07-01"; do
  for f in "${subdir}"/episode_*.hdf5; do
    cp "${f}" "${PLAN_A_DIR}/episode_${idx}.hdf5"
    idx=$((idx + 1))
  done
done

python3 - <<PY
import csv, json, shutil
from pathlib import Path

plan_a = Path("${PLAN_A_DIR}")
base = Path("${BASE_HDF5}")
staging = Path("${STAGING_ROOT}")
parts = [base, staging / "2026-06-29", staging / "2026-07-01"]

rows = []
for part in parts:
    report = part / "quality_report.csv"
    if not report.is_file():
        continue
    with report.open() as handle:
        rows.extend(list(csv.DictReader(handle)))

for new_idx, row in enumerate(rows):
    row = dict(row)
    row["episode_id"] = new_idx
    row["hdf5_path"] = str(plan_a / f"episode_{new_idx}.hdf5")
    rows[new_idx] = row

manifest_fields = ["episode_id", "session", "status", "task_id", "hdf5_path", "T"]
quality_fields = [
    "episode_id", "session", "status", "task_id", "T",
    "pool_jpg", "scan_2d_jpg", "paper_aruco_jpg", "tool_pose_rows", "hdf5_path",
]

with (plan_a / "manifest.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=manifest_fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)

with (plan_a / "quality_report.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=quality_fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)

base_meta = json.loads((base / "metadata.json").read_text())
task_ids = sorted({int(r["task_id"]) for r in rows})
metadata = {
    "raw_dir": "merged: 2026-06-25_task + 2026-06-29 + 2026-07-01",
    "out_dir": str(plan_a),
    "num_episodes": len(rows),
    "camera_names": base_meta.get("camera_names", ["pool", "scan_2d", "paper_aruco"]),
    "state_dim": base_meta.get("state_dim", 6),
    "image_shapes": base_meta.get("image_shapes"),
    "task_ids": task_ids,
    "num_tasks": max(task_ids) + 1 if task_ids else 0,
    "action_alignment": base_meta.get("action_alignment"),
    "timestamp_scale": base_meta.get("timestamp_scale", 1e-6),
    "sessions": rows,
    "plan": "A_mixed_all_tasks",
}
(plan_a / "metadata.json").write_text(json.dumps(metadata, indent=2))
print(f"Plan A episodes: {len(rows)}")
PY

echo "=== [3/5] 生成方案 B: ${PLAN_B_DIR} ==="
python3 scripts/build_task_subset_hdf5.py \
  --src_dir "${PLAN_A_DIR}" \
  --out_dir "${PLAN_B_DIR}" \
  --task_ids 0 \
  --overwrite

echo "=== [4/5] 汇总 ==="
python3 - <<PY
import json
from pathlib import Path
for name, path in [
    ("Plan A (mixed)", "${PLAN_A_DIR}"),
    ("Plan B (task0 only)", "${PLAN_B_DIR}"),
]:
    meta = json.loads(Path(path).joinpath("metadata.json").read_text())
    task0 = sum(1 for s in meta["sessions"] if int(s["task_id"]) == 0)
    print(f"{name}: num_episodes={meta['num_episodes']}, task0={task0}, dir={path}")
PY

echo "=== [5/5] 同步 task_map 到外置盘 ==="
mkdir -p /media/shugen/LcxDisk/yanjie/data_collect
cp "${TASK_MAP}" /media/shugen/LcxDisk/yanjie/data_collect/task_map.json

echo ""
echo "完成。训练命令："
echo "  bash scripts/run_train_brush_plan_a.sh"
echo "  bash scripts/run_train_brush_plan_b.sh"
