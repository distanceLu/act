#!/usr/bin/env python3
"""从已有 HDF5 数据集中筛选指定 task_id，重编号 episode 并写 metadata。"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import h5py


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter ACT HDF5 dataset by task_id")
    parser.add_argument("--src_dir", required=True, help="源 HDF5 目录（含 episode_*.hdf5）")
    parser.add_argument("--out_dir", required=True, help="输出目录")
    parser.add_argument("--task_ids", default="0", help="保留的 task_id，逗号分隔，如 0 或 0,1")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_rows(src_dir: Path) -> list[dict]:
    report = src_dir / "quality_report.csv"
    if not report.is_file():
        return []
    with report.open() as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    args = parse_args()
    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    keep_ids = {int(x.strip()) for x in args.task_ids.split(",") if x.strip()}

    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_dir} 已存在，请加 --overwrite")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_rows = {int(row["episode_id"]): row for row in load_rows(src_dir)}
    selected = []
    for src_path in sorted(src_dir.glob("episode_*.hdf5")):
        src_idx = int(src_path.stem.split("_")[1])
        with h5py.File(src_path, "r") as handle:
            task_id = int(handle.attrs.get("task_id", 0))
        if task_id not in keep_ids:
            continue
        dst_idx = len(selected)
        dst_path = out_dir / f"episode_{dst_idx}.hdf5"
        shutil.copy2(src_path, dst_path)
        row = dict(src_rows.get(src_idx, {}))
        row.update(
            {
                "episode_id": dst_idx,
                "task_id": task_id,
                "hdf5_path": str(dst_path),
                "status": row.get("status", "success"),
            }
        )
        selected.append(row)

    if not selected:
        raise RuntimeError(f"未找到 task_ids={sorted(keep_ids)} 的 episode")

    manifest_fields = ["episode_id", "session", "status", "task_id", "hdf5_path", "T"]
    quality_fields = [
        "episode_id",
        "session",
        "status",
        "task_id",
        "T",
        "pool_jpg",
        "scan_2d_jpg",
        "paper_aruco_jpg",
        "tool_pose_rows",
        "hdf5_path",
    ]

    with (out_dir / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)

    with (out_dir / "quality_report.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=quality_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)

    src_meta_path = src_dir / "metadata.json"
    src_meta = json.loads(src_meta_path.read_text()) if src_meta_path.is_file() else {}
    task_ids = sorted({int(row["task_id"]) for row in selected})
    metadata = {
        "src_dir": str(src_dir),
        "out_dir": str(out_dir),
        "filter_task_ids": sorted(keep_ids),
        "num_episodes": len(selected),
        "camera_names": src_meta.get("camera_names", ["pool", "scan_2d", "paper_aruco"]),
        "state_dim": src_meta.get("state_dim", 6),
        "image_shapes": src_meta.get(
            "image_shapes",
            {
                "pool": [256, 320, 3],
                "scan_2d": [256, 320, 3],
                "paper_aruco": [256, 320, 3],
            },
        ),
        "task_ids": task_ids,
        "num_tasks": (max(task_ids) + 1) if task_ids else 0,
        "action_alignment": src_meta.get(
            "action_alignment", "action[t] = qpos[min(t + 1, T - 1)]"
        ),
        "timestamp_scale": src_meta.get("timestamp_scale", 1e-6),
        "sessions": selected,
    }
    with (out_dir / "metadata.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"Filtered {len(selected)} episodes (task_ids={sorted(keep_ids)}) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
