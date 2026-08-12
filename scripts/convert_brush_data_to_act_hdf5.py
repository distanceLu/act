"""
python3 scripts/convert_brush_data_to_act_hdf5.py \
    --overwrite \
    --raw_dir /mnt/data/lcx/data/brush/data_collect/2026-06-15/ \
    --out_dir /mnt/data/lcx/data/brush/hdf5/2026-06-15/ 
"""

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from constants import BRUSH_HDF5_DATA_DIR, BRUSH_RAW_DATA_DIR


CSV_HEADER = ["timestamp", "x", "y", "z", "rx", "ry", "rz"]
CAMERA_CONFIGS = {
    "pool": {
        "raw_dir": "camera_pool",
        "size": (320, 256),  # width, height
    },
    "pool1": {
        "raw_dir": "camera_pool1",
        "size": (320, 256),  # second melt-pool camera
    },
    "scan_2d": {
        "raw_dir": "camera_3d_2d",
        "size": (320, 256),  # width, height; must match pool for the current ACT image tensor
    },
    "paper_aruco": {
        "raw_dir": "camera_paper_aruco",
        "size": (320, 256),
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description="Convert brush TCP pose data to ACT HDF5.")
    parser.add_argument("--raw_dir", default=BRUSH_RAW_DATA_DIR, help="Local raw data dir, e.g. .../data_collect/2026-06-15")
    parser.add_argument("--out_dir", default=BRUSH_HDF5_DATA_DIR, help="Output ACT HDF5 dataset dir")
    parser.add_argument("--max_sessions", type=int, default=None, help="Convert only the first N sessions")
    parser.add_argument(
        "--task_map",
        default=None,
        help="JSON file mapping session name (e.g. '2026-06-25/15-50-43' or just '15-50-43') to integer task_id. "
        "Sessions not listed fall back to --default_task_id.",
    )
    parser.add_argument(
        "--default_task_id",
        type=int,
        default=0,
        help="task_id assigned to sessions absent from --task_map (default 0)",
    )
    parser.add_argument(
        "--session_start",
        default=None,
        help="Inclusive start session key 'YYYY-MM-DD/HH-MM-SS' when --raw_dir is a multi-day data_collect root",
    )
    parser.add_argument(
        "--session_end",
        default=None,
        help="Inclusive end session key 'YYYY-MM-DD/HH-MM-SS' when --raw_dir is a multi-day data_collect root",
    )
    parser.add_argument(
        "--start_episode",
        type=int,
        default=0,
        help="Skip sessions before this episode index (resume conversion without redoing earlier episodes)",
    )
    parser.add_argument("--timestamp_scale", type=float, default=1e-6, help="Multiply raw timestamps by this to get seconds")
    parser.add_argument("--compression", default="lzf", choices=["none", "lzf", "gzip"], help="HDF5 image compression")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing episode files")
    return parser.parse_args()


FRAME_NAME_RE = re.compile(r"^(\d+\.\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)


def parse_timestamp_from_path(path):
    """Parse timestamp from canonical frame names like 60624801622.000009.jpg.

    Derived preview files such as *_400x320.jpg / *.mp4 are intentionally ignored
    by list_timestamped_images() and should never reach this helper.
    """
    match = FRAME_NAME_RE.match(path.name)
    if match is None:
        raise ValueError(f"Not a canonical frame filename: {path.name}")
    return float(match.group(1))


def load_task_map(task_map_path):
    if task_map_path is None:
        return {}
    with open(task_map_path) as f:
        raw = json.load(f)
    flat: dict[str, int] = {}
    for key, value in raw.items():
        if str(key).startswith("_"):
            continue
        if isinstance(value, dict):
            # nested: { "2026-06-23": { "14-56-26": 0, ... } }
            for session_name, task_id in value.items():
                flat[f"{key}/{session_name}"] = int(task_id)
                flat[str(session_name)] = int(task_id)
        else:
            flat[str(key)] = int(value)
    return flat


def resolve_task_id(task_map, session, default_task_id, session_dir=None):
    if session in task_map:
        return task_map[session]
    bare = session.split("/")[-1]
    if bare in task_map:
        return task_map[bare]
    # fall back to task_id recorded in session_meta.json at collection time
    if session_dir is not None:
        meta_path = Path(session_dir) / "session_meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text())
                if "task_id" in meta:
                    return int(meta["task_id"])
            except (ValueError, OSError):
                pass
    return default_task_id


def list_timestamped_images(directory):
    # Only keep raw capture frames: <timestamp>.<index>.jpg
    # Skip preview derivatives like *_400x320.jpg / *.png / *.mp4.
    directory = Path(directory)
    paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and FRAME_NAME_RE.match(path.name)
    )
    if not paths:
        raise FileNotFoundError(f"No jpg images found in {directory}")
    timestamps = np.array([parse_timestamp_from_path(path) for path in paths], dtype=np.float64)
    order = np.argsort(timestamps)
    return timestamps[order], [paths[idx] for idx in order]


def read_tool_pose_csv(path):
    rows = []
    header_count = 0
    bad_rows = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        for line_idx, row in enumerate(reader, start=1):
            row = [item.strip() for item in row]
            if row == CSV_HEADER:
                header_count += 1
                continue
            if len(row) != 7:
                if row:
                    bad_rows.append((line_idx, "wrong_column_count"))
                continue
            try:
                values = [float(item) for item in row]
            except ValueError:
                bad_rows.append((line_idx, "parse_error"))
                continue
            rows.append(values)

    if not rows:
        raise ValueError(f"No numeric tool pose rows found in {path}")

    data = np.array(rows, dtype=np.float64)
    order = np.argsort(data[:, 0])
    data = data[order]
    return data[:, 0], data[:, 1:].astype(np.float32), header_count, bad_rows


def nearest_indices(source_timestamps, query_timestamps):
    indices = np.searchsorted(source_timestamps, query_timestamps)
    indices = np.clip(indices, 0, len(source_timestamps) - 1)
    prev_indices = np.clip(indices - 1, 0, len(source_timestamps) - 1)
    choose_prev = np.abs(source_timestamps[prev_indices] - query_timestamps) <= np.abs(source_timestamps[indices] - query_timestamps)
    return np.where(choose_prev, prev_indices, indices)


def read_resize_rgb(path, size):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def compute_qvel(timestamps, qpos, timestamp_scale):
    qvel = np.zeros_like(qpos, dtype=np.float32)
    ts_seconds = timestamps.astype(np.float64) * timestamp_scale
    dt = np.diff(ts_seconds)
    dq = np.diff(qpos.astype(np.float64), axis=0)
    valid = dt > 0
    if np.any(valid):
        velocity = np.zeros_like(dq, dtype=np.float32)
        velocity[valid] = (dq[valid] / dt[valid, None]).astype(np.float32)
        qvel[1:] = velocity
    return qvel


def max_or_zero(values):
    return float(np.max(values)) if len(values) else 0.0


def write_episode_hdf5(out_path, session, pool_timestamps, pool_paths, scan_timestamps, scan_paths,
                       pose_timestamps, poses, timestamp_scale, compression,
                       paper_timestamps=None, paper_paths=None,
                       pool1_timestamps=None, pool1_paths=None, task_id=0):
    pose_indices = nearest_indices(pose_timestamps, pool_timestamps)
    scan_indices = nearest_indices(scan_timestamps, pool_timestamps)
    paper_indices = None
    paper_dt = np.asarray([], dtype=np.float64)
    paper_repeats = 0
    if paper_timestamps is not None and paper_paths is not None and len(paper_paths) > 0:
        paper_indices = nearest_indices(paper_timestamps, pool_timestamps)
        paper_dt = np.abs(paper_timestamps[paper_indices] - pool_timestamps) * timestamp_scale
        paper_repeats = len(paper_indices) - len(np.unique(paper_indices))

    pool1_indices = None
    pool1_dt = np.asarray([], dtype=np.float64)
    pool1_repeats = 0
    if pool1_timestamps is not None and pool1_paths is not None and len(pool1_paths) > 0:
        pool1_indices = nearest_indices(pool1_timestamps, pool_timestamps)
        pool1_dt = np.abs(pool1_timestamps[pool1_indices] - pool_timestamps) * timestamp_scale
        pool1_repeats = len(pool1_indices) - len(np.unique(pool1_indices))

    qpos = poses[pose_indices].astype(np.float32)
    qvel = compute_qvel(pool_timestamps, qpos, timestamp_scale)
    action = np.concatenate([qpos[1:], qpos[-1:]], axis=0).astype(np.float32)

    pose_dt = np.abs(pose_timestamps[pose_indices] - pool_timestamps) * timestamp_scale
    scan_dt = np.abs(scan_timestamps[scan_indices] - pool_timestamps) * timestamp_scale
    scan_repeats = len(scan_indices) - len(np.unique(scan_indices))

    image_compression = None if compression == "none" else compression
    with h5py.File(out_path, "w", rdcc_nbytes=1024 ** 2 * 2) as root:
        root.attrs["sim"] = False
        root.attrs["state_dim"] = 6
        root.attrs["task_id"] = int(task_id)
        root.attrs["source_session"] = session
        root.attrs["raw_qpos_semantics"] = "tcp_pose_xyz_rxryrz"
        root.attrs["action_semantics"] = "next_tcp_pose"
        root.attrs["action_alignment"] = "action[t] = qpos[t + 1]"
        root.attrs["has_gripper"] = False
        root.attrs["pool_to_tool_pose_max_dt_sec"] = max_or_zero(pose_dt)
        root.attrs["pool_to_scan_2d_max_dt_sec"] = max_or_zero(scan_dt)
        root.attrs["scan_2d_repeat_count"] = int(scan_repeats)
        if pool1_indices is not None:
            root.attrs["pool_to_pool1_max_dt_sec"] = max_or_zero(pool1_dt)
            root.attrs["pool1_repeat_count"] = int(pool1_repeats)
        if paper_indices is not None:
            root.attrs["pool_to_paper_aruco_max_dt_sec"] = max_or_zero(paper_dt)
            root.attrs["paper_aruco_repeat_count"] = int(paper_repeats)

        obs = root.create_group("observations")
        images = obs.create_group("images")
        obs.create_dataset("qpos", data=qpos)
        obs.create_dataset("qvel", data=qvel)
        root.create_dataset("action", data=action)

        pool_h, pool_w = CAMERA_CONFIGS["pool"]["size"][1], CAMERA_CONFIGS["pool"]["size"][0]
        scan_h, scan_w = CAMERA_CONFIGS["scan_2d"]["size"][1], CAMERA_CONFIGS["scan_2d"]["size"][0]
        pool_ds = images.create_dataset(
            "pool",
            (len(pool_paths), pool_h, pool_w, 3),
            dtype="uint8",
            chunks=(1, pool_h, pool_w, 3),
            compression=image_compression,
        )
        scan_ds = images.create_dataset(
            "scan_2d",
            (len(pool_paths), scan_h, scan_w, 3),
            dtype="uint8",
            chunks=(1, scan_h, scan_w, 3),
            compression=image_compression,
        )
        pool1_ds = None
        if pool1_indices is not None:
            pool1_h, pool1_w = CAMERA_CONFIGS["pool1"]["size"][1], CAMERA_CONFIGS["pool1"]["size"][0]
            pool1_ds = images.create_dataset(
                "pool1",
                (len(pool_paths), pool1_h, pool1_w, 3),
                dtype="uint8",
                chunks=(1, pool1_h, pool1_w, 3),
                compression=image_compression,
            )
        paper_ds = None
        if paper_indices is not None:
            paper_h, paper_w = CAMERA_CONFIGS["paper_aruco"]["size"][1], CAMERA_CONFIGS["paper_aruco"]["size"][0]
            paper_ds = images.create_dataset(
                "paper_aruco",
                (len(pool_paths), paper_h, paper_w, 3),
                dtype="uint8",
                chunks=(1, paper_h, paper_w, 3),
                compression=image_compression,
            )

        for idx, pool_path in enumerate(pool_paths):
            pool_ds[idx] = read_resize_rgb(pool_path, CAMERA_CONFIGS["pool"]["size"])
            scan_ds[idx] = read_resize_rgb(scan_paths[scan_indices[idx]], CAMERA_CONFIGS["scan_2d"]["size"])
            if pool1_indices is not None and pool1_ds is not None:
                pool1_ds[idx] = read_resize_rgb(
                    pool1_paths[pool1_indices[idx]],
                    CAMERA_CONFIGS["pool1"]["size"],
                )
            if paper_indices is not None and paper_ds is not None:
                paper_ds[idx] = read_resize_rgb(
                    paper_paths[paper_indices[idx]],
                    CAMERA_CONFIGS["paper_aruco"]["size"],
                )

    result = {
        "T": len(pool_paths),
        "pool_to_tool_pose_max_dt_sec": max_or_zero(pose_dt),
        "pool_to_tool_pose_mean_dt_sec": float(pose_dt.mean()) if len(pose_dt) else 0.0,
        "pool_to_scan_2d_max_dt_sec": max_or_zero(scan_dt),
        "pool_to_scan_2d_mean_dt_sec": float(scan_dt.mean()) if len(scan_dt) else 0.0,
        "scan_2d_repeat_count": int(scan_repeats),
        "unique_scan_2d_frames": int(len(np.unique(scan_indices))),
    }
    if pool1_indices is not None:
        result.update({
            "pool1_jpg": len(pool1_paths),
            "pool_to_pool1_max_dt_sec": max_or_zero(pool1_dt),
            "pool_to_pool1_mean_dt_sec": float(pool1_dt.mean()) if len(pool1_dt) else 0.0,
            "pool1_repeat_count": int(pool1_repeats),
            "unique_pool1_frames": int(len(np.unique(pool1_indices))),
        })
    if paper_indices is not None:
        result.update({
            "paper_aruco_jpg": len(paper_paths),
            "pool_to_paper_aruco_max_dt_sec": max_or_zero(paper_dt),
            "pool_to_paper_aruco_mean_dt_sec": float(paper_dt.mean()) if len(paper_dt) else 0.0,
            "paper_aruco_repeat_count": int(paper_repeats),
            "unique_paper_aruco_frames": int(len(np.unique(paper_indices))),
        })
    return result


def convert_session(episode_idx, session_dir, out_dir, timestamp_scale, compression, overwrite, task_id=0):
    session = f"{session_dir.parent.name}/{session_dir.name}"
    out_path = out_dir / f"episode_{episode_idx}.hdf5"
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} exists. Pass --overwrite to replace it.")

    pool_timestamps, pool_paths = list_timestamped_images(session_dir / CAMERA_CONFIGS["pool"]["raw_dir"])
    scan_timestamps, scan_paths = list_timestamped_images(session_dir / CAMERA_CONFIGS["scan_2d"]["raw_dir"])
    pose_timestamps, poses, header_count, bad_rows = read_tool_pose_csv(session_dir / "robot_state" / "tool_pose.csv")

    pool1_dir = session_dir / CAMERA_CONFIGS["pool1"]["raw_dir"]
    pool1_timestamps = None
    pool1_paths = None
    if pool1_dir.is_dir():
        try:
            pool1_timestamps, pool1_paths = list_timestamped_images(pool1_dir)
        except FileNotFoundError:
            pool1_timestamps = None
            pool1_paths = None

    paper_dir = session_dir / CAMERA_CONFIGS["paper_aruco"]["raw_dir"]
    paper_timestamps = None
    paper_paths = None
    if paper_dir.is_dir():
        try:
            paper_timestamps, paper_paths = list_timestamped_images(paper_dir)
        except FileNotFoundError:
            paper_timestamps = None
            paper_paths = None

    quality = write_episode_hdf5(
        out_path,
        session,
        pool_timestamps,
        pool_paths,
        scan_timestamps,
        scan_paths,
        pose_timestamps,
        poses,
        timestamp_scale,
        compression,
        paper_timestamps=paper_timestamps,
        paper_paths=paper_paths,
        pool1_timestamps=pool1_timestamps,
        pool1_paths=pool1_paths,
        task_id=task_id,
    )
    quality.update({
        "episode_id": episode_idx,
        "session": session,
        "status": "success",
        "task_id": int(task_id),
        "pool_jpg": len(pool_paths),
        "pool1_jpg": len(pool1_paths) if pool1_paths is not None else 0,
        "scan_2d_jpg": len(scan_paths),
        "paper_aruco_jpg": len(paper_paths) if paper_paths is not None else 0,
        "tool_pose_rows": len(poses),
        "csv_header_rows": header_count,
        "csv_bad_rows": len(bad_rows),
        "hdf5_path": str(out_path),
    })
    return quality


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def load_quality_report_rows(out_dir):
    report_path = out_dir / "quality_report.csv"
    if not report_path.is_file():
        return {}
    rows = {}
    with open(report_path, newline="") as f:
        for row in csv.DictReader(f):
            rows[int(row["episode_id"])] = row
    return rows


def coerce_quality_row(row):
    numeric_fields = {
        "episode_id",
        "task_id",
        "T",
        "pool_jpg",
        "pool1_jpg",
        "scan_2d_jpg",
        "paper_aruco_jpg",
        "tool_pose_rows",
        "csv_header_rows",
        "csv_bad_rows",
        "scan_2d_repeat_count",
        "unique_scan_2d_frames",
        "pool1_repeat_count",
        "unique_pool1_frames",
        "paper_aruco_repeat_count",
        "unique_paper_aruco_frames",
    }
    float_fields = {
        "pool_to_tool_pose_max_dt_sec",
        "pool_to_tool_pose_mean_dt_sec",
        "pool_to_scan_2d_max_dt_sec",
        "pool_to_scan_2d_mean_dt_sec",
        "pool_to_pool1_max_dt_sec",
        "pool_to_pool1_mean_dt_sec",
        "pool_to_paper_aruco_max_dt_sec",
        "pool_to_paper_aruco_mean_dt_sec",
    }
    coerced = dict(row)
    for field in numeric_fields:
        if field in coerced and coerced[field] != "":
            coerced[field] = int(float(coerced[field]))
    for field in float_fields:
        if field in coerced and coerced[field] != "":
            coerced[field] = float(coerced[field])
    return coerced


def load_existing_episode_quality(episode_idx, session_dir, out_dir, cached_rows):
    if episode_idx in cached_rows:
        return coerce_quality_row(cached_rows[episode_idx])

    out_path = out_dir / f"episode_{episode_idx}.hdf5"
    if not out_path.is_file():
        raise FileNotFoundError(
            f"episode_{episode_idx}.hdf5 not found in {out_dir}. "
            f"Either convert it first or lower --start_episode."
        )

    with h5py.File(out_path, "r") as f:
        episode_len = int(f["/observations/qpos"].shape[0])
        existing_task_id = int(f.attrs["task_id"]) if "task_id" in f.attrs else 0

    session = f"{session_dir.parent.name}/{session_dir.name}"
    return {
        "episode_id": episode_idx,
        "session": session,
        "status": "success",
        "task_id": existing_task_id,
        "T": episode_len,
        "hdf5_path": str(out_path),
    }


# Non-teach runs to skip, e.g. 10-16-53_infer / 10-00-13-draw
_EXCLUDED_SESSION_SUFFIX_RE = re.compile(r"(?:^|[_-])(infer|draw)$", re.IGNORECASE)


def is_excluded_session_name(name: str) -> bool:
    """True for session folders ending with infer/draw (teach-adjacent runs)."""
    return bool(_EXCLUDED_SESSION_SUFFIX_RE.search(name))


def discover_session_dirs(raw_dir, session_start=None, session_end=None):
    """List session dirs. Supports either:
    - single-day: raw_dir/HH-MM-SS/
    - multi-day root: raw_dir/YYYY-MM-DD/HH-MM-SS/

    Skips folders whose names end with infer/draw (e.g. *_infer, *-draw).
    """
    raw_dir = Path(raw_dir)
    children = sorted(path for path in raw_dir.iterdir() if path.is_dir())
    if not children:
        return []

    # Prefer YYYY-MM-DD children even if raw_dir also has unrelated folders
    # (e.g. probe_*, staging). Require at least one day dir to enter multi-day mode.
    day_dirs = [p for p in children if re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.name)]
    if day_dirs:
        session_dirs = []
        for day_dir in day_dirs:
            for session_dir in sorted(path for path in day_dir.iterdir() if path.is_dir()):
                if is_excluded_session_name(session_dir.name):
                    continue
                key = f"{day_dir.name}/{session_dir.name}"
                if session_start and key < session_start:
                    continue
                if session_end and key > session_end:
                    continue
                session_dirs.append(session_dir)
        return session_dirs

    # single-day layout
    session_dirs = [
        p for p in children if not is_excluded_session_name(p.name)
    ]
    if session_start or session_end:
        filtered = []
        for session_dir in session_dirs:
            key = f"{session_dir.parent.name}/{session_dir.name}"
            bare = session_dir.name
            if session_start and key < session_start and bare < session_start.split("/")[-1]:
                # allow bare HH-MM-SS compare when start has no date mismatch intent
                if "/" in session_start and key < session_start:
                    continue
                if "/" not in session_start and bare < session_start:
                    continue
            if session_end:
                if "/" in session_end and key > session_end:
                    continue
                if "/" not in session_end and bare > session_end:
                    continue
            filtered.append(session_dir)
        session_dirs = filtered
    return session_dirs


def main():
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    task_map = load_task_map(args.task_map)

    session_dirs = discover_session_dirs(raw_dir, args.session_start, args.session_end)
    if args.max_sessions is not None:
        session_dirs = session_dirs[:args.max_sessions]
    if not session_dirs:
        raise FileNotFoundError(
            f"No session directories found in {raw_dir} "
            f"(session_start={args.session_start}, session_end={args.session_end})"
        )
    if args.start_episode < 0:
        raise ValueError("--start_episode must be >= 0")
    if args.start_episode >= len(session_dirs):
        raise ValueError(
            f"--start_episode={args.start_episode} but only {len(session_dirs)} sessions found in {raw_dir}"
        )

    cached_rows = load_quality_report_rows(out_dir)
    quality_rows = []
    converted_count = 0
    skipped_count = 0
    next_episode_idx = 0
    for session_dir in session_dirs:
        session_name = f"{session_dir.parent.name}/{session_dir.name}"
        pool_dir = session_dir / CAMERA_CONFIGS["pool"]["raw_dir"]
        scan_dir = session_dir / CAMERA_CONFIGS["scan_2d"]["raw_dir"]
        if not any(pool_dir.glob("*.jpg")) and not any(pool_dir.glob("*.png")):
            print(f"SKIP empty pool images: {session_name}")
            skipped_count += 1
            continue
        if not any(scan_dir.glob("*.jpg")) and not any(scan_dir.glob("*.png")):
            print(f"SKIP empty scan_2d images: {session_name}")
            skipped_count += 1
            continue

        episode_idx = next_episode_idx
        out_path = out_dir / f"episode_{episode_idx}.hdf5"
        if episode_idx < args.start_episode:
            print(f"Skipping episode_{episode_idx} (already converted): {session_dir}")
            quality_rows.append(load_existing_episode_quality(
                episode_idx, session_dir, out_dir, cached_rows,
            ))
            skipped_count += 1
            next_episode_idx += 1
            continue

        if out_path.exists() and not args.overwrite:
            print(f"Skipping episode_{episode_idx} (exists, pass --overwrite to replace): {session_dir}")
            quality_rows.append(load_existing_episode_quality(
                episode_idx, session_dir, out_dir, cached_rows,
            ))
            skipped_count += 1
            next_episode_idx += 1
            continue

        print(f"Converting episode_{episode_idx}: {session_dir}")
        task_id = resolve_task_id(task_map, session_name, args.default_task_id, session_dir=session_dir)
        quality_rows.append(convert_session(
            episode_idx,
            session_dir,
            out_dir,
            args.timestamp_scale,
            args.compression,
            args.overwrite,
            task_id=task_id,
        ))
        converted_count += 1
        next_episode_idx += 1

    manifest_fields = ["episode_id", "session", "status", "task_id", "hdf5_path", "T"]
    quality_fields = [
        "episode_id",
        "session",
        "status",
        "task_id",
        "T",
        "pool_jpg",
        "pool1_jpg",
        "scan_2d_jpg",
        "paper_aruco_jpg",
        "tool_pose_rows",
        "csv_header_rows",
        "csv_bad_rows",
        "pool_to_tool_pose_max_dt_sec",
        "pool_to_tool_pose_mean_dt_sec",
        "pool_to_scan_2d_max_dt_sec",
        "pool_to_scan_2d_mean_dt_sec",
        "scan_2d_repeat_count",
        "unique_scan_2d_frames",
        "pool_to_pool1_max_dt_sec",
        "pool_to_pool1_mean_dt_sec",
        "pool1_repeat_count",
        "unique_pool1_frames",
        "pool_to_paper_aruco_max_dt_sec",
        "pool_to_paper_aruco_mean_dt_sec",
        "paper_aruco_repeat_count",
        "unique_paper_aruco_frames",
        "hdf5_path",
    ]
    write_csv(out_dir / "manifest.csv", quality_rows, manifest_fields)
    write_csv(out_dir / "quality_report.csv", quality_rows, quality_fields)

    camera_names = ["pool", "scan_2d"]
    image_shapes = {
        "pool": [256, 320, 3],
        "scan_2d": [256, 320, 3],
    }
    if any(int(row.get("pool1_jpg", 0) or 0) for row in quality_rows):
        # Keep pool1 next to pool for dual-melt-pool policies.
        camera_names = ["pool", "pool1", "scan_2d"]
        image_shapes["pool1"] = [256, 320, 3]
    if any(int(row.get("paper_aruco_jpg", 0) or 0) for row in quality_rows):
        camera_names.append("paper_aruco")
        image_shapes["paper_aruco"] = [256, 320, 3]

    task_ids = sorted({int(row["task_id"]) for row in quality_rows if row.get("task_id") not in (None, "")})
    metadata = {
        "raw_dir": str(raw_dir),
        "out_dir": str(out_dir),
        "num_episodes": len(quality_rows),
        "camera_names": camera_names,
        "state_dim": 6,
        "image_shapes": image_shapes,
        "task_ids": task_ids,
        "num_tasks": (max(task_ids) + 1) if task_ids else 0,
        "action_alignment": "action[t] = qpos[min(t + 1, T - 1)]",
        "timestamp_scale": args.timestamp_scale,
        "sessions": quality_rows,
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Converted {converted_count} new episodes, skipped {skipped_count}, total {len(quality_rows)} in {out_dir}")


if __name__ == "__main__":
    main()
