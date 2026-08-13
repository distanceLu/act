#!/usr/bin/env python3
"""Convert 2026-08-05+ sessions with robot_command_state.csv into ACT HDF5.

Action semantics (correct teach-command delta):
  action[t] = command_tcp[t+1] - actual_tcp[t]
aligned on the pool-camera timeline.

HDF5 contents intended for discrete ACT:
  /observations/images/{pool,pool1,scan_2d,paper_aruco}   # default 4-cam
  /observations/images/{pool,pool1,paper_aruco}            # --cameras without scan_2d
  /observations/qpos   = actual_tcp[t]   # required by existing ACT encoder/infer
  /action              = delta 6D

qpos is kept only because the current ACT code always feeds current TCP state.
It is NOT used as the supervised target; the supervised target is /action delta.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import importlib.util

_BASE_PATH = Path(__file__).resolve().parent / "convert_brush_data_to_act_hdf5.py"
_SPEC = importlib.util.spec_from_file_location("convert_brush_data_to_act_hdf5", _BASE_PATH)
_BASE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_BASE)

CAMERA_CONFIGS = _BASE.CAMERA_CONFIGS
coerce_quality_row = _BASE.coerce_quality_row
discover_session_dirs = _BASE.discover_session_dirs
list_timestamped_images = _BASE.list_timestamped_images
load_existing_episode_quality = _BASE.load_existing_episode_quality
load_quality_report_rows = _BASE.load_quality_report_rows
load_task_map = _BASE.load_task_map
max_or_zero = _BASE.max_or_zero
nearest_indices = _BASE.nearest_indices
read_resize_rgb = _BASE.read_resize_rgb
resolve_task_id = _BASE.resolve_task_id
write_csv = _BASE.write_csv
compute_qvel = _BASE.compute_qvel


COMMAND_CSV = "robot_state/robot_command_state.csv"
DEFAULT_CAMERAS = ["pool", "pool1", "scan_2d", "paper_aruco"]
ALLOWED_CAMERAS = {"pool", "pool1", "scan_2d", "paper_aruco"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert robot_command_state command-delta demos to ACT HDF5."
    )
    parser.add_argument(
        "--raw_dir",
        default="/home/shugen/yanjie/ros2_ws/data_collect",
        help="data_collect root or single-day directory",
    )
    parser.add_argument(
        "--out_dir",
        default="/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-08-05_dualpool_cmd_delta",
        help="Output ACT HDF5 directory",
    )
    parser.add_argument("--session_start", default="2026-08-05/14-09-53")
    parser.add_argument("--session_end", default="2026-08-05/14-40-19")
    parser.add_argument("--max_sessions", type=int, default=None)
    parser.add_argument("--task_map", default=None)
    parser.add_argument("--default_task_id", type=int, default=0)
    parser.add_argument("--start_episode", type=int, default=0)
    parser.add_argument("--timestamp_scale", type=float, default=1e-6)
    parser.add_argument("--compression", default="lzf", choices=["none", "lzf", "gzip"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--append",
        action="store_true",
        help=(
            "Append mode: keep existing episode_*.hdf5, skip sessions already in the dataset "
            "(by quality_report/source_session), and write new episodes from max_id+1. "
            "Mutually exclusive with --overwrite."
        ),
    )
    parser.add_argument(
        "--cameras",
        nargs="+",
        default=list(DEFAULT_CAMERAS),
        help=(
            "Image cameras to pack into HDF5. Default keeps 4-cam "
            "(pool pool1 scan_2d paper_aruco). For 3-cam mainline use: "
            "pool pool1 paper_aruco"
        ),
    )
    parser.add_argument(
        "--omit_qpos",
        action="store_true",
        help="Do not write /observations/qpos. Breaks current ACT train/infer unless code is changed.",
    )
    return parser.parse_args()


def normalize_cameras(cameras) -> list[str]:
    names = [str(name).strip() for name in cameras if str(name).strip()]
    if not names:
        raise ValueError("--cameras must not be empty")
    if "pool" not in names:
        raise ValueError("--cameras must include pool (timeline anchor)")
    unknown = [name for name in names if name not in ALLOWED_CAMERAS]
    if unknown:
        raise ValueError(f"Unsupported cameras: {unknown}; allowed={sorted(ALLOWED_CAMERAS)}")
    # Preserve caller order but drop duplicates.
    ordered: list[str] = []
    for name in names:
        if name not in ordered:
            ordered.append(name)
    return ordered


def wrap_angle(delta: np.ndarray) -> np.ndarray:
    return (delta + np.pi) % (2.0 * np.pi) - np.pi


def read_command_state_csv(path: Path):
    rows = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = [
            "timestamp",
            "actual_tcp_x",
            "actual_tcp_y",
            "actual_tcp_z",
            "actual_tcp_rx",
            "actual_tcp_ry",
            "actual_tcp_rz",
            "command_tcp_x",
            "command_tcp_y",
            "command_tcp_z",
            "command_tcp_rx",
            "command_tcp_ry",
            "command_tcp_rz",
            "status_valid",
        ]
        missing = [name for name in required if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")
        for line_idx, row in enumerate(reader, start=2):
            try:
                if int(float(row["status_valid"])) != 1:
                    continue
                values = [
                    float(row["timestamp"]),
                    float(row["actual_tcp_x"]),
                    float(row["actual_tcp_y"]),
                    float(row["actual_tcp_z"]),
                    float(row["actual_tcp_rx"]),
                    float(row["actual_tcp_ry"]),
                    float(row["actual_tcp_rz"]),
                    float(row["command_tcp_x"]),
                    float(row["command_tcp_y"]),
                    float(row["command_tcp_z"]),
                    float(row["command_tcp_rx"]),
                    float(row["command_tcp_ry"]),
                    float(row["command_tcp_rz"]),
                ]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_idx} parse failed: {exc}") from exc
            rows.append(values)
    if not rows:
        raise ValueError(f"No valid rows in {path}")
    data = np.asarray(rows, dtype=np.float64)
    order = np.argsort(data[:, 0])
    data = data[order]
    return data[:, 0], data[:, 1:7].astype(np.float32), data[:, 7:13].astype(np.float32)


def compute_command_delta(actual: np.ndarray, command_next: np.ndarray) -> np.ndarray:
    delta = command_next.astype(np.float64) - actual.astype(np.float64)
    delta[:, 3:] = wrap_angle(delta[:, 3:])
    return delta.astype(np.float32)


def write_episode_hdf5(
    out_path: Path,
    session: str,
    pool_timestamps,
    pool_paths,
    scan_timestamps,
    scan_paths,
    cmd_timestamps,
    actual_poses,
    command_poses,
    timestamp_scale,
    compression,
    paper_timestamps=None,
    paper_paths=None,
    pool1_timestamps=None,
    pool1_paths=None,
    task_id: int = 0,
    omit_qpos: bool = False,
    include_scan: bool = True,
):
    actual_indices = nearest_indices(cmd_timestamps, pool_timestamps)
    # For each pool frame t, take command pose nearest to the next pool timestamp.
    next_pool_timestamps = np.concatenate([pool_timestamps[1:], pool_timestamps[-1:]])
    command_next_indices = nearest_indices(cmd_timestamps, next_pool_timestamps)

    scan_indices = None
    scan_dt = np.asarray([], dtype=np.float64)
    scan_repeats = 0
    if include_scan:
        scan_indices = nearest_indices(scan_timestamps, pool_timestamps)
        scan_dt = np.abs(scan_timestamps[scan_indices] - pool_timestamps) * timestamp_scale
        scan_repeats = len(scan_indices) - len(np.unique(scan_indices))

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

    qpos = actual_poses[actual_indices].astype(np.float32)
    command_next = command_poses[command_next_indices].astype(np.float32)
    action = compute_command_delta(qpos, command_next)
    # Last frame has no future image; force zero delta.
    action[-1] = 0.0
    qvel = compute_qvel(pool_timestamps, qpos, timestamp_scale)

    pose_dt = np.abs(cmd_timestamps[actual_indices] - pool_timestamps) * timestamp_scale
    cmd_next_dt = np.abs(cmd_timestamps[command_next_indices] - next_pool_timestamps) * timestamp_scale

    image_compression = None if compression == "none" else compression
    with h5py.File(out_path, "w", rdcc_nbytes=1024 ** 2 * 2) as root:
        root.attrs["sim"] = False
        root.attrs["state_dim"] = 0 if omit_qpos else 6
        root.attrs["task_id"] = int(task_id)
        root.attrs["source_session"] = session
        root.attrs["raw_qpos_semantics"] = "actual_tcp_xyz_rxryrz"
        root.attrs["action_semantics"] = "command_tcp_delta_from_actual"
        root.attrs["action_alignment"] = (
            "action[t] = wrap(command_tcp[nearest(pool_t+1)] - actual_tcp[nearest(pool_t)])"
        )
        root.attrs["has_gripper"] = False
        root.attrs["delta_translation_unit"] = "m"
        root.attrs["delta_rotation_unit"] = "rad"
        root.attrs["pool_to_actual_tcp_max_dt_sec"] = max_or_zero(pose_dt)
        root.attrs["pool_next_to_command_tcp_max_dt_sec"] = max_or_zero(cmd_next_dt)
        if include_scan:
            root.attrs["pool_to_scan_2d_max_dt_sec"] = max_or_zero(scan_dt)
            root.attrs["scan_2d_repeat_count"] = int(scan_repeats)
        root.attrs["action_xyz_abs_mean_m"] = float(np.mean(np.linalg.norm(action[:, :3], axis=1)))
        root.attrs["action_xyz_abs_max_m"] = float(np.max(np.linalg.norm(action[:, :3], axis=1)))
        if pool1_indices is not None:
            root.attrs["pool_to_pool1_max_dt_sec"] = max_or_zero(pool1_dt)
            root.attrs["pool1_repeat_count"] = int(pool1_repeats)
        if paper_indices is not None:
            root.attrs["pool_to_paper_aruco_max_dt_sec"] = max_or_zero(paper_dt)
            root.attrs["paper_aruco_repeat_count"] = int(paper_repeats)

        obs = root.create_group("observations")
        images = obs.create_group("images")
        if not omit_qpos:
            obs.create_dataset("qpos", data=qpos)
            obs.create_dataset("qvel", data=qvel)
        root.create_dataset("action", data=action)

        pool_h, pool_w = CAMERA_CONFIGS["pool"]["size"][1], CAMERA_CONFIGS["pool"]["size"][0]
        pool_ds = images.create_dataset(
            "pool",
            (len(pool_paths), pool_h, pool_w, 3),
            dtype="uint8",
            chunks=(1, pool_h, pool_w, 3),
            compression=image_compression,
        )
        scan_ds = None
        if include_scan:
            scan_h, scan_w = CAMERA_CONFIGS["scan_2d"]["size"][1], CAMERA_CONFIGS["scan_2d"]["size"][0]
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
            if include_scan and scan_ds is not None and scan_indices is not None:
                scan_ds[idx] = read_resize_rgb(
                    scan_paths[scan_indices[idx]], CAMERA_CONFIGS["scan_2d"]["size"]
                )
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

    return {
        "T": len(pool_paths),
        "pool_to_actual_tcp_max_dt_sec": max_or_zero(pose_dt),
        "pool_to_actual_tcp_mean_dt_sec": float(pose_dt.mean()) if len(pose_dt) else 0.0,
        "pool_next_to_command_tcp_max_dt_sec": max_or_zero(cmd_next_dt),
        "pool_to_scan_2d_max_dt_sec": max_or_zero(scan_dt) if include_scan else 0.0,
        "scan_2d_repeat_count": int(scan_repeats) if include_scan else 0,
        "unique_scan_2d_frames": int(len(np.unique(scan_indices))) if include_scan else 0,
        "action_xyz_abs_mean_m": float(np.mean(np.linalg.norm(action[:, :3], axis=1))),
        "action_xyz_abs_max_m": float(np.max(np.linalg.norm(action[:, :3], axis=1))),
        "pool1_repeat_count": int(pool1_repeats) if pool1_indices is not None else 0,
        "unique_pool1_frames": int(len(np.unique(pool1_indices))) if pool1_indices is not None else 0,
        "paper_aruco_repeat_count": int(paper_repeats) if paper_indices is not None else 0,
        "unique_paper_aruco_frames": int(len(np.unique(paper_indices))) if paper_indices is not None else 0,
    }


def convert_session(
    episode_idx,
    session_dir,
    out_dir,
    timestamp_scale,
    compression,
    overwrite,
    task_id=0,
    omit_qpos=False,
    cameras=None,
):
    cameras = normalize_cameras(cameras or DEFAULT_CAMERAS)
    include_scan = "scan_2d" in cameras
    include_pool1 = "pool1" in cameras
    include_paper = "paper_aruco" in cameras

    session = f"{session_dir.parent.name}/{session_dir.name}"
    out_path = out_dir / f"episode_{episode_idx}.hdf5"
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} exists. Pass --overwrite to replace it.")

    command_csv = session_dir / COMMAND_CSV
    if not command_csv.is_file():
        raise FileNotFoundError(f"Missing {command_csv}")

    pool_timestamps, pool_paths = list_timestamped_images(session_dir / CAMERA_CONFIGS["pool"]["raw_dir"])
    scan_timestamps = np.asarray([], dtype=np.float64)
    scan_paths: list = []
    if include_scan:
        scan_timestamps, scan_paths = list_timestamped_images(
            session_dir / CAMERA_CONFIGS["scan_2d"]["raw_dir"]
        )
    cmd_timestamps, actual_poses, command_poses = read_command_state_csv(command_csv)

    pool1_timestamps = None
    pool1_paths = None
    if include_pool1:
        pool1_dir = session_dir / CAMERA_CONFIGS["pool1"]["raw_dir"]
        if pool1_dir.is_dir():
            try:
                pool1_timestamps, pool1_paths = list_timestamped_images(pool1_dir)
            except FileNotFoundError:
                pool1_timestamps = None
                pool1_paths = None
        # 三相机（无 scan）时 pool1 必选，禁止静默漏写 HDF5
        if not include_scan and (pool1_paths is None or len(pool1_paths) == 0):
            raise FileNotFoundError(f"Missing pool1 images for 3-cam session: {pool1_dir}")

    paper_timestamps = None
    paper_paths = None
    if include_paper:
        paper_dir = session_dir / CAMERA_CONFIGS["paper_aruco"]["raw_dir"]
        if paper_dir.is_dir():
            try:
                paper_timestamps, paper_paths = list_timestamped_images(paper_dir)
            except FileNotFoundError:
                paper_timestamps = None
                paper_paths = None
        if not include_scan and (paper_paths is None or len(paper_paths) == 0):
            raise FileNotFoundError(f"Missing paper_aruco images for 3-cam session: {paper_dir}")

    quality = write_episode_hdf5(
        out_path,
        session,
        pool_timestamps,
        pool_paths,
        scan_timestamps,
        scan_paths,
        cmd_timestamps,
        actual_poses,
        command_poses,
        timestamp_scale,
        compression,
        paper_timestamps=paper_timestamps,
        paper_paths=paper_paths,
        pool1_timestamps=pool1_timestamps,
        pool1_paths=pool1_paths,
        task_id=task_id,
        omit_qpos=omit_qpos,
        include_scan=include_scan,
    )
    quality.update(
        {
            "episode_id": episode_idx,
            "session": session,
            "status": "success",
            "task_id": int(task_id),
            "pool_jpg": len(pool_paths),
            "pool1_jpg": len(pool1_paths) if pool1_paths is not None else 0,
            "scan_2d_jpg": len(scan_paths) if include_scan else 0,
            "paper_aruco_jpg": len(paper_paths) if paper_paths is not None else 0,
            "command_state_rows": len(actual_poses),
            "hdf5_path": str(out_path),
            "omit_qpos": int(omit_qpos),
            "cameras": " ".join(cameras),
        }
    )
    return quality


def _has_images(folder: Path) -> bool:
    return folder.is_dir() and (
        any(folder.glob("*.jpg")) or any(folder.glob("*.png"))
    )


def max_existing_episode_idx(out_dir: Path) -> int:
    """Return max N for episode_N.hdf5, or -1 if none."""
    max_idx = -1
    for path in out_dir.glob("episode_*.hdf5"):
        stem = path.stem
        if not stem.startswith("episode_"):
            continue
        try:
            idx = int(stem.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if idx > max_idx:
            max_idx = idx
    return max_idx


def _attr_str(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def load_existing_session_names(out_dir: Path, cached_rows: dict) -> set[str]:
    """Sessions already packed: quality_report + HDF5 source_session attrs."""
    sessions: set[str] = set()
    for row in cached_rows.values():
        session = str(row.get("session", "")).strip()
        if session:
            sessions.add(session)
    for path in sorted(out_dir.glob("episode_*.hdf5")):
        try:
            with h5py.File(path, "r") as f:
                if "source_session" in f.attrs:
                    session = _attr_str(f.attrs["source_session"]).strip()
                    if session:
                        sessions.add(session)
        except OSError:
            continue
    return sessions


def load_existing_quality_rows_for_append(out_dir: Path, cached_rows: dict) -> list[dict]:
    """Prefer quality_report; fill gaps from episode_*.hdf5 when needed."""
    max_idx = max_existing_episode_idx(out_dir)
    if max_idx < 0:
        return []

    rows: list[dict] = []
    for episode_idx in range(max_idx + 1):
        out_path = out_dir / f"episode_{episode_idx}.hdf5"
        if episode_idx in cached_rows:
            rows.append(coerce_quality_row(cached_rows[episode_idx]))
            continue
        if not out_path.is_file():
            # Sparse numbering is unusual; keep gap out of report.
            continue
        with h5py.File(out_path, "r") as f:
            if "/observations/qpos" in f:
                episode_len = int(f["/observations/qpos"].shape[0])
            else:
                episode_len = int(f["/action"].shape[0])
            task_id = int(f.attrs["task_id"]) if "task_id" in f.attrs else 0
            session = (
                _attr_str(f.attrs["source_session"])
                if "source_session" in f.attrs
                else ""
            )
        rows.append(
            {
                "episode_id": episode_idx,
                "session": session,
                "status": "success",
                "task_id": task_id,
                "T": episode_len,
                "hdf5_path": str(out_path),
            }
        )
    return rows


def main():
    args = parse_args()
    if args.append and args.overwrite:
        raise ValueError("--append and --overwrite are mutually exclusive")

    cameras = normalize_cameras(args.cameras)
    include_scan = "scan_2d" in cameras
    include_pool1 = "pool1" in cameras
    include_paper = "paper_aruco" in cameras

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.omit_qpos:
        print(
            "WARNING: --omit_qpos is set. Existing ACT train/infer will fail until the model "
            "is changed to image-only."
        )
    print(f"cameras={' '.join(cameras)}")
    if args.append:
        print("mode=append (keep existing episodes; skip already-packed sessions)")
    elif args.overwrite:
        print("mode=overwrite (replace episode files by index in selected range)")
    else:
        print("mode=resume-skip (skip existing episode files; no --overwrite/--append)")

    task_map = load_task_map(args.task_map)
    session_dirs = discover_session_dirs(raw_dir, args.session_start, args.session_end)
    if args.max_sessions is not None:
        session_dirs = session_dirs[: args.max_sessions]
    if not session_dirs:
        raise FileNotFoundError(
            f"No session directories found in {raw_dir} "
            f"(session_start={args.session_start}, session_end={args.session_end})"
        )

    cached_rows = load_quality_report_rows(out_dir)
    converted_count = 0
    skipped_count = 0
    existing_sessions: set[str] = set()

    if args.append:
        quality_rows = load_existing_quality_rows_for_append(out_dir, cached_rows)
        existing_sessions = load_existing_session_names(out_dir, cached_rows)
        next_episode_idx = max_existing_episode_idx(out_dir) + 1
        print(
            f"APPEND: existing_episodes={len(quality_rows)} "
            f"known_sessions={len(existing_sessions)} next_episode_idx={next_episode_idx}"
        )
    else:
        quality_rows = []
        next_episode_idx = 0

    for session_dir in session_dirs:
        session_name = f"{session_dir.parent.name}/{session_dir.name}"
        pool_dir = session_dir / CAMERA_CONFIGS["pool"]["raw_dir"]
        scan_dir = session_dir / CAMERA_CONFIGS["scan_2d"]["raw_dir"]
        pool1_dir = session_dir / CAMERA_CONFIGS["pool1"]["raw_dir"]
        paper_dir = session_dir / CAMERA_CONFIGS["paper_aruco"]["raw_dir"]
        command_csv = session_dir / COMMAND_CSV
        if not command_csv.is_file():
            print(f"SKIP missing command state: {session_name}")
            skipped_count += 1
            continue
        if not _has_images(pool_dir):
            print(f"SKIP empty pool images: {session_name}")
            skipped_count += 1
            continue
        if include_scan and not _has_images(scan_dir):
            print(f"SKIP empty scan_2d images: {session_name}")
            skipped_count += 1
            continue
        # 三相机主线（无 scan）时 pool1/paper 必选；四相机保持旧行为：pool1/paper 可选
        if not include_scan:
            if include_pool1 and not _has_images(pool1_dir):
                print(f"SKIP empty pool1 images: {session_name}")
                skipped_count += 1
                continue
            if include_paper and not _has_images(paper_dir):
                print(f"SKIP empty paper_aruco images: {session_name}")
                skipped_count += 1
                continue

        if args.append and session_name in existing_sessions:
            print(f"SKIP already in dataset: {session_name}")
            skipped_count += 1
            continue

        if args.append:
            episode_idx = next_episode_idx
            out_path = out_dir / f"episode_{episode_idx}.hdf5"
            if out_path.exists():
                raise FileExistsError(
                    f"APPEND refused to overwrite existing {out_path}. "
                    "Fix numbering or use --overwrite rebuild."
                )
            print(f"Appending episode_{episode_idx}: {session_dir}")
            task_id = resolve_task_id(
                task_map, session_name, args.default_task_id, session_dir=session_dir
            )
            quality_rows.append(
                convert_session(
                    episode_idx,
                    session_dir,
                    out_dir,
                    args.timestamp_scale,
                    args.compression,
                    overwrite=False,
                    task_id=task_id,
                    omit_qpos=args.omit_qpos,
                    cameras=cameras,
                )
            )
            existing_sessions.add(session_name)
            converted_count += 1
            next_episode_idx += 1
            continue

        episode_idx = next_episode_idx
        out_path = out_dir / f"episode_{episode_idx}.hdf5"
        if episode_idx < args.start_episode:
            print(f"Skipping episode_{episode_idx} (already converted): {session_dir}")
            quality_rows.append(
                load_existing_episode_quality(episode_idx, session_dir, out_dir, cached_rows)
            )
            skipped_count += 1
            next_episode_idx += 1
            continue
        if out_path.exists() and not args.overwrite:
            print(
                f"Skipping episode_{episode_idx} (exists, pass --overwrite to replace): {session_dir}"
            )
            quality_rows.append(
                load_existing_episode_quality(episode_idx, session_dir, out_dir, cached_rows)
            )
            skipped_count += 1
            next_episode_idx += 1
            continue

        print(f"Converting episode_{episode_idx}: {session_dir}")
        task_id = resolve_task_id(task_map, session_name, args.default_task_id, session_dir=session_dir)
        quality_rows.append(
            convert_session(
                episode_idx,
                session_dir,
                out_dir,
                args.timestamp_scale,
                args.compression,
                args.overwrite,
                task_id=task_id,
                omit_qpos=args.omit_qpos,
                cameras=cameras,
            )
        )
        converted_count += 1
        next_episode_idx += 1

    if not quality_rows:
        raise RuntimeError("No episodes converted or resumed")

    fieldnames = [
        "episode_id",
        "session",
        "status",
        "task_id",
        "T",
        "pool_jpg",
        "pool1_jpg",
        "scan_2d_jpg",
        "paper_aruco_jpg",
        "command_state_rows",
        "omit_qpos",
        "cameras",
        "pool_to_actual_tcp_max_dt_sec",
        "pool_to_actual_tcp_mean_dt_sec",
        "pool_next_to_command_tcp_max_dt_sec",
        "pool_to_scan_2d_max_dt_sec",
        "scan_2d_repeat_count",
        "unique_scan_2d_frames",
        "action_xyz_abs_mean_m",
        "action_xyz_abs_max_m",
        "pool1_repeat_count",
        "unique_pool1_frames",
        "paper_aruco_repeat_count",
        "unique_paper_aruco_frames",
        "hdf5_path",
    ]
    write_csv(out_dir / "quality_report.csv", [coerce_quality_row(row) for row in quality_rows], fieldnames)

    task_ids = sorted({int(row.get("task_id", 0)) for row in quality_rows})
    metadata = {
        "raw_dir": str(raw_dir),
        "out_dir": str(out_dir),
        "session_start": args.session_start,
        "session_end": args.session_end,
        "mode": "append" if args.append else ("overwrite" if args.overwrite else "resume-skip"),
        "cameras": cameras,
        "num_episodes": len(quality_rows),
        "converted_count": converted_count,
        "skipped_count": skipped_count,
        "task_ids": task_ids,
        "num_tasks": (max(task_ids) + 1) if task_ids else 0,
        "action_semantics": "command_tcp_delta_from_actual",
        "action_alignment": "action[t] = wrap(command_tcp[nearest(pool_t+1)] - actual_tcp[nearest(pool_t)])",
        "omit_qpos": bool(args.omit_qpos),
        "timestamp_scale": args.timestamp_scale,
        "sessions": quality_rows,
        "note": (
            "Existing ACT train/infer still requires /observations/qpos=actual_tcp as state input. "
            "Supervised label is only /action delta. Inference must become target=current+delta."
        ),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(
        f"Done. episodes={len(quality_rows)} converted={converted_count} skipped={skipped_count} "
        f"cameras={' '.join(cameras)} out={out_dir}"
    )


if __name__ == "__main__":
    main()
