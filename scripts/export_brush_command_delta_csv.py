#!/usr/bin/env python3
"""Export / compute teach-command delta from robot_command_state.csv.

Correct label (aligned to pool-camera timeline):

    action[t] = wrap(command_tcp[nearest(pool_t+1)] - actual_tcp[nearest(pool_t)])

where wrap maps rotation components into (-pi, pi].

NOT the same as same-frame tracking error:
    command_tcp[t] - actual_tcp[t]   # this is lag, NOT the control delta

Usage examples:

  # One session -> robot_state/command_delta.csv
  python3 scripts/export_brush_command_delta_csv.py \\
    --session_dir /data/lcx_workspace/ros2_ws/data_collect/2026-08-05/14-17-57

  # All 2026-08-05 sessions
  python3 scripts/export_brush_command_delta_csv.py \\
    --raw_dir /data/lcx_workspace/ros2_ws/data_collect \\
    --session_start 2026-08-05/14-09-53 \\
    --session_end 2026-08-05/14-40-19 \\
    --also_copy_to /media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-08-05_dualpool_cmd_delta/delta_csv
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_BASE_PATH = Path(__file__).resolve().parent / "convert_brush_data_to_act_hdf5.py"
_SPEC = importlib.util.spec_from_file_location("convert_brush_data_to_act_hdf5", _BASE_PATH)
_BASE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_BASE)

CAMERA_CONFIGS = _BASE.CAMERA_CONFIGS
discover_session_dirs = _BASE.discover_session_dirs
list_timestamped_images = _BASE.list_timestamped_images
nearest_indices = _BASE.nearest_indices

_CMD_PATH = Path(__file__).resolve().parent / "convert_brush_command_delta_to_act_hdf5.py"
_CMD_SPEC = importlib.util.spec_from_file_location("convert_brush_command_delta_to_act_hdf5", _CMD_PATH)
_CMD = importlib.util.module_from_spec(_CMD_SPEC)
assert _CMD_SPEC.loader is not None
_CMD_SPEC.loader.exec_module(_CMD)

compute_command_delta = _CMD.compute_command_delta
read_command_state_csv = _CMD.read_command_state_csv

COMMAND_CSV = "robot_state/robot_command_state.csv"
DELTA_CSV_NAME = "command_delta.csv"


def parse_args():
    parser = argparse.ArgumentParser(description="Export pool-aligned command-delta CSV.")
    parser.add_argument("--session_dir", default=None, help="Single session directory")
    parser.add_argument(
        "--raw_dir",
        default="/data/lcx_workspace/ros2_ws/data_collect",
        help="data_collect root (used when --session_dir is omitted)",
    )
    parser.add_argument("--session_start", default="2026-08-05/14-09-53")
    parser.add_argument("--session_end", default="2026-08-05/14-40-19")
    parser.add_argument("--timestamp_scale", type=float, default=1e-6)
    parser.add_argument(
        "--also_copy_to",
        default=None,
        help="Optional central directory; writes episode_N_command_delta.csv copies there",
    )
    parser.add_argument(
        "--no_write_in_session",
        action="store_true",
        help="Do not write robot_state/command_delta.csv inside each session",
    )
    return parser.parse_args()


def compute_session_delta(session_dir: Path, timestamp_scale: float = 1e-6):
    """Return (pool_timestamps, rows_dict_list, summary)."""
    command_csv = session_dir / COMMAND_CSV
    if not command_csv.is_file():
        raise FileNotFoundError(f"Missing {command_csv}")

    pool_timestamps, pool_paths = list_timestamped_images(
        session_dir / CAMERA_CONFIGS["pool"]["raw_dir"]
    )
    cmd_timestamps, actual_poses, command_poses = read_command_state_csv(command_csv)

    actual_indices = nearest_indices(cmd_timestamps, pool_timestamps)
    next_pool_timestamps = np.concatenate([pool_timestamps[1:], pool_timestamps[-1:]])
    command_next_indices = nearest_indices(cmd_timestamps, next_pool_timestamps)

    actual = actual_poses[actual_indices]
    command_next = command_poses[command_next_indices]
    delta = compute_command_delta(actual, command_next)
    delta[-1] = 0.0  # last pool frame has no future image

    pose_dt = np.abs(cmd_timestamps[actual_indices] - pool_timestamps) * timestamp_scale
    cmd_next_dt = (
        np.abs(cmd_timestamps[command_next_indices] - next_pool_timestamps) * timestamp_scale
    )

    rows = []
    for i in range(len(pool_timestamps)):
        rows.append(
            {
                "frame_idx": i,
                "pool_timestamp": int(pool_timestamps[i]),
                "pool_image": pool_paths[i].name,
                "actual_cmd_row": int(actual_indices[i]),
                "command_next_cmd_row": int(command_next_indices[i]),
                "pool_to_actual_dt_sec": float(pose_dt[i]),
                "pool_next_to_command_dt_sec": float(cmd_next_dt[i]),
                "actual_tcp_x": float(actual[i, 0]),
                "actual_tcp_y": float(actual[i, 1]),
                "actual_tcp_z": float(actual[i, 2]),
                "actual_tcp_rx": float(actual[i, 3]),
                "actual_tcp_ry": float(actual[i, 4]),
                "actual_tcp_rz": float(actual[i, 5]),
                "command_next_tcp_x": float(command_next[i, 0]),
                "command_next_tcp_y": float(command_next[i, 1]),
                "command_next_tcp_z": float(command_next[i, 2]),
                "command_next_tcp_rx": float(command_next[i, 3]),
                "command_next_tcp_ry": float(command_next[i, 4]),
                "command_next_tcp_rz": float(command_next[i, 5]),
                "delta_x": float(delta[i, 0]),
                "delta_y": float(delta[i, 1]),
                "delta_z": float(delta[i, 2]),
                "delta_rx": float(delta[i, 3]),
                "delta_ry": float(delta[i, 4]),
                "delta_rz": float(delta[i, 5]),
                "delta_xyz_norm_m": float(np.linalg.norm(delta[i, :3])),
            }
        )

    summary = {
        "T": len(rows),
        "action_xyz_abs_mean_m": float(np.mean([r["delta_xyz_norm_m"] for r in rows])),
        "action_xyz_abs_max_m": float(np.max([r["delta_xyz_norm_m"] for r in rows])),
        "pool_to_actual_tcp_max_dt_sec": float(np.max(pose_dt)) if len(pose_dt) else 0.0,
        "pool_next_to_command_tcp_max_dt_sec": float(np.max(cmd_next_dt)) if len(cmd_next_dt) else 0.0,
    }
    return pool_timestamps, rows, summary


def write_delta_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else [
        "frame_idx",
        "pool_timestamp",
        "delta_x",
        "delta_y",
        "delta_z",
        "delta_rx",
        "delta_ry",
        "delta_rz",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    if args.session_dir:
        session_dirs = [Path(args.session_dir)]
    else:
        session_dirs = discover_session_dirs(
            Path(args.raw_dir), args.session_start, args.session_end
        )
    if not session_dirs:
        raise FileNotFoundError("No sessions found")

    copy_dir = Path(args.also_copy_to) if args.also_copy_to else None
    if copy_dir is not None:
        copy_dir.mkdir(parents=True, exist_ok=True)

    for episode_idx, session_dir in enumerate(session_dirs):
        session_dir = Path(session_dir)
        session = f"{session_dir.parent.name}/{session_dir.name}"
        _, rows, summary = compute_session_delta(session_dir, args.timestamp_scale)

        written = []
        if not args.no_write_in_session:
            out_in_session = session_dir / "robot_state" / DELTA_CSV_NAME
            write_delta_csv(out_in_session, rows)
            written.append(str(out_in_session))

        if copy_dir is not None:
            out_copy = copy_dir / f"episode_{episode_idx}_{DELTA_CSV_NAME}"
            write_delta_csv(out_copy, rows)
            written.append(str(out_copy))

        print(
            f"[{episode_idx}] {session} T={summary['T']} "
            f"xyz_mean={summary['action_xyz_abs_mean_m']:.4f}m "
            f"xyz_max={summary['action_xyz_abs_max_m']:.4f}m -> {written[0] if written else 'no-write'}"
        )

    print(f"Done. sessions={len(session_dirs)}")
    print("Formula: delta[t] = wrap(command_tcp[nearest(pool_t+1)] - actual_tcp[nearest(pool_t)])")


if __name__ == "__main__":
    main()
