"""Per-episode data_collect-compatible recording for real-robot PPO."""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import cv2
import numpy as np


CAMERA_DIRS = {
    "pool": "camera_pool",
    "pool1": "camera_pool1",
    "scan_2d": "camera_3d_2d",
    "paper_aruco": "camera_paper_aruco",
}


class EpisodeDataRecorder:
    """Save one PPO episode as frames, TCP CSV, transitions, metadata and MP4s."""

    def __init__(
        self,
        record_root: Path,
        episode_id: int,
        camera_names: list[str],
        action_dim: int,
        pose_dim: int,
        metadata: dict[str, Any],
        frames_to_video_script: Path,
    ) -> None:
        now = datetime.now()
        date_dir = Path(record_root).expanduser() / now.strftime("%Y-%m-%d")
        session_dir = date_dir / now.strftime("%H-%M-%S")
        if session_dir.exists():
            session_dir = date_dir / f"{now.strftime('%H-%M-%S')}_episode_{episode_id:04d}"
        self.session_dir = session_dir
        self.camera_names = list(camera_names)
        self.action_dim = int(action_dim)
        self.pose_dim = int(pose_dim)
        self.frames_to_video_script = Path(frames_to_video_script)
        self._frame_index = 0
        self._closed = False
        self.session_dir.mkdir(parents=True, exist_ok=False)
        for name in self.camera_names:
            (self.session_dir / CAMERA_DIRS.get(name, f"camera_{name}")).mkdir(
                parents=True, exist_ok=True
            )
        robot_dir = self.session_dir / "robot_state"
        robot_dir.mkdir(parents=True, exist_ok=True)
        self.pose_csv = robot_dir / "tool_pose.csv"
        with self.pose_csv.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(["timestamp", "x", "y", "z", "rx", "ry", "rz"])
        self.command_csv = robot_dir / "robot_command_state.csv"
        with self.command_csv.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                ["timestamp", "receive_timestamp", "source_timestamp_ns", "sequence"]
                + [f"actual_tcp_{name}" for name in ("x", "y", "z", "rx", "ry", "rz")]
                + [f"command_tcp_{name}" for name in ("x", "y", "z", "rx", "ry", "rz")]
            )

        self.transition_csv = self.session_dir / "world_model_transitions.csv"
        self._transition_handle = self.transition_csv.open(
            "w", newline="", encoding="utf-8", buffering=1
        )
        self._transition_writer = csv.writer(self._transition_handle)
        self._transition_writer.writerow(
            [
                "episode_id", "step_id", "macro_id", "chunk_step",
                "obs_timestamp_us", "next_obs_timestamp_us", "action_source",
                "intervention", "reward", "done",
            ]
            + [f"action_{i}" for i in range(self.action_dim)]
            + [f"policy_action_{i}" for i in range(self.action_dim)]
            + [f"target_{i}" for i in range(self.pose_dim)]
            + [f"obs_pose_{i}" for i in range(self.pose_dim)]
            + [f"next_obs_pose_{i}" for i in range(self.pose_dim)]
        )
        self.meta_path = self.session_dir / "session_meta.json"
        self.meta = {
            "created_at": now.isoformat(),
            "mode": "ppo_real_episode",
            "episode_id": int(episode_id),
            "camera_names": self.camera_names,
            "camera_dirs": {
                name: CAMERA_DIRS.get(name, f"camera_{name}") for name in self.camera_names
            },
            "robot_pose_file": "robot_state/tool_pose.csv",
            "robot_command_state_schema": {
                "file": "robot_state/robot_command_state.csv",
                "actual_tcp": "post-action measured TCP",
                "command_tcp": "policy/keyboard target TCP",
                "tcp_translation_unit": "m",
                "tcp_rotation_unit": "rad",
            },
            "transition_file": self.transition_csv.name,
            "transition_semantics": "obs_t + action_t -> obs_t_plus_1",
            "action_semantics": "effective commanded TCP delta in m/rad",
            "video": "one MP4 is generated in every camera directory on episode close",
            **metadata,
        }
        self._write_meta()

    def _write_meta(self) -> None:
        self.meta_path.write_text(
            json.dumps(self.meta, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

    @staticmethod
    def _values(value: np.ndarray, size: int) -> list[str]:
        flat = np.asarray(value, dtype=np.float64).reshape(-1)
        if flat.size != size:
            raise ValueError(f"episode vector size mismatch: expected {size}, got {flat.size}")
        return [f"{float(item):.9f}" for item in flat]

    def record_observation(
        self,
        timestamp_us: int,
        pose: np.ndarray,
        images: dict[str, np.ndarray],
    ) -> None:
        self._frame_index += 1
        pose_values = np.asarray(pose, dtype=np.float64).reshape(-1)
        with self.pose_csv.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                [str(int(timestamp_us))] + [f"{float(v):.9f}" for v in pose_values[:6]]
            )
        for name in self.camera_names:
            rgb = images.get(name)
            if rgb is None:
                continue
            cam_dir = self.session_dir / CAMERA_DIRS.get(name, f"camera_{name}")
            frame_path = cam_dir / f"{int(timestamp_us)}.{self._frame_index:06d}.jpg"
            bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(frame_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                raise OSError(f"failed to write episode frame: {frame_path}")

    def record_transition(
        self,
        *,
        episode_id: int, step_id: int, macro_id: int, chunk_step: int,
        obs_timestamp_us: int, next_obs_timestamp_us: int, action_source: str,
        intervention: bool, reward: float, done: bool, action: np.ndarray,
        policy_action: np.ndarray, target: np.ndarray, obs_pose: np.ndarray,
        next_obs_pose: np.ndarray,
    ) -> None:
        with self.command_csv.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(
                [
                    int(next_obs_timestamp_us),
                    int(next_obs_timestamp_us),
                    "",
                    int(step_id),
                ]
                + self._values(next_obs_pose, self.pose_dim)
                + self._values(target, self.pose_dim)
            )
        self._transition_writer.writerow(
            [
                int(episode_id), int(step_id), int(macro_id), int(chunk_step),
                int(obs_timestamp_us), int(next_obs_timestamp_us), str(action_source),
                int(bool(intervention)), f"{float(reward):.9f}", int(bool(done)),
            ]
            + self._values(action, self.action_dim)
            + self._values(policy_action, self.action_dim)
            + self._values(target, self.pose_dim)
            + self._values(obs_pose, self.pose_dim)
            + self._values(next_obs_pose, self.pose_dim)
        )

    def flush(self) -> None:
        if not self._closed:
            self._transition_handle.flush()

    def _mark_last_transition_done(self) -> None:
        with self.transition_csv.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            rows = list(reader)
        if not rows or "done" not in fields:
            return
        rows[-1]["done"] = "1"
        temp = self.transition_csv.with_suffix(self.transition_csv.suffix + ".tmp")
        with temp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(self.transition_csv)

    def close(self, *, final_transition_done: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        self._transition_handle.flush()
        self._transition_handle.close()
        if final_transition_done:
            self._mark_last_transition_done()
        cmd = [
            sys.executable, str(self.frames_to_video_script), str(self.session_dir),
            "--width", "400", "--height", "320",
        ]
        for name in self.camera_names:
            cmd.extend(["--camera", CAMERA_DIRS.get(name, f"camera_{name}")])
        completed = subprocess.run(cmd, check=False, capture_output=True, text=True)
        self.meta.update(
            {
                "closed_at": datetime.now().isoformat(),
                "frame_count": self._frame_index,
                "video_export_ok": completed.returncode == 0,
                "video_export_output": (completed.stdout or completed.stderr or "").strip(),
            }
        )
        self._write_meta()
        if completed.returncode == 0:
            print(f"episode 数据+视频: {self.session_dir}", flush=True)
        else:
            print(
                f"[warn] episode={self.meta['episode_id']} 视频生成失败: "
                f"{(completed.stderr or completed.stdout).strip()}", flush=True,
            )
