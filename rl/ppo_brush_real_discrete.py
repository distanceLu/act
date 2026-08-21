#!/usr/bin/env python3
"""Real-robot PPO fine-tuning for discrete command-delta ACT.

Infer / reset I/O matches ``RUN_BRUSH/02_infer_discrete.sh``:
  three cameras (pool, pool1, paper_aruco), ZMQ observation/target,
  physical per-dim bins, delta TCP, infer-reset.
PPO replay / clipped loss matches ``rl/ppo_draw_triangle_discrete_replay.py``.

By default a complete ACT chunk is executed before the next policy forward,
matching ``02_infer_discrete.sh``. The old inference-limited behavior remains
available with ``--replan_interval 0``: a background forward can then replace
the unexecuted suffix of the current chunk. PPO uses only the executed prefix
(mask). GAE is computed when a full episode ends.

Reward:
    ``trajectory_rec`` scores coverage/overflow after every recorded episode;
    incremental visual scores are aligned to ACT macro steps before GAE.
    Legacy keyboard intervention reward remains available only when visual
    reward is disabled.

Example (ROS stack already up via 06_rl_real_discrete.sh):
    python3 rl/ppo_brush_real_discrete.py \\
        --ckpt_dir /data/yanjie/checkpoint/... \\
        --ckpt_name policy_last.ckpt
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import select
import shutil
import subprocess
import sys
import termios
import tempfile
import threading
import time
import tty
from collections import deque
from dataclasses import replace
from math import ceil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
WORKSPACE_ROOT = REPO_ROOT.parent
ROS2_SCRIPTS = WORKSPACE_ROOT / "ros2_ws" / "scripts"
for path in (REPO_ROOT, SCRIPTS_DIR, ROS2_SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def default_auto_welding_setup() -> str:
    env = str(os.environ.get("AUTO_WELDING_SETUP", "")).strip()
    candidates = [
        Path(env) if env else None,
        Path.home() / "Documents/auto_welding/install/local_setup.bash",
        Path("/home/shugen/Documents/auto_welding/install/local_setup.bash"),
    ]
    for path in candidates:
        if path is not None and path.is_file():
            return str(path)
    return str(Path.home() / "Documents/auto_welding/install/local_setup.bash")

import infer_brush_robot as infer  # noqa: E402
from episode_data_recorder import EpisodeDataRecorder  # noqa: E402
from brush_visual_reward import (  # noqa: E402
    BrushVisualRewardConfig,
    parse_roi,
    rewrite_transition_rewards,
    score_recorded_episode,
)
from ppo_gradient_accum import accumulated_ppo_update  # noqa: E402
from policy import decode_discrete_bin_indices  # noqa: E402
from utils import resolve_action_denorm_stats  # noqa: E402
from constants import TASK_CONFIGS  # noqa: E402


class BrushDiscreteActorCritic(nn.Module):
    """Value-head wrapper around a loaded discrete ACTPolicy (per-dim physical bins)."""

    def __init__(self, policy: nn.Module):
        super().__init__()
        if getattr(policy, "action_type", None) != "discrete":
            raise ValueError("BrushDiscreteActorCritic requires a discrete ACTPolicy")
        self.policy = policy
        hidden_dim = int(policy.model.action_head.in_features)
        self.num_action_bins = int(policy.num_action_bins)
        self.value_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.value_head[-1].weight)
        nn.init.zeros_(self.value_head[-1].bias)
        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1),
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1),
        )

    def _normalize_image(self, image: torch.Tensor) -> torch.Tensor:
        return (image - self.image_mean) / self.image_std

    def _decoder_features(
        self,
        qpos: torch.Tensor,
        image: torch.Tensor,
        task_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        model = self.policy.model
        image = self._normalize_image(image)
        bs = qpos.shape[0]
        latent_sample = torch.zeros(
            [bs, model.latent_dim], dtype=torch.float32, device=qpos.device
        )
        latent_input = model.latent_out_proj(latent_sample)
        all_cam_features = []
        all_cam_pos = []
        for cam_id, _ in enumerate(model.camera_names):
            features, pos = model.backbones[0](image[:, cam_id])
            all_cam_features.append(model.input_proj(features[0]))
            all_cam_pos.append(pos[0])
        src = torch.cat(all_cam_features, axis=3)
        pos = torch.cat(all_cam_pos, axis=3)
        proprio_input = model.input_proj_robot_state(qpos)
        task_input = model._task_input(qpos, task_id) if hasattr(model, "_task_input") else None
        return model.transformer(
            src,
            None,
            model.query_embed.weight,
            pos,
            latent_input,
            proprio_input,
            model.additional_pos_embed.weight,
            task_input=task_input,
        )[0]

    def _heads(
        self,
        qpos: torch.Tensor,
        image: torch.Tensor,
        task_id: torch.Tensor | None = None,
        action_horizon: int | None = None,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self._decoder_features(qpos, image, task_id=task_id)
        action_features = features if action_horizon is None else features[:, :action_horizon]
        logits = self.policy.model.action_head(action_features)
        logits = logits.view(*logits.shape[:-1], self.policy.model.state_dim, self.num_action_bins)
        temp = float(temperature)
        if not np.isfinite(temp) or temp <= 0:
            raise ValueError(f"temperature must be a finite positive number, got {temperature!r}")
        logits = logits / temp
        value = self.value_head(features.mean(dim=1))
        return logits, value

    def get_value(
        self,
        qpos: torch.Tensor,
        image: torch.Tensor,
        task_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, value = self._heads(qpos, image, task_id=task_id)
        return value

    def get_action_and_value(
        self,
        qpos: torch.Tensor,
        image: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
        action_horizon: int | None = None,
        task_id: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self._heads(
            qpos,
            image,
            task_id=task_id,
            action_horizon=action_horizon,
            temperature=temperature,
        )
        probs = Categorical(logits=logits)
        if action is None:
            action_bins = logits.argmax(dim=-1) if deterministic else probs.sample()
        elif action.dtype.is_floating_point:
            action_bins = self.policy.discretize_normalized_actions(action)
        else:
            action_bins = action.long()
        physical_action = decode_discrete_bin_indices(self.policy.action_bin_centers, action_bins)
        log_prob = probs.log_prob(action_bins)
        entropy = probs.entropy()
        return physical_action, log_prob, entropy, value


class StdinControlListener:
    """Responsive GUI-held-key listener with raw-TTY fallback."""

    UP = "up"
    DOWN = "down"
    QUIT = "quit"
    _RELEASE_DEBOUNCE_MS = 50
    _TTY_KEY_LEASE_SEC = 0.16

    def __init__(self, enabled: bool = True) -> None:
        self._requested = bool(enabled)
        self._fd: Optional[int] = None
        self._old_attrs = None
        self._lock = threading.Lock()
        self._held = {self.UP: False, self.DOWN: False}
        self._tty_held_until = {self.UP: 0.0, self.DOWN: 0.0}
        self._quit_requested = False
        self._gui_stop = threading.Event()
        self._gui_thread: threading.Thread | None = None
        self._gui_started = False

        tty_enabled = self._requested and sys.stdin.isatty()
        if tty_enabled:
            self._fd = sys.stdin.fileno()
            self._old_attrs = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
            while select.select([sys.stdin], [], [], 0.0)[0]:
                os.read(self._fd, 32)

        gui_enabled = self._requested and bool(os.environ.get("DISPLAY"))
        if gui_enabled:
            self._gui_thread = threading.Thread(
                target=self._run_gui,
                name="ppo_keyboard_gui",
                daemon=True,
            )
            self._gui_thread.start()
        self.enabled = tty_enabled or gui_enabled

    def _set_held(self, direction: str, held: bool) -> None:
        with self._lock:
            self._held[direction] = bool(held)

    def _clear_held(self) -> None:
        with self._lock:
            self._held[self.UP] = False
            self._held[self.DOWN] = False

    def _run_gui(self) -> None:
        try:
            import tkinter as tk
            from tkinter import ttk

            root = tk.Tk()
            root.title("PPO 键盘干预")
            root.geometry("500x270")
            root.minsize(460, 250)
            try:
                root.attributes("-topmost", True)
            except tk.TclError:
                pass
            status = tk.StringVar(value="停止")
            hint = tk.StringVar(value="请单击本窗口，再按住 ↑/↓ 或 W/S")
            frame = ttk.Frame(root, padding=20)
            frame.pack(fill=tk.BOTH, expand=True)
            ttk.Label(frame, text="PPO 末端 Z 键盘干预", font=("Sans", 18, "bold")).pack()
            ttk.Label(frame, text="按住 ↑/W：+Z    按住 ↓/S：-Z", font=("Sans", 14)).pack(pady=12)
            ttk.Label(frame, textvariable=status, font=("Sans", 26, "bold")).pack()
            ttk.Label(frame, textvariable=hint, foreground="#a33").pack(pady=12)
            ttk.Label(frame, text="q：急停训练；窗口失焦会立即清除按键状态").pack(side=tk.BOTTOM)

            release_jobs: dict[str, str] = {}

            def direction_for(keysym: str) -> str | None:
                key = keysym.lower()
                if key in ("up", "w"):
                    return self.UP
                if key in ("down", "s"):
                    return self.DOWN
                return None

            def refresh_status() -> None:
                with self._lock:
                    up = self._held[self.UP]
                    down = self._held[self.DOWN]
                status.set("+Z" if up and not down else ("-Z" if down and not up else "停止"))

            def cancel_release(direction: str) -> None:
                job = release_jobs.pop(direction, None)
                if job is not None:
                    try:
                        root.after_cancel(job)
                    except tk.TclError:
                        pass

            def confirm_release(direction: str) -> None:
                release_jobs.pop(direction, None)
                self._set_held(direction, False)
                refresh_status()

            def on_press(event):
                if event.keysym.lower() == "q":
                    with self._lock:
                        self._quit_requested = True
                    self._clear_held()
                    status.set("急停")
                    return "break"
                direction = direction_for(event.keysym)
                if direction is not None:
                    cancel_release(direction)
                    self._set_held(direction, True)
                    refresh_status()
                return "break"

            def on_release(event):
                direction = direction_for(event.keysym)
                if direction is not None:
                    cancel_release(direction)
                    release_jobs[direction] = root.after(
                        self._RELEASE_DEBOUNCE_MS,
                        lambda d=direction: confirm_release(d),
                    )
                return "break"

            def clear_for_focus_loss() -> None:
                for direction in list(release_jobs):
                    cancel_release(direction)
                self._clear_held()
                refresh_status()
                hint.set("窗口已失焦，干预停止；单击窗口后继续")

            def on_focus_out(event) -> None:
                if str(event.widget) == str(root):
                    root.after(20, clear_for_focus_loss)

            def check_stop() -> None:
                if self._gui_stop.is_set():
                    self._clear_held()
                    root.quit()
                    return
                root.after(50, check_stop)

            root.bind("<KeyPress>", on_press)
            root.bind("<KeyRelease>", on_release)
            root.bind("<FocusOut>", on_focus_out)
            root.protocol("WM_DELETE_WINDOW", lambda: (self._clear_held(), root.quit()))
            root.after(50, check_stop)
            root.after(150, lambda: (root.lift(), root.focus_force()))
            self._gui_started = True
            print("[kbd] 已打开 PPO 键盘干预窗口；请聚焦窗口后按住 ↑/↓ 或 W/S", flush=True)
            try:
                root.mainloop()
            finally:
                self._gui_started = False
                self._clear_held()
                try:
                    root.destroy()
                except tk.TclError:
                    pass
        except Exception as exc:
            self._clear_held()
            print(f"[kbd] 图形键盘窗口不可用，继续使用 infer 终端: {exc}", flush=True)

    @property
    def gui_active(self) -> bool:
        return bool(self._gui_started)

    def held_z_direction(self) -> int:
        with self._lock:
            return int(self._held[self.UP]) - int(self._held[self.DOWN])

    def tty_z_direction(self) -> int:
        now = time.monotonic()
        return int(now < self._tty_held_until[self.UP]) - int(
            now < self._tty_held_until[self.DOWN]
        )

    def poll_events(self) -> list[str]:
        if not self.enabled:
            return []
        events: list[str] = []
        if self._fd is not None:
            while select.select([sys.stdin], [], [], 0.0)[0]:
                chunk = os.read(self._fd, 32)
                text = chunk.decode(errors="ignore")
                if "q" in text.lower():
                    events.append(self.QUIT)
                if "\x1b[A" in text or "\x1bOA" in text or "w" in text.lower():
                    self._tty_held_until[self.UP] = (
                        time.monotonic() + self._TTY_KEY_LEASE_SEC
                    )
                if "\x1b[B" in text or "\x1bOB" in text or "s" in text.lower():
                    self._tty_held_until[self.DOWN] = (
                        time.monotonic() + self._TTY_KEY_LEASE_SEC
                    )
        with self._lock:
            if self._quit_requested:
                events.append(self.QUIT)
                self._quit_requested = False
            gui_up = self._held[self.UP]
            gui_down = self._held[self.DOWN]
        now = time.monotonic()
        up = gui_up or now < self._tty_held_until[self.UP]
        down = gui_down or now < self._tty_held_until[self.DOWN]
        if up and not down:
            events.append(self.UP)
        elif down and not up:
            events.append(self.DOWN)
        return events

    def close(self) -> None:
        self._gui_stop.set()
        self._clear_held()
        if self._gui_thread is not None:
            self._gui_thread.join(timeout=2.0)
        if self._fd is not None and self._old_attrs is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except termios.error:
                pass
        self._fd = None
        self._old_attrs = None
        self._tty_held_until[self.UP] = 0.0
        self._tty_held_until[self.DOWN] = 0.0
        self.enabled = False


class ReplayBatch(NamedTuple):
    qpos: torch.Tensor
    images: torch.Tensor
    actions: torch.Tensor
    old_logprobs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    old_values: torch.Tensor
    executed_len: torch.Tensor


class SampledChunk:
    """One ACT sample: decision-time obs + full chunk; only a prefix may be executed."""

    def __init__(
        self,
        qpos: torch.Tensor,
        image: torch.Tensor,
        action: torch.Tensor,
        logprob: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        self.qpos = qpos
        self.image = image
        self.action = action
        self.logprob = logprob
        self.value = value


class ExecutedStep(NamedTuple):
    stepped: bool
    keyboard_hit: bool
    quit_hit: bool
    target: np.ndarray | None
    action_source: str


class WorldModelTransitionRecorder:
    """Write obs/action/next-obs alignment for the bridge-recorded camera frames."""

    def __init__(
        self,
        session_dir: Path,
        camera_names: list[str],
        action_dim: int,
        pose_dim: int,
        metadata: dict[str, Any],
    ) -> None:
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self.session_dir / "world_model_transitions.csv"
        if csv_path.exists():
            suffix = time.strftime("%Y%m%d_%H%M%S")
            csv_path = self.session_dir / f"world_model_transitions_{suffix}.csv"
        self.csv_path = csv_path
        self.meta_path = csv_path.with_name(f"{csv_path.stem}_meta.json")
        self.action_dim = int(action_dim)
        self.pose_dim = int(pose_dim)
        self._handle = csv_path.open("w", newline="", encoding="utf-8", buffering=1)
        self._writer = csv.writer(self._handle)
        self._writer.writerow(
            [
                "episode_id",
                "step_id",
                "macro_id",
                "chunk_step",
                "obs_timestamp_us",
                "next_obs_timestamp_us",
                "action_source",
                "intervention",
                "reward",
                "done",
            ]
            + [f"action_{i}" for i in range(self.action_dim)]
            + [f"policy_action_{i}" for i in range(self.action_dim)]
            + [f"target_{i}" for i in range(self.pose_dim)]
            + [f"obs_pose_{i}" for i in range(self.pose_dim)]
            + [f"next_obs_pose_{i}" for i in range(self.pose_dim)]
        )
        camera_dirs = {
            "pool": "camera_pool",
            "pool1": "camera_pool1",
            "scan_2d": "camera_3d_2d",
            "paper_aruco": "camera_paper_aruco",
        }
        meta = {
            "schema_version": 1,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "transition_csv": csv_path.name,
            "transition_semantics": "obs_t + action_t -> obs_t_plus_1",
            "action_semantics": (
                "effective commanded TCP delta from obs_pose to the final target; "
                "when action_source=keyboard this replaces policy_action for training"
            ),
            "policy_action_semantics": (
                "raw physical action sampled from the discrete ACT chunk; diagnostics only"
            ),
            "rotation_delta": "wrapped to [-pi, pi]",
            "camera_names": list(camera_names),
            "image_path_templates": {
                name: (
                    f"{camera_dirs.get(name, f'camera_{name}')}/"
                    "{observation_timestamp_us}.*.jpg"
                )
                for name in camera_names
            },
            "note": (
                "Each row references the bridge-recorded pre/post observations by timestamp. "
                "Use action_* as the world-model action. policy_action_* is not executed when overridden."
            ),
            **metadata,
        }
        self.meta_path.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )

    @staticmethod
    def _values(value: np.ndarray, size: int) -> list[str]:
        flat = np.asarray(value, dtype=np.float64).reshape(-1)
        if flat.size != size:
            raise ValueError(f"world-model vector size mismatch: expected {size}, got {flat.size}")
        return [f"{float(item):.9f}" for item in flat]

    def record(
        self,
        *,
        episode_id: int,
        step_id: int,
        macro_id: int,
        chunk_step: int,
        obs_timestamp_us: int,
        next_obs_timestamp_us: int,
        action_source: str,
        intervention: bool,
        reward: float,
        done: bool,
        action: np.ndarray,
        policy_action: np.ndarray,
        target: np.ndarray,
        obs_pose: np.ndarray,
        next_obs_pose: np.ndarray,
    ) -> None:
        self._writer.writerow(
            [
                int(episode_id),
                int(step_id),
                int(macro_id),
                int(chunk_step),
                int(obs_timestamp_us),
                int(next_obs_timestamp_us),
                str(action_source),
                int(bool(intervention)),
                f"{float(reward):.9f}",
                int(bool(done)),
            ]
            + self._values(action, self.action_dim)
            + self._values(policy_action, self.action_dim)
            + self._values(target, self.pose_dim)
            + self._values(obs_pose, self.pose_dim)
            + self._values(next_obs_pose, self.pose_dim)
        )

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.flush()
            self._handle.close()


class AsyncChunkSampler:
    """Infer the next chunk on a worker thread while the current prefix is executed."""

    def __init__(
        self,
        agent: "BrushDiscreteActorCritic",
        device: torch.device,
        chunk_size: int,
        task_id: torch.Tensor | None,
        temperature: float,
        deterministic: bool,
    ) -> None:
        self.agent = agent
        self.device = device
        self.chunk_size = int(chunk_size)
        self.task_id = task_id
        self.temperature = float(temperature)
        self.deterministic = bool(deterministic)
        self._cv = threading.Condition()
        self._pending: tuple[torch.Tensor, torch.Tensor] | None = None
        self._result: SampledChunk | None = None
        self._busy = False
        self._stop = False
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._worker, name="act-chunk-infer", daemon=True)
        self._thread.start()

    def submit(self, qpos: torch.Tensor, image: torch.Tensor) -> None:
        with self._cv:
            self._raise_if_failed()
            self._pending = (qpos.detach().cpu().contiguous(), image.detach().cpu().contiguous())
            self._result = None
            self._cv.notify_all()

    def poll(self) -> SampledChunk | None:
        with self._cv:
            self._raise_if_failed()
            result = self._result
            self._result = None
            return result

    def wait(self, timeout_sec: float) -> SampledChunk:
        deadline = time.monotonic() + float(timeout_sec)
        with self._cv:
            while True:
                self._raise_if_failed()
                if self._result is not None:
                    result = self._result
                    self._result = None
                    return result
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._raise_if_failed()
                    raise TimeoutError("等待下一段 ACT chunk 推理超时")
                self._cv.wait(timeout=remaining)

    def idle(self) -> bool:
        with self._cv:
            return (not self._busy) and self._pending is None and self._result is None

    def drain(self, timeout_sec: float = 60.0) -> None:
        """Drop any in-flight / queued chunk so the next episode does not reuse it."""
        deadline = time.monotonic() + float(timeout_sec)
        with self._cv:
            self._raise_if_failed()
            self._pending = None
            while self._busy:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cv.wait(timeout=remaining)
            self._result = None

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        self._thread.join(timeout=5.0)

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise RuntimeError("后台 ACT 推理失败") from self._error

    def _worker(self) -> None:
        try:
            if self.device.type == "cuda" and torch.cuda.is_available():
                index = self.device.index
                if index is None:
                    index = torch.cuda.current_device()
                torch.cuda.set_device(index)
            while True:
                with self._cv:
                    while not self._stop and self._pending is None:
                        self._cv.wait()
                    if self._stop:
                        return
                    qpos_cpu, image_cpu = self._pending
                    self._pending = None
                    self._busy = True
                qpos = qpos_cpu.to(self.device, non_blocking=False)
                image = image_cpu.to(self.device, non_blocking=False)
                with torch.no_grad():
                    action, logprob, _, value = evaluate_action_elements(
                        self.agent,
                        qpos.unsqueeze(0),
                        image.unsqueeze(0),
                        action=None,
                        action_horizon=self.chunk_size,
                        task_id=self.task_id,
                        temperature=self.temperature,
                        deterministic=self.deterministic,
                    )
                result = SampledChunk(
                    qpos=qpos.detach().clone(),
                    image=image.detach().clone(),
                    action=action.squeeze(0).detach().clone(),
                    logprob=logprob.squeeze(0).detach().clone(),
                    value=value.flatten()[0].detach().clone(),
                )
                with self._cv:
                    if self._pending is None:
                        self._result = result
                    self._busy = False
                    self._cv.notify_all()
        except BaseException as exc:
            with self._cv:
                self._error = exc
                self._busy = False
                self._cv.notify_all()


class BrushPPOReplayBuffer:
    """FIFO replay of macro transitions; actions padded to chunk_size, loss uses executed_len."""

    def __init__(
        self,
        buffer_size: int,
        qpos_dim: int,
        image_shape: tuple[int, ...],
        chunk_size: int,
        action_dim: int,
        device: torch.device,
    ):
        self.buffer_size = int(buffer_size)
        self.chunk_size = int(chunk_size)
        self.device = device
        self.pos = 0
        self.full = False
        self.qpos = np.zeros((buffer_size, qpos_dim), dtype=np.float32)
        self.images = np.zeros((buffer_size, *image_shape), dtype=np.uint8)
        self.actions = np.zeros((buffer_size, chunk_size, action_dim), dtype=np.float32)
        self.old_logprobs = np.zeros((buffer_size, chunk_size, action_dim), dtype=np.float32)
        self.advantages = np.zeros((buffer_size,), dtype=np.float32)
        self.returns = np.zeros((buffer_size,), dtype=np.float32)
        self.old_values = np.zeros((buffer_size,), dtype=np.float32)
        self.executed_len = np.zeros((buffer_size,), dtype=np.int64)

    def size(self) -> int:
        return self.buffer_size if self.full else self.pos

    def add_batch(
        self,
        qpos: torch.Tensor,
        images: torch.Tensor,
        actions: torch.Tensor,
        old_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor,
        old_values: torch.Tensor,
        executed_len: torch.Tensor,
    ) -> None:
        batch_size = int(qpos.shape[0])
        qpos_np = qpos.detach().cpu().numpy().astype(np.float32)
        image_np = images.detach().cpu().clamp(0.0, 1.0).mul(255.0).round().byte().numpy()
        actions_np = actions.detach().cpu().numpy().astype(np.float32)
        logprobs_np = old_logprobs.detach().cpu().numpy().astype(np.float32)
        advantages_np = advantages.detach().cpu().numpy().astype(np.float32)
        returns_np = returns.detach().cpu().numpy().astype(np.float32)
        values_np = old_values.detach().cpu().numpy().astype(np.float32)
        executed_np = executed_len.detach().cpu().numpy().astype(np.int64)
        for i in range(batch_size):
            self.qpos[self.pos] = qpos_np[i]
            self.images[self.pos] = image_np[i]
            self.actions[self.pos] = actions_np[i]
            self.old_logprobs[self.pos] = logprobs_np[i]
            self.advantages[self.pos] = advantages_np[i]
            self.returns[self.pos] = returns_np[i]
            self.old_values[self.pos] = values_np[i]
            self.executed_len[self.pos] = int(executed_np[i])
            self.pos += 1
            if self.pos == self.buffer_size:
                self.full = True
                self.pos = 0

    def sample(self, batch_size: int, device: torch.device | None = None) -> ReplayBatch:
        if self.size() <= 0:
            raise ValueError("cannot sample from an empty replay buffer")
        batch_inds = np.random.randint(0, self.size(), size=batch_size)
        target_device = self.device if device is None else device
        return ReplayBatch(
            qpos=torch.as_tensor(self.qpos[batch_inds], device=target_device),
            images=torch.as_tensor(self.images[batch_inds], device=target_device),
            actions=torch.as_tensor(self.actions[batch_inds], device=target_device),
            old_logprobs=torch.as_tensor(self.old_logprobs[batch_inds], device=target_device),
            advantages=torch.as_tensor(self.advantages[batch_inds], device=target_device),
            returns=torch.as_tensor(self.returns[batch_inds], device=target_device),
            old_values=torch.as_tensor(self.old_values[batch_inds], device=target_device),
            executed_len=torch.as_tensor(self.executed_len[batch_inds], device=target_device),
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-robot replay PPO for discrete brush ACT")
    parser.add_argument("--ckpt_dir", required=True)
    parser.add_argument("--ckpt_name", default="policy_last.ckpt")
    parser.add_argument("--task_name", default="brush_tool_pose_2026_08_12_dualpool_paper_cmd_delta")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--resume", default="", help="optional ppo_actor_critic.pt to resume value/optimizer")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--chunk_size", type=int, default=50)
    parser.add_argument(
        "--replan_interval",
        type=int,
        default=50,
        help="chunk_size=与标准 infer 一致完整执行 chunk；0=推理就绪即切换；其他正数=固定执行该前缀长度",
    )
    parser.add_argument("--max_timesteps", type=int, default=300)
    parser.add_argument("--kl_weight", type=int, default=10)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dim_feedforward", type=int, default=3200)
    parser.add_argument("--discrete_decode", default="sample", choices=["argmax", "sample", "expectation"])
    parser.add_argument("--discrete_temperature", type=float, default=1.0)
    parser.add_argument("--no_qpos", action="store_true", default=True)
    parser.add_argument("--use_qpos", action="store_true")
    parser.add_argument("--observation_zmq", default="tcp://127.0.0.1:5554")
    parser.add_argument("--target_zmq", default="tcp://127.0.0.1:5555")
    parser.add_argument("--observation_timeout_sec", type=float, default=60.0)
    parser.add_argument("--sleep_sec", type=float, default=0.18)
    parser.add_argument("--target_delta_gain", type=float, default=1.0)
    parser.add_argument("--max_amplified_step_m", type=float, default=0.01)
    parser.add_argument("--print_action", default="delta", choices=["target", "delta"])
    parser.add_argument("--keyboard_stop", action="store_true", default=True)
    parser.add_argument("--no_keyboard_stop", action="store_true")
    parser.add_argument("--keyboard_z_step_m", type=float, default=0.005)
    parser.add_argument("--keyboard_penalty", type=float, default=-1.0)
    parser.add_argument("--image_width", type=int, default=320)
    parser.add_argument("--image_height", type=int, default=256)
    parser.add_argument(
        "--episode_record_root",
        default="/data/lcx_workspace/outputs/rl_data",
        help="one data_collect-style directory (including MP4s) is written per episode",
    )
    parser.add_argument("--record_targets_csv", default="/tmp/ppo_brush_real_discrete.csv")
    parser.add_argument("--record_world_model", action="store_true")
    parser.add_argument("--visual_reward", action="store_true",
                        help="replace keyboard reward with trajectory_rec coverage/overflow")
    parser.add_argument("--visual_reward_roi", default="250,180,1400,300")
    parser.add_argument("--visual_reference_frame", type=int, default=1)
    parser.add_argument("--visual_median_window", type=int, default=5)
    parser.add_argument("--visual_search_samples", type=int, default=12)
    parser.add_argument("--visual_overflow_coef", type=float, default=0.3)
    parser.add_argument("--visual_lateral_tolerance_ratio", type=float, default=0.5)
    parser.add_argument("--visual_contact_radius_ratio", type=float, default=0.5)
    parser.add_argument("--visual_max_connect_gap_frames", type=int, default=3)
    parser.add_argument("--visual_ink_min_darkening", type=int, default=35)
    parser.add_argument("--visual_ink_max_gray", type=int, default=55)
    parser.add_argument("--visual_ink_persistence_frames", type=int, default=2)
    parser.add_argument("--visual_overflow_margin_ratio", type=float, default=1.0)
    parser.add_argument("--visual_brush_exclusion_radius_ratio", type=float, default=2.0)
    parser.add_argument("--visual_template_report", default="")

    parser.add_argument(
        "--total_episodes",
        type=int,
        default=12,
        help="stop after this many complete episodes (warmup included)",
    )
    parser.add_argument(
        "--total_timesteps",
        type=int,
        default=3600,
        help="safety cap on PPO macro steps (worst case = total_episodes * max_timesteps)",
    )
    parser.add_argument("--replay_buffer_size", type=int, default=1200)
    parser.add_argument("--replay_warmup_episodes", type=int, default=4)
    parser.add_argument("--train_batch_size", type=int, default=12)
    parser.add_argument(
        "--train_microbatch_size",
        type=int,
        default=0,
        help="GPU microbatch; 0 uses train_batch_size (set below batch size for gradient accumulation)",
    )
    parser.add_argument("--train_steps_per_cycle", type=int, default=4)
    parser.add_argument("--collect_episodes_per_cycle", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-6)
    parser.add_argument("--anneal_lr", action="store_true", default=True)
    parser.add_argument("--no_anneal_lr", action="store_true")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--norm_adv", action="store_true", default=True)
    parser.add_argument("--no_norm_adv", action="store_true")
    parser.add_argument("--clip_coef", type=float, default=0.2)
    parser.add_argument("--clip_vloss", action="store_true", default=True)
    parser.add_argument("--no_clip_vloss", action="store_true")
    parser.add_argument("--ent_coef", type=float, default=0.0)
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--target_kl", type=float, default=None)

    parser.add_argument("--reset_lift_z_min_m", type=float, default=0.04)
    parser.add_argument("--reset_lift_z_max_m", type=float, default=0.06)
    parser.add_argument("--reset_xy_jitter_m", type=float, default=0.02)
    parser.add_argument("--reset_settle_sec", type=float, default=2.0)
    parser.add_argument("--reset_first", action="store_true", default=True)
    parser.add_argument("--no_reset_first", action="store_true")
    parser.add_argument("--prompt_reset", action="store_true", help="Enter=reset / c=skip / q=quit, like infer auto_loop")
    parser.add_argument(
        "--task_boundary_prompt",
        action="store_true",
        help="每 max_timesteps 步阻塞等待 c/d；d 开启新任务但保持末端位姿",
    )
    parser.add_argument("--skip_reset", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--ros_domain_id", default="9")
    parser.add_argument("--ros2_ws", default=str(WORKSPACE_ROOT / "ros2_ws"))
    parser.add_argument(
        "--auto_welding_setup",
        default=default_auto_welding_setup(),
    )
    parser.add_argument(
        "--training_config",
        default=str(WORKSPACE_ROOT / "ros2_ws" / "scripts" / "training_session_config.json"),
    )
    parser.add_argument("--save_every", type=int, default=1)
    return parser.parse_args()


def apply_bool_flags(args: argparse.Namespace) -> None:
    if args.use_qpos:
        args.no_qpos = False
    if args.no_keyboard_stop:
        args.keyboard_stop = False
    if args.no_anneal_lr:
        args.anneal_lr = False
    if args.no_norm_adv:
        args.norm_adv = False
    if args.no_clip_vloss:
        args.clip_vloss = False
    if args.no_reset_first:
        args.reset_first = False
    if args.dry_run:
        args.skip_reset = True


def to_infer_args(args: argparse.Namespace) -> argparse.Namespace:
    return SimpleNamespace(
        ckpt_dir=args.ckpt_dir,
        ckpt_name=args.ckpt_name,
        task_name=args.task_name,
        policy_class="ACT",
        device=args.device,
        chunk_size=args.chunk_size,
        action_lookahead=0,
        kl_weight=args.kl_weight,
        hidden_dim=args.hidden_dim,
        dim_feedforward=args.dim_feedforward,
        lr=args.learning_rate,
        lr_backbone=1e-5,
        backbone="resnet18",
        temporal_agg=False,
        num_tasks=0,
        task_id=args.task_id,
        action_type="auto",
        num_action_bins=0,
        action_bin_min=None,
        action_bin_max=None,
        discrete_decode=args.discrete_decode,
        discrete_temperature=args.discrete_temperature,
        io_backend="zmq",
        observation_zmq=args.observation_zmq,
        target_zmq=args.target_zmq,
        zmq_hwm=1,
        capture_scan=False,
        image_width=args.image_width,
        image_height=args.image_height,
        max_timesteps=args.max_timesteps,
        sleep_sec=args.sleep_sec,
        observation_timeout_sec=args.observation_timeout_sec,
        # Match infer_brush_robot.py defaults used by 02_infer_discrete.sh.
        max_step_m=0.01,
        max_step_rad=0.05,
        allow_large_steps=False,
        debug_chunk=True,
        record_targets_csv=args.record_targets_csv,
        print_action=args.print_action,
        keyboard_stop=args.keyboard_stop,
        target_delta_gain=args.target_delta_gain,
        max_amplified_step_m=args.max_amplified_step_m,
        no_qpos=bool(args.no_qpos) and not bool(args.use_qpos),
        use_qpos=bool(args.use_qpos),
        action_mode="auto",
        execute=False,
    )


def build_qpos_image(
    node: Any,
    device: torch.device,
    stats: dict[str, Any],
    state_dim: int,
    use_qpos: bool,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    current_pose = node.latest_pose.copy()
    if use_qpos:
        qpos_mean = np.asarray(stats["qpos_mean"], dtype=np.float32)
        qpos_std = np.asarray(stats["qpos_std"], dtype=np.float32)
        qpos_np = (current_pose - qpos_mean) / qpos_std
    else:
        qpos_np = np.zeros((state_dim,), dtype=np.float32)
    qpos = torch.from_numpy(qpos_np).float().to(device)
    image = node.build_image_tensor(device).squeeze(0)
    return qpos, image, current_pose


def wait_observation(node: Any, timeout_sec: float) -> None:
    node.trigger_scan_capture()
    node.wait_for_observation(timeout_sec)


def validate_visual_reward_frame(
    images: dict[str, np.ndarray], config: BrushVisualRewardConfig
) -> tuple[int, int]:
    """Fail before robot motion when the calibrated ROI cannot fit the paper frame."""
    frame = images.get("paper_aruco")
    if frame is None or np.asarray(frame).ndim < 2:
        raise RuntimeError("视觉 reward 缺少 paper_aruco 图像")
    height, width = np.asarray(frame).shape[:2]
    x, y, roi_width, roi_height = config.roi
    if x + roi_width > width or y + roi_height > height:
        raise RuntimeError(
            f"视觉 reward ROI {config.roi} 超出 paper_aruco payload {width}x{height}。"
            "当前 ROI 按 1920x1080 标定；请先执行 "
            "act/RUN_BRUSH/06_rl_real_discrete.sh kill，再重新 run，"
            "并确认 bridge 日志包含 payload=1920x1080。"
        )
    return width, height


def run_infer_reset(args: argparse.Namespace) -> int:
    if args.skip_reset:
        print("[reset] skip (dry-run / --skip_reset)")
        return 0
    ros2_ws = Path(args.ros2_ws)
    script = ros2_ws / "scripts" / "training_session.py"
    config = Path(args.training_config)
    auto_welding = Path(args.auto_welding_setup)
    setup = ros2_ws / "install" / "local_setup.bash"
    parts = [
        "unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH",
        f"export ROS_DOMAIN_ID={args.ros_domain_id}",
        "if command -v conda >/dev/null 2>&1; then conda deactivate >/dev/null 2>&1 || true; fi",
        r"""export PATH="$(echo "$PATH" | tr ':' '\n' | grep -v '/miniconda3/\|anaconda3/' | paste -sd: -)" """,
        "export PYTHON_BIN=/usr/bin/python3",
    ]
    if Path("/opt/ros/jazzy/setup.bash").is_file():
        parts.append("source /opt/ros/jazzy/setup.bash")
    if auto_welding.is_file():
        parts.append(f"source '{auto_welding}'")
    else:
        print(
            f"[reset] 找不到 auto_welding overlay: {auto_welding}；"
            "请 export AUTO_WELDING_SETUP=/home/shugen/Documents/auto_welding/install/local_setup.bash"
        )
    if setup.is_file():
        parts.append(f"source '{setup}'")
    parts.append(f"cd '{ros2_ws}'")
    parts.append(
        f"/usr/bin/python3 '{script}' -c '{config}' infer-reset "
        f"--lift-z-min-m '{args.reset_lift_z_min_m}' "
        f"--lift-z-max-m '{args.reset_lift_z_max_m}' "
        f"--xy-jitter-m '{args.reset_xy_jitter_m}'"
    )
    cmd = "; ".join(parts)
    print(
        f"[reset] infer-reset Z∈[{args.reset_lift_z_min_m},{args.reset_lift_z_max_m}]m "
        f"xy≤{args.reset_xy_jitter_m}m"
    )
    result = subprocess.run(["bash", "-lc", cmd], check=False)
    if result.returncode != 0:
        print(f"[reset] infer-reset 失败 exit={result.returncode}，仍继续")
    if args.reset_settle_sec > 0:
        print(f"[reset] settle {args.reset_settle_sec}s")
        time.sleep(float(args.reset_settle_sec))
    return int(result.returncode)


def prompt_reset_or_quit() -> str:
    print("[next] Enter=抬笔+XY reset 再继续；c=不reset继续；q=退出训练")
    try:
        answer = input().strip()
    except EOFError:
        return "q"
    if answer.lower() == "q":
        return "q"
    if answer.lower() == "c":
        return "c"
    return "reset"


def prompt_task_boundary() -> str:
    """Block at an episode boundary until the operator enters c or d."""
    print("输入c或者d", flush=True)
    print("[task] c=继续当前任务；d=开启新任务并保持当前末端位姿", flush=True)
    if sys.stdin.isatty():
        fd = sys.stdin.fileno()
        old_attrs = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while True:
                raw = os.read(fd, 1)
                answer = raw.decode("utf-8", errors="ignore").lower()
                if answer in ("c", "d"):
                    print(f"[task] selected={answer}", flush=True)
                    return answer
                print("输入c或者d", flush=True)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
    while True:
        try:
            answer = input().strip().lower()
        except EOFError as error:
            raise RuntimeError("等待输入c或者d时 stdin 已关闭") from error
        if answer in ("c", "d"):
            return answer
        print("输入c或者d", flush=True)


def append_episode_to_visual_session(
    cumulative_session_dir: Path,
    episode_session_dir: Path,
    frame_offset: int,
    *,
    skip_initial_frame: bool,
) -> int:
    """Append one episode as ordered symlinks without duplicating image data."""
    source_dir = Path(episode_session_dir) / "camera_paper_aruco"
    sources = sorted(source_dir.glob("*.jpg"))
    if not sources:
        raise RuntimeError(f"visual episode has no paper frames: {source_dir}")
    if skip_initial_frame:
        sources = sources[1:]
    target_dir = Path(cumulative_session_dir) / "camera_paper_aruco"
    target_dir.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(sources, frame_offset + 1):
        target = target_dir / f"{index:012d}.jpg"
        target.symlink_to(source.resolve())
    return frame_offset + len(sources)


def copy_infer_sidecar_files(ckpt_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("dataset_stats.pkl", "action_bin_bounds.csv"):
        src = ckpt_dir / name
        dst = output_dir / name
        if not src.is_file() or src.resolve() == dst.resolve():
            continue
        try:
            shutil.copy2(src, dst)
        except PermissionError:
            print(f"[warn] 无法写入 {dst}（权限不足），跳过 sidecar 复制")


def ensure_writable_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    probe = path / ".write_test"
    try:
        probe.write_text("", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        raise PermissionError(
            f"无法写入 output_dir={path}：{exc}\n"
            "请设置 RL_OUTPUT_DIR 到当前用户可写目录，例如 "
            "/data/lcx_workspace/act/outputs/ppo_real"
        ) from exc
    return path


def save_checkpoints(
    agent: BrushDiscreteActorCritic,
    optimizer: optim.Optimizer,
    output_dir: Path,
    global_step: int,
    extra: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    policy_path = output_dir / "policy_last.ckpt"
    ppo_path = output_dir / "ppo_actor_critic.pt"
    torch.save(agent.policy.state_dict(), policy_path)
    torch.save(
        {
            "policy": agent.policy.state_dict(),
            "value_head": agent.value_head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "global_step": global_step,
            **extra,
        },
        ppo_path,
    )
    print(f"[save] infer-compatible {policy_path}")
    print(f"[save] ppo resume {ppo_path}")


def maybe_writer(output_dir: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter

        log_dir = output_dir / "runs" / f"ppo_brush_real_{int(time.time())}"
        writer = SummaryWriter(str(log_dir))
        print(f"tensorboard: {log_dir}")
        return writer
    except Exception as exc:
        print(f"tensorboard 不可用，仅打印日志: {exc}")
        return None


def evaluate_action_elements(
    agent: BrushDiscreteActorCritic,
    qpos: torch.Tensor,
    image: torch.Tensor,
    action: torch.Tensor | None,
    action_horizon: int,
    task_id: torch.Tensor | None,
    temperature: float,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return agent.get_action_and_value(
        qpos,
        image,
        action=action,
        deterministic=deterministic,
        action_horizon=action_horizon,
        task_id=task_id,
        temperature=temperature,
    )


def main() -> int:
    args = parse_args()
    apply_bool_flags(args)
    if args.replay_buffer_size < args.train_batch_size:
        raise ValueError("--replay_buffer_size must be >= --train_batch_size")
    if args.train_microbatch_size <= 0:
        args.train_microbatch_size = args.train_batch_size
    if args.train_microbatch_size > args.train_batch_size:
        raise ValueError("--train_microbatch_size must be <= --train_batch_size")
    args.train_microbatch_size = int(args.train_microbatch_size)
    if args.replay_warmup_episodes <= 0:
        raise ValueError("--replay_warmup_episodes must be positive")
    if args.train_steps_per_cycle <= 0:
        raise ValueError("--train_steps_per_cycle must be positive")
    if args.collect_episodes_per_cycle <= 0:
        raise ValueError("--collect_episodes_per_cycle must be positive")
    if args.total_episodes <= args.replay_warmup_episodes:
        raise ValueError("--total_episodes must be > --replay_warmup_episodes")
    if args.visual_reward and not args.record_world_model:
        raise ValueError("--visual_reward requires --record_world_model for full episode frames")
    if args.visual_reference_frame <= 0:
        raise ValueError("--visual_reference_frame must be positive")
    if args.visual_median_window <= 0 or args.visual_search_samples < 2:
        raise ValueError("visual median/search parameters must be positive")
    if args.visual_overflow_coef < 0:
        raise ValueError("--visual_overflow_coef must be non-negative")
    if args.visual_lateral_tolerance_ratio <= 0 or args.visual_contact_radius_ratio <= 0:
        raise ValueError("visual tolerance/radius ratios must be positive")
    if args.visual_max_connect_gap_frames <= 0:
        raise ValueError("--visual_max_connect_gap_frames must be positive")
    if not 0 <= args.visual_ink_min_darkening <= 255 or not 0 <= args.visual_ink_max_gray <= 255:
        raise ValueError("visual ink thresholds must be in 0..255")
    if args.visual_ink_persistence_frames <= 0:
        raise ValueError("--visual_ink_persistence_frames must be positive")
    if args.visual_overflow_margin_ratio <= 0 or args.visual_brush_exclusion_radius_ratio < 0:
        raise ValueError("visual overflow margin must be positive and brush exclusion non-negative")
    if args.task_boundary_prompt and args.prompt_reset:
        raise ValueError("--task_boundary_prompt and --prompt_reset cannot be used together")

    visual_reward_config = BrushVisualRewardConfig(
        roi=parse_roi(args.visual_reward_roi),
        reference_frame=args.visual_reference_frame,
        median_window=args.visual_median_window,
        search_samples=args.visual_search_samples,
        overflow_coef=args.visual_overflow_coef,
        lateral_tolerance_ratio=args.visual_lateral_tolerance_ratio,
        contact_radius_ratio=args.visual_contact_radius_ratio,
        max_connect_gap_frames=args.visual_max_connect_gap_frames,
        ink_min_darkening=args.visual_ink_min_darkening,
        ink_max_gray=args.visual_ink_max_gray,
        ink_persistence_frames=args.visual_ink_persistence_frames,
        overflow_margin_ratio=args.visual_overflow_margin_ratio,
        brush_exclusion_radius_ratio=args.visual_brush_exclusion_radius_ratio,
        template_report=(Path(args.visual_template_report) if args.visual_template_report else None),
    )

    estimated_optimizer_steps = ceil(
        (args.total_episodes - args.replay_warmup_episodes) / args.collect_episodes_per_cycle
    ) * args.train_steps_per_cycle

    infer_args = to_infer_args(args)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用；请改 --device cpu")

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    policy, meta = infer.load_policy_and_stats(infer_args, device)
    stats = meta["stats"]
    camera_names = meta["camera_names"]
    state_dim = int(meta["state_dim"])
    chunk_size = int(meta["policy_config"]["num_queries"])
    adaptive_replan = int(args.replan_interval) == 0
    max_execute = int(args.replan_interval) if int(args.replan_interval) > 0 else chunk_size
    if max_execute > chunk_size:
        raise ValueError(f"--replan_interval ({max_execute}) > chunk_size ({chunk_size})")
    max_macros_per_episode = args.max_timesteps if adaptive_replan else ceil(args.max_timesteps / max_execute)
    min_buffer = int(args.replay_warmup_episodes) * int(max_macros_per_episode)
    if args.replay_buffer_size < min_buffer:
        print(
            f"WARNING: replay_buffer_size={args.replay_buffer_size} < "
            f"warmup_episodes*max_macros_per_episode={min_buffer}，"
            f"已把 buffer 扩到 {min_buffer} 以免 warmup 被 FIFO 冲掉"
        )
        args.replay_buffer_size = min_buffer
    min_macro_budget = int(args.total_episodes) * int(max_macros_per_episode)
    if args.total_timesteps < min_macro_budget:
        print(
            f"WARNING: total_timesteps={args.total_timesteps} < "
            f"total_episodes*max_macros_per_episode={min_macro_budget}，"
            f"已把宏步上限改到 {min_macro_budget}，否则 warmup 可能填不满"
        )
        args.total_timesteps = min_macro_budget
    if infer_args.action_type != "discrete":
        raise RuntimeError(f"需要 discrete 权重，当前 action_type={infer_args.action_type!r}")
    expected_cams = ["pool", "pool1", "paper_aruco"]
    if list(camera_names) != expected_cams:
        print(
            f"WARNING: 期望三相机 {expected_cams}（对齐 02_infer_discrete.sh），"
            f"当前 task 相机={list(camera_names)}"
        )

    action_mean, action_std, _ = resolve_action_denorm_stats(stats)
    action_mode = infer.resolve_action_mode(infer_args, TASK_CONFIGS[args.task_name])
    use_qpos = infer.resolve_use_qpos(infer_args, stats)
    task_id = None
    num_tasks = int(meta["policy_config"].get("num_tasks", 0) or 0)
    if num_tasks > 0:
        task_id = torch.tensor([args.task_id], dtype=torch.long, device=device)

    if args.discrete_decode == "expectation":
        print("WARNING: PPO 需要可计算 logprob，expectation 解码已改为 sample")
        args.discrete_decode = "sample"
        infer_args.discrete_decode = "sample"

    agent = BrushDiscreteActorCritic(policy).to(device)
    agent.eval()
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    output_dir = ensure_writable_dir(Path(args.output_dir or "/data/lcx_workspace/outputs/rl/ppo_brush_real/ppo_real"))
    copy_infer_sidecar_files(Path(args.ckpt_dir), output_dir)
    with (output_dir / "args.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True, default=str)
    if args.resume:
        resume_path = Path(args.resume)
        payload = torch.load(resume_path, map_location=device)
        if "value_head" in payload:
            agent.value_head.load_state_dict(payload["value_head"])
        if "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        print(f"resumed value/optimizer from {resume_path}")

    node = infer.ZmqRobotIO(infer_args, camera_names)
    publisher = infer.ZmqTargetPublisher(args.target_zmq, 1)
    writer = maybe_writer(output_dir)
    live_intervention = (not args.visual_reward) and (not args.prompt_reset) and (
        args.keyboard_z_step_m != 0
    )
    keys = StdinControlListener(enabled=live_intervention)
    quit_listener = infer.StdinQuitListener(enabled=args.keyboard_stop and not keys.enabled)
    stop_training = False
    sampler = AsyncChunkSampler(
        agent,
        device,
        chunk_size=chunk_size,
        task_id=task_id,
        temperature=args.discrete_temperature,
        deterministic=(args.discrete_decode == "argmax"),
    )
    active_episode_recorder: EpisodeDataRecorder | None = None
    visual_task_id = 0
    task_transition_macro_ids: list[int] = []
    task_internal_len = 0
    task_macro_len = 0
    task_segment_id = 1
    task_episode_dirs: list[Path] = []
    task_visual_session_dir: Path | None = None
    task_visual_frame_count = 0

    try:
        node.wait_for_ready()
        if args.visual_reward:
            paper_width, paper_height = validate_visual_reward_frame(
                node.latest_images, visual_reward_config
            )
            print(f"视觉 reward 预检通过: paper_aruco={paper_width}x{paper_height}")
        if args.record_world_model:
            recording_scope = (
                "每个300步 episode 独立保存目录/视频，视觉状态跨目录累计"
                if args.task_boundary_prompt
                else "每个 episode 独立保存数据+视频"
            )
            print(f"{recording_scope}: {Path(args.episode_record_root)}")
        if args.visual_reward:
            print(
                "视觉 reward: trajectory_rec；"
                f"ROI={visual_reward_config.roi} coverage-overflow*{visual_reward_config.overflow_coef:g}；"
                "episode 结束后回填逐步增量 reward，再计算 GAE"
            )
        print(f"已加载策略: {Path(args.ckpt_dir) / args.ckpt_name}")
        print(f"RL 权重保存目录: {output_dir}  （不覆盖原始 ckpt）")
        print(f"  - {output_dir / 'policy_last.ckpt'}  可直接给 02_infer_discrete.sh 推理")
        print(f"  - {output_dir / 'ppo_actor_critic.pt'}  含 value_head + optimizer，可用 --resume")
        print(f"相机: {camera_names}（对齐 02_infer_discrete：pool=pool0，paper_aruco=paper）")
        print(f"action_mode={action_mode} use_qpos={int(use_qpos)} decode={args.discrete_decode}")
        print(
            f"PPO replay: total_episodes={args.total_episodes} total_macros={args.total_timesteps} "
            f"buffer={args.replay_buffer_size} warmup_episodes={args.replay_warmup_episodes} "
            f"logical_batch={args.train_batch_size} microbatch={args.train_microbatch_size} "
            f"accum_steps={ceil(args.train_batch_size / args.train_microbatch_size)} train/cycle={args.train_steps_per_cycle} "
            f"collect_episodes/cycle={args.collect_episodes_per_cycle} lr={args.learning_rate} "
            f"max_timesteps={args.max_timesteps}"
        )
        replan_text = (
            "adaptive（新 chunk 就绪即丢弃旧剩余）"
            if adaptive_replan
            else f"fixed-prefix={max_execute}（chunk_size 时与 02 infer 一致）"
        )
        print(f"replan: {replan_text}，chunk={chunk_size}；GAE 在整轮 episode 结束时计算")
        if args.task_boundary_prompt:
            print(
                f"任务分段模式：每 {args.max_timesteps} 内部步暂停；"
                "c=同任务续写且累计视觉 reward，d=新任务并保持当前末端位姿"
            )
        print(
            f"reset: Z∈[{args.reset_lift_z_min_m},{args.reset_lift_z_max_m}]m "
            f"xy≤{args.reset_xy_jitter_m}m settle={args.reset_settle_sec}s"
        )
        if keys.enabled:
            reward_note = (
                "reward 仍由视觉算法计算" if args.visual_reward
                else f"有方向键则该宏步 reward={args.keyboard_penalty}，否则 0"
            )
            print(
                f"键盘优先于当前一步策略：↑/w=+Z {args.keyboard_z_step_m * 1000:.1f}mm，"
                f"↓/s=-Z；{reward_note}；q=急停并结束训练",
                flush=True,
            )
        elif quit_listener.enabled:
            print("键盘急停已启用：在 infer 窗口按 q 立即停止推理和训练")
        elif not sys.stdin.isatty() and not args.visual_reward:
            print("WARNING: stdin 不是 TTY，键盘 Z 控制不可用，宏步 reward 恒为 0")

        if args.reset_first:
            if args.prompt_reset and prompt_reset_or_quit() == "q":
                return 0
            run_infer_reset(args)
            wait_observation(node, args.observation_timeout_sec)

        next_qpos, next_image, current_pose = build_qpos_image(
            node, device, stats, state_dim, use_qpos
        )
        previous_target = current_pose.copy()
        next_obs_timestamp_us = getattr(node, "latest_observation_timestamp_us", None)
        if next_obs_timestamp_us is None:
            raise RuntimeError("observation response is missing a timestamp")

        replay_buffer = BrushPPOReplayBuffer(
            args.replay_buffer_size,
            qpos_dim=int(next_qpos.shape[0]),
            image_shape=tuple(next_image.shape),
            chunk_size=chunk_size,
            action_dim=state_dim,
            device=device,
        )

        global_step = 0
        episode_id = 0
        episode_return = 0.0
        episode_macro_len = 0
        episode_internal_len = 0
        infer_run_id = int(time.time() * 1000)
        seq = 0
        pending_keyboard_dz = 0.0
        pending_keyboard_source: str | None = None
        start_time = time.time()
        latest_episodic_return: float | None = None
        latest_episodic_macro_length: int | None = None
        latest_episodic_internal_length: int | None = None
        latest_episode_count = 0
        reward_window: deque[float] = deque(maxlen=20)
        optimizer_step = 0
        pg_loss = torch.tensor(0.0, device=device)
        v_loss = torch.tensor(0.0, device=device)
        entropy_loss = torch.tensor(0.0, device=device)
        old_approx_kl = torch.tensor(0.0, device=device)
        approx_kl = torch.tensor(0.0, device=device)

        def observe() -> tuple[torch.Tensor, torch.Tensor, np.ndarray, int]:
            wait_observation(node, args.observation_timeout_sec)
            qpos, image, pose = build_qpos_image(node, device, stats, state_dim, use_qpos)
            timestamp_us = getattr(node, "latest_observation_timestamp_us", None)
            if timestamp_us is None:
                raise RuntimeError("observation response is missing a timestamp")
            return qpos, image, pose, int(timestamp_us)

        def consume_keys() -> tuple[float, bool, bool]:
            dz = 0.0
            keyboard_hit = False
            quit_hit = quit_listener.poll_quit()
            for event in keys.poll_events():
                if event == StdinControlListener.QUIT:
                    quit_hit = True
                elif event == StdinControlListener.UP:
                    dz += float(args.keyboard_z_step_m)
                    keyboard_hit = True
                elif event == StdinControlListener.DOWN:
                    dz -= float(args.keyboard_z_step_m)
                    keyboard_hit = True
            return dz, keyboard_hit, quit_hit

        def send_target(target: np.ndarray) -> None:
            nonlocal previous_target, seq
            seq += 1
            publisher.send_target(seq, target, infer_run_id)
            previous_target = target.copy()

        def execute_one_step(
            raw_action: np.ndarray,
            current: np.ndarray,
            runtime: dict[str, Any],
        ) -> ExecutedStep:
            nonlocal previous_target, seq, episode_internal_len, pending_keyboard_dz
            nonlocal pending_keyboard_source
            dz, keyboard_hit, qhit = consume_keys()
            if pending_keyboard_dz != 0.0:
                if not keyboard_hit:
                    dz = pending_keyboard_dz
                pending_keyboard_dz = 0.0
                pending_keyboard_source = None
                keyboard_hit = True
            manual_commanded = False
            if qhit:
                return ExecutedStep(False, keyboard_hit, True, None, "none")
            if keyboard_hit:
                manual_commanded = True
                target = current.astype(np.float32).copy()
                target[2] += dz
                print(
                    f"[kbd] skip policy this step, Z {dz * 1000:+.1f}mm → z={target[2]:.4f}",
                    flush=True,
                )
            else:
                target = infer.denorm_action_to_target(
                    raw_action, current, action_mean, action_std, action_mode
                )
                target = infer.apply_target_delta_gain(target, previous_target, infer_args, runtime)
            infer.validate_target(previous_target, target, infer_args)
            pending_reward = float(args.keyboard_penalty) if keyboard_hit else 0.0
            reward_text = (
                "visual_pending" if args.visual_reward else f"{pending_reward:.3f}"
            )
            if args.print_action == "delta":
                delta = target.astype(np.float64) - current.astype(np.float64)
                delta[3:] = infer.wrap_angle(delta[3:])
                pose_text = infer.format_pose(delta.astype(np.float32))
                kind = "delta"
            else:
                pose_text = infer.format_pose(target)
                kind = "target"
            skipped = "  skip_policy" if manual_commanded else ""
            print(
                f"[{episode_internal_len + 1:04d}/{args.max_timesteps}] {kind} {pose_text}  "
                f"reward={reward_text}{skipped}",
                flush=True,
            )
            send_target(target)
            episode_internal_len += 1
            quit_hit = False
            if args.sleep_sec > 0:
                deadline = time.monotonic() + float(args.sleep_sec)
                while time.monotonic() < deadline:
                    extra_dz, _, extra_q = consume_keys()
                    if extra_q:
                        quit_hit = True
                        break
                    if extra_dz != 0.0:
                        gui_direction = keys.held_z_direction()
                        source = "gui" if gui_direction != 0 else "tty"
                        changed = extra_dz != pending_keyboard_dz or source != pending_keyboard_source
                        pending_keyboard_dz = extra_dz
                        pending_keyboard_source = source
                        if changed:
                            print(
                                f"[kbd:{source}] 已排队 Z {extra_dz * 1000:+.1f}mm；下一步跳过 policy 并执行",
                                flush=True,
                            )
                    elif keys.gui_active and pending_keyboard_source == "gui":
                        pending_keyboard_dz = 0.0
                        pending_keyboard_source = None
                    time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
            action_source = "keyboard" if manual_commanded else "policy"
            return ExecutedStep(
                True,
                keyboard_hit,
                quit_hit,
                previous_target.copy(),
                action_source,
            )

        def finish_episode(
            quit_hit: bool, *, start_new_task: bool = True
        ) -> None:
            nonlocal previous_target, next_qpos, next_image, next_obs_timestamp_us
            nonlocal episode_id, episode_return, episode_macro_len, episode_internal_len
            nonlocal infer_run_id, seq, pending_keyboard_dz, pending_keyboard_source
            nonlocal latest_episodic_return, stop_training
            nonlocal latest_episodic_macro_length, latest_episodic_internal_length
            nonlocal latest_episode_count
            latest_episodic_return = episode_return
            latest_episodic_macro_length = episode_macro_len
            latest_episodic_internal_length = episode_internal_len
            latest_episode_count = episode_id + 1
            reward_window.append(episode_return)
            print(
                f"[REWARD] episode={episode_id} episode_return={episode_return:.4f} "
                f"macro_len={episode_macro_len} internal_len={episode_internal_len}",
                flush=True,
            )
            if writer is not None:
                writer.add_scalar("charts/episodic_return", episode_return, global_step)
                writer.add_scalar("charts/episodic_macro_length", episode_macro_len, global_step)
                writer.add_scalar("charts/episodic_internal_length", episode_internal_len, global_step)
                writer.add_scalar("charts/episode_count", latest_episode_count, global_step)
            if quit_hit:
                print("[急停] 已结束本轮并停止训练")
                stop_training = True
            elif args.task_boundary_prompt:
                task_action = "d 新任务" if start_new_task else "c 继续当前任务"
                print(
                    f"[reset] skip physical reset: {task_action}，保持当前末端位姿",
                    flush=True,
                )
            elif args.prompt_reset:
                choice = prompt_reset_or_quit()
                if choice == "q":
                    stop_training = True
                elif choice == "reset":
                    run_infer_reset(args)
            else:
                run_infer_reset(args)
            if not stop_training:
                next_qpos, next_image, pose, next_obs_timestamp_us = observe()
                previous_target = pose.copy()
            sampler.drain(args.observation_timeout_sec)
            episode_id += 1
            episode_return = 0.0
            episode_macro_len = 0
            episode_internal_len = 0
            infer_run_id = int(time.time() * 1000)
            seq = 0
            pending_keyboard_dz = 0.0
            pending_keyboard_source = None

        def commit_episode_gae(
            ep_qpos: list[torch.Tensor],
            ep_images: list[torch.Tensor],
            ep_actions: list[torch.Tensor],
            ep_logprobs: list[torch.Tensor],
            ep_rewards: list[float],
            ep_values: list[torch.Tensor],
            ep_executed: list[int],
        ) -> int:
            n = len(ep_rewards)
            if n <= 0:
                return 0
            rewards_t = torch.tensor(ep_rewards, device=device, dtype=torch.float32)
            values_t = torch.stack(ep_values)
            advantages = torch.zeros_like(rewards_t)
            lastgaelam = torch.zeros((), device=device)
            for t in reversed(range(n)):
                if t == n - 1:
                    nextnonterminal = 0.0
                    nextvalues = torch.zeros((), device=device)
                else:
                    nextnonterminal = 1.0
                    nextvalues = values_t[t + 1]
                delta = rewards_t[t] + args.gamma * nextvalues * nextnonterminal - values_t[t]
                lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + values_t
            replay_buffer.add_batch(
                torch.stack(ep_qpos),
                torch.stack(ep_images),
                torch.stack(ep_actions),
                torch.stack(ep_logprobs),
                advantages,
                returns,
                values_t,
                torch.tensor(ep_executed, device=device, dtype=torch.int64),
            )
            if writer is not None:
                writer.add_scalar("charts/replay_buffer_size", replay_buffer.size(), global_step)
                writer.add_scalar("charts/episode_executed_len_mean", float(np.mean(ep_executed)), global_step)
            print(
                f"[GAE] episode macros={n} executed_len mean={float(np.mean(ep_executed)):.2f} "
                f"min={min(ep_executed)} max={max(ep_executed)}",
                flush=True,
            )
            return n

        def apply_visual_result(
            visual_result: Any,
            task_transition_macro_ids: list[int],
            ep_rewards: list[float],
            ep_global_steps: list[int],
            macro_offset: int,
            context: str,
        ) -> float:
            expected_macros = macro_offset + len(ep_rewards)
            if len(visual_result.macro_rewards) != expected_macros:
                raise RuntimeError(
                    "visual cumulative macro reward alignment mismatch: "
                    f"{len(visual_result.macro_rewards)} != {expected_macros}"
                )
            ep_rewards[:] = visual_result.macro_rewards[macro_offset:expected_macros]
            macro_last_step: dict[int, int] = {}
            for step_id, macro_id in enumerate(task_transition_macro_ids):
                macro_last_step[macro_id] = step_id
            for local_macro_id, reward in enumerate(ep_rewards):
                task_macro_id = macro_offset + local_macro_id
                metric = visual_result.step_metrics[macro_last_step[task_macro_id]]
                log_step = ep_global_steps[local_macro_id]
                if writer is not None:
                    writer.add_scalar("charts/step_reward", reward, log_step)
                    writer.add_scalar("charts/coverage", metric["coverage"], log_step)
                    writer.add_scalar("charts/converge", metric["converge"], log_step)
                    writer.add_scalar("charts/overflow", metric["overflow"], log_step)
                    writer.add_scalar(
                        "charts/overflow_paint_ratio",
                        metric["overflow_paint_ratio"],
                        log_step,
                    )
                    writer.add_scalar("charts/visual_score", metric["score"], log_step)
                print(
                    f"[VISUAL] {context} episode={episode_id} "
                    f"macro={local_macro_id + 1} task_macro={task_macro_id + 1} "
                    f"reward={reward:+.6f} coverage={metric['coverage']:.4f} "
                    f"overflow={metric['overflow']:.4f} score={metric['score']:.4f}",
                    flush=True,
                )
            final = visual_result.final_metrics
            print(
                f"[VISUAL] {context} final coverage={final['coverage']:.4f} "
                f"overflow={final['overflow']:.4f} score={final['score']:.4f} "
                f"report={visual_result.score_report}",
                flush=True,
            )
            return float(sum(ep_rewards))

        def collect_one_episode() -> int:
            nonlocal visual_reward_config
            nonlocal global_step, next_qpos, next_image, previous_target
            nonlocal episode_return, episode_macro_len, stop_training
            nonlocal visual_task_id, task_internal_len, task_macro_len, task_segment_id
            nonlocal task_transition_macro_ids, task_episode_dirs
            nonlocal task_visual_session_dir, task_visual_frame_count

            ep_qpos: list[torch.Tensor] = []
            ep_images: list[torch.Tensor] = []
            ep_actions: list[torch.Tensor] = []
            ep_logprobs: list[torch.Tensor] = []
            ep_rewards: list[float] = []
            ep_global_steps: list[int] = []
            nonlocal active_episode_recorder
            ep_values: list[torch.Tensor] = []
            ep_executed: list[int] = []

            current_chunk = None
            sampler.drain(args.observation_timeout_sec)
            sampler.submit(next_qpos, next_image)
            current_chunk = sampler.wait(args.observation_timeout_sec)
            next_chunk: SampledChunk | None = None
            infer_submitted = False
            quit_hit = False
            done = False
            current_pose = node.latest_pose.copy()
            current_obs_timestamp_us = int(next_obs_timestamp_us)
            if args.record_world_model:
                if active_episode_recorder is not None:
                    raise RuntimeError("previous episode recorder is still active")
                active_episode_recorder = EpisodeDataRecorder(
                    Path(args.episode_record_root),
                    episode_id=episode_id,
                    camera_names=list(camera_names),
                    action_dim=state_dim,
                    pose_dim=int(current_pose.size),
                    frames_to_video_script=ROS2_SCRIPTS / "frames_to_video.py",
                    metadata={
                        "task_name": args.task_name,
                        "task_id": args.task_id,
                        "checkpoint": str(Path(args.ckpt_dir) / args.ckpt_name),
                        "action_mode": action_mode,
                        "image_width": args.image_width,
                        "image_height": args.image_height,
                        "max_timesteps": args.max_timesteps,
                        "mode": "ppo_real_episode",
                        "task_boundary_mode": bool(args.task_boundary_prompt),
                        "visual_task_id": visual_task_id,
                        "reward_source": "trajectory_rec_visual" if args.visual_reward else "keyboard",
                        "visual_reward_roi": list(visual_reward_config.roi),
                        "visual_overflow_coef": visual_reward_config.overflow_coef,
                        "visual_overflow_mode": "target_pill_pixel_area",
                        "visual_ink_min_darkening": visual_reward_config.ink_min_darkening,
                        "visual_ink_max_gray": visual_reward_config.ink_max_gray,
                        "visual_ink_persistence_frames": visual_reward_config.ink_persistence_frames,
                        "visual_overflow_margin_ratio": visual_reward_config.overflow_margin_ratio,
                        "visual_brush_exclusion_radius_ratio": visual_reward_config.brush_exclusion_radius_ratio,
                    },
                )
                active_episode_recorder.record_observation(
                    current_obs_timestamp_us, current_pose, node.latest_images
                )

            while not stop_training and not done and not quit_hit:
                runtime = {"target_delta_gain_anchor": None}
                keyboard_hit = False
                executed_len = 0
                chunk_np = current_chunk.action.detach().cpu().numpy()
                max_steps = min(max_execute, int(chunk_np.shape[0]))

                while executed_len < max_steps:
                    chunk_step = executed_len
                    obs_pose = current_pose.copy()
                    obs_timestamp_us = current_obs_timestamp_us
                    execution = execute_one_step(
                        chunk_np[chunk_step],
                        current_pose,
                        runtime,
                    )
                    keyboard_hit = keyboard_hit or execution.keyboard_hit
                    quit_hit = execution.quit_hit
                    if not execution.stepped:
                        break
                    executed_len += 1
                    task_internal_len += 1
                    done = episode_internal_len >= args.max_timesteps

                    fresh_qpos, fresh_image, fresh_pose, fresh_timestamp_us = observe()
                    if execution.target is None:
                        raise RuntimeError("executed step is missing its final target")
                    effective_action = execution.target.astype(np.float64) - obs_pose.astype(np.float64)
                    effective_action[3:] = infer.wrap_angle(effective_action[3:])
                    if active_episode_recorder is not None:
                        active_episode_recorder.record_observation(
                            fresh_timestamp_us, fresh_pose, node.latest_images
                        )
                        active_episode_recorder.record_transition(
                            episode_id=episode_id,
                            step_id=task_internal_len - 1,
                            macro_id=task_macro_len,
                            chunk_step=chunk_step,
                            obs_timestamp_us=obs_timestamp_us,
                            next_obs_timestamp_us=fresh_timestamp_us,
                            action_source=execution.action_source,
                            intervention=execution.keyboard_hit,
                            # Visual rewards are computed after the complete
                            # episode and rewritten into this CSV before GAE.
                            reward=(
                                0.0 if args.visual_reward else
                                (float(args.keyboard_penalty) if execution.keyboard_hit else 0.0)
                            ),
                            done=done or quit_hit,
                            action=effective_action,
                            policy_action=chunk_np[chunk_step],
                            target=execution.target,
                            obs_pose=obs_pose,
                            next_obs_pose=fresh_pose,
                        )
                    task_transition_macro_ids.append(task_macro_len)
                    current_pose = fresh_pose
                    current_obs_timestamp_us = fresh_timestamp_us
                    if quit_hit or done:
                        break
                    if adaptive_replan and not infer_submitted:
                        sampler.submit(fresh_qpos, fresh_image)
                        infer_submitted = True
                    if adaptive_replan:
                        next_chunk = sampler.poll()
                        if next_chunk is not None and executed_len >= 1:
                            leftover = max_steps - executed_len
                            if leftover > 0 and executed_len > 1:
                                print(
                                    f"[replan] 新 chunk 就绪，丢弃旧 chunk 剩余 {leftover} 步 "
                                    f"(已执行 {executed_len})",
                                    flush=True,
                                )
                            break

                if executed_len <= 0:
                    break

                global_step += 1
                reward = (
                    0.0 if args.visual_reward else
                    (float(args.keyboard_penalty) if keyboard_hit else 0.0)
                )
                episode_return += reward
                episode_macro_len += 1
                task_macro_len += 1
                ep_global_steps.append(global_step)
                ep_qpos.append(current_chunk.qpos.detach())
                ep_images.append(current_chunk.image.detach())
                ep_actions.append(current_chunk.action.detach())
                ep_logprobs.append(current_chunk.logprob.detach())
                ep_rewards.append(reward)
                ep_values.append(current_chunk.value.detach())
                ep_executed.append(int(executed_len))
                if writer is not None:
                    writer.add_scalar("charts/keyboard_hit", float(keyboard_hit), global_step)
                    if not args.visual_reward:
                        writer.add_scalar("charts/step_reward", reward, global_step)
                    writer.add_scalar("charts/executed_len", float(executed_len), global_step)
                reward_label = "pending_visual" if args.visual_reward else f"{reward:.3f}"
                print(
                    f"[REWARD] global_step={global_step} reward={reward_label} "
                    f"keyboard={int(keyboard_hit)} executed_len={executed_len} "
                    f"episode={episode_id} macro={episode_macro_len}",
                    flush=True,
                )

                if quit_hit or done:
                    break
                if next_chunk is None:
                    if not infer_submitted:
                        sampler.submit(fresh_qpos, fresh_image)
                        infer_submitted = True
                    next_chunk = sampler.wait(args.observation_timeout_sec)
                current_chunk = next_chunk
                next_qpos = current_chunk.qpos
                next_image = current_chunk.image
                next_chunk = None
                infer_submitted = False

            continue_task = False
            if not quit_hit and args.task_boundary_prompt:
                choice = prompt_task_boundary()
                continue_task = choice == "c"

            episode_session_dir: Path | None = None
            if active_episode_recorder is not None:
                episode_session_dir = active_episode_recorder.session_dir
                active_episode_recorder.close(final_transition_done=not quit_hit)
                active_episode_recorder = None

            if quit_hit:
                print("[急停] 跳过未完成 episode 的视觉评分和 PPO replay")
                finish_episode(True)
                return 0

            if args.visual_reward:
                if episode_session_dir is None:
                    raise RuntimeError("visual reward episode has no recorder directory")
                if task_visual_session_dir is None:
                    task_visual_session_dir = Path(
                        tempfile.mkdtemp(
                            prefix=f"ppo_brush_visual_task_{visual_task_id:04d}_"
                        )
                    )
                task_visual_frame_count = append_episode_to_visual_session(
                    task_visual_session_dir,
                    episode_session_dir,
                    task_visual_frame_count,
                    skip_initial_frame=bool(task_episode_dirs),
                )
                task_episode_dirs.append(episode_session_dir)
                context = (
                    f"task={visual_task_id} segment={task_segment_id}"
                    if continue_task
                    else "task_final"
                )
                print(
                    f"[VISUAL] cumulative episode scoring: {episode_session_dir} "
                    f"frames={task_visual_frame_count}",
                    flush=True,
                )
                visual_result = score_recorded_episode(
                    task_visual_session_dir,
                    task_transition_macro_ids,
                    visual_reward_config,
                    detector_output_dir=episode_session_dir / "trajectory_rec_reward",
                    score_report_path=episode_session_dir / "visual_reward.json",
                    rewrite_rewards=False,
                )
                for task_episode_dir in task_episode_dirs:
                    rewrite_transition_rewards(
                        task_episode_dir / "world_model_transitions.csv",
                        visual_result.step_rewards,
                    )
                macro_offset = task_macro_len - episode_macro_len
                episode_return = apply_visual_result(
                    visual_result,
                    task_transition_macro_ids,
                    ep_rewards,
                    ep_global_steps,
                    macro_offset,
                    context,
                )
                visual_reward_config = replace(
                    visual_reward_config,
                    template_report=(
                        visual_result.detector_report
                        if continue_task or not args.task_boundary_prompt
                        else None
                    ),
                    prefer_template=(
                        continue_task and args.task_boundary_prompt
                    ),
                )

            committed = commit_episode_gae(
                ep_qpos, ep_images, ep_actions, ep_logprobs, ep_rewards, ep_values, ep_executed
            )
            if continue_task:
                task_segment_id += 1
            else:
                visual_task_id += 1
                task_transition_macro_ids.clear()
                task_internal_len = 0
                task_macro_len = 0
                task_segment_id = 1
                task_episode_dirs.clear()
                task_visual_session_dir = None
                task_visual_frame_count = 0
            finish_episode(False, start_new_task=not continue_task)
            return committed

        def collect_episodes(n_episodes: int) -> int:
            collected_eps = 0
            for _ in range(int(n_episodes)):
                if stop_training:
                    break
                collect_one_episode()
                collected_eps += 1
            return collected_eps

        def budget_reached() -> bool:
            return latest_episode_count >= args.total_episodes or global_step >= args.total_timesteps

        def train_replay_batch(cycle: int, cycle_train_step: int) -> bool:
            nonlocal optimizer_step, pg_loss, v_loss, entropy_loss, old_approx_kl, approx_kl
            if args.anneal_lr:
                frac = 1.0 - optimizer_step / max(estimated_optimizer_steps, 1)
                optimizer.param_groups[0]["lr"] = max(frac, 0.0) * args.learning_rate

            data = replay_buffer.sample(args.train_batch_size, device=torch.device("cpu"))
            result = accumulated_ppo_update(
                agent=agent,
                optimizer=optimizer,
                data=data,
                args=args,
                device=device,
                chunk_size=chunk_size,
                task_id=task_id,
                evaluate_fn=evaluate_action_elements,
            )
            pg_loss = result.pg_loss
            v_loss = result.v_loss
            entropy_loss = result.entropy
            old_approx_kl = result.old_approx_kl
            approx_kl = result.approx_kl
            clipfrac = result.clipfrac
            explained_var = result.explained_var
            if not result.updated:
                print(
                    f"skip optimizer_step={optimizer_step + 1}, "
                    f"approx_kl={approx_kl:.6f} > target_kl={args.target_kl:.6f}"
                )
                if writer is not None:
                    writer.add_scalar(
                        "optimizer_step/skipped_target_kl", 1.0, optimizer_step + 1
                    )
                return False

            optimizer_step += 1
            print(
                f"cycle={cycle}, cycle_train_step={cycle_train_step}, "
                f"optimizer_step={optimizer_step}, global_step={global_step}, "
                f"replay_size={replay_buffer.size()}, logical_batch={args.train_batch_size}, "
                f"microbatch={args.train_microbatch_size}, pg_loss={pg_loss:.6f}, "
                f"v_loss={v_loss:.6f}, entropy_loss={entropy_loss:.6f}, "
                f"approx_kl={approx_kl:.6f}"
            )
            if writer is not None:
                writer.add_scalar("optimizer_step/losses/value_loss", v_loss, optimizer_step)
                writer.add_scalar("optimizer_step/losses/policy_loss", pg_loss, optimizer_step)
                writer.add_scalar("optimizer_step/losses/entropy", entropy_loss, optimizer_step)
                writer.add_scalar("optimizer_step/losses/old_approx_kl", old_approx_kl, optimizer_step)
                writer.add_scalar("optimizer_step/losses/approx_kl", approx_kl, optimizer_step)
                writer.add_scalar("optimizer_step/losses/clipfrac", clipfrac, optimizer_step)
                writer.add_scalar("optimizer_step/losses/explained_variance", explained_var, optimizer_step)
                writer.add_scalar("optimizer_step/charts/replay_buffer_size", replay_buffer.size(), optimizer_step)
                writer.add_scalar("optimizer_step/charts/learning_rate", optimizer.param_groups[0]["lr"], optimizer_step)
                writer.add_scalar("optimizer_step/charts/episode_count", latest_episode_count, optimizer_step)
                if latest_episodic_return is not None:
                    writer.add_scalar("optimizer_step/episodic_return", latest_episodic_return, optimizer_step)
                    writer.add_scalar(
                        "optimizer_step/episodic_macro_length", latest_episodic_macro_length, optimizer_step
                    )
                    writer.add_scalar(
                        "optimizer_step/episodic_internal_length",
                        latest_episodic_internal_length,
                        optimizer_step,
                    )
                writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
                writer.add_scalar("losses/value_loss", v_loss, global_step)
                writer.add_scalar("losses/policy_loss", pg_loss, global_step)
                writer.add_scalar("losses/entropy", entropy_loss, global_step)
                writer.add_scalar("losses/old_approx_kl", old_approx_kl, global_step)
                writer.add_scalar("losses/approx_kl", approx_kl, global_step)
                writer.add_scalar("losses/clipfrac", clipfrac, global_step)
                writer.add_scalar("losses/explained_variance", explained_var, global_step)
            return True

        cycle = 0
        print(
            f"warming up {args.replay_warmup_episodes} complete episodes "
            f"(max_timesteps={args.max_timesteps}/ep, then PPO updates)"
        )
        collect_episodes(args.replay_warmup_episodes)
        while not stop_training:
            if replay_buffer.size() >= args.train_batch_size:
                cycle += 1
                for cycle_train_step in range(1, args.train_steps_per_cycle + 1):
                    train_replay_batch(cycle, cycle_train_step)
            else:
                print(
                    f"[warn] replay_size={replay_buffer.size()} < batch={args.train_batch_size}，跳过本轮更新"
                )
            sps = int(global_step / max(1e-6, time.time() - start_time))
            print(
                f"cycle={cycle} SPS={sps} global_step={global_step}/{args.total_timesteps} "
                f"episodes={latest_episode_count}/{args.total_episodes}"
            )
            if writer is not None:
                writer.add_scalar("charts/SPS", sps, global_step)
            if cycle % max(1, args.save_every) == 0:
                save_checkpoints(
                    agent,
                    optimizer,
                    output_dir,
                    global_step,
                    {"cycle": cycle, "episode_id": episode_id},
                )
            if budget_reached():
                print(
                    f"budget reached: episodes={latest_episode_count}/{args.total_episodes} "
                    f"macros={global_step}/{args.total_timesteps}"
                )
                break
            collect_episodes(args.collect_episodes_per_cycle)

        save_checkpoints(
            agent,
            optimizer,
            output_dir,
            global_step,
            {"cycle": cycle, "episode_id": episode_id},
        )
        return 0
    finally:
        if active_episode_recorder is not None:
            active_episode_recorder.close()
        sampler.close()
        keys.close()
        quit_listener.close()
        publisher.close()
        node.shutdown()
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    raise SystemExit(main())
