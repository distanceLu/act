#!/usr/bin/env python3
"""Real-robot PPO fine-tuning for discrete command-delta ACT.

Infer / reset I/O matches ``RUN_BRUSH/02_infer_discrete.sh``:
  three cameras (pool, pool1, paper_aruco), ZMQ observation/target,
  physical per-dim bins, delta TCP, infer-reset.
PPO replay / GAE / clipped loss matches ``rl/ppo_draw_triangle_discrete_replay.py``.

Keyboard (infer 窗口):
  ↑ / ↓ 控制 TCP Z；该宏步 reward = keyboard_penalty，否则 0。
  q 急停本轮并结束训练。

Example (ROS stack already up via 06_rl_real_discrete.sh):
    python3 rl/ppo_brush_real_discrete.py \\
        --ckpt_dir /data/yanjie/checkpoint/... \\
        --ckpt_name policy_last.ckpt
"""

from __future__ import annotations

import argparse
import json
import os
import random
import select
import shutil
import subprocess
import sys
import termios
import time
import tty
from collections import deque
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

import infer_brush_robot as infer  # noqa: E402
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
    """TTY 非阻塞：↑=+Z、↓=-Z、q=急停。"""

    UP = "up"
    DOWN = "down"
    QUIT = "quit"

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled) and sys.stdin.isatty()
        self._fd: Optional[int] = None
        self._old_attrs = None
        if not self.enabled:
            return
        self._fd = sys.stdin.fileno()
        self._old_attrs = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        while select.select([sys.stdin], [], [], 0.0)[0]:
            os.read(self._fd, 1)

    def poll_events(self) -> list[str]:
        if not self.enabled or self._fd is None:
            return []
        events: list[str] = []
        while select.select([sys.stdin], [], [], 0.0)[0]:
            ch = os.read(self._fd, 1)
            if ch in (b"q", b"Q"):
                events.append(self.QUIT)
                continue
            if ch == b"\x1b":
                seq = ch
                if select.select([sys.stdin], [], [], 0.02)[0]:
                    seq += os.read(self._fd, 8)
                if seq.startswith((b"\x1b[A", b"\x1bOA")):
                    events.append(self.UP)
                elif seq.startswith((b"\x1b[B", b"\x1bOB")):
                    events.append(self.DOWN)
                continue
            if ch in (b"w", b"W"):
                events.append(self.UP)
            elif ch in (b"s", b"S"):
                events.append(self.DOWN)
        return events

    def close(self) -> None:
        if self._fd is not None and self._old_attrs is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except termios.error:
                pass
        self._fd = None
        self._old_attrs = None
        self.enabled = False


class ReplayBatch(NamedTuple):
    qpos: torch.Tensor
    images: torch.Tensor
    actions: torch.Tensor
    old_logprobs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    old_values: torch.Tensor


class BrushPPOReplayBuffer:
    """FIFO replay of macro transitions; same layout as DrawTrianglePPOReplayBuffer."""

    def __init__(
        self,
        buffer_size: int,
        qpos_dim: int,
        image_shape: tuple[int, ...],
        replan_interval: int,
        action_dim: int,
        device: torch.device,
    ):
        self.buffer_size = int(buffer_size)
        self.device = device
        self.pos = 0
        self.full = False
        self.qpos = np.zeros((buffer_size, qpos_dim), dtype=np.float32)
        self.images = np.zeros((buffer_size, *image_shape), dtype=np.uint8)
        self.actions = np.zeros((buffer_size, replan_interval, action_dim), dtype=np.float32)
        self.old_logprobs = np.zeros((buffer_size, replan_interval, action_dim), dtype=np.float32)
        self.advantages = np.zeros((buffer_size,), dtype=np.float32)
        self.returns = np.zeros((buffer_size,), dtype=np.float32)
        self.old_values = np.zeros((buffer_size,), dtype=np.float32)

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
    ) -> None:
        batch_size = int(qpos.shape[0])
        qpos_np = qpos.detach().cpu().numpy().astype(np.float32)
        image_np = images.detach().cpu().clamp(0.0, 1.0).mul(255.0).round().byte().numpy()
        actions_np = actions.detach().cpu().numpy().astype(np.float32)
        logprobs_np = old_logprobs.detach().cpu().numpy().astype(np.float32)
        advantages_np = advantages.detach().cpu().numpy().astype(np.float32)
        returns_np = returns.detach().cpu().numpy().astype(np.float32)
        values_np = old_values.detach().cpu().numpy().astype(np.float32)
        for i in range(batch_size):
            self.qpos[self.pos] = qpos_np[i]
            self.images[self.pos] = image_np[i]
            self.actions[self.pos] = actions_np[i]
            self.old_logprobs[self.pos] = logprobs_np[i]
            self.advantages[self.pos] = advantages_np[i]
            self.returns[self.pos] = returns_np[i]
            self.old_values[self.pos] = values_np[i]
            self.pos += 1
            if self.pos == self.buffer_size:
                self.full = True
                self.pos = 0

    def sample(self, batch_size: int) -> ReplayBatch:
        if self.size() <= 0:
            raise ValueError("cannot sample from an empty replay buffer")
        batch_inds = np.random.randint(0, self.size(), size=batch_size)
        return ReplayBatch(
            qpos=torch.as_tensor(self.qpos[batch_inds], device=self.device),
            images=torch.as_tensor(self.images[batch_inds], device=self.device).float() / 255.0,
            actions=torch.as_tensor(self.actions[batch_inds], device=self.device),
            old_logprobs=torch.as_tensor(self.old_logprobs[batch_inds], device=self.device),
            advantages=torch.as_tensor(self.advantages[batch_inds], device=self.device),
            returns=torch.as_tensor(self.returns[batch_inds], device=self.device),
            old_values=torch.as_tensor(self.old_values[batch_inds], device=self.device),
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
    parser.add_argument("--replan_interval", type=int, default=0, help="0 = use chunk_size")
    parser.add_argument("--max_timesteps", type=int, default=150)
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
    parser.add_argument("--record_targets_csv", default="/tmp/ppo_brush_real_discrete.csv")

    parser.add_argument("--total_timesteps", type=int, default=120, help="PPO macro steps")
    parser.add_argument("--replay_buffer_size", type=int, default=128)
    parser.add_argument("--replay_warmup_steps", type=int, default=12)
    parser.add_argument("--train_batch_size", type=int, default=12)
    parser.add_argument("--train_steps_per_cycle", type=int, default=4)
    parser.add_argument("--collect_steps_per_cycle", type=int, default=4)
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

    parser.add_argument("--reset_lift_z_min_m", type=float, default=0.05)
    parser.add_argument("--reset_lift_z_max_m", type=float, default=0.10)
    parser.add_argument("--reset_xy_jitter_m", type=float, default=0.02)
    parser.add_argument("--reset_settle_sec", type=float, default=2.0)
    parser.add_argument("--reset_first", action="store_true", default=True)
    parser.add_argument("--no_reset_first", action="store_true")
    parser.add_argument("--prompt_reset", action="store_true", help="Enter=reset / c=skip / q=quit, like infer auto_loop")
    parser.add_argument("--skip_reset", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--ros_domain_id", default="9")
    parser.add_argument("--ros2_ws", default=str(WORKSPACE_ROOT / "ros2_ws"))
    parser.add_argument(
        "--auto_welding_setup",
        default=str(Path.home() / "Documents/auto_welding/install/local_setup.bash"),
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
        max_step_m=0.25,
        max_step_rad=0.5,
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


def copy_infer_sidecar_files(ckpt_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("dataset_stats.pkl", "action_bin_bounds.csv"):
        src = ckpt_dir / name
        dst = output_dir / name
        if src.is_file() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)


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
    if args.replay_warmup_steps < args.train_batch_size:
        raise ValueError("--replay_warmup_steps must be >= --train_batch_size")
    if args.train_steps_per_cycle <= 0:
        raise ValueError("--train_steps_per_cycle must be positive")
    if args.collect_steps_per_cycle <= 0:
        raise ValueError("--collect_steps_per_cycle must be positive")
    if args.total_timesteps <= args.replay_warmup_steps:
        raise ValueError("--total_timesteps must be > --replay_warmup_steps")

    estimated_optimizer_steps = ceil(
        (args.total_timesteps - args.replay_warmup_steps) / args.collect_steps_per_cycle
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
    replan_interval = int(args.replan_interval or chunk_size)
    if replan_interval > chunk_size:
        raise ValueError(f"--replan_interval ({replan_interval}) > chunk_size ({chunk_size})")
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

    output_dir = Path(args.output_dir or (Path(args.ckpt_dir) / "ppo_real"))
    copy_infer_sidecar_files(Path(args.ckpt_dir), output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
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
    live_keys = (not args.prompt_reset) and (args.keyboard_stop or args.keyboard_z_step_m != 0)
    keys = StdinControlListener(enabled=live_keys)
    stop_training = False

    try:
        node.wait_for_ready()
        print(f"已加载策略: {Path(args.ckpt_dir) / args.ckpt_name}")
        print(f"RL 权重保存目录: {output_dir}  （不覆盖原始 ckpt）")
        print(f"  - {output_dir / 'policy_last.ckpt'}  可直接给 02_infer_discrete.sh 推理")
        print(f"  - {output_dir / 'ppo_actor_critic.pt'}  含 value_head + optimizer，可用 --resume")
        print(f"相机: {camera_names}（对齐 02_infer_discrete：pool=pool0，paper_aruco=paper）")
        print(f"action_mode={action_mode} use_qpos={int(use_qpos)} decode={args.discrete_decode}")
        print(
            f"PPO replay: total={args.total_timesteps} buffer={args.replay_buffer_size} "
            f"warmup={args.replay_warmup_steps} batch={args.train_batch_size} "
            f"train/cycle={args.train_steps_per_cycle} collect/cycle={args.collect_steps_per_cycle} "
            f"lr={args.learning_rate}"
        )
        print(
            f"reset: Z∈[{args.reset_lift_z_min_m},{args.reset_lift_z_max_m}]m "
            f"xy≤{args.reset_xy_jitter_m}m settle={args.reset_settle_sec}s"
        )
        if keys.enabled:
            print(
                f"键盘优先于当前一步策略（请聚焦 infer 窗口）：↑/w=+Z {args.keyboard_z_step_m * 1000:.1f}mm，"
                f"↓/s=-Z {args.keyboard_z_step_m * 1000:.1f}mm；该步不发推理动作，只动 Z，下一步恢复推理。"
                f"有方向键则该宏步 reward={args.keyboard_penalty}，否则 0；q=急停并结束训练",
                flush=True,
            )
        elif not sys.stdin.isatty():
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
        next_done = torch.zeros((), device=device)

        replay_buffer = BrushPPOReplayBuffer(
            args.replay_buffer_size,
            qpos_dim=int(next_qpos.shape[0]),
            image_shape=tuple(next_image.shape),
            replan_interval=replan_interval,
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

        def observe() -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
            wait_observation(node, args.observation_timeout_sec)
            return build_qpos_image(node, device, stats, state_dim, use_qpos)

        def consume_keys() -> tuple[float, bool, bool]:
            dz = 0.0
            keyboard_hit = False
            quit_hit = False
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

        def execute_chunk(action_chunk: np.ndarray) -> tuple[bool, bool, bool]:
            nonlocal previous_target, seq, episode_internal_len, infer_run_id
            runtime = {"target_delta_gain_anchor": None}
            quit_hit = False
            keyboard_hit = False
            for i, raw_action in enumerate(action_chunk):
                dz, kbd, qhit = consume_keys()
                keyboard_hit = keyboard_hit or kbd
                if qhit:
                    quit_hit = True
                    break
                if i > 0:
                    _, _, pose_i = observe()
                    current = pose_i
                else:
                    current = node.latest_pose.copy()
                if dz != 0.0:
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
                if args.print_action == "delta":
                    delta = target.astype(np.float64) - current.astype(np.float64)
                    delta[3:] = infer.wrap_angle(delta[3:])
                    pose_text = infer.format_pose(delta.astype(np.float32))
                    kind = "delta"
                else:
                    pose_text = infer.format_pose(target)
                    kind = "target"
                skipped = "  skip_policy" if dz != 0.0 else ""
                print(
                    f"[{episode_internal_len + 1:04d}/{args.max_timesteps}] {kind} {pose_text}  "
                    f"reward={pending_reward:.3f}{skipped}",
                    flush=True,
                )
                send_target(target)
                episode_internal_len += 1
                if args.sleep_sec > 0:
                    deadline = time.monotonic() + float(args.sleep_sec)
                    while time.monotonic() < deadline:
                        extra_dz, extra_kbd, extra_q = consume_keys()
                        keyboard_hit = keyboard_hit or extra_kbd
                        if extra_q:
                            quit_hit = True
                            break
                        if extra_dz != 0.0:
                            nudged = previous_target.copy()
                            nudged[2] += extra_dz
                            infer.validate_target(previous_target, nudged, infer_args)
                            print(
                                f"[kbd] skip remaining sleep, Z {extra_dz * 1000:+.1f}mm → z={nudged[2]:.4f}  "
                                f"reward={float(args.keyboard_penalty):.3f}",
                                flush=True,
                            )
                            send_target(nudged)
                        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
                    if quit_hit:
                        break
                if episode_internal_len >= args.max_timesteps:
                    break
            done = episode_internal_len >= args.max_timesteps
            return done, quit_hit, keyboard_hit

        def finish_episode(quit_hit: bool) -> None:
            nonlocal previous_target, next_qpos, next_image
            nonlocal episode_id, episode_return, episode_macro_len, episode_internal_len
            nonlocal infer_run_id, seq, latest_episodic_return, stop_training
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
            elif args.prompt_reset:
                choice = prompt_reset_or_quit()
                if choice == "q":
                    stop_training = True
                elif choice == "reset":
                    run_infer_reset(args)
            else:
                run_infer_reset(args)
            if not stop_training:
                next_qpos, next_image, pose = observe()
                previous_target = pose.copy()
            episode_id += 1
            episode_return = 0.0
            episode_macro_len = 0
            episode_internal_len = 0
            infer_run_id = int(time.time() * 1000)
            seq = 0

        def collect_rollout(num_steps: int) -> int:
            nonlocal global_step, next_qpos, next_image, next_done, previous_target
            nonlocal episode_return, episode_macro_len, stop_training

            rollout_qpos = []
            rollout_images = []
            rollout_actions = []
            rollout_logprobs = []
            rollout_rewards = []
            rollout_dones = []
            rollout_values = []

            collected = 0
            for _step in range(num_steps):
                if stop_training:
                    break
                global_step += 1
                collected += 1
                rollout_qpos.append(next_qpos.clone())
                rollout_images.append(next_image.clone())
                rollout_dones.append(next_done.clone())

                with torch.no_grad():
                    action, logprob_elem, _, value = evaluate_action_elements(
                        agent,
                        next_qpos.unsqueeze(0),
                        next_image.unsqueeze(0),
                        action=None,
                        action_horizon=replan_interval,
                        task_id=task_id,
                        temperature=args.discrete_temperature,
                        deterministic=(args.discrete_decode == "argmax"),
                    )
                    rollout_values.append(value.flatten()[0])
                rollout_actions.append(action.squeeze(0).clone())
                rollout_logprobs.append(logprob_elem.squeeze(0).clone())

                chunk_np = rollout_actions[-1].detach().cpu().numpy()
                done, quit_hit, keyboard_hit = execute_chunk(chunk_np)
                reward = float(args.keyboard_penalty) if keyboard_hit else 0.0
                rollout_rewards.append(reward)
                episode_return += reward
                episode_macro_len += 1
                next_done = torch.tensor(float(done or quit_hit), device=device)
                if writer is not None:
                    writer.add_scalar("charts/keyboard_hit", float(keyboard_hit), global_step)
                    writer.add_scalar("charts/step_reward", reward, global_step)
                print(
                    f"[REWARD] global_step={global_step}  reward={reward:.3f}  "
                    f"keyboard={int(keyboard_hit)}  episode_return={episode_return:.3f}  "
                    f"episode={episode_id} macro={episode_macro_len}",
                    flush=True,
                )

                if done or quit_hit:
                    finish_episode(quit_hit)
                else:
                    next_qpos, next_image, pose = observe()
                    previous_target = pose.copy()

            if collected <= 0:
                return 0

            with torch.no_grad():
                next_value = agent.get_value(
                    next_qpos.unsqueeze(0), next_image.unsqueeze(0), task_id=task_id
                ).reshape(-1)[0]

            rollout_qpos_t = torch.stack(rollout_qpos)
            rollout_images_t = torch.stack(rollout_images)
            rollout_actions_t = torch.stack(rollout_actions)
            rollout_logprobs_t = torch.stack(rollout_logprobs)
            rollout_rewards_t = torch.tensor(rollout_rewards, device=device, dtype=torch.float32)
            rollout_dones_t = torch.stack(rollout_dones)
            rollout_values_t = torch.stack(rollout_values)
            advantages = torch.zeros_like(rollout_rewards_t)
            lastgaelam = torch.zeros((), device=device)
            for t in reversed(range(collected)):
                if t == collected - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - rollout_dones_t[t + 1]
                    nextvalues = rollout_values_t[t + 1]
                delta = rollout_rewards_t[t] + args.gamma * nextvalues * nextnonterminal - rollout_values_t[t]
                lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + rollout_values_t
            replay_buffer.add_batch(
                rollout_qpos_t,
                rollout_images_t,
                rollout_actions_t,
                rollout_logprobs_t,
                advantages,
                returns,
                rollout_values_t,
            )
            if writer is not None:
                writer.add_scalar("charts/replay_buffer_size", replay_buffer.size(), global_step)
            return collected

        def train_replay_batch(cycle: int, cycle_train_step: int) -> bool:
            nonlocal optimizer_step, pg_loss, v_loss, entropy_loss, old_approx_kl, approx_kl
            if args.anneal_lr:
                frac = 1.0 - optimizer_step / max(estimated_optimizer_steps, 1)
                optimizer.param_groups[0]["lr"] = max(frac, 0.0) * args.learning_rate

            data = replay_buffer.sample(args.train_batch_size)
            task_mb = None
            if task_id is not None:
                task_mb = task_id.expand(args.train_batch_size)
            _, newlogprob_elem, entropy_elem, newvalue = evaluate_action_elements(
                agent,
                data.qpos,
                data.images,
                action=data.actions,
                action_horizon=replan_interval,
                task_id=task_mb,
                temperature=args.discrete_temperature,
            )
            logratio = newlogprob_elem - data.old_logprobs
            ratio = logratio.exp()
            with torch.no_grad():
                old_approx_kl = (-logratio).mean()
                approx_kl = ((ratio - 1) - logratio).mean()
                clipfrac = ((ratio - 1.0).abs() > args.clip_coef).float().mean().item()

            skip_update = args.target_kl is not None and approx_kl.item() > args.target_kl
            if skip_update:
                print(
                    f"skip optimizer_step={optimizer_step + 1}, "
                    f"approx_kl={approx_kl.item():.6f} > target_kl={args.target_kl:.6f}"
                )
                if writer is not None:
                    writer.add_scalar("optimizer_step/skipped_target_kl", 1.0, optimizer_step + 1)
                return False

            mb_advantages = data.advantages
            if args.norm_adv:
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                    mb_advantages.std(unbiased=False) + 1e-8
                )
            adv = mb_advantages.unsqueeze(1).unsqueeze(2)
            pg_loss1 = -adv * ratio
            pg_loss2 = -adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            newvalue = newvalue.view(-1)
            if args.clip_vloss:
                v_loss_unclipped = (newvalue - data.returns) ** 2
                v_clipped = data.old_values + torch.clamp(
                    newvalue - data.old_values,
                    -args.clip_coef,
                    args.clip_coef,
                )
                v_loss_clipped = (v_clipped - data.returns) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
            else:
                v_loss = 0.5 * ((newvalue - data.returns) ** 2).mean()

            entropy_loss = entropy_elem.mean()
            loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * v_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
            optimizer.step()
            optimizer_step += 1

            y_pred = data.old_values.detach().cpu().numpy()
            y_true = data.returns.detach().cpu().numpy()
            var_y = np.var(y_true)
            explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
            print(
                f"cycle={cycle}, cycle_train_step={cycle_train_step}, "
                f"optimizer_step={optimizer_step}, global_step={global_step}, "
                f"replay_size={replay_buffer.size()}, pg_loss={pg_loss.item():.6f}, "
                f"v_loss={v_loss.item():.6f}, entropy_loss={entropy_loss.item():.6f}, "
                f"approx_kl={approx_kl.item():.6f}"
            )
            if writer is not None:
                writer.add_scalar("optimizer_step/losses/value_loss", v_loss.item(), optimizer_step)
                writer.add_scalar("optimizer_step/losses/policy_loss", pg_loss.item(), optimizer_step)
                writer.add_scalar("optimizer_step/losses/entropy", entropy_loss.item(), optimizer_step)
                writer.add_scalar("optimizer_step/losses/old_approx_kl", old_approx_kl.item(), optimizer_step)
                writer.add_scalar("optimizer_step/losses/approx_kl", approx_kl.item(), optimizer_step)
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
                writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
                writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
                writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
                writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
                writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
                writer.add_scalar("losses/clipfrac", clipfrac, global_step)
                writer.add_scalar("losses/explained_variance", explained_var, global_step)
            return True

        cycle = 0
        print(f"warming up replay buffer with {args.replay_warmup_steps} macro steps")
        collect_rollout(args.replay_warmup_steps)
        while global_step < args.total_timesteps and not stop_training:
            cycle += 1
            if replay_buffer.size() >= args.train_batch_size:
                for cycle_train_step in range(1, args.train_steps_per_cycle + 1):
                    train_replay_batch(cycle, cycle_train_step)
            else:
                print(f"[warn] replay_size={replay_buffer.size()} < batch={args.train_batch_size}，跳过本轮更新")
            steps_to_collect = min(args.collect_steps_per_cycle, args.total_timesteps - global_step)
            if steps_to_collect > 0 and not stop_training:
                collect_rollout(steps_to_collect)
            sps = int(global_step / max(1e-6, time.time() - start_time))
            print(f"cycle={cycle} SPS={sps} global_step={global_step}/{args.total_timesteps}")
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

        save_checkpoints(
            agent,
            optimizer,
            output_dir,
            global_step,
            {"cycle": cycle, "episode_id": episode_id},
        )
        return 0
    finally:
        keys.close()
        publisher.close()
        node.shutdown()
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    raise SystemExit(main())
