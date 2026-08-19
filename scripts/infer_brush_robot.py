#!/usr/bin/env python3
"""Run an ACT brush policy on the real robot through the ROS2 /mov_jog service."""

from __future__ import annotations

import argparse
import csv
import ctypes
import os
import pickle
import select
import sys
import termios
import time
import tty
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT_DIR = Path(__file__).resolve().parent / "__pycache__" / "brush_policy_3cam"
WORKSPACE_ROOT = REPO_ROOT.parent
ROS2_WS = WORKSPACE_ROOT / "ros2_ws"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _prepend_env_path(var_name: str, value: str) -> None:
    current = os.environ.get(var_name, "")
    items = [item for item in current.split(os.pathsep) if item]
    if value in items:
        return
    os.environ[var_name] = value if not current else value + os.pathsep + current


def bootstrap_local_ros_paths() -> None:
    pyver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    install_root = ROS2_WS / "install"
    candidates = [
        ROS2_WS / "venv" / "lib" / pyver / "site-packages",
    ]
    lib_dirs: list[Path] = []
    if install_root.is_dir():
        for child in sorted(install_root.iterdir()):
            lib_dir = child / "lib"
            if lib_dir.is_dir():
                lib_dirs.append(lib_dir)
            site_packages = child / "lib" / pyver / "site-packages"
            if site_packages.is_dir():
                candidates.append(site_packages)

    for candidate in candidates:
        if not candidate.is_dir():
            continue
        resolved = str(candidate.resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)
        _prepend_env_path("PYTHONPATH", resolved)
        _prepend_env_path("LD_LIBRARY_PATH", resolved)

    for lib_dir in lib_dirs:
        resolved = str(lib_dir.resolve())
        _prepend_env_path("LD_LIBRARY_PATH", resolved)
        _prepend_env_path("LIBRARY_PATH", resolved)
        for library_path in sorted(lib_dir.glob("lib*.so")):
            try:
                ctypes.CDLL(str(library_path), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                continue


from constants import DT, TASK_CONFIGS
from policy import ACTPolicy, CNNMLPPolicy


def make_policy(policy_class: str, policy_config: dict[str, Any]) -> torch.nn.Module:
    if policy_class == "ACT":
        return ACTPolicy(policy_config)
    if policy_class == "CNNMLP":
        return CNNMLPPolicy(policy_config)
    raise NotImplementedError(f"Unsupported policy class: {policy_class}")


def image_to_rgb(height: int, width: int, encoding: str, step: int, data: bytes) -> np.ndarray:
    encoding = encoding.lower()

    def reshape(channels: int) -> np.ndarray:
        itemsize = 1
        row_bytes = step
        expected = width * channels * itemsize
        if row_bytes == expected:
            return np.frombuffer(data, dtype=np.uint8).reshape(height, width, channels).copy()
        rows = np.frombuffer(data, dtype=np.uint8).reshape(height, row_bytes)
        return rows[:, :expected].reshape(height, width, channels).copy()

    if encoding == "rgb8":
        return reshape(3)
    if encoding in ("bgr8", "8uc3"):
        return reshape(3)[..., ::-1].copy()
    if encoding in ("mono8", "8uc1"):
        return np.repeat(reshape(1), 3, axis=2)
    if encoding == "bgra8":
        return reshape(4)[..., [2, 1, 0]].copy()
    if encoding == "rgba8":
        return reshape(4)[..., :3].copy()
    raise ValueError(f"Unsupported image encoding: {encoding}")


def image_msg_to_rgb(msg: Any) -> np.ndarray:
    return image_to_rgb(int(msg.height), int(msg.width), str(msg.encoding), int(msg.step), bytes(msg.data))


def image_payload_to_rgb(payload: dict[str, Any]) -> np.ndarray:
    return image_to_rgb(
        int(payload["height"]),
        int(payload["width"]),
        str(payload["encoding"]),
        int(payload["step"]),
        bytes(payload["data"]),
    )


def pose_msg_to_array(msg: Any) -> np.ndarray:
    return np.asarray([msg.x, msg.y, msg.z, msg.rx, msg.ry, msg.rz], dtype=np.float32)


def format_pose(pose: np.ndarray) -> str:
    return (
        f"x={pose[0]:.6f}, y={pose[1]:.6f}, z={pose[2]:.6f}, "
        f"rx={pose[3]:.6f}, ry={pose[4]:.6f}, rz={pose[5]:.6f}"
    )


def format_delta_xyz(delta: np.ndarray) -> str:
    mm = delta[:3].astype(np.float64) * 1000.0
    return (
        f"dx={mm[0]:+.2f}mm dy={mm[1]:+.2f}mm dz={mm[2]:+.2f}mm "
        f"|Δ|={float(np.linalg.norm(mm)):.2f}mm"
    )


def format_safety_feedback(feedback: Optional[dict[str, Any]]) -> str:
    if not feedback:
        return "safety=无回执"
    status = str(feedback.get("status") or "")
    code = str(feedback.get("code") or "").strip()
    if status == "accepted":
        return "safety=通过"
    if status == "filtered":
        return f"safety=已过滤 {code}".rstrip()
    if status == "dropped":
        return f"safety=丢弃 {code}".rstrip()
    return f"safety={status} {code}".strip()


class StdinQuitListener:
    """TTY 下非阻塞检测按键 q/Q，用于推理急停。"""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled) and sys.stdin.isatty()
        self._fd: Optional[int] = None
        self._old_attrs = None
        if not self.enabled:
            return
        self._fd = sys.stdin.fileno()
        self._old_attrs = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)
        # 清掉启动前残留按键，避免误触发
        while select.select([sys.stdin], [], [], 0.0)[0]:
            os.read(self._fd, 1)

    def poll_quit(self) -> bool:
        if not self.enabled or self._fd is None:
            return False
        if not select.select([sys.stdin], [], [], 0.0)[0]:
            return False
        ch = os.read(self._fd, 1)
        try:
            text = ch.decode("utf-8", errors="ignore")
        except Exception:
            return False
        return text in ("q", "Q")

    def interruptible_sleep(self, seconds: float) -> bool:
        """睡眠最多 seconds；若检测到 q 返回 True。"""
        if seconds <= 0:
            return self.poll_quit()
        deadline = time.monotonic() + float(seconds)
        while time.monotonic() < deadline:
            if self.poll_quit():
                return True
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        return False

    def close(self) -> None:
        if self._fd is not None and self._old_attrs is not None:
            try:
                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except termios.error:
                pass
        self._fd = None
        self._old_attrs = None
        self.enabled = False


def summarize_chunk(actions: np.ndarray) -> str:
    if actions.ndim != 2 or actions.shape[1] != 6:
        return f"invalid chunk shape={actions.shape}"
    xyz_from_first = np.linalg.norm(actions[:, :3] - actions[[0], :3], axis=1)
    xyz_step = np.linalg.norm(np.diff(actions[:, :3], axis=0), axis=1) if len(actions) > 1 else np.asarray([0.0])
    xyz_span = actions[:, :3].max(axis=0) - actions[:, :3].min(axis=0)
    rot_from_first = np.linalg.norm(actions[:, 3:] - actions[[0], 3:], axis=1)
    return (
        f"chunk_len={len(actions)}, "
        f"first={format_pose(actions[0])}, last={format_pose(actions[-1])}, "
        f"xyz_first_to_last={np.linalg.norm(actions[-1, :3] - actions[0, :3]) * 1000.0:.2f}mm, "
        f"xyz_max_from_first={xyz_from_first.max() * 1000.0:.2f}mm, "
        f"xyz_span=[{xyz_span[0] * 1000.0:.2f},{xyz_span[1] * 1000.0:.2f},{xyz_span[2] * 1000.0:.2f}]mm, "
        f"xyz_step_mean/max={xyz_step.mean() * 1000.0:.2f}/{xyz_step.max() * 1000.0:.2f}mm, "
        f"rot_max_from_first={rot_from_first.max():.5f}rad"
    )


def apply_target_delta_gain(target: np.ndarray, previous_target: np.ndarray, args: argparse.Namespace, runtime: dict[str, Any]) -> np.ndarray:
    gain = float(args.target_delta_gain)
    if gain == 1.0:
        return target

    anchor = runtime.get("target_delta_gain_anchor")
    if anchor is None:
        runtime["target_delta_gain_anchor"] = target.copy()
        return target

    adjusted = target.copy()
    anchor_np = np.asarray(anchor, dtype=np.float32)
    adjusted[:3] = anchor_np[:3] + gain * (target[:3] - anchor_np[:3])

    max_step = float(args.max_amplified_step_m)
    step = float(np.linalg.norm(adjusted[:3] - previous_target[:3]))
    if max_step > 0.0 and step > max_step:
        scale = max_step / step
        adjusted[:3] = previous_target[:3] + (adjusted[:3] - previous_target[:3]) * scale
        step = max_step

    print(
        "DEBUG target_delta_gain: "
        f"gain={gain:.2f}, xyz_step_after={step * 1000.0:.2f}mm, "
        f"target={format_pose(adjusted)}"
    )
    return adjusted


class LiveRobotIO:
    def __init__(self, args: argparse.Namespace, camera_names: list[str]):
        bootstrap_local_ros_paths()
        import rclpy
        from common_interface.msg import TcpPos
        from common_interface.srv import Move
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        from std_srvs.srv import Trigger

        if not rclpy.ok():
            rclpy.init()
        self.rclpy = rclpy
        self.Move = Move
        self.Trigger = Trigger
        self.node = Node("act_brush_inference")
        self.args = args
        self.camera_names = camera_names
        self.latest_pose: np.ndarray | None = None
        self.latest_images: dict[str, np.ndarray] = {}

        self.node.create_subscription(TcpPos, args.pose_topic, self._on_pose, 10)
        self.node.create_subscription(Image, args.pool_topic, self._on_pool_image, qos_profile_sensor_data)
        if "pool1" in camera_names:
            self.node.create_subscription(
                Image,
                args.pool1_topic,
                self._on_pool1_image,
                qos_profile_sensor_data,
            )
        self.node.create_subscription(Image, args.scan_topic, self._on_scan_image, qos_profile_sensor_data)

        self.move_client = self.node.create_client(Move, args.move_service)
        self.capture_client = self.node.create_client(Trigger, args.capture_2d_service)

    def _on_pose(self, msg: Any) -> None:
        self.latest_pose = pose_msg_to_array(msg)

    def _on_pool_image(self, msg: Any) -> None:
        try:
            self.latest_images["pool"] = image_msg_to_rgb(msg)
        except ValueError as exc:
            self.node.get_logger().warning(str(exc), throttle_duration_sec=5.0)

    def _on_pool1_image(self, msg: Any) -> None:
        try:
            self.latest_images["pool1"] = image_msg_to_rgb(msg)
        except ValueError as exc:
            self.node.get_logger().warning(str(exc), throttle_duration_sec=5.0)

    def _on_scan_image(self, msg: Any) -> None:
        try:
            self.latest_images["scan_2d"] = image_msg_to_rgb(msg)
        except ValueError as exc:
            self.node.get_logger().warning(str(exc), throttle_duration_sec=5.0)

    def wait_for_ready(self) -> None:
        if not self.args.target_zmq and self.args.execute and not self.move_client.wait_for_service(timeout_sec=self.args.service_timeout_sec):
            raise RuntimeError(f"服务不可用: {self.args.move_service}")
        if self.args.capture_scan and not self.capture_client.wait_for_service(timeout_sec=self.args.service_timeout_sec):
            raise RuntimeError(f"服务不可用: {self.args.capture_2d_service}")
        self.wait_for_observation(self.args.observation_timeout_sec)

    def wait_for_observation(self, timeout_sec: float) -> None:
        deadline = time.time() + timeout_sec
        required = set(self.camera_names)
        while time.time() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            if self.latest_pose is not None and required.issubset(self.latest_images):
                return
        missing = sorted(required.difference(self.latest_images))
        if self.latest_pose is None:
            missing.append(self.args.pose_topic)
        raise RuntimeError(f"等待实时观测超时，缺少: {', '.join(missing)}")

    def trigger_scan_capture(self) -> None:
        if not self.args.capture_scan:
            return
        future = self.capture_client.call_async(self.Trigger.Request())
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=self.args.capture_timeout_sec)
        result = future.result()
        if result is None:
            raise RuntimeError(f"{self.args.capture_2d_service} 调用失败: {future.exception()}")
        if not result.success:
            raise RuntimeError(f"{self.args.capture_2d_service} 返回失败: {result.message}")

    def build_image_tensor(self, device: torch.device) -> torch.Tensor:
        tensors = []
        for name in self.camera_names:
            image = self.latest_images[name].transpose(2, 0, 1)
            tensor = torch.from_numpy(image / 255.0).float().unsqueeze(0)
            tensor = F.interpolate(
                tensor,
                size=(self.args.image_height, self.args.image_width),
                mode="bilinear",
                align_corners=False,
            )
            tensors.append(tensor)
        return torch.cat(tensors, dim=0).unsqueeze(0).to(device)

    def move_absolute(self, pose: np.ndarray) -> bool:
        request = self.Move.Request()
        request.a = float(pose[0])
        request.b = float(pose[1])
        request.c = float(pose[2])
        request.d = float(pose[3])
        request.e = float(pose[4])
        request.f = float(pose[5])
        request.block = bool(self.args.block)
        request.name = ""
        future = self.move_client.call_async(request)
        self.rclpy.spin_until_future_complete(self.node, future, timeout_sec=self.args.move_timeout_sec)
        if future.result() is None:
            self.node.get_logger().error(f"运动命令失败: {future.exception()}")
            return False
        return True

    def shutdown(self) -> None:
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


class ZmqRobotIO:
    def __init__(self, args: argparse.Namespace, camera_names: list[str]):
        try:
            import zmq
        except ImportError as exc:
            raise RuntimeError("缺少 pyzmq，请在 aloha 环境安装 pyzmq 后使用 --io_backend zmq") from exc
        self.zmq = zmq
        self.args = args
        self.camera_names = camera_names
        self.latest_pose: np.ndarray | None = None
        self.latest_images: dict[str, np.ndarray] = {}
        self.latest_observation_timestamp_us: int | None = None
        self.record_session_dir: str | None = None
        self.context = zmq.Context.instance()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, int(args.observation_timeout_sec * 1000))
        self.socket.setsockopt(zmq.SNDTIMEO, int(args.observation_timeout_sec * 1000))
        self.socket.connect(args.observation_zmq)

    def wait_for_ready(self) -> None:
        self.wait_for_observation(self.args.observation_timeout_sec)

    def wait_for_observation(self, timeout_sec: float) -> None:
        deadline = time.time() + timeout_sec
        last_error = "unknown"
        while time.time() < deadline:
            try:
                self.socket.send_json({"capture_scan": bool(self.args.capture_scan)})
                response = self.socket.recv_pyobj()
            except self.zmq.Again:
                last_error = f"ZMQ observation timeout: {self.args.observation_zmq}"
                continue
            if not response.get("ok", False):
                last_error = f"{response.get('code')}: {response.get('message')}"
                time.sleep(0.05)
                continue
            self.latest_pose = np.asarray(response["pose"]["pose"], dtype=np.float32)
            self.latest_images = {
                name: image_payload_to_rgb(response["images"][name])
                for name in self.camera_names
            }
            timestamp_us = response.get("observation_timestamp_us")
            if timestamp_us is None:
                timestamp_us = round(float(response.get("timestamp", time.time())) * 1_000_000)
            self.latest_observation_timestamp_us = int(timestamp_us)
            session_dir = response.get("record_session_dir")
            self.record_session_dir = str(session_dir) if session_dir else None
            return
        raise RuntimeError(f"等待 ZMQ observation 超时: {last_error}")

    def trigger_scan_capture(self) -> None:
        return

    def build_image_tensor(self, device: torch.device) -> torch.Tensor:
        tensors = []
        for name in self.camera_names:
            image = self.latest_images[name].transpose(2, 0, 1)
            tensor = torch.from_numpy(image / 255.0).float().unsqueeze(0)
            tensor = F.interpolate(
                tensor,
                size=(self.args.image_height, self.args.image_width),
                mode="bilinear",
                align_corners=False,
            )
            tensors.append(tensor)
        return torch.cat(tensors, dim=0).unsqueeze(0).to(device)

    def move_absolute(self, pose: np.ndarray) -> bool:
        raise RuntimeError("ZMQ IO backend does not call /mov_jog directly; use --target_zmq")

    def shutdown(self) -> None:
        self.socket.close(linger=0)


class ZmqTargetPublisher:
    def __init__(self, endpoint: str, hwm: int):
        try:
            import zmq
        except ImportError as exc:
            raise RuntimeError("缺少 pyzmq，请在 aloha 环境安装 pyzmq 后使用 --target_zmq") from exc
        self.zmq = zmq
        self.context = zmq.Context.instance()
        self.socket = self.context.socket(zmq.PUSH)
        self.socket.setsockopt(zmq.SNDHWM, int(hwm))
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(endpoint)

    def send_target(self, seq: int, pose: np.ndarray, run_id: int) -> bool:
        try:
            self.socket.send_json(
                {
                    "version": 1,
                    "run_id": int(run_id),
                    "seq": int(seq),
                    "timestamp": time.time(),
                    "target_type": "tcp_pose_abs",
                    "pose": [float(value) for value in pose.tolist()],
                },
                flags=self.zmq.NOBLOCK,
            )
            return True
        except self.zmq.Again:
            return False

    def close(self) -> None:
        self.socket.close(linger=0)


class ZmqSafetyFeedback:
    """Subscribe to safety-box accept/filter results for the infer window."""

    def __init__(self, endpoint: str):
        try:
            import zmq
        except ImportError as exc:
            raise RuntimeError("缺少 pyzmq，无法订阅 safety 过滤结果") from exc
        self.zmq = zmq
        self.context = zmq.Context.instance()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.socket.setsockopt(zmq.RCVHWM, 16)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(endpoint)
        # PUB/SUB slow-joiner：等 safety 侧 PUB 就绪
        time.sleep(0.2)

    def wait_for(self, seq: int, run_id: int, timeout_sec: float) -> Optional[dict[str, Any]]:
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        latest: Optional[dict[str, Any]] = None
        while time.monotonic() < deadline:
            try:
                message = self.socket.recv_json(flags=self.zmq.NOBLOCK)
            except self.zmq.Again:
                time.sleep(0.01)
                continue
            if not isinstance(message, dict):
                continue
            msg_seq = message.get("seq")
            if msg_seq is None:
                continue
            try:
                if int(msg_seq) != int(seq):
                    continue
            except (TypeError, ValueError):
                continue
            msg_run = message.get("run_id")
            if msg_run is not None:
                try:
                    if int(msg_run) != int(run_id):
                        continue
                except (TypeError, ValueError):
                    continue
            latest = message
            return latest
        return latest

    def close(self) -> None:
        self.socket.close(linger=0)


def build_policy_config(args: argparse.Namespace, camera_names: list[str], state_dim: int) -> dict[str, Any]:
    if args.policy_class == "ACT":
        cfg: dict[str, Any] = {
            "lr": args.lr,
            "num_queries": args.chunk_size,
            "kl_weight": args.kl_weight,
            "hidden_dim": args.hidden_dim,
            "dim_feedforward": args.dim_feedforward,
            "lr_backbone": args.lr_backbone,
            "backbone": args.backbone,
            "enc_layers": 4,
            "dec_layers": 7,
            "nheads": 8,
            "camera_names": camera_names,
            "state_dim": state_dim,
            "num_tasks": args.num_tasks,
            "action_type": getattr(args, "action_type", "continuous"),
        }
        if cfg["action_type"] == "discrete":
            cfg["num_action_bins"] = getattr(args, "num_action_bins", 256)
            cfg["action_bin_min"] = getattr(args, "action_bin_min", -3.0)
            cfg["action_bin_max"] = getattr(args, "action_bin_max", 3.0)
        return cfg
    if args.policy_class == "CNNMLP":
        return {
            "lr": args.lr,
            "lr_backbone": args.lr_backbone,
            "backbone": args.backbone,
            "num_queries": 1,
            "camera_names": camera_names,
            "state_dim": state_dim,
        }
    raise NotImplementedError(f"Unsupported policy class: {args.policy_class}")


def _register_numpy_core_shim() -> None:
    """Allow unpickling dataset_stats saved by numpy>=1.26 inside older numpy (e.g. aloha 1.24)."""
    import numpy.core as numpy_core

    sys.modules.setdefault("numpy._core", numpy_core)
    for submodule in ("multiarray", "umath", "_multiarray_umath"):
        module_name = f"numpy._core.{submodule}"
        if module_name in sys.modules:
            continue
        try:
            sys.modules[module_name] = __import__(f"numpy.core.{submodule}", fromlist=[submodule])
        except ImportError:
            continue


def load_dataset_stats(stats_path: Path) -> dict[str, Any]:
    try:
        with stats_path.open("rb") as handle:
            return pickle.load(handle)
    except ModuleNotFoundError as exc:
        if "numpy._core" not in str(exc):
            raise
        _register_numpy_core_shim()
        with stats_path.open("rb") as handle:
            return pickle.load(handle)


def load_policy_and_stats(args: argparse.Namespace, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:  # noqa: E501
    ckpt_path = Path(args.ckpt_dir) / args.ckpt_name
    stats_path = Path(args.ckpt_dir) / "dataset_stats.pkl"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint: {ckpt_path}")
    if not stats_path.is_file():
        raise FileNotFoundError(f"找不到 dataset_stats.pkl: {stats_path}")

    task_config = TASK_CONFIGS[args.task_name]
    camera_names = task_config["camera_names"]
    state_dim = int(task_config.get("state_dim", 14))

    # 先读 stats，用于检测 action_type
    stats = load_dataset_stats(stats_path)

    # detect task-conditioning size from the checkpoint so the user need not pass --num_tasks
    raw_state_dict = torch.load(ckpt_path, map_location=device)
    detected_num_tasks = 0
    if "model.task_embed.weight" in raw_state_dict:
        detected_num_tasks = int(raw_state_dict["model.task_embed.weight"].shape[0])
    detected_chunk_size = 0
    if "model.query_embed.weight" in raw_state_dict:
        detected_chunk_size = int(raw_state_dict["model.query_embed.weight"].shape[0])
    if detected_chunk_size and args.chunk_size != detected_chunk_size:
        print(
            f"WARNING: --chunk_size={args.chunk_size} 与权重 query_embed 行数({detected_chunk_size})不一致，"
            f"自动改用 {detected_chunk_size}"
        )
        args.chunk_size = detected_chunk_size
    if args.num_tasks <= 0:
        args.num_tasks = detected_num_tasks
    elif detected_num_tasks and args.num_tasks != detected_num_tasks:
        raise RuntimeError(
            f"--num_tasks={args.num_tasks} 与权重内 task_embed 行数({detected_num_tasks})不一致"
        )

    # 从 dataset_stats.pkl 自动检测 action_type（discrete / continuous）
    detected_action_type = stats.get("action_type", "continuous")
    if getattr(args, "action_type", "auto") in ("auto", "continuous"):
        # auto 或未显式指定离散时从 stats 覆盖
        args.action_type = detected_action_type
    if args.action_type == "discrete":
        from policy import _normalize_bin_bound, _bounds_to_tensors
        from utils import resolve_discrete_bin_bounds

        if detected_action_type != "discrete":
            raise RuntimeError(
                f"请求离散推理，但 dataset_stats.pkl 中 action_type={detected_action_type!r}"
            )
        if stats.get("normalize_action", False) is True:
            raise RuntimeError(
                "离散权重要求 normalize_action=False。请用 RUN_BRUSH/03_train_discrete.sh 重训。"
            )
        if getattr(args, "num_action_bins", 0) <= 1:
            args.num_action_bins = int(stats.get("num_action_bins", 256))
        lower, upper, bound_source = resolve_discrete_bin_bounds(
            args.ckpt_dir,
            stats,
            cli_min=getattr(args, "action_bin_min", None),
            cli_max=getattr(args, "action_bin_max", None),
            require_csv=True,
        )
        args.action_bin_min = _normalize_bin_bound(lower, "action_bin_min")
        args.action_bin_max = _normalize_bin_bound(upper, "action_bin_max")
        _bounds_to_tensors(args.action_bin_min, args.action_bin_max)
        print(
            f"离散权重(物理空间): num_action_bins={args.num_action_bins}, "
            f"action_bin_range=[{args.action_bin_min}, {args.action_bin_max}], "
            f"bin_source={bound_source}, "
            f"normalize_action=False, "
            f"decode={getattr(args, 'discrete_decode', 'argmax')}, "
            f"temperature={getattr(args, 'discrete_temperature', 1.0)}"
        )
        print("action 不做反归一化：decode 输出即为物理 delta (m/rad)")

    policy_config = build_policy_config(args, camera_names, state_dim)

    policy = make_policy(args.policy_class, policy_config)
    policy.load_state_dict(raw_state_dict)
    policy.to(device)
    # Centers come from ckpt; keep discretize bounds consistent with them
    # (same as offline eval). Critical for per-dim bins.
    if getattr(policy, "action_type", None) == "discrete":
        from policy import sync_action_bin_bounds_from_centers

        sync_action_bin_bounds_from_centers(policy)
    policy.eval()

    if args.policy_class == "ACT" and hasattr(policy, "diagnose_task_conditioning"):
        diag_task_ids = sorted({0, 1, args.task_id})
        policy.diagnose_task_conditioning(
            device=device,
            task_ids=diag_task_ids,
            image_size=(args.image_height, args.image_width),
        )

    return policy, {"stats": stats, "camera_names": camera_names, "state_dim": state_dim, "policy_config": policy_config}


def wrap_angle(delta: np.ndarray) -> np.ndarray:
    return (delta + np.pi) % (2.0 * np.pi) - np.pi


def resolve_action_mode(args: argparse.Namespace, task_config: dict[str, Any]) -> str:
    mode = str(getattr(args, "action_mode", "auto") or "auto").lower()
    if mode == "auto":
        semantics = str(task_config.get("action_semantics", "") or "").lower()
        mode = "delta" if "delta" in semantics else "absolute"
    if mode not in ("absolute", "delta"):
        raise ValueError(f"Unsupported action_mode: {mode}")
    return mode


def resolve_use_qpos(args: argparse.Namespace, stats: dict[str, Any]) -> bool:
    """Decide whether network state input is real TCP/qpos or zeros.

    Priority: explicit --no_qpos / --use_qpos > dataset_stats.pkl use_qpos > True (legacy).
    """
    if bool(getattr(args, "no_qpos", False)) and bool(getattr(args, "use_qpos", False)):
        raise RuntimeError("--no_qpos 与 --use_qpos 不能同时设置")
    if bool(getattr(args, "no_qpos", False)):
        return False
    if bool(getattr(args, "use_qpos", False)):
        return True
    if "use_qpos" in stats:
        return bool(stats["use_qpos"])
    if "no_qpos" in stats:
        return not bool(stats["no_qpos"])
    # Old checkpoints trained before this flag always used qpos.
    return True


def denorm_action_to_target(
    action: np.ndarray,
    current_pose: np.ndarray,
    action_mean: np.ndarray,
    action_std: np.ndarray,
    action_mode: str,
) -> np.ndarray:
    denorm = action * action_std + action_mean
    if action_mode == "absolute":
        return denorm.astype(np.float32)
    target = current_pose.astype(np.float64).copy()
    target[:3] = current_pose[:3] + denorm[:3]
    target[3:] = wrap_angle(current_pose[3:] + denorm[3:])
    return target.astype(np.float32)


def validate_target(current: np.ndarray, target: np.ndarray, args: argparse.Namespace) -> None:
    if target.shape != (6,) or not np.all(np.isfinite(target)):
        raise RuntimeError(f"模型输出非法: shape={target.shape}, target={target}")
    xyz_step = float(np.linalg.norm(target[:3] - current[:3]))
    rot_step = float(np.linalg.norm(target[3:] - current[3:]))
    if args.allow_large_steps:
        return
    if xyz_step > args.max_step_m or rot_step > args.max_step_rad:
        if args.target_zmq:
            print(
                "WARNING: 预测目标单步过大，交由安全节点过滤。"
                f" xyz={xyz_step * 1000:.2f}mm, rot={rot_step:.5f}rad"
            )
            return
        raise RuntimeError(
            "预测目标单步过大，已中止。"
            f" xyz={xyz_step * 1000:.2f}mm, rot={rot_step:.5f}rad；"
            "确认安全后可增大阈值或添加 --allow-large-steps。"
        )


def _decode_discrete(
    a_hat: torch.Tensor,
    policy: torch.nn.Module,
    mode: str = "argmax",
    temperature: float = 1.0,
) -> torch.Tensor:
    """将离散模型输出 logits [B, T, state_dim, bins] → 连续 action [B, T, state_dim]。"""
    from policy import decode_discrete_bin_indices

    # a_hat shape: [B, T, state_dim, num_action_bins]
    bin_centers = policy.action_bin_centers  # [num_bins] or [state_dim, num_bins]
    temp = float(temperature)
    if not np.isfinite(temp) or temp <= 0:
        raise ValueError(f"discrete_temperature 必须是有限正数，当前为 {temperature!r}")
    logits = a_hat / temp
    if mode == "argmax":
        bin_idx = logits.argmax(dim=-1)
        return decode_discrete_bin_indices(bin_centers, bin_idx)
    if mode == "sample":
        bin_idx = torch.distributions.Categorical(logits=logits).sample()
        return decode_discrete_bin_indices(bin_centers, bin_idx)
    if mode == "expectation":
        # 对 bin 中心做 softmax 加权平均，平滑且可复现
        probs = torch.softmax(logits, dim=-1)
        if bin_centers.ndim == 1:
            return (probs * bin_centers).sum(dim=-1)
        # bin_centers: [state_dim, bins] -> broadcast on [B,T,state_dim,bins]
        return (probs * bin_centers).sum(dim=-1)
    raise ValueError(f"unsupported discrete_decode mode: {mode!r}")


def infer_action(
    policy: torch.nn.Module,
    qpos: torch.Tensor,
    image: torch.Tensor,
    t: int,
    args: argparse.Namespace,
    runtime: dict[str, Any],
) -> torch.Tensor:
    task_id = runtime.get("task_id")
    is_discrete = getattr(args, "action_type", "continuous") == "discrete"

    if args.policy_class == "CNNMLP":
        return policy(qpos, image)

    query_frequency = runtime["query_frequency"]
    if t % query_frequency == 0:
        raw = policy(qpos, image, task_id=task_id)
        # 离散权重推理时 raw shape: [B, T, state_dim, num_bins]；连续时: [B, T, state_dim]
        if is_discrete:
            runtime["all_actions"] = _decode_discrete(
                raw,
                policy,
                mode=getattr(args, "discrete_decode", "argmax"),
                temperature=getattr(args, "discrete_temperature", 1.0),
            )
        else:
            runtime["all_actions"] = raw
        runtime["last_forward_t"] = t

    if not args.temporal_agg:
        action_index = min(t % query_frequency + args.action_lookahead, runtime["all_actions"].shape[1] - 1)
        return runtime["all_actions"][:, action_index]

    all_time_actions = runtime["all_time_actions"]
    num_queries = runtime["num_queries"]
    all_actions = runtime["all_actions"]
    all_time_actions[[t], t : t + num_queries] = all_actions
    actions_for_curr_step = all_time_actions[:, t]
    actions_populated = torch.all(actions_for_curr_step != 0, axis=1)
    actions_for_curr_step = actions_for_curr_step[actions_populated]
    weights = np.exp(-0.01 * np.arange(len(actions_for_curr_step)))
    weights = weights / weights.sum()
    weights_t = torch.from_numpy(weights).to(image.device).float().unsqueeze(dim=1)
    return (actions_for_curr_step * weights_t).sum(dim=0, keepdim=True)


def run(args: argparse.Namespace) -> int:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前环境不可用 CUDA；请使用 --device cpu 或检查 CUDA。")

    policy, meta = load_policy_and_stats(args, device)
    stats = meta["stats"]
    camera_names = meta["camera_names"]
    state_dim = meta["state_dim"]
    if state_dim != 6:
        raise RuntimeError(f"当前脚本只执行 6D TCP pose 策略，但任务 state_dim={state_dim}")

    qpos_mean = np.asarray(stats["qpos_mean"], dtype=np.float32)
    qpos_std = np.asarray(stats["qpos_std"], dtype=np.float32)
    from utils import resolve_action_denorm_stats

    action_mean, action_std, normalize_action = resolve_action_denorm_stats(stats)
    action_mode = resolve_action_mode(args, TASK_CONFIGS[args.task_name])
    use_qpos = resolve_use_qpos(args, stats)

    if args.io_backend == "ros":
        node = LiveRobotIO(args, camera_names)
    else:
        if not args.target_zmq:
            raise RuntimeError("--io_backend zmq requires --target_zmq so inferred targets go through the safety filter")
        node = ZmqRobotIO(args, camera_names)
    target_publisher = ZmqTargetPublisher(args.target_zmq, args.zmq_hwm) if args.target_zmq else None
    safety_feedback = None
    feedback_endpoint = str(getattr(args, "safety_feedback_zmq", "") or "").strip()
    if target_publisher is not None and feedback_endpoint:
        safety_feedback = ZmqSafetyFeedback(feedback_endpoint)
        print(f"safety 过滤回执: {feedback_endpoint}")
    csv_handle = None
    csv_writer = None
    try:
        if args.record_targets_csv:
            csv_path = Path(args.record_targets_csv)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            csv_handle = csv_path.open("w", newline="")
            csv_writer = csv.writer(csv_handle)
            csv_writer.writerow(["label", "x", "y", "z", "rx", "ry", "rz"])
            print(f"记录 infer target CSV: {csv_path}")

        node.wait_for_ready()
        print(f"已加载策略: {Path(args.ckpt_dir) / args.ckpt_name}")
        if target_publisher is not None:
            execute_mode = f"ZMQ target stream -> {args.target_zmq}"
        else:
            execute_mode = "真实执行" if args.execute else "dry-run"
        print(f"相机: {camera_names}; 执行模式: {execute_mode}")
        print(f"action_mode={action_mode} (delta => target=current_pose+predicted_delta)")
        print(f"use_qpos={int(use_qpos)} (0=网络状态输入全零，不喂 TCP)")
        if args.action_type == "discrete":
            print("discrete: 物理 bin + 无 action 反归一化")
        else:
            print(f"normalize_action={int(normalize_action)}")

        query_frequency = meta["policy_config"]["num_queries"]
        runtime: dict[str, Any] = {"query_frequency": query_frequency}
        num_tasks = meta["policy_config"].get("num_tasks", 0)
        if num_tasks > 0:
            if not (0 <= args.task_id < num_tasks):
                raise RuntimeError(
                    f"--task_id={args.task_id} 超出范围 [0, {num_tasks})；该权重训练时 num_tasks={num_tasks}"
                )
            runtime["task_id"] = torch.tensor([args.task_id], dtype=torch.long, device=device)
            print(f"任务条件化已启用: task_id={args.task_id} (num_tasks={num_tasks})")
        else:
            runtime["task_id"] = None
            if args.task_id != 0:
                print(f"警告: 指定了 --task_id={args.task_id}，但该权重未启用任务条件化(num_tasks=0)，将忽略")
        if args.temporal_agg:
            runtime["query_frequency"] = 1
            runtime["num_queries"] = query_frequency
            runtime["all_time_actions"] = torch.zeros(
                [args.max_timesteps, args.max_timesteps + query_frequency, state_dim],
                device=device,
            )

        previous_target = node.latest_pose.copy()
        infer_run_id = int(time.time() * 1000)
        print(f"infer 会话 run_id={infer_run_id}")
        keyboard_stop = bool(getattr(args, "keyboard_stop", False))
        quit_listener = StdinQuitListener(enabled=keyboard_stop)
        if quit_listener.enabled:
            print("键盘急停已启用：在 infer 窗口按 q 立即停止本轮推理（不再发目标）")
        try:
            with torch.inference_mode():
                for t in range(args.max_timesteps):
                    if quit_listener.poll_quit():
                        print(f"[急停] 检测到按键 q，已在 step {t}/{args.max_timesteps} 停止推理")
                        return 2
                    node.trigger_scan_capture()
                    node.wait_for_observation(args.observation_timeout_sec)
                    if quit_listener.poll_quit():
                        print(f"[急停] 检测到按键 q，已在 step {t + 1}/{args.max_timesteps} 停止推理")
                        return 2
                    current_pose = node.latest_pose.copy()
                    if use_qpos:
                        qpos_np = (current_pose - qpos_mean) / qpos_std
                    else:
                        qpos_np = np.zeros((state_dim,), dtype=np.float32)
                    qpos = torch.from_numpy(qpos_np).float().to(device).unsqueeze(0)
                    image = node.build_image_tensor(device)

                    raw_action = infer_action(policy, qpos, image, t, args, runtime)
                    if args.debug_chunk and runtime.get("last_forward_t") == t:
                        all_actions = runtime["all_actions"].detach().cpu().numpy()[0]
                        denorm_actions = all_actions * action_std + action_mean
                        print(f"[chunk @ step {t + 1:04d}] {summarize_chunk(denorm_actions)}")
                    action = raw_action.squeeze(0).detach().cpu().numpy()
                    target = denorm_action_to_target(
                        action, current_pose, action_mean, action_std, action_mode
                    )
                    target = apply_target_delta_gain(target, previous_target, args, runtime)
                    validate_target(previous_target, target, args)

                    print_action = str(getattr(args, "print_action", "target") or "target").lower()
                    delta = target.astype(np.float64) - current_pose.astype(np.float64)
                    delta[3:] = wrap_angle(delta[3:])
                    if print_action == "delta":
                        step_text = f"delta {format_delta_xyz(delta)}"
                    else:
                        step_text = f"target {format_pose(target)}"

                    if csv_writer is not None:
                        csv_writer.writerow(
                            [f"infer_{t + 1:04d}", *[float(value) for value in target.tolist()]]
                        )
                        if csv_handle is not None:
                            csv_handle.flush()

                    safety_text = ""
                    wait_used = 0.0
                    if target_publisher is not None:
                        sent = target_publisher.send_target(t + 1, target, infer_run_id)
                        if not sent:
                            safety_text = "safety=发送失败"
                        elif safety_feedback is not None:
                            wait_timeout = min(0.15, max(0.05, float(args.sleep_sec) * 0.7))
                            wait_t0 = time.monotonic()
                            feedback = safety_feedback.wait_for(
                                t + 1, infer_run_id, wait_timeout
                            )
                            wait_used = time.monotonic() - wait_t0
                            safety_text = format_safety_feedback(feedback)
                    elif args.execute and not node.move_absolute(target):
                        return 1

                    if safety_text:
                        print(f"[{t + 1:04d}/{args.max_timesteps}] {step_text}  {safety_text}")
                    else:
                        print(f"[{t + 1:04d}/{args.max_timesteps}] {step_text}")
                    previous_target = target

                    remain_sleep = float(args.sleep_sec) - wait_used
                    if remain_sleep > 0:
                        if quit_listener.interruptible_sleep(remain_sleep):
                            print(
                                f"[急停] 检测到按键 q，已在 step {t + 1}/{args.max_timesteps} 停止推理"
                            )
                            return 2
            return 0
        finally:
            quit_listener.close()
    finally:
        if safety_feedback is not None:
            safety_feedback.close()
        if target_publisher is not None:
            target_publisher.close()
        if csv_handle is not None:
            csv_handle.close()
        node.shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ACT brush policy real-robot inference")
    parser.add_argument("--task_name", default="brush_tool_pose_2026_06_15")
    parser.add_argument("--ckpt_dir", default=str(DEFAULT_CKPT_DIR))
    parser.add_argument("--ckpt_name", default="policy_best.ckpt")
    parser.add_argument(
        "--action_mode",
        default="auto",
        choices=["auto", "absolute", "delta"],
        help="absolute=模型输出绝对 TCP；delta=输出增量并叠加到当前 TCP；auto 时读 task.action_semantics",
    )
    parser.add_argument("--policy_class", default="ACT", choices=["ACT", "CNNMLP"])
    parser.add_argument("--device", default="cuda")

    parser.add_argument("--chunk_size", type=int, default=15)
    parser.add_argument("--action_lookahead", type=int, default=0, help="非 temporal_agg 模式下，取 chunk 中更远的未来动作")
    parser.add_argument("--kl_weight", type=int, default=10)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dim_feedforward", type=int, default=3200)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr_backbone", type=float, default=1e-5)
    parser.add_argument("--backbone", default="resnet18")
    parser.add_argument("--temporal_agg", action="store_true")
    parser.add_argument("--num_tasks", type=int, default=0, help="任务条件化数量；<=0 时自动从权重检测")
    parser.add_argument("--task_id", type=int, default=0, help="本次推理要执行的轮廓任务 id（0-based）")
    parser.add_argument(
        "--action_type", default="auto", choices=["auto", "continuous", "discrete"],
        help="动作类型；auto 时从 dataset_stats.pkl 自动检测（推荐）"
    )
    parser.add_argument("--num_action_bins", type=int, default=0, help="离散 bin 数；<=0 时从 dataset_stats.pkl 自动检测")
    parser.add_argument(
        "--action_bin_min",
        nargs="+",
        type=float,
        default=None,
        help="离散 bin 最小值覆盖；默认优先读 {ckpt_dir}/action_bin_bounds.csv，"
             "否则读 dataset_stats.pkl（新离散训练为物理单位 m/rad）",
    )
    parser.add_argument(
        "--action_bin_max",
        nargs="+",
        type=float,
        default=None,
        help="离散 bin 最大值覆盖；默认优先读 {ckpt_dir}/action_bin_bounds.csv，"
             "否则读 dataset_stats.pkl（新离散训练为物理单位 m/rad）",
    )
    parser.add_argument(
        "--discrete_decode",
        default="argmax",
        choices=["argmax", "sample", "expectation"],
        help="离散动作解码：argmax(默认/最稳)、sample(随机)、expectation(概率加权平均)",
    )
    parser.add_argument(
        "--discrete_temperature",
        type=float,
        default=1.0,
        help="离散解码温度；>0。sample/expectation 时越小越接近 argmax",
    )

    parser.add_argument("--io_backend", default="ros", choices=["ros", "zmq"])
    parser.add_argument("--pose_topic", default="/tool_pos")
    parser.add_argument("--pool_topic", default="/pool_camera/image_raw")
    parser.add_argument("--pool1_topic", default="/pool_camera1/image_raw")
    parser.add_argument("--scan_topic", default="/scan/image_raw")
    parser.add_argument("--capture_2d_service", default="/capture_2d")
    parser.add_argument("--observation_zmq", default="tcp://127.0.0.1:5554")
    parser.add_argument("--move_service", default="/mov_jog")
    parser.add_argument("--safe_mov_jog", default="/safe_mov_jog")
    parser.add_argument("--target_zmq", default="", help="发送推理目标位姿到 ZMQ PUSH endpoint；设置后不直接调用 /mov_jog")
    parser.add_argument("--zmq_hwm", type=int, default=1)
    parser.add_argument("--capture_scan", action="store_true", help="每步推理前经 bridge 调用 /capture_2d_image 刷新 scan_2d")

    parser.add_argument("--image_width", type=int, default=320)
    parser.add_argument("--image_height", type=int, default=256)
    parser.add_argument("--max_timesteps", type=int, default=200)
    parser.add_argument("--sleep_sec", type=float, default=DT)
    parser.add_argument("--block", action="store_true", help="调用 /mov_jog 时等待单次运动完成")
    parser.add_argument("--execute", action="store_true", help="真正发送 /mov_jog；不加时只打印预测目标")

    parser.add_argument("--service_timeout_sec", type=float, default=10.0)
    parser.add_argument("--observation_timeout_sec", type=float, default=5.0)
    parser.add_argument("--capture_timeout_sec", type=float, default=2.0)
    parser.add_argument("--move_timeout_sec", type=float, default=10.0)
    parser.add_argument("--max_step_m", type=float, default=0.01)
    parser.add_argument("--max_step_rad", type=float, default=0.05)
    parser.add_argument("--allow_large_steps", action="store_true")
    parser.add_argument("--debug_chunk", action="store_true", help="打印每次 ACT forward 的完整 action chunk 空间跨度")
    parser.add_argument("--record_targets_csv", default="", help="把每步 infer target 记录成 run-inspection 可读取的 CSV")
    parser.add_argument(
        "--print_action",
        default="target",
        choices=["target", "delta"],
        help="infer 窗口逐步打印：target=绝对 TCP；delta=相对当前位姿的 dx/dy/dz(mm)",
    )
    parser.add_argument(
        "--safety_feedback_zmq",
        default="",
        help="订阅 safety box 过滤回执的 ZMQ SUB endpoint；空=不显示过滤结果",
    )
    parser.add_argument(
        "--keyboard_stop",
        action="store_true",
        help="启用键盘急停：infer 窗口按 q/Q 立即停止本轮推理",
    )
    parser.add_argument("--target_delta_gain", type=float, default=1.0, help="调试用：放大 target 相对第一步 target 的 xyz 偏移，不放大姿态")
    parser.add_argument("--max_amplified_step_m", type=float, default=0.01, help="target_delta_gain 后允许的相邻 target 最大 xyz 步长；<=0 表示不限制")
    parser.add_argument(
        "--no_qpos",
        action="store_true",
        help="不给网络喂 TCP/qpos（输入全零）。与 --use_qpos 互斥；都不设时跟随 dataset_stats.pkl 的 use_qpos（缺省视为 True）",
    )
    parser.add_argument(
        "--use_qpos",
        action="store_true",
        help="强制给网络喂当前 TCP/qpos。与 --no_qpos 互斥",
    )
    return parser.parse_args()


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
