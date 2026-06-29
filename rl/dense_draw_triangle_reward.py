from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import imageio
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
RL_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, RL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


@dataclass
class DenseDrawTriangleRewardConfig:
    camera_name: str = "base_camera"
    use_render_reward: bool = True
    target_capture_qpos: tuple[float, ...] = (0.0, -0.8, 0.0, -2.2, 0.0, 1.6, 0.8)
    canvas_min: int = 180
    canvas_dilate_px: int = 0
    black_thresh: int = 80
    red_min: int = 120
    red_margin: int = 40
    target_tolerance_px: int = 12
    overflow_coef: float = 1.0
    debug_video: bool = False
    debug_video_width: int = 1280
    debug_video_height: int = 960
    debug_font_size: int = 32


def parse_qpos(value: str | tuple[float, ...] | list[float]) -> tuple[float, ...]:
    if isinstance(value, str):
        return tuple(float(part.strip()) for part in value.split(",") if part.strip())
    return tuple(float(v) for v in value)


def first_env(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    else:
        value = np.asarray(value)
    if value.ndim >= 4:
        value = value[0]
    return value


def obs_rgb(obs: dict[str, Any], camera_name: str) -> np.ndarray:
    image = first_env(obs["sensor_data"][camera_name]["rgb"])
    image = image[..., :3]
    if image.dtype != np.uint8:
        if image.max(initial=0) <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def save_mp4(frames: list[np.ndarray], video_path: Path, fps: int) -> None:
    video_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        video_path,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=16,
    ) as writer:
        for frame in frames:
            writer.append_data(frame.astype(np.uint8))
    print(f"Saved dense reward debug video to: {video_path}")


class DenseDrawTriangleRewardWrapper(gym.Wrapper):
    """Replace DrawTriangle sparse reward with image-mask coverage reward."""

    def __init__(self, env: gym.Env, config: DenseDrawTriangleRewardConfig | None = None):
        super().__init__(env)
        self.config = config or DenseDrawTriangleRewardConfig()
        self.canvas_mask: np.ndarray | None = None
        self.target_mask: np.ndarray | None = None
        self.target_tolerance_mask: np.ndarray | None = None
        self.accum_paint_mask: np.ndarray | None = None
        self.prev_score = 0.0
        self.step_count = 0
        self.last_metrics: dict[str, float] = {}
        self.last_obs: dict[str, Any] | None = None
        self.target_frame: np.ndarray | None = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        target_frame = self._capture_target_frame_without_obstruction()
        self.target_frame = target_frame
        self.canvas_mask = self._canvas_mask(target_frame)
        self.target_mask = np.logical_and(self._black_mask(target_frame), self.canvas_mask)
        self.target_tolerance_mask = self._dilate_mask(
            self.target_mask,
            int(self.config.target_tolerance_px),
        )
        self.target_tolerance_mask = np.logical_and(self.target_tolerance_mask, self.canvas_mask)
        self.accum_paint_mask = np.zeros_like(self.target_mask, dtype=bool)
        self.prev_score = 0.0
        self.step_count = 0
        self.last_obs = obs
        self.last_metrics = self._empty_metrics()
        return obs, info

    def step(self, action):
        obs, original_reward, terminated, truncated, info = self.env.step(action)
        reward, metrics = self._compute_reward(obs, original_reward)
        info = dict(info)
        info["visual_reward"] = metrics
        self.last_obs = obs
        self.last_metrics = metrics
        self.step_count += 1
        return obs, self._reward_like(original_reward, reward), terminated, truncated, info

    def _capture_target_frame_without_obstruction(self) -> np.ndarray:
        env = self.env.unwrapped
        state = self._clone_state(env.get_state_dict())
        qpos = torch.tensor(
            self.config.target_capture_qpos,
            dtype=torch.float32,
            device=env.device,
        ).reshape(1, -1)
        current_qpos = env.agent.robot.get_qpos()
        if qpos.shape[-1] != current_qpos.shape[-1]:
            raise ValueError(
                f"target_capture_qpos has {qpos.shape[-1]} values, "
                f"but robot qpos has {current_qpos.shape[-1]}"
            )

        env.agent.robot.set_qpos(qpos)
        env.agent.robot.set_qvel(torch.zeros_like(env.agent.robot.get_qvel()))
        self._sync_sim(env)
        target_info = env.get_info()
        target_obs = env.get_obs(target_info)
        target_frame = self._frame_from_obs(target_obs)

        env.set_state_dict(state)
        if isinstance(env.agent.controller, dict):
            for controller in env.agent.controller.values():
                controller.reset()
        else:
            env.agent.controller.reset()
        self._sync_sim(env)
        return target_frame

    def _clone_state(self, value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.clone()
        if isinstance(value, np.ndarray):
            return value.copy()
        if isinstance(value, dict):
            return {key: self._clone_state(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._clone_state(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._clone_state(item) for item in value)
        return value

    def _sync_sim(self, env: Any) -> None:
        if getattr(env, "gpu_sim_enabled", False):
            env.scene._gpu_apply_all()
            env.scene.px.gpu_update_articulation_kinematics()
            env.scene._gpu_fetch_all()

    def _compute_reward(self, obs: dict[str, Any], original_reward: Any) -> tuple[float, dict[str, float]]:
        if (
            self.canvas_mask is None
            or self.target_mask is None
            or self.target_tolerance_mask is None
            or self.accum_paint_mask is None
        ):
            raise RuntimeError("DenseDrawTriangleRewardWrapper.step called before reset")

        frame = self._frame_from_obs(obs)
        red_mask = np.logical_and(self._red_mask(frame), self.canvas_mask)
        self.accum_paint_mask = np.logical_or(self.accum_paint_mask, red_mask)

        target_area = int(self.target_mask.sum())
        paint_area = int(self.accum_paint_mask.sum())
        tolerance_area = int(self.target_tolerance_mask.sum())
        overlap_area = int(np.logical_and(self.accum_paint_mask, self.target_mask).sum())
        tolerance_overlap_area = int(np.logical_and(self.accum_paint_mask, self.target_tolerance_mask).sum())
        overflow_area = int(np.logical_and(self.accum_paint_mask, np.logical_not(self.target_tolerance_mask)).sum())

        coverage = overlap_area / max(target_area, 1)
        overflow = overflow_area / max(target_area, 1)
        overflow_paint_ratio = overflow_area / max(paint_area, 1)
        score = coverage - self.config.overflow_coef * overflow
        reward = score - self.prev_score
        self.prev_score = score

        metrics = {
            "reward": float(reward),
            "coverage": float(coverage),
            "overflow": float(overflow),
            "overflow_paint_ratio": float(overflow_paint_ratio),
            "score": float(score),
            "target_area": float(target_area),
            "tolerance_area": float(tolerance_area),
            "paint_area": float(paint_area),
            "overlap_area": float(overlap_area),
            "tolerance_overlap_area": float(tolerance_overlap_area),
            "overflow_area": float(overflow_area),
            "original_reward": self._scalar(original_reward),
        }
        return float(reward), metrics

    def _canvas_mask(self, frame: np.ndarray) -> np.ndarray:
        rgb = frame.astype(np.int16)
        white_pixels = np.all(rgb > int(self.config.canvas_min), axis=-1)
        black_pixels = np.all(rgb < int(self.config.black_thresh), axis=-1)
        canvas = np.logical_or(white_pixels, black_pixels)
        return self._dilate_mask(canvas, int(self.config.canvas_dilate_px))

    def _black_mask(self, frame: np.ndarray) -> np.ndarray:
        rgb = frame.astype(np.int16)
        return np.all(rgb < int(self.config.black_thresh), axis=-1)

    def _red_mask(self, frame: np.ndarray) -> np.ndarray:
        rgb = frame.astype(np.int16)
        red = rgb[..., 0]
        green_blue_max = np.maximum(rgb[..., 1], rgb[..., 2])
        return (red > int(self.config.red_min)) & (
            red - green_blue_max > int(self.config.red_margin)
        )

    def _dilate_mask(self, mask: np.ndarray, radius: int) -> np.ndarray:
        radius = int(radius)
        if radius <= 0:
            return mask.copy()
        try:
            from PIL import Image, ImageFilter

            image = Image.fromarray(mask.astype(np.uint8) * 255)
            image = image.filter(ImageFilter.MaxFilter(radius * 2 + 1))
            return np.asarray(image) > 0
        except Exception:
            padded = np.pad(mask, radius, mode="constant", constant_values=False)
            out = np.zeros_like(mask, dtype=bool)
            for dy in range(radius * 2 + 1):
                for dx in range(radius * 2 + 1):
                    out |= padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
            return out

    def _empty_metrics(self) -> dict[str, float]:
        target_area = float(self.target_mask.sum()) if self.target_mask is not None else 0.0
        return {
            "reward": 0.0,
            "coverage": 0.0,
            "overflow": 0.0,
            "overflow_paint_ratio": 0.0,
            "score": 0.0,
            "target_area": target_area,
            "tolerance_area": float(self.target_tolerance_mask.sum()) if self.target_tolerance_mask is not None else 0.0,
            "paint_area": 0.0,
            "overlap_area": 0.0,
            "tolerance_overlap_area": 0.0,
            "overflow_area": 0.0,
            "original_reward": 0.0,
        }

    def _reward_like(self, original_reward: Any, reward: float):
        if isinstance(original_reward, torch.Tensor):
            return torch.full_like(original_reward, float(reward), dtype=torch.float32)
        if isinstance(original_reward, np.ndarray):
            return np.full_like(original_reward, float(reward), dtype=np.float32)
        return float(reward)

    def _scalar(self, value: Any) -> float:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        return float(np.asarray(value).reshape(-1)[0])

    def _frame_from_obs(self, obs: dict[str, Any] | None = None) -> np.ndarray:
        if self.config.use_render_reward:
            frame = first_env(self.env.render())
            frame = frame[..., :3]
            if frame.dtype != np.uint8:
                if frame.max(initial=0) <= 1.0:
                    frame = frame * 255.0
                frame = np.clip(frame, 0, 255).astype(np.uint8)
            return frame
        if obs is None:
            if self.last_obs is None:
                raise RuntimeError("Observation is required when use_render_reward=False")
            obs = self.last_obs
        return obs_rgb(obs, self.config.camera_name)

    def get_debug_frame(self, obs: dict[str, Any] | None = None) -> np.ndarray:
        if obs is None:
            obs = self.last_obs
        if obs is None:
            if self.target_frame is None:
                raise RuntimeError("No observation is available for debug rendering")
            frame = self.target_frame.copy()
        else:
            frame = self._frame_from_obs(obs).copy()
        return self.render_debug_frame(frame)

    def render_debug_frame(self, frame: np.ndarray) -> np.ndarray:
        original_frame = frame[..., :3].copy()
        overlay_frame = self._resize_debug_frame(original_frame, nearest=False)
        if (
            self.canvas_mask is not None
            and self.target_mask is not None
            and self.target_tolerance_mask is not None
            and self.accum_paint_mask is not None
        ):
            canvas = self._resize_debug_mask(self.canvas_mask, overlay_frame.shape[:2])
            target = self._resize_debug_mask(self.target_mask, overlay_frame.shape[:2])
            tolerance = self._resize_debug_mask(self.target_tolerance_mask, overlay_frame.shape[:2])
            paint = self._resize_debug_mask(self.accum_paint_mask, overlay_frame.shape[:2])
            tolerance_only = np.logical_and(tolerance, np.logical_not(target))
            overlap = np.logical_and(tolerance, paint)
            overlay = overlay_frame.astype(np.float32)
            overlay[canvas] = overlay[canvas] * 0.95 + np.array([80, 160, 255]) * 0.05
            overlay[tolerance_only] = overlay[tolerance_only] * 0.80 + np.array([0, 220, 255]) * 0.20
            overlay[target] = overlay[target] * 0.55 + np.array([0, 255, 0]) * 0.45
            overlay[paint] = overlay[paint] * 0.55 + np.array([255, 0, 0]) * 0.45
            overlay[overlap] = overlay[overlap] * 0.35 + np.array([255, 255, 0]) * 0.65
            overlay_frame = np.clip(overlay, 0, 255).astype(np.uint8)
        overlay_frame = self._draw_text(overlay_frame, self._debug_lines())
        original_frame = self._resize_debug_frame(original_frame, nearest=False)
        return np.concatenate([overlay_frame, original_frame], axis=1)

    def _resize_debug_frame(self, frame: np.ndarray, nearest: bool = False) -> np.ndarray:
        width = int(self.config.debug_video_width)
        height = int(self.config.debug_video_height)
        if width <= 0 or height <= 0:
            return frame
        if frame.shape[1] == width and frame.shape[0] == height:
            return frame
        try:
            from PIL import Image

            image = Image.fromarray(frame)
            resample = Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
            image = image.resize((width, height), resample=resample)
            return np.asarray(image)
        except Exception:
            y_idx = np.linspace(0, frame.shape[0] - 1, height).astype(np.int64)
            x_idx = np.linspace(0, frame.shape[1] - 1, width).astype(np.int64)
            return frame[y_idx][:, x_idx]

    def _resize_debug_mask(self, mask: np.ndarray, shape_hw: tuple[int, int]) -> np.ndarray:
        height, width = shape_hw
        if mask.shape == (height, width):
            return mask
        try:
            from PIL import Image

            image = Image.fromarray(mask.astype(np.uint8) * 255)
            image = image.resize((width, height), resample=Image.Resampling.NEAREST)
            return np.asarray(image) > 0
        except Exception:
            y_idx = np.linspace(0, mask.shape[0] - 1, height).astype(np.int64)
            x_idx = np.linspace(0, mask.shape[1] - 1, width).astype(np.int64)
            return mask[y_idx][:, x_idx]

    def _debug_lines(self) -> list[str]:
        m = self.last_metrics or self._empty_metrics()
        return [
            f"step={self.step_count} reward={m['reward']:.4f}",
            f"coverage={m['coverage']:.4f} overflow={m['overflow']:.4f}",
            f"paint_out={m['overflow_paint_ratio']:.4f}",
            f"score={m['score']:.4f} original={m['original_reward']:.4f}",
            f"target={m['target_area']:.0f} tol={m['tolerance_area']:.0f} paint={m['paint_area']:.0f}",
        ]

    def _draw_text(self, frame: np.ndarray, lines: list[str]) -> np.ndarray:
        try:
            from PIL import Image, ImageDraw, ImageFont

            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image)
            font = self._debug_font()
            margin = max(8, int(self.config.debug_font_size * 0.35))
            x, y = margin, margin
            bbox = draw.textbbox((0, 0), "Ag", font=font)
            line_height = max(1, bbox[3] - bbox[1]) + max(4, int(self.config.debug_font_size * 0.25))
            box_height = line_height * len(lines) + margin
            max_width = max(draw.textlength(line, font=font) for line in lines) + margin * 2
            draw.rectangle([4, 4, 4 + max_width, 4 + box_height], fill=(0, 0, 0))
            for line in lines:
                draw.text((x, y), line, fill=(255, 255, 255), font=font)
                y += line_height
            return np.asarray(image)
        except Exception:
            return frame

    def _debug_font(self):
        from PIL import ImageFont

        size = max(8, int(self.config.debug_font_size))
        font_paths = (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        )
        for font_path in font_paths:
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                pass
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def wrap_draw_triangle_env(
    env: gym.Env,
    config: DenseDrawTriangleRewardConfig | None = None,
) -> DenseDrawTriangleRewardWrapper:
    return DenseDrawTriangleRewardWrapper(env, config=config)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera-name", default="base_camera")
    parser.add_argument("--use-render-reward", dest="use_render_reward", action="store_true", default=True)
    parser.add_argument("--no-use-render-reward", dest="use_render_reward", action="store_false")
    parser.add_argument("--target-capture-qpos", default="0.0,-0.8,0.0,-2.2,0.0,1.6,0.8")
    parser.add_argument("--canvas-min", type=int, default=180)
    parser.add_argument("--canvas-dilate-px", type=int, default=0)
    parser.add_argument("--black-thresh", type=int, default=80)
    parser.add_argument("--red-min", type=int, default=120)
    parser.add_argument("--red-margin", type=int, default=40)
    parser.add_argument("--target-tolerance-px", type=int, default=12)
    parser.add_argument("--overflow-coef", type=float, default=1.0)
    parser.add_argument("--debug-video-width", type=int, default=1280)
    parser.add_argument("--debug-video-height", type=int, default=960)
    parser.add_argument("--debug-font-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--zero-action", action="store_true")
    parser.add_argument("--video-path", default=str(REPO_ROOT / "dense_draw_triangle_reward_debug.mp4"))
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--render-mode", default="rgb_array")
    parser.add_argument("--sim-backend", default="auto", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--render-backend", default="gpu", choices=["gpu", "cpu", "none"])
    return parser


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = build_parser().parse_args()

    import mani_skill.envs  # noqa: F401

    if args.use_render_reward and args.render_mode == "none":
        args.render_mode = "rgb_array"
    render_mode = None if args.render_mode == "none" else args.render_mode
    env = gym.make(
        "DrawTriangle-v1",
        obs_mode="rgb",
        control_mode="pd_joint_pos",
        render_mode=render_mode,
        robot_uids="panda_stick",
        num_envs=1,
        sim_backend=args.sim_backend,
        render_backend=args.render_backend,
    )
    wrapper = DenseDrawTriangleRewardWrapper(
        env,
        DenseDrawTriangleRewardConfig(
            camera_name=args.camera_name,
            use_render_reward=args.use_render_reward,
            target_capture_qpos=parse_qpos(args.target_capture_qpos),
            canvas_min=args.canvas_min,
            canvas_dilate_px=args.canvas_dilate_px,
            black_thresh=args.black_thresh,
            red_min=args.red_min,
            red_margin=args.red_margin,
            target_tolerance_px=args.target_tolerance_px,
            overflow_coef=args.overflow_coef,
            debug_video=True,
            debug_video_width=args.debug_video_width,
            debug_video_height=args.debug_video_height,
            debug_font_size=args.debug_font_size,
        ),
    )
    obs, _ = wrapper.reset(seed=args.seed, options=dict(reconfigure=True))
    print(f"target_area={wrapper.last_metrics['target_area']:.0f}")

    frames = [wrapper.get_debug_frame(obs)]
    for step in range(args.steps):
        if args.zero_action:
            action = np.zeros(wrapper.action_space.shape, dtype=wrapper.action_space.dtype)
        else:
            action = wrapper.action_space.sample()
        obs, reward, terminated, truncated, info = wrapper.step(action)
        metrics = info["visual_reward"]
        print(
            f"step={step} reward={metrics['reward']:.4f} "
            f"coverage={metrics['coverage']:.4f} overflow={metrics['overflow']:.4f} "
            f"score={metrics['score']:.4f}"
        )
        frames.append(wrapper.get_debug_frame(obs))
        done = bool(np.asarray(terminated.detach().cpu() if isinstance(terminated, torch.Tensor) else terminated).reshape(-1)[0]) or bool(
            np.asarray(truncated.detach().cpu() if isinstance(truncated, torch.Tensor) else truncated).reshape(-1)[0]
        )
        if done:
            break

    save_mp4(frames, Path(args.video_path), args.video_fps)
    wrapper.close()


if __name__ == "__main__":
    main()
