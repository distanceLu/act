#!/usr/bin/env python3
"""Preview DrawTriangleRealCamera-v1 camera views as a tiled video.

The script replays one saved ManiSkill trajectory episode and records the three
real-layout cameras: pool, scan_2d, paper_aruco. It does not modify datasets or
training configs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import h5py
import imageio.v2 as imageio
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rl.draw_triangle_real_cameras_env  # noqa: F401,E402


DEFAULT_RAW_DIR = Path(
    "/media/shugen/LcxDisk/yanjie/act/draw_triangle_raw/DrawTriangle-v1/motionplanning"
)
DEFAULT_OUT = Path(
    "/data/lcx_workspace/outputs/eval/draw_triangle_real_camera_preview.mp4"
)
DEFAULT_CAMERA_NAMES = "pool,scan_2d,paper_aruco"


def first_env(value):
    value = np.asarray(value.detach().cpu().numpy() if hasattr(value, "detach") else value)
    if value.ndim > 1 and value.shape[0] == 1:
        return value[0]
    return value


def get_rgb(obs, camera_name: str) -> np.ndarray:
    image = first_env(obs["sensor_data"][camera_name]["rgb"])[..., :3]
    if image.dtype != np.uint8:
        if image.max(initial=0) <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def put_label(image: np.ndarray, label: str) -> np.ndarray:
    try:
        import cv2

        out = image.copy()
        cv2.rectangle(out, (0, 0), (min(out.shape[1], 210), 28), (0, 0, 0), -1)
        cv2.putText(
            out,
            label,
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return out
    except Exception:
        return image


def tile_images(images: list[np.ndarray], labels: list[str]) -> np.ndarray:
    labeled = [put_label(image, label) for image, label in zip(images, labels)]
    heights = [image.shape[0] for image in labeled]
    if len(set(heights)) != 1:
        target_h = min(heights)
        labeled = [image[:target_h] for image in labeled]
    return np.concatenate(labeled, axis=1)


def numeric_traj_keys(h5_file):
    return sorted(h5_file.keys(), key=lambda key: int(key.split("_")[1]))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--source", default="trajectory", choices=["trajectory", "reset", "random"],
                        help="trajectory replays trajectory.h5; reset records a static reset state; random steps random actions")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--camera-names", default=DEFAULT_CAMERA_NAMES)
    parser.add_argument("--camera-width", type=int, default=320)
    parser.add_argument("--camera-height", type=int, default=240)
    parser.add_argument("--shader", default="default")
    parser.add_argument("--sim-backend", default="auto", choices=["auto", "cpu", "gpu", "physx_cpu", "physx_gpu"])
    return parser.parse_args()


def main():
    args = parse_args()
    camera_names = [name.strip() for name in args.camera_names.split(",") if name.strip()]
    traj_path = args.raw_dir / "trajectory.h5"
    if args.source == "trajectory" and not traj_path.exists():
        raise FileNotFoundError(traj_path)

    env = gym.make(
        "DrawTriangleRealCamera-v1",
        obs_mode="rgb",
        render_mode="rgb_array",
        sim_backend=args.sim_backend,
        draw_triangle_real_camera_names=",".join(camera_names),
        draw_triangle_real_camera_width=args.camera_width,
        draw_triangle_real_camera_height=args.camera_height,
        draw_triangle_real_camera_shader=args.shader,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        env.reset(seed=0)
        with imageio.get_writer(args.out, fps=args.fps, codec="libx264", quality=8) as writer:
            if args.source == "trajectory":
                from mani_skill.trajectory import utils as trajectory_utils
                from mani_skill.utils import common

                with h5py.File(traj_path, "r") as src:
                    keys = numeric_traj_keys(src)
                    if args.episode_index >= len(keys):
                        raise IndexError(f"episode-index {args.episode_index} >= {len(keys)} episodes")
                    key = keys[args.episode_index]
                    traj_group = src[key]
                    env_states = trajectory_utils.dict_to_list_of_dicts(traj_group["env_states"])
                    horizon = min(len(env_states), traj_group["actions"].shape[0])
                    written = 0
                    for t in range(0, horizon, max(args.stride, 1)):
                        if written >= args.max_frames:
                            break
                        env.unwrapped.set_state_dict(common.batch(env_states[t]))
                        obs = env.unwrapped.get_obs()
                        frames = [get_rgb(obs, name) for name in camera_names]
                        writer.append_data(tile_images(frames, camera_names))
                        written += 1
            else:
                obs = env.unwrapped.get_obs()
                for _ in range(args.max_frames):
                    if args.source == "random":
                        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
                        if terminated or truncated:
                            obs, _ = env.reset()
                    frames = [get_rgb(obs, name) for name in camera_names]
                    writer.append_data(tile_images(frames, camera_names))
    finally:
        env.close()

    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
