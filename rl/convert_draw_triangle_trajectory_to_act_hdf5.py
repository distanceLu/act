"""
Convert ManiSkill DrawTriangle-v1 trajectory.h5 into ACT episode_*.hdf5 files.

This script replays saved ManiSkill env states and renders base_camera images, so
it must run on a machine/session where SAPIEN rendering works.

Example:
    python rl/convert_draw_triangle_trajectory_to_act_hdf5.py --overwrite
"""

import argparse
import json
import os
import sys
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.draw_triangle_cameras import (  # noqa: E402
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_NAMES,
    DEFAULT_CAMERA_WIDTH,
    describe_draw_triangle_cameras,
    draw_triangle_env_id_for_cameras,
    draw_triangle_env_kwargs_for_cameras,
    parse_camera_names,
)


DEFAULT_RAW_DIR = Path("/mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning")
DEFAULT_OUT_DIR = Path("/mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning_act_hdf5")
PANDA_STICK_QPOS = slice(13, 20)
PANDA_STICK_QVEL = slice(20, 27)


def numeric_traj_keys(h5_file):
    return sorted(h5_file.keys(), key=lambda key: int(key.split("_")[1]))


def to_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def first_env(value):
    value = to_numpy(value)
    if value.ndim > 1 and value.shape[0] == 1:
        return value[0]
    return value


def get_rgb(obs, camera_name):
    image = first_env(obs["sensor_data"][camera_name]["rgb"])
    image = image[..., :3]
    if image.dtype != np.uint8:
        if image.max(initial=0) <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def make_env(args, camera_names):
    import mani_skill.envs  # noqa: F401

    render_mode = None if args.render_mode == "none" else args.render_mode
    env_kwargs = draw_triangle_env_kwargs_for_cameras(
        camera_names,
        width=args.camera_width,
        height=args.camera_height,
        shader_pack=args.shader,
    )
    return gym.make(
        draw_triangle_env_id_for_cameras(camera_names),
        obs_mode="rgb",
        control_mode="pd_joint_pos",
        render_mode=render_mode,
        robot_uids="panda_stick",
        num_envs=1,
        sim_backend=args.sim_backend,
        render_backend=args.render_backend,
        **env_kwargs,
    )


def episode_metadata(raw_dir):
    with open(raw_dir / "trajectory.json") as f:
        data = json.load(f)
    return {episode["episode_id"]: episode for episode in data["episodes"]}


def write_episode(out_path, traj_group, images_by_camera, camera_names, compression):
    actions = traj_group["actions"][()].astype(np.float32)
    robot_state = traj_group["env_states/articulations/panda_stick"][()].astype(np.float32)

    horizon = actions.shape[0]
    qpos = robot_state[:horizon, PANDA_STICK_QPOS]
    qvel = robot_state[:horizon, PANDA_STICK_QVEL]
    for camera_name in camera_names:
        images = images_by_camera[camera_name]
        if images.shape[0] != horizon:
            raise ValueError(f"Image/action length mismatch for {out_path} {camera_name}: {images.shape[0]} vs {horizon}")

    image_compression = None if compression == "none" else compression
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w", rdcc_nbytes=1024**2 * 2) as root:
        root.attrs["sim"] = True
        root.attrs["source_format"] = "ManiSkill trajectory.h5"
        root.attrs["source_control_mode"] = "pd_joint_pos"
        root.attrs["state_dim"] = 7
        root.attrs["raw_qpos_semantics"] = "panda_stick_joint_qpos"
        root.attrs["action_semantics"] = "pd_joint_pos_target"
        root.attrs["camera_names"] = np.array(camera_names, dtype=h5py.string_dtype(encoding="utf-8"))

        obs = root.create_group("observations")
        obs.create_dataset("qpos", data=qpos)
        obs.create_dataset("qvel", data=qvel)

        image_group = obs.create_group("images")
        for camera_name in camera_names:
            images = images_by_camera[camera_name]
            height, width = images.shape[1:3]
            image_group.create_dataset(
                camera_name,
                data=images,
                dtype="uint8",
                chunks=(1, height, width, 3),
                compression=image_compression,
            )
        root.create_dataset("action", data=actions)


def convert_episode(env, traj_group, episode, out_path, camera_names, compression):
    from mani_skill.trajectory import utils as trajectory_utils
    from mani_skill.utils import common

    env_states = trajectory_utils.dict_to_list_of_dicts(traj_group["env_states"])
    horizon = traj_group["actions"].shape[0]
    if len(env_states) < horizon:
        raise ValueError(f"{traj_group.name} has {len(env_states)} env states but {horizon} actions")

    env.reset(seed=episode["episode_seed"], options=episode.get("reset_kwargs", {}).get("options", {}))

    image_lists = {camera_name: [] for camera_name in camera_names}
    for t in range(horizon):
        env.unwrapped.set_state_dict(common.batch(env_states[t]))
        obs = env.unwrapped.get_obs()
        for camera_name in camera_names:
            image_lists[camera_name].append(get_rgb(obs, camera_name))
    images_by_camera = {
        camera_name: np.stack(images, axis=0)
        for camera_name, images in image_lists.items()
    }

    write_episode(out_path, traj_group, images_by_camera, camera_names, compression)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--start-episode", type=int, default=0)
    parser.add_argument("--compression", default="lzf", choices=["none", "lzf", "gzip"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--camera-names", default=DEFAULT_CAMERA_NAMES,
                        help=f"comma-separated cameras; {describe_draw_triangle_cameras()}")
    parser.add_argument("--camera-width", type=int, default=DEFAULT_CAMERA_WIDTH)
    parser.add_argument("--camera-height", type=int, default=DEFAULT_CAMERA_HEIGHT)
    parser.add_argument("--sim-backend", default="auto", choices=["auto", "cpu", "gpu", "physx_cpu", "physx_gpu"])
    parser.add_argument("--render-backend", default="gpu", choices=["gpu", "cpu", "none"])
    parser.add_argument("--render-mode", default="rgb_array")
    parser.add_argument("--shader", default="default")
    return parser.parse_args()


def main():
    args = parse_args()
    traj_path = args.raw_dir / "trajectory.h5"
    if not traj_path.exists():
        raise FileNotFoundError(traj_path)

    episodes = episode_metadata(args.raw_dir)
    camera_names = parse_camera_names(args.camera_names)
    env = make_env(args, camera_names)
    try:
        with h5py.File(traj_path, "r") as src:
            keys = numeric_traj_keys(src)
            keys = keys[args.start_episode :]
            if args.max_episodes is not None:
                keys = keys[: args.max_episodes]

            for key in tqdm(keys, desc="Converting DrawTriangle"):
                episode_id = int(key.split("_")[1])
                out_path = args.out_dir / f"episode_{episode_id}.hdf5"
                if out_path.exists() and not args.overwrite:
                    continue
                convert_episode(env, src[key], episodes[episode_id], out_path, camera_names, args.compression)
    finally:
        env.close()

    print(f"Converted cameras {camera_names} to {args.out_dir}")


if __name__ == "__main__":
    main()
