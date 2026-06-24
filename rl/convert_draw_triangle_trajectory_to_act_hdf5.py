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


DEFAULT_RAW_DIR = Path("/mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning")
DEFAULT_OUT_DIR = Path("/mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning_act_hdf5")
CAMERA_NAME = "base_camera"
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


def get_rgb(obs):
    image = first_env(obs["sensor_data"][CAMERA_NAME]["rgb"])
    image = image[..., :3]
    if image.dtype != np.uint8:
        if image.max(initial=0) <= 1.0:
            image = image * 255.0
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def make_env(args):
    import mani_skill.envs  # noqa: F401

    render_mode = None if args.render_mode == "none" else args.render_mode
    return gym.make(
        "DrawTriangle-v1",
        obs_mode="rgb",
        control_mode="pd_joint_pos",
        render_mode=render_mode,
        robot_uids="panda_stick",
        num_envs=1,
        sim_backend=args.sim_backend,
        render_backend=args.render_backend,
        sensor_configs=dict(shader_pack=args.shader),
    )


def episode_metadata(raw_dir):
    with open(raw_dir / "trajectory.json") as f:
        data = json.load(f)
    return {episode["episode_id"]: episode for episode in data["episodes"]}


def write_episode(out_path, traj_group, images, compression):
    actions = traj_group["actions"][()].astype(np.float32)
    robot_state = traj_group["env_states/articulations/panda_stick"][()].astype(np.float32)

    horizon = actions.shape[0]
    qpos = robot_state[:horizon, PANDA_STICK_QPOS]
    qvel = robot_state[:horizon, PANDA_STICK_QVEL]
    if images.shape[0] != horizon:
        raise ValueError(f"Image/action length mismatch for {out_path}: {images.shape[0]} vs {horizon}")

    image_compression = None if compression == "none" else compression
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w", rdcc_nbytes=1024**2 * 2) as root:
        root.attrs["sim"] = True
        root.attrs["source_format"] = "ManiSkill trajectory.h5"
        root.attrs["source_control_mode"] = "pd_joint_pos"
        root.attrs["state_dim"] = 7
        root.attrs["raw_qpos_semantics"] = "panda_stick_joint_qpos"
        root.attrs["action_semantics"] = "pd_joint_pos_target"

        obs = root.create_group("observations")
        obs.create_dataset("qpos", data=qpos)
        obs.create_dataset("qvel", data=qvel)

        image_group = obs.create_group("images")
        height, width = images.shape[1:3]
        image_group.create_dataset(
            CAMERA_NAME,
            data=images,
            dtype="uint8",
            chunks=(1, height, width, 3),
            compression=image_compression,
        )
        root.create_dataset("action", data=actions)


def convert_episode(env, traj_group, episode, out_path, compression):
    from mani_skill.trajectory import utils as trajectory_utils
    from mani_skill.utils import common

    env_states = trajectory_utils.dict_to_list_of_dicts(traj_group["env_states"])
    horizon = traj_group["actions"].shape[0]
    if len(env_states) < horizon:
        raise ValueError(f"{traj_group.name} has {len(env_states)} env states but {horizon} actions")

    env.reset(seed=episode["episode_seed"], options=episode.get("reset_kwargs", {}).get("options", {}))

    images = []
    for t in range(horizon):
        env.unwrapped.set_state_dict(common.batch(env_states[t]))
        obs = env.unwrapped.get_obs()
        images.append(get_rgb(obs))
    images = np.stack(images, axis=0)

    write_episode(out_path, traj_group, images, compression)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--start-episode", type=int, default=0)
    parser.add_argument("--compression", default="lzf", choices=["none", "lzf", "gzip"])
    parser.add_argument("--overwrite", action="store_true")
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
    env = make_env(args)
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
                convert_episode(env, src[key], episodes[episode_id], out_path, args.compression)
    finally:
        env.close()

    print(f"Converted data written to {args.out_dir}")


if __name__ == "__main__":
    main()
