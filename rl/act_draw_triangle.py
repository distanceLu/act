"""
Minimal ACT rollout on ManiSkill DrawTriangle-v1.

Example:
    CUDA_VISIBLE_DEVICES=1 python rl/act_draw_triangle.py \
        --ckpt-dir /mnt/data/lcx/act/ckpt/draw_triangle \
        --num-episodes 30 \
        --save-video 
"""

import argparse
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import imageio
import numpy as np
import torch
import torch.nn as nn
from einops import rearrange


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from detr.models import build_ACT_model  # noqa: E402


MODEL_DEFAULTS = {
    "hidden_dim": 512,
    "dim_feedforward": 3200,
    "lr_backbone": 1e-5,
    "backbone": "resnet18",
    "enc_layers": 4,
    "dec_layers": 7,
    "nheads": 8,
    "dropout": 0.1,
    "pre_norm": False,
    "masks": False,
    "dilation": False,
    "position_embedding": "sine",
}


class ACTInferencePolicy(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1))

    def forward(self, qpos: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        image = (image - self.image_mean) / self.image_std
        actions, _, _ = self.model(qpos, image, None)
        return actions


from rl.draw_triangle_cameras import (  # noqa: E402
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
    draw_triangle_env_id_for_cameras,
    draw_triangle_env_kwargs_for_cameras,
    parse_camera_names,
)


def infer_chunk_size(state_dict: dict[str, torch.Tensor]) -> int:
    return int(state_dict["model.query_embed.weight"].shape[0])


def strip_policy_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        key.removeprefix("model."): value
        for key, value in state_dict.items()
        if key.startswith("model.")
    }


def to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def first_env(value: np.ndarray) -> np.ndarray:
    if value.ndim > 1 and value.shape[0] == 1:
        return value[0]
    return value


def get_joint_qpos(obs: dict[str, Any], state_dim: int) -> np.ndarray:
    qpos = first_env(to_numpy(obs["agent"]["qpos"])).reshape(-1).astype(np.float32)
    return qpos[:state_dim]


def get_image_tensor(obs: dict[str, Any], camera_names: list[str]) -> torch.Tensor:
    images = []
    for camera_name in camera_names:
        image = first_env(to_numpy(obs["sensor_data"][camera_name]["rgb"]))
        image = image[..., :3].astype(np.float32)
        if image.max(initial=0) > 1:
            image = image / 255.0
        images.append(rearrange(image, "h w c -> c h w"))
    return torch.from_numpy(np.stack(images, axis=0)).float().unsqueeze(0)


def load_act(ckpt_dir: str, ckpt_name: str, camera_names: list[str], device: torch.device):
    ckpt_path = os.path.join(ckpt_dir, ckpt_name)
    stats_path = os.path.join(ckpt_dir, "dataset_stats.pkl")

    state_dict = torch.load(ckpt_path, map_location=device)
    with open(stats_path, "rb") as f:
        stats = pickle.load(f)

    chunk_size = infer_chunk_size(state_dict)
    state_dim = len(stats["qpos_mean"])
    policy_config = {
        **MODEL_DEFAULTS,
        "num_queries": chunk_size,
        "camera_names": camera_names,
        "state_dim": state_dim,
    }

    model = build_ACT_model(argparse.Namespace(**policy_config))
    print(model.load_state_dict(strip_policy_prefix(state_dict)))
    policy = ACTInferencePolicy(model)
    policy.to(device)
    policy.eval()
    print(f"Loaded {ckpt_path}")
    print(f"Inferred chunk_size={chunk_size}, state_dim={state_dim}")
    return policy, stats, chunk_size


def preprocess_qpos(qpos: np.ndarray, stats: dict[str, Any]) -> torch.Tensor:
    qpos = (qpos - stats["qpos_mean"]) / stats["qpos_std"]
    return torch.from_numpy(qpos.astype(np.float32)).unsqueeze(0)


def postprocess_action(raw_action: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    return raw_action * stats["action_std"] + stats["action_mean"]


def action_to_env_action(act_action: np.ndarray, env: gym.Env) -> np.ndarray:
    low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)

    action = np.zeros_like(low)
    action[: min(action.size, act_action.size)] = act_action[: min(action.size, act_action.size)]
    return np.clip(action, low, high).reshape(env.action_space.shape)


def make_env(args: argparse.Namespace):
    import mani_skill.envs  # noqa: F401

    camera_names = parse_camera_names(args.camera_names)
    render_mode = None if args.render_mode == "none" else args.render_mode
    if args.save_video and render_mode is None:
        render_mode = "rgb_array"
    env_kwargs = draw_triangle_env_kwargs_for_cameras(
        camera_names,
        width=getattr(args, "camera_width", DEFAULT_CAMERA_WIDTH),
        height=getattr(args, "camera_height", DEFAULT_CAMERA_HEIGHT),
        shader_pack=getattr(args, "shader", "default"),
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


def get_render_frame(env: gym.Env) -> np.ndarray:
    frame = env.render()
    frame = first_env(to_numpy(frame))
    if frame.ndim != 3 or frame.shape[-1] < 3:
        raise ValueError(f"Expected RGB render frame, got shape {frame.shape}")
    return frame[..., :3].astype(np.uint8)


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
            writer.append_data(frame)
    print(f"Saved video to: {video_path}")


def info_success(info: dict[str, Any]) -> bool:
    if "success" not in info:
        return False
    success = np.asarray(to_numpy(info["success"])).reshape(-1)
    return bool(success[0])


def run_episode(
    env: gym.Env,
    policy: ACTInferencePolicy,
    stats: dict[str, Any],
    camera_names: list[str],
    args: argparse.Namespace,
    device: torch.device,
    episode_id: int,
) -> bool:
    seed = None if args.seed is None else args.seed + episode_id
    obs, _ = env.reset(seed=seed, options=dict(reconfigure=True))
    if seed is not None:
        env.action_space.seed(seed)

    chunk_actions = None
    chunk_index = 0
    success = False
    video_frames = []

    with torch.inference_mode():
        for t in range(args.max_steps):
            qpos = get_joint_qpos(obs, len(stats["qpos_mean"]))

            if chunk_actions is None or chunk_index >= args.replan_interval:
                qpos_tensor = preprocess_qpos(qpos, stats).to(device)
                image_tensor = get_image_tensor(obs, camera_names).to(device)
                chunk_actions = policy(qpos_tensor, image_tensor).squeeze(0).cpu().numpy()
                chunk_index = 0
                print(f"[episode {episode_id} step {t}] infer chunk {chunk_actions.shape}")

            raw_action = chunk_actions[chunk_index]
            act_action = postprocess_action(raw_action, stats)
            env_action = action_to_env_action(act_action, env)

            obs, reward, terminated, truncated, info = env.step(env_action)
            chunk_index += 1
            success = success or info_success(info)

            if args.render_mode == "human":
                env.render()
            if args.save_video:
                video_frames.append(get_render_frame(env))

            done = bool(np.asarray(terminated | truncated).reshape(-1)[0])
            if done:
                print(f"Episode {episode_id} ended at step {t}, reward={reward}, info={info}")
                break

    if args.save_video:
        video_dir = Path(args.video_dir or Path(args.ckpt_dir) / "rollout_videos")
        video_path = video_dir / f"episode_{episode_id:03d}.mp4"
        save_mp4(video_frames, video_path, args.video_fps)

    return success


def main(args: argparse.Namespace):
    device = torch.device(args.device)
    camera_names = parse_camera_names(args.camera_names)
    policy, stats, chunk_size = load_act(args.ckpt_dir, args.ckpt_name, camera_names, device)

    if args.replan_interval > chunk_size:
        raise ValueError(f"--replan-interval ({args.replan_interval}) must be <= checkpoint chunk_size ({chunk_size})")

    env = make_env(args)
    print("Action space:", env.action_space)
    print("Control mode:", env.unwrapped.control_mode)

    success_count = 0
    for episode_id in range(args.num_episodes):
        success = run_episode(env, policy, stats, camera_names, args, device, episode_id)
        success_count += int(success)
        total = episode_id + 1
        success_rate = success_count / total
        print(
            f"Episode {episode_id}: success={success} | "
            f"success_rate={success_rate:.3f} ({success_count}/{total})"
        )

    env.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", default=str(REPO_ROOT / "ckpt" / "brush"))
    parser.add_argument("--ckpt-name", default="policy_best.ckpt")
    parser.add_argument("--replan-interval", type=int, default=30)
    parser.add_argument("--camera-names", default="base_camera")
    parser.add_argument("--camera-width", type=int, default=DEFAULT_CAMERA_WIDTH)
    parser.add_argument("--camera-height", type=int, default=DEFAULT_CAMERA_HEIGHT)
    parser.add_argument("--shader", default="default")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--render-mode", default="rgb_array")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--video-dir", default=None)
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--sim-backend", default="auto", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--render-backend", default="gpu", choices=["gpu", "cpu", "none"])
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
