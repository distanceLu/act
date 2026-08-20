"""
Minimal ACT rollout on ManiSkill DrawTriangle-v1.

Example:
    CUDA_VISIBLE_DEVICES=1 python rl/actor_critic.py \
        --ckpt-dir /mnt/data/lcx/act/ckpt/draw_triangle \
        --num-episodes 30 \
        --save-video 
"""

from __future__ import annotations 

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
from torch.distributions.normal import Normal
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

LOG_STD_MIN = -5
LOG_STD_MAX = 2


class ACTActorCriticPolicy(nn.Module):
    def __init__(self, model: nn.Module, initial_logstd: float = -5.0):
        super().__init__()
        self.model = model
        hidden_dim = model.action_head.in_features
        action_dim = model.action_head.out_features
        self.actor_logstd = nn.Parameter(torch.full((1, 1, action_dim), float(initial_logstd)))
        self.value_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.value_head[-1].weight)
        nn.init.zeros_(self.value_head[-1].bias)
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1))

    def _normalize_image(self, image: torch.Tensor) -> torch.Tensor:
        return (image - self.image_mean) / self.image_std

    def _zero_latent_input(self, qpos: torch.Tensor) -> torch.Tensor:
        bs = qpos.shape[0]
        latent_sample = torch.zeros([bs, self.model.latent_dim], dtype=torch.float32, device=qpos.device)
        return self.model.latent_out_proj(latent_sample)

    def _decoder_features(self, qpos: torch.Tensor, image: torch.Tensor, env_state: torch.Tensor | None = None) -> torch.Tensor:
        image = self._normalize_image(image)
        if self.model.backbones is None:
            if env_state is None:
                raise ValueError("env_state is required for ACT models without image backbones")
            qpos_embed = self.model.input_proj_robot_state(qpos)
            env_state_embed = self.model.input_proj_env_state(env_state)
            transformer_input = torch.cat([qpos_embed, env_state_embed], axis=1)
            return self.model.transformer(transformer_input, None, self.model.query_embed.weight, self.model.pos.weight)[0]

        all_cam_features = []
        all_cam_pos = []
        for cam_id, _ in enumerate(self.model.camera_names):
            features, pos = self.model.backbones[0](image[:, cam_id])
            features = features[0]
            pos = pos[0]
            all_cam_features.append(self.model.input_proj(features))
            all_cam_pos.append(pos)

        src = torch.cat(all_cam_features, axis=3)
        pos = torch.cat(all_cam_pos, axis=3)
        latent_input = self._zero_latent_input(qpos)
        proprio_input = self.model.input_proj_robot_state(qpos)
        return self.model.transformer(
            src,
            None,
            self.model.query_embed.weight,
            pos,
            latent_input,
            proprio_input,
            self.model.additional_pos_embed.weight,
        )[0]

    def _heads(
        self,
        qpos: torch.Tensor,
        image: torch.Tensor,
        action_horizon: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self._decoder_features(qpos, image)
        action_features = features if action_horizon is None else features[:, :action_horizon]
        action_mean = self.model.action_head(action_features)
        action_logstd = self.actor_logstd.clamp(LOG_STD_MIN, LOG_STD_MAX).expand_as(action_mean)
        value = self.value_head(features.mean(dim=1))
        return action_mean, action_logstd, value

    def forward(self, qpos: torch.Tensor, image: torch.Tensor, action_horizon: int | None = None) -> torch.Tensor:
        action_mean, _, _ = self._heads(qpos, image, action_horizon=action_horizon)
        return action_mean

    def get_value(self, qpos: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        _, _, value = self._heads(qpos, image)
        return value

    def get_action_and_value(
        self,
        qpos: torch.Tensor,
        image: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
        action_horizon: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        action_mean, action_logstd, value = self._heads(qpos, image, action_horizon=action_horizon)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = action_mean if deterministic else probs.sample()
        log_prob = probs.log_prob(action).flatten(start_dim=1).sum(1)
        entropy = probs.entropy().flatten(start_dim=1).sum(1)
        return action, log_prob, entropy, value


ACTInferencePolicy = ACTActorCriticPolicy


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


def load_act(
    ckpt_dir: str,
    ckpt_name: str,
    camera_names: list[str],
    device: torch.device,
    initial_logstd: float = -5.0,
):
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
    policy = ACTActorCriticPolicy(model, initial_logstd=initial_logstd)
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
                if not args.deterministic_action:
                    action, log_prob, entropy, value = policy.get_action_and_value(
                        qpos_tensor,
                        image_tensor,
                        action_horizon=args.replan_interval,
                    )
                    chunk_actions = action.squeeze(0).cpu().numpy()
                    print(
                        f"[episode {episode_id} step {t}] sample chunk {chunk_actions.shape} "
                        f"log_prob={log_prob.item():.3f} entropy={entropy.item():.3f} value={value.item():.3f}"
                    )
                else:
                    chunk_actions = policy.forward(qpos_tensor, image_tensor).squeeze(0).cpu().numpy()
                    print(f"[episode {episode_id} step {t}] infer chunk {chunk_actions.shape}")
                chunk_index = 0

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
    policy, stats, chunk_size = load_act(
        args.ckpt_dir,
        args.ckpt_name,
        camera_names,
        device,
        initial_logstd=args.initial_logstd,
    )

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
    parser.add_argument("--deterministic-action", action="store_true")
    parser.add_argument("--initial-logstd", type=float, default=-5.0)
    parser.add_argument("--render-mode", default="rgb_array")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--video-dir", default=None)
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--sim-backend", default="auto", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--render-backend", default="gpu", choices=["gpu", "cpu", "none"])
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
