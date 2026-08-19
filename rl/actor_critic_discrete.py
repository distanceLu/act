"""
Minimal discrete ACT rollout on ManiSkill DrawTriangle-v1.

Example:
    CUDA_VISIBLE_DEVICES=0 python rl/actor_critic_discrete.py \
        --ckpt-dir /data/yanjie/draw_triangle_discrete \
        --ckpt-name policy_best.ckpt \
        --num-episodes 10 \
        --save-video \
        --use-dense-visual-reward \
        --visual-debug-video
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical


REPO_ROOT = Path(__file__).resolve().parents[1]
RL_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, RL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from actor_critic import (  # noqa: E402
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
    MODEL_DEFAULTS,
    action_to_env_action,
    get_image_tensor,
    get_joint_qpos,
    get_render_frame,
    infer_chunk_size,
    info_success,
    make_env,
    parse_camera_names,
    postprocess_action,
    preprocess_qpos,
    save_mp4,
    strip_policy_prefix,
    to_numpy,
)
from dense_draw_triangle_reward import (  # noqa: E402
    DenseDrawTriangleRewardConfig,
    DenseDrawTriangleRewardWrapper,
    parse_qpos,
)
from detr.models import build_ACT_model  # noqa: E402

WRITABLE_VIDEO_DIR = Path("/data/lcx_workspace/outputs/rl/draw_triangle_discrete/rollout_videos")


def resolve_video_dir(ckpt_dir: str, video_dir: str | None) -> Path:
    """Prefer --video-dir, else {ckpt_dir}/rollout_videos; fall back if unwritable."""
    candidates = []
    if video_dir:
        candidates.append(Path(video_dir))
    candidates.append(Path(ckpt_dir) / "rollout_videos")
    candidates.append(WRITABLE_VIDEO_DIR)
    last_error: OSError | None = None
    seen: set[Path] = set()
    for path in candidates:
        path = path.expanduser()
        if path in seen:
            continue
        seen.add(path)
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write_probe"
            probe.write_text("", encoding="utf-8")
            probe.unlink()
            if path != candidates[0]:
                print(f"WARNING: 视频目录不可写，改存到 {path}")
            return path
        except OSError as exc:
            last_error = exc
    raise PermissionError(f"无法创建可写视频目录: {last_error}") from last_error


class ACTDiscreteActorCriticPolicy(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        num_action_bins: int,
        action_bin_min: float = -3.0,
        action_bin_max: float = 3.0,
    ):
        super().__init__()
        if num_action_bins <= 1:
            raise ValueError("num_action_bins must be > 1 for discrete ACT")
        if action_bin_min >= action_bin_max:
            raise ValueError("action_bin_min must be < action_bin_max")

        self.model = model
        self.num_action_bins = num_action_bins
        self.action_bin_min = float(action_bin_min)
        self.action_bin_max = float(action_bin_max)

        hidden_dim = model.action_head.in_features
        self.value_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.value_head[-1].weight)
        nn.init.zeros_(self.value_head[-1].bias)

        self.register_buffer(
            "action_bin_centers",
            torch.linspace(self.action_bin_min, self.action_bin_max, self.num_action_bins),
        )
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self._decoder_features(qpos, image)
        action_features = features if action_horizon is None else features[:, :action_horizon]
        logits = self.model.action_head(action_features)
        logits = logits.view(*logits.shape[:-1], self.model.state_dim, self.num_action_bins)
        value = self.value_head(features.mean(dim=1))
        return logits, value

    def action_bins_to_normalized_action(self, action_bins: torch.Tensor) -> torch.Tensor:
        return self.action_bin_centers[action_bins.long()]

    def normalized_action_to_bins(self, action: torch.Tensor) -> torch.Tensor:
        action = action.clamp(self.action_bin_min, self.action_bin_max)
        scaled = (action - self.action_bin_min) / (self.action_bin_max - self.action_bin_min)
        return torch.round(scaled * (self.num_action_bins - 1)).long()

    def forward(self, qpos: torch.Tensor, image: torch.Tensor, action_horizon: int | None = None) -> torch.Tensor:
        logits, _ = self._heads(qpos, image, action_horizon=action_horizon)
        action_bins = logits.argmax(dim=-1)
        return self.action_bins_to_normalized_action(action_bins)

    def get_value(self, qpos: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        _, value = self._heads(qpos, image)
        return value

    def get_action_and_value(
        self,
        qpos: torch.Tensor,
        image: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
        action_horizon: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self._heads(qpos, image, action_horizon=action_horizon)
        probs = Categorical(logits=logits)
        if action is None:
            action_bins = logits.argmax(dim=-1) if deterministic else probs.sample()
        elif action.dtype.is_floating_point:
            action_bins = self.normalized_action_to_bins(action)
        else:
            action_bins = action.long()

        normalized_action = self.action_bins_to_normalized_action(action_bins)
        log_prob = probs.log_prob(action_bins)
        entropy = probs.entropy()
        return normalized_action, log_prob, entropy, value


ACTInferencePolicy = ACTDiscreteActorCriticPolicy


def infer_num_action_bins(state_dict: dict[str, torch.Tensor], action_dim: int) -> int:
    output_dim = int(state_dict["model.action_head.weight"].shape[0])
    if output_dim % action_dim != 0:
        raise ValueError(f"action_head output dim {output_dim} is not divisible by action_dim {action_dim}")
    num_action_bins = output_dim // action_dim
    if num_action_bins <= 1:
        raise ValueError(
            f"Checkpoint action_head looks continuous: output_dim={output_dim}, action_dim={action_dim}"
        )
    return num_action_bins


def load_act_discrete(
    ckpt_dir: str,
    ckpt_name: str,
    camera_names: list[str],
    device: torch.device,
    num_action_bins: int | None = None,
    action_bin_min: float | None = None,
    action_bin_max: float | None = None,
):
    ckpt_path = os.path.join(ckpt_dir, ckpt_name)
    stats_path = os.path.join(ckpt_dir, "dataset_stats.pkl")

    state_dict = torch.load(ckpt_path, map_location=device)
    with open(stats_path, "rb") as f:
        stats = pickle.load(f)

    if stats.get("action_type", "discrete") != "discrete":
        raise ValueError(f"Expected a discrete checkpoint, got action_type={stats.get('action_type')!r}")

    chunk_size = infer_chunk_size(state_dict)
    state_dim = len(stats["qpos_mean"])
    action_dim = len(stats["action_mean"])
    if action_dim != state_dim:
        raise ValueError(f"Expected action_dim == state_dim for ACT, got {action_dim} and {state_dim}")

    inferred_bins = infer_num_action_bins(state_dict, action_dim)
    num_action_bins = int(num_action_bins or stats.get("num_action_bins", inferred_bins))
    if num_action_bins != inferred_bins:
        raise ValueError(f"Requested {num_action_bins} bins, but checkpoint action_head has {inferred_bins}")

    action_bin_min = float(action_bin_min if action_bin_min is not None else stats.get("action_bin_min", -3.0))
    action_bin_max = float(action_bin_max if action_bin_max is not None else stats.get("action_bin_max", 3.0))

    policy_config = {
        **MODEL_DEFAULTS,
        "num_queries": chunk_size,
        "camera_names": camera_names,
        "state_dim": state_dim,
        "action_type": "discrete",
        "num_action_bins": num_action_bins,
    }

    model = build_ACT_model(argparse.Namespace(**policy_config))
    print(model.load_state_dict(strip_policy_prefix(state_dict)))
    policy = ACTDiscreteActorCriticPolicy(
        model,
        num_action_bins=num_action_bins,
        action_bin_min=action_bin_min,
        action_bin_max=action_bin_max,
    )
    policy.to(device)
    policy.eval()
    print(f"Loaded {ckpt_path}")
    print(
        f"Inferred chunk_size={chunk_size}, state_dim={state_dim}, "
        f"num_action_bins={num_action_bins}, action_bin_range=[{action_bin_min}, {action_bin_max}]"
    )
    return policy, stats, chunk_size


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
                if args.deterministic_action:
                    action = policy.forward(
                        qpos_tensor,
                        image_tensor,
                        action_horizon=args.replan_interval,
                    )
                    chunk_actions = action.squeeze(0).cpu().numpy()
                    print(f"[episode {episode_id} step {t}] infer discrete chunk {chunk_actions.shape}")
                else:
                    action, log_prob, entropy, value = policy.get_action_and_value(
                        qpos_tensor,
                        image_tensor,
                        action_horizon=args.replan_interval,
                    )
                    chunk_actions = action.squeeze(0).cpu().numpy()
                    print(
                        f"[episode {episode_id} step {t}] sample discrete chunk {chunk_actions.shape} "
                        f"log_prob_mean={log_prob.mean().item():.3f} "
                        f"entropy_mean={entropy.mean().item():.3f} value={value.item():.3f}"
                    )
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
                if args.visual_debug_video and hasattr(env, "get_debug_frame"):
                    video_frames.append(env.get_debug_frame(obs))
                else:
                    video_frames.append(get_render_frame(env))

            if "visual_reward" in info:
                metrics = info["visual_reward"]
                print(
                    f"[episode {episode_id} step {t}] dense_reward={metrics['reward']:.4f} "
                    f"coverage={metrics['coverage']:.4f} overflow={metrics['overflow']:.4f} "
                    f"score={metrics['score']:.4f} original_reward={metrics['original_reward']:.4f}"
                )

            done = bool(np.asarray(to_numpy(terminated) | to_numpy(truncated)).reshape(-1)[0])
            if done:
                print(f"Episode {episode_id} ended at step {t}, reward={reward}, info={info}")
                break

    if args.save_video:
        video_dir = resolve_video_dir(args.ckpt_dir, args.video_dir)
        video_path = video_dir / f"episode_{episode_id:03d}.mp4"
        save_mp4(video_frames, video_path, args.video_fps)

    return success


def main(args: argparse.Namespace):
    device = torch.device(args.device)
    camera_names = parse_camera_names(args.camera_names)
    policy, stats, chunk_size = load_act_discrete(
        args.ckpt_dir,
        args.ckpt_name,
        camera_names,
        device,
        num_action_bins=args.num_action_bins,
        action_bin_min=args.action_bin_min,
        action_bin_max=args.action_bin_max,
    )

    if args.replan_interval > chunk_size:
        raise ValueError(f"--replan-interval ({args.replan_interval}) must be <= checkpoint chunk_size ({chunk_size})")

    if args.use_dense_visual_reward and args.use_render_reward and args.render_mode == "none":
        args.render_mode = "rgb_array"
    env = make_env(args)
    if args.use_dense_visual_reward:
        env = DenseDrawTriangleRewardWrapper(
            env,
            DenseDrawTriangleRewardConfig(
                camera_name=args.visual_reward_camera,
                use_render_reward=args.use_render_reward,
                target_capture_qpos=parse_qpos(args.target_capture_qpos),
                canvas_min=args.canvas_min,
                canvas_dilate_px=args.canvas_dilate_px,
                black_thresh=args.black_thresh,
                red_min=args.red_min,
                red_margin=args.red_margin,
                target_tolerance_px=args.target_tolerance_px,
                overflow_coef=args.overflow_coef,
                debug_video=args.visual_debug_video,
                debug_video_width=args.visual_debug_width,
                debug_video_height=args.visual_debug_height,
                debug_font_size=args.visual_debug_font_size,
            ),
        )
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
    parser.add_argument("--ckpt-dir", default="/media/shugen/LcxDisk/checkpoint/draw_triangle_discrete")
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
    parser.add_argument("--num-action-bins", type=int, default=None)
    parser.add_argument("--action-bin-min", type=float, default=None)
    parser.add_argument("--action-bin-max", type=float, default=None)
    parser.add_argument("--render-mode", default="rgb_array")
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--video-dir", default=None)
    parser.add_argument("--video-fps", type=int, default=20)
    parser.add_argument("--use-dense-visual-reward", action="store_true")
    parser.add_argument("--visual-reward-camera", default="base_camera")
    parser.add_argument("--use-render-reward", dest="use_render_reward", action="store_true", default=True)
    parser.add_argument("--no-use-render-reward", dest="use_render_reward", action="store_false")
    parser.add_argument("--target-capture-qpos", default="0.0,-0.8,0.0,-2.2,0.0,1.6,0.8")
    parser.add_argument("--canvas-min", type=int, default=180)
    parser.add_argument("--canvas-dilate-px", type=int, default=0)
    parser.add_argument("--black-thresh", type=int, default=80)
    parser.add_argument("--red-min", type=int, default=120)
    parser.add_argument("--red-margin", type=int, default=40)
    parser.add_argument("--target-tolerance-px", type=int, default=3)
    parser.add_argument("--overflow-coef", type=float, default=0.3)
    parser.add_argument("--visual-debug-video", action="store_true")
    parser.add_argument("--visual-debug-width", type=int, default=1280)
    parser.add_argument("--visual-debug-height", type=int, default=960)
    parser.add_argument("--visual-debug-font-size", type=int, default=32)
    parser.add_argument("--sim-backend", default="auto", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--render-backend", default="gpu", choices=["gpu", "cpu", "none"])
    return parser


if __name__ == "__main__":
    main(build_parser().parse_args())
