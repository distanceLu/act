"""
SAC fine-tuning for ACT on ManiSkill DrawTriangle-v1.

The SAC actor is the ACT model itself: ACT predicts the mean of a chunk of
normalized joint-position actions, and this script adds a diagonal Gaussian
distribution around that mean so SAC can sample actions and compute log_prob.

One SAC/MDP step is a macro step. If --replan-interval is 30, the sampled chunk
executes 30 env.step calls, the reward is accumulated, and only the latest
observation is stored in replay.

Example:
    CUDA_VISIBLE_DEVICES=3 python rl/sac_draw_triangle.py \
        --ckpt-dir /mnt/data/lcx/act/ckpt/draw_triangle \
        --ckpt-name policy_best.ckpt \
        --total-timesteps 10000 \
        --policy-lr 0.0 \
        --replan-interval 30
"""

from __future__ import annotations

import os
import random
import sys
import time
import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter


REPO_ROOT = Path(__file__).resolve().parents[1]
RL_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, RL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from act_draw_triangle import (  # noqa: E402
    action_to_env_action,
    get_image_tensor,
    get_joint_qpos,
    info_success,
    load_act,
    parse_camera_names,
    postprocess_action,
    preprocess_qpos,
    run_episode as run_act_episode,
    to_numpy,
)
from rl.draw_triangle_cameras import (  # noqa: E402
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
    draw_triangle_env_id_for_cameras,
    draw_triangle_env_kwargs_for_cameras,
)


LOG_STD_MAX = 2
LOG_STD_MIN = -5


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int | None = None
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, torch.backends.cudnn.deterministic=True"""
    cuda: bool = True
    """if toggled, cuda will be enabled when available"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb project name"""
    wandb_entity: str | None = None
    """the wandb entity/team"""

    # ManiSkill / ACT arguments
    env_id: str = "DrawTriangle-v1"
    """the ManiSkill environment id"""
    ckpt_dir: str = "/mnt/data/lcx/act/ckpt/draw_triangle"
    """directory containing ACT checkpoint and dataset_stats.pkl"""
    ckpt_name: str = "policy_best.ckpt"
    """ACT checkpoint filename inside --ckpt-dir"""
    camera_names: str = "base_camera"
    """comma-separated cameras used by ACT"""
    replan_interval: int = 30
    """number of internal env steps per SAC macro step"""
    max_episode_steps: int = 300
    """maximum internal env steps per episode"""
    render_mode: str = "rgb_array"
    """ManiSkill render mode; use rgb_array/human only when needed"""
    sim_backend: str = "auto"
    """ManiSkill sim backend"""
    render_backend: str = "gpu"
    """ManiSkill render backend"""
    camera_width: int = DEFAULT_CAMERA_WIDTH
    """camera observation width"""
    camera_height: int = DEFAULT_CAMERA_HEIGHT
    """camera observation height"""
    shader: str = "default"
    """ManiSkill camera shader pack"""

    # SAC arguments. total_timesteps counts macro steps, not raw env steps.
    total_timesteps: int = 100000
    """total SAC macro steps"""
    buffer_size: int = 50000
    """replay buffer size in macro transitions"""
    gamma: float = 0.99
    """discount factor per macro step"""
    tau: float = 0.005
    """target smoothing coefficient"""
    batch_size: int = 64
    """batch size sampled from replay"""
    learning_starts: int = 1000
    """macro steps before gradient updates"""
    policy_lr: float = 1e-5
    """learning rate for ACT actor fine-tuning"""
    q_lr: float = 3e-4
    """learning rate for critic networks"""
    policy_frequency: int = 2
    """frequency of actor updates"""
    target_network_frequency: int = 1
    """frequency of target critic updates"""
    alpha: float = 0.2
    """initial entropy coefficient, or fixed coefficient when --no-autotune is used"""
    autotune: bool = True
    """automatic tuning of entropy coefficient"""
    target_entropy: float | None = None
    """target entropy; defaults to one internal action when chunk log-prob is averaged"""
    average_chunk_log_prob: bool = True
    """average log_prob across the temporal chunk before SAC entropy terms"""
    bootstrap_on_timeout: bool = True
    """bootstrap replay targets across max_episode_steps timeouts, matching CleanRL timeout handling"""
    init_log_std: float = -3.0
    """initial log_std for the Gaussian around ACT's chunk mean"""
    random_actions_before_learning: bool = False
    """sample random normalized chunks before learning_starts instead of ACT chunks"""
    eval_only: bool = False
    """run the original act_draw_triangle.py rollout path and exit"""
    num_eval_episodes: int = 30
    """number of episodes for --eval-only"""

    # Logging / checkpointing
    save_interval: int = 10000
    """save SAC actor every this many macro steps; 0 disables periodic saves"""
    output_dir: str | None = None
    """directory for tensorboard logs and fine-tuned actor checkpoints"""


class ObsBatch(NamedTuple):
    qpos: torch.Tensor
    image: torch.Tensor


class ReplayBatch(NamedTuple):
    observations: ObsBatch
    actions: torch.Tensor
    next_observations: ObsBatch
    dones: torch.Tensor
    rewards: torch.Tensor


class DrawTriangleReplayBuffer:
    def __init__(
        self,
        buffer_size: int,
        qpos_dim: int,
        image_shape: tuple[int, int, int, int],
        action_dim: int,
        device: torch.device,
    ):
        self.buffer_size = int(buffer_size)
        self.device = device
        self.pos = 0
        self.full = False

        self.qpos = np.zeros((buffer_size, qpos_dim), dtype=np.float32)
        self.next_qpos = np.zeros((buffer_size, qpos_dim), dtype=np.float32)
        self.image = np.zeros((buffer_size, *image_shape), dtype=np.uint8)
        self.next_image = np.zeros((buffer_size, *image_shape), dtype=np.uint8)
        self.actions = np.zeros((buffer_size, action_dim), dtype=np.float32)
        self.rewards = np.zeros((buffer_size, 1), dtype=np.float32)
        self.dones = np.zeros((buffer_size, 1), dtype=np.float32)

    def add(
        self,
        obs: dict[str, np.ndarray],
        next_obs: dict[str, np.ndarray],
        action: np.ndarray,
        reward: float,
        done: bool,
    ) -> None:
        self.qpos[self.pos] = obs["qpos"]
        self.image[self.pos] = obs["image"]
        self.next_qpos[self.pos] = next_obs["qpos"]
        self.next_image[self.pos] = next_obs["image"]
        self.actions[self.pos] = action.reshape(-1)
        self.rewards[self.pos] = reward
        self.dones[self.pos] = float(done)

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            self.pos = 0

    def size(self) -> int:
        return self.buffer_size if self.full else self.pos

    def sample(self, batch_size: int) -> ReplayBatch:
        upper_bound = self.size()
        batch_inds = np.random.randint(0, upper_bound, size=batch_size)

        obs = ObsBatch(
            qpos=torch.as_tensor(self.qpos[batch_inds], device=self.device),
            image=torch.as_tensor(self.image[batch_inds], device=self.device).float() / 255.0,
        )
        next_obs = ObsBatch(
            qpos=torch.as_tensor(self.next_qpos[batch_inds], device=self.device),
            image=torch.as_tensor(self.next_image[batch_inds], device=self.device).float() / 255.0,
        )
        return ReplayBatch(
            observations=obs,
            actions=torch.as_tensor(self.actions[batch_inds], device=self.device),
            next_observations=next_obs,
            dones=torch.as_tensor(self.dones[batch_inds], device=self.device),
            rewards=torch.as_tensor(self.rewards[batch_inds], device=self.device),
        )


class SACACTActor(nn.Module):
    def __init__(
        self,
        act_policy: nn.Module,
        replan_interval: int,
        action_dim: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        init_log_std: float,
        average_chunk_log_prob: bool,
    ):
        super().__init__()
        self.act_policy = act_policy
        self.replan_interval = replan_interval
        self.single_action_dim = action_dim
        self.macro_action_dim = replan_interval * action_dim
        self.average_chunk_log_prob = average_chunk_log_prob
        self.log_std = nn.Parameter(torch.full((self.macro_action_dim,), float(init_log_std)))
        action_low = torch.as_tensor(action_low.reshape(-1), dtype=torch.float32)
        action_high = torch.as_tensor(action_high.reshape(-1), dtype=torch.float32)
        self.register_buffer("action_scale", (action_high - action_low) / 2.0)
        self.register_buffer("action_bias", (action_high + action_low) / 2.0)

    def forward(self, obs: ObsBatch) -> torch.Tensor:
        chunk = self.act_policy(obs.qpos, obs.image)
        chunk = chunk[:, : self.replan_interval]
        mean = chunk.reshape(chunk.shape[0], -1)
        low = self.action_bias - self.action_scale
        high = self.action_bias + self.action_scale
        return torch.max(torch.min(mean, high), low)

    def get_action(self, obs: ObsBatch, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean_action = self.forward(obs)
        mean_unit = ((mean_action - self.action_bias) / self.action_scale).clamp(-1 + 1e-6, 1 - 1e-6)
        pre_tanh_mean = torch.atanh(mean_unit)
        log_std = self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).expand_as(pre_tanh_mean)
        std = log_std.exp()
        dist = Normal(pre_tanh_mean, std)

        if deterministic:
            pre_tanh_action = pre_tanh_mean
            log_prob = torch.zeros((pre_tanh_mean.shape[0], 1), device=pre_tanh_mean.device)
        else:
            pre_tanh_action = dist.rsample()
            action_unit = torch.tanh(pre_tanh_action)
            log_prob = dist.log_prob(pre_tanh_action)
            log_prob -= torch.log(self.action_scale * (1 - action_unit.pow(2)) + 1e-6)
            # Keep the entropy term on a per-internal-step scale; summing a whole chunk dominates sparse rewards.
            log_prob = log_prob.reshape(-1, self.replan_interval, self.single_action_dim).sum(dim=2)
            if self.average_chunk_log_prob:
                log_prob = log_prob.mean(dim=1, keepdim=True)
            else:
                log_prob = log_prob.sum(dim=1, keepdim=True)

        action = torch.tanh(pre_tanh_action) * self.action_scale + self.action_bias
        mean = torch.tanh(pre_tanh_mean) * self.action_scale + self.action_bias
        return action, log_prob, mean


class SoftQNetwork(nn.Module):
    def __init__(self, act_backbone: nn.Module, qpos_dim: int, action_dim: int, num_cameras: int):
        super().__init__()
        self.backbones = nn.ModuleList([copy.deepcopy(act_backbone) for _ in range(num_cameras)])
        backbone_channels = int(act_backbone.num_channels)
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1))
        self.image_down_proj = nn.Sequential(
            nn.Conv2d(backbone_channels * num_cameras, 256, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.net = nn.Sequential(
            nn.Linear(256 * 4 * 4 + qpos_dim + action_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1),
        )

    def forward(self, obs: ObsBatch, action: torch.Tensor) -> torch.Tensor:
        image = (obs.image - self.image_mean) / self.image_std
        camera_features = []
        for cam_id, backbone in enumerate(self.backbones):
            features, _ = backbone(image[:, cam_id])
            camera_features.append(features[0])
        image_features = self.image_down_proj(torch.cat(camera_features, dim=1))
        x = torch.cat([image_features, obs.qpos, action], dim=1)
        return self.net(x)


def scalar(value: Any) -> float:
    return float(np.asarray(to_numpy(value)).reshape(-1)[0])


def flag_bool(value: Any) -> bool:
    return bool(np.asarray(to_numpy(value)).reshape(-1)[0])


def get_obs_np(obs: dict[str, Any], camera_names: list[str], stats: dict[str, Any]) -> dict[str, np.ndarray]:
    qpos = get_joint_qpos(obs, len(stats["qpos_mean"]))
    qpos_tensor = preprocess_qpos(qpos, stats)
    image_tensor = get_image_tensor(obs, camera_names)

    image = image_tensor.squeeze(0).numpy()
    image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    return {
        "qpos": qpos_tensor.squeeze(0).numpy().astype(np.float32),
        "image": image,
    }


def obs_to_batch(obs: dict[str, np.ndarray], device: torch.device) -> ObsBatch:
    qpos = torch.as_tensor(obs["qpos"], device=device).float().unsqueeze(0)
    image = torch.as_tensor(obs["image"], device=device).float().unsqueeze(0) / 255.0
    return ObsBatch(qpos=qpos, image=image)


def deterministic_act_action_from_raw_obs(
    obs: dict[str, Any],
    actor: SACACTActor,
    stats: dict[str, Any],
    camera_names: list[str],
    device: torch.device,
) -> np.ndarray:
    qpos = get_joint_qpos(obs, len(stats["qpos_mean"]))
    qpos_tensor = preprocess_qpos(qpos, stats).to(device)
    image_tensor = get_image_tensor(obs, camera_names).to(device)
    chunk = actor.act_policy(qpos_tensor, image_tensor).squeeze(0)
    return chunk[: actor.replan_interval].detach().cpu().numpy()


def normalized_action_bounds(env: gym.Env, stats: dict[str, Any], replan_interval: int) -> tuple[np.ndarray, np.ndarray]:
    low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    action_mean = np.asarray(stats["action_mean"], dtype=np.float32).reshape(-1)
    action_std = np.asarray(stats["action_std"], dtype=np.float32).reshape(-1)
    action_std = np.maximum(action_std, 1e-6)

    low = (low[: action_mean.size] - action_mean) / action_std
    high = (high[: action_mean.size] - action_mean) / action_std
    return np.tile(low, replan_interval).astype(np.float32), np.tile(high, replan_interval).astype(np.float32)


def sample_random_normalized_action(
    action_low: np.ndarray,
    action_high: np.ndarray,
    action_shape: tuple[int, int],
) -> np.ndarray:
    action = np.random.uniform(action_low, action_high).astype(np.float32)
    return action.reshape(action_shape)


def make_draw_triangle_env(args: Args) -> gym.Env:
    import mani_skill.envs  # noqa: F401

    camera_names = parse_camera_names(args.camera_names)
    render_mode = None if args.render_mode == "none" else args.render_mode
    env_kwargs = draw_triangle_env_kwargs_for_cameras(
        camera_names,
        width=args.camera_width,
        height=args.camera_height,
        shader_pack=args.shader,
    )
    env_id = draw_triangle_env_id_for_cameras(camera_names) if args.env_id == "DrawTriangle-v1" else args.env_id
    return gym.make(
        env_id,
        obs_mode="rgb",
        control_mode="pd_joint_pos",
        render_mode=render_mode,
        robot_uids="panda_stick",
        num_envs=1,
        sim_backend=args.sim_backend,
        render_backend=args.render_backend,
        **env_kwargs,
    )


def macro_step(
    env: gym.Env,
    action_flat: np.ndarray,
    stats: dict[str, Any],
    replan_interval: int,
    internal_step_count: int,
    max_episode_steps: int,
) -> tuple[dict[str, Any], float, bool, bool, bool, int]:
    action_dim = len(stats["action_mean"])
    chunk = action_flat.reshape(replan_interval, action_dim)
    total_reward = 0.0
    success = False
    obs = None
    episode_done = False
    terminal = False

    for action_norm in chunk:
        act_action = postprocess_action(action_norm, stats)
        env_action = action_to_env_action(act_action, env)
        obs, reward, terminated, truncated, info = env.step(env_action)

        total_reward += scalar(reward)
        internal_step_count += 1
        success = success or info_success(info)
        terminal = terminal or flag_bool(terminated)
        episode_done = terminal or flag_bool(truncated) or internal_step_count >= max_episode_steps
        if episode_done:
            break

    if obs is None:
        raise RuntimeError("macro_step executed no internal steps")
    return obs, total_reward, episode_done, terminal, success, internal_step_count


def save_actor(actor: SACACTActor, output_dir: Path, global_step: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"sac_act_actor_step_{global_step}.pt"
    torch.save(actor.state_dict(), path)
    print(f"Saved actor checkpoint to {path}")


def main(args: Args) -> None:
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    output_dir = Path(args.output_dir or Path(args.ckpt_dir) / "sac_finetune")

    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            save_code=True,
        )

    writer = SummaryWriter(str(output_dir / "runs" / run_name))
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % "\n".join([f"|{key}|{value}|" for key, value in vars(args).items()]),
    )

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    camera_names = parse_camera_names(args.camera_names)

    act_policy, stats, chunk_size = load_act(args.ckpt_dir, args.ckpt_name, camera_names, device)
    if args.replan_interval > chunk_size:
        raise ValueError(f"--replan-interval ({args.replan_interval}) must be <= checkpoint chunk_size ({chunk_size})")
    # Keep ACT dropout disabled. eval() does not freeze gradients; actor_optimizer
    # still fine-tunes ACT parameters during SAC actor updates.
    act_policy.eval()

    env = make_draw_triangle_env(args)
    if args.seed is not None:
        env.action_space.seed(args.seed)
    print("Action space:", env.action_space)
    print("Control mode:", env.unwrapped.control_mode)

    if args.eval_only:
        eval_args = SimpleNamespace(
            seed=args.seed,
            replan_interval=args.replan_interval,
            max_steps=args.max_episode_steps,
            render_mode=args.render_mode,
            save_video=False,
            video_dir=None,
            video_fps=20,
            ckpt_dir=args.ckpt_dir,
        )
        success_count = 0
        for episode_id in range(args.num_eval_episodes):
            success = run_act_episode(env, act_policy, stats, camera_names, eval_args, device, episode_id)
            success_count += int(success)
            total = episode_id + 1
            print(
                f"Eval episode {episode_id}: success={success} | "
                f"success_rate={success_count / total:.3f} ({success_count}/{total})"
            )
        env.close()
        writer.close()
        return

    obs_raw, _ = env.reset(seed=args.seed, options=dict(reconfigure=True))
    obs = get_obs_np(obs_raw, camera_names, stats)
    qpos_dim = obs["qpos"].shape[0]
    image_shape = obs["image"].shape
    single_action_dim = len(stats["action_mean"])
    macro_action_dim = args.replan_interval * single_action_dim
    action_low, action_high = normalized_action_bounds(env, stats, args.replan_interval)

    actor = SACACTActor(
        act_policy=act_policy,
        replan_interval=args.replan_interval,
        action_dim=single_action_dim,
        action_low=action_low,
        action_high=action_high,
        init_log_std=args.init_log_std,
        average_chunk_log_prob=args.average_chunk_log_prob,
    ).to(device)
    act_backbone = actor.act_policy.model.backbones[0]
    qf1 = SoftQNetwork(act_backbone, qpos_dim, macro_action_dim, len(camera_names)).to(device)
    qf2 = SoftQNetwork(act_backbone, qpos_dim, macro_action_dim, len(camera_names)).to(device)
    qf1_target = SoftQNetwork(act_backbone, qpos_dim, macro_action_dim, len(camera_names)).to(device)
    qf2_target = SoftQNetwork(act_backbone, qpos_dim, macro_action_dim, len(camera_names)).to(device)
    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())

    q_optimizer = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=args.q_lr)
    actor_optimizer = optim.Adam(actor.parameters(), lr=args.policy_lr)

    if args.autotune:
        if args.alpha <= 0:
            raise ValueError(f"--alpha must be positive when --autotune is enabled, got {args.alpha}")
        if args.target_entropy is None:
            entropy_dim = single_action_dim if args.average_chunk_log_prob else macro_action_dim
            target_entropy = -float(entropy_dim)
        else:
            target_entropy = float(args.target_entropy)
        log_alpha = torch.tensor([np.log(args.alpha)], dtype=torch.float32, requires_grad=True, device=device)
        alpha = log_alpha.exp().item()
        a_optimizer = optim.Adam([log_alpha], lr=args.q_lr)
    else:
        target_entropy = None
        log_alpha = None
        alpha = args.alpha
        a_optimizer = None

    print(
        f"Entropy setup: alpha={alpha:.4g}, target_entropy={target_entropy}, "
        f"average_chunk_log_prob={args.average_chunk_log_prob}"
    )

    rb = DrawTriangleReplayBuffer(
        args.buffer_size,
        qpos_dim=qpos_dim,
        image_shape=image_shape,
        action_dim=macro_action_dim,
        device=device,
    )

    start_time = time.time()
    episode_id = 0
    episode_return = 0.0
    episode_macro_len = 0
    episode_internal_len = 0
    episode_success = False
    success_count = 0
    actor_loss = torch.tensor(0.0, device=device)
    alpha_loss = torch.tensor(0.0, device=device)

    for global_step in range(args.total_timesteps):
        if global_step < args.learning_starts and args.random_actions_before_learning:
            action = sample_random_normalized_action(
                action_low,
                action_high,
                (args.replan_interval, single_action_dim),
            )
        else:
            deterministic_action = args.policy_lr == 0.0 or global_step < args.learning_starts
            if deterministic_action:
                with torch.inference_mode():
                    action = deterministic_act_action_from_raw_obs(obs_raw, actor, stats, camera_names, device)
            else:
                with torch.no_grad():
                    action_tensor, _, _ = actor.get_action(obs_to_batch(obs, device))
                action = action_tensor.squeeze(0).cpu().numpy().reshape(args.replan_interval, single_action_dim)

        next_obs_raw, reward, done, terminal, success, episode_internal_len = macro_step(
            env,
            action.reshape(-1),
            stats,
            args.replan_interval,
            episode_internal_len,
            args.max_episode_steps,
        )
        next_obs = get_obs_np(next_obs_raw, camera_names, stats)
        replay_done = terminal or (done and not args.bootstrap_on_timeout)
        rb.add(obs, next_obs, action.reshape(-1), reward, replay_done)

        episode_return += reward
        episode_macro_len += 1
        episode_success = episode_success or success
        obs_raw = next_obs_raw
        obs = next_obs

        if done:
            success_count += int(episode_success)
            total_episodes = episode_id + 1
            success_rate = success_count / total_episodes
            print(
                f"global_step={global_step}, episode={episode_id}, "
                f"return={episode_return:.3f}, macro_len={episode_macro_len}, "
                f"internal_len={episode_internal_len}, success={episode_success}, "
                f"success_rate={success_rate:.3f} ({success_count}/{total_episodes})"
            )
            writer.add_scalar("charts/episodic_return", episode_return, global_step)
            writer.add_scalar("charts/episodic_macro_length", episode_macro_len, global_step)
            writer.add_scalar("charts/episodic_internal_length", episode_internal_len, global_step)
            writer.add_scalar("charts/success", float(episode_success), global_step)
            writer.add_scalar("charts/success_rate", success_rate, global_step)

            episode_id += 1
            episode_return = 0.0
            episode_macro_len = 0
            episode_internal_len = 0
            episode_success = False
            seed = None if args.seed is None else args.seed + episode_id
            obs_raw, _ = env.reset(seed=seed, options=dict(reconfigure=True))
            obs = get_obs_np(obs_raw, camera_names, stats)

        if global_step > args.learning_starts and rb.size() >= args.batch_size:
            data = rb.sample(args.batch_size)
            with torch.no_grad():
                next_state_actions, next_state_log_pi, _ = actor.get_action(data.next_observations)
                qf1_next_target = qf1_target(data.next_observations, next_state_actions)
                qf2_next_target = qf2_target(data.next_observations, next_state_actions)
                min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - alpha * next_state_log_pi
                next_q_value = data.rewards + (1 - data.dones) * args.gamma * min_qf_next_target

            qf1_a_values = qf1(data.observations, data.actions)
            qf2_a_values = qf2(data.observations, data.actions)
            qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
            qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
            qf_loss = qf1_loss + qf2_loss

            q_optimizer.zero_grad()
            qf_loss.backward()
            q_optimizer.step()

            if global_step % args.policy_frequency == 0:
                for _ in range(args.policy_frequency):
                    pi, log_pi, _ = actor.get_action(data.observations)
                    qf1_pi = qf1(data.observations, pi)
                    qf2_pi = qf2(data.observations, pi)
                    min_qf_pi = torch.min(qf1_pi, qf2_pi)
                    actor_loss = ((alpha * log_pi) - min_qf_pi).mean()

                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    actor_optimizer.step()

                    if args.autotune:
                        with torch.no_grad():
                            _, log_pi, _ = actor.get_action(data.observations)
                        alpha_loss = (-log_alpha.exp() * (log_pi + target_entropy)).mean()

                        a_optimizer.zero_grad()
                        alpha_loss.backward()
                        a_optimizer.step()
                        alpha = log_alpha.exp().item()

            if global_step % args.target_network_frequency == 0:
                for param, target_param in zip(qf1.parameters(), qf1_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)
                for param, target_param in zip(qf2.parameters(), qf2_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

            if global_step % 100 == 0:
                writer.add_scalar("losses/qf1_values", qf1_a_values.mean().item(), global_step)
                writer.add_scalar("losses/qf2_values", qf2_a_values.mean().item(), global_step)
                writer.add_scalar("losses/qf1_loss", qf1_loss.item(), global_step)
                writer.add_scalar("losses/qf2_loss", qf2_loss.item(), global_step)
                writer.add_scalar("losses/qf_loss", qf_loss.item() / 2.0, global_step)
                writer.add_scalar("losses/actor_loss", actor_loss.item(), global_step)
                writer.add_scalar("losses/actor_log_std_mean", actor.log_std.mean().item(), global_step)
                writer.add_scalar("losses/log_pi", log_pi.mean().item(), global_step)
                writer.add_scalar("losses/alpha", alpha, global_step)
                sps = int((global_step + 1) / (time.time() - start_time))
                print("SPS:", sps)
                writer.add_scalar("charts/SPS", sps, global_step)
                if args.autotune:
                    writer.add_scalar("losses/alpha_loss", alpha_loss.item(), global_step)

        if args.save_interval > 0 and global_step > 0 and global_step % args.save_interval == 0:
            save_actor(actor, output_dir, global_step)

    save_actor(actor, output_dir, args.total_timesteps)
    env.close()
    writer.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
