"""
PPO fine-tuning for discrete ACT on ManiSkill DrawTriangle-v1.

One PPO step is a macro step: ACT samples a normalized action chunk with shape
``(replan_interval, action_dim)`` and the environment executes it as multiple
low-level ``env.step`` calls. Discrete ACT keeps policy ratios at the finest
``(chunk, action_dim)`` granularity.

Example:
    CUDA_VISIBLE_DEVICES=2 python rl/ppo_draw_triangle_discrete_replay.py \
        --ckpt-dir /media/shugen/LcxDisk/checkpoint/draw_triangle_discrete \
        --ckpt-name policy_best.ckpt \
        --total-timesteps 100000 \
        --replay-warmup-steps 512 \
        --train-steps-per-cycle 128 \
        --collect-steps-per-cycle 16 \
        --train-batch-size 32 \
        --replay-buffer-size 4096 \
        --learning-rate 1e-6
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import deque
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any, NamedTuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter


REPO_ROOT = Path(__file__).resolve().parents[1]
RL_DIR = Path(__file__).resolve().parent
for path in (REPO_ROOT, RL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from actor_critic_discrete import (  # noqa: E402
    ACTDiscreteActorCriticPolicy,
    action_to_env_action,
    get_render_frame,
    get_image_tensor,
    get_joint_qpos,
    info_success,
    load_act_discrete,
    make_env,
    parse_camera_names,
    postprocess_action,
    preprocess_qpos,
    save_mp4,
    to_numpy,
)
from dense_draw_triangle_reward import (  # noqa: E402
    DenseDrawTriangleRewardConfig,
    DenseDrawTriangleRewardWrapper,
    parse_qpos,
)
from rl.draw_triangle_cameras import DEFAULT_CAMERA_HEIGHT, DEFAULT_CAMERA_WIDTH  # noqa: E402


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int | None = 1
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
    ckpt_dir: str = "/media/shugen/LcxDisk/checkpoint/draw_triangle_discrete"
    """directory containing discrete ACT checkpoint and dataset_stats.pkl"""
    ckpt_name: str = "policy_best.ckpt"
    """ACT checkpoint filename inside --ckpt-dir"""
    camera_names: str = "base_camera"
    """comma-separated cameras used by ACT"""
    replan_interval: int = 30
    """number of internal env steps per PPO macro step"""
    max_episode_steps: int = 300
    """maximum internal env steps per episode"""
    render_mode: str = "rgb_array"
    """ManiSkill render mode; use none for headless training when possible"""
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
    num_action_bins: int | None = None
    """override number of discrete bins; defaults to checkpoint metadata"""
    action_bin_min: float | None = None
    """override minimum normalized action bin center"""
    action_bin_max: float | None = None
    """override maximum normalized action bin center"""

    # Dense visual reward arguments
    use_dense_visual_reward: bool = True
    """replace ManiSkill sparse reward with image-mask dense reward"""
    visual_reward_camera: str = "base_camera"
    """camera used when --no-use-render-reward is selected"""
    use_render_reward: bool = True
    """use env.render() images for dense reward instead of obs sensor images"""
    target_capture_qpos: str = "0.0,-0.8,0.0,-2.2,0.0,1.6,0.8"
    """comma-separated qpos used to move robot away while capturing target mask"""
    canvas_min: int = 180
    """minimum RGB channel value for detecting white paper pixels"""
    canvas_dilate_px: int = 0
    """optional dilation radius for paper mask"""
    black_thresh: int = 80
    """maximum RGB channel value for detecting black target pixels"""
    red_min: int = 120
    """minimum red channel value for detecting red paint pixels"""
    red_margin: int = 40
    """required red-channel margin over max(green, blue) for paint pixels"""
    target_tolerance_px: int = 3
    """pixel radius around target mask that does not count as overflow"""
    overflow_coef: float = 0.3
    """coefficient for overflow penalty in dense visual score"""

    # PPO arguments. Timesteps are macro steps, not raw ManiSkill env steps.
    total_timesteps: int = 100000
    """total PPO macro steps"""
    learning_rate: float = 1e-5
    """the learning rate of the optimizer"""
    num_envs: int = 1
    """kept for CleanRL-style logging; only num_envs=1 is supported"""
    replay_buffer_size: int = 4096
    """maximum number of macro transitions in the FIFO replay buffer"""
    replay_warmup_steps: int = 512
    """number of macro transitions collected before optimizer updates start"""
    train_batch_size: int = 128
    """number of randomly sampled replay transitions per optimizer step"""
    train_steps_per_cycle: int = 32
    """number of replay optimizer steps attempted before collecting fresh data"""
    collect_steps_per_cycle: int = 16
    """number of fresh macro transitions collected after each training cycle"""
    anneal_lr: bool = True
    """toggle learning rate annealing"""
    gamma: float = 0.99
    """discount factor per macro step"""
    gae_lambda: float = 0.95
    """lambda for generalized advantage estimation"""
    norm_adv: bool = True
    """toggle advantage normalization"""
    clip_coef: float = 0.2
    """PPO clipping coefficient"""
    clip_vloss: bool = True
    """toggle clipped value loss"""
    ent_coef: float = 0.0
    """entropy coefficient"""
    vf_coef: float = 0.5
    """value loss coefficient"""
    max_grad_norm: float = 0.5
    """maximum gradient norm"""
    target_kl: float | None = None
    """skip stale replay batches whose pre-update KL is above this threshold"""

    # Logging / checkpointing
    save_model: bool = False
    """whether to save model into the run folder at the end"""
    output_dir: str | None = None
    """directory for tensorboard logs and PPO actor-critic checkpoints"""
    train_video: bool = True
    """record randomly selected training episodes for inspection"""
    train_video_interval_episodes: int = 100
    """record every N episodes, starting from the first episode"""
    train_video_dir: str | None = None
    """directory for training videos; defaults to output_dir/train_videos/run_name"""
    train_video_fps: int = 20
    """FPS for saved training videos"""
    success_rate_window_size: int = 100
    """episode window size for charts/window_success_rate"""

def scalar(value: Any) -> float:
    return float(np.asarray(to_numpy(value)).reshape(-1)[0])


def flag_bool(value: Any) -> bool:
    return bool(np.asarray(to_numpy(value)).reshape(-1)[0])


def obs_to_tensors(
    obs: dict[str, Any],
    camera_names: list[str],
    stats: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    qpos = get_joint_qpos(obs, len(stats["qpos_mean"]))
    qpos_tensor = preprocess_qpos(qpos, stats).squeeze(0).to(device)
    image_tensor = get_image_tensor(obs, camera_names).squeeze(0).to(device)
    return qpos_tensor, image_tensor


def evaluate_action_elements(
    agent: ACTDiscreteActorCriticPolicy,
    qpos: torch.Tensor,
    image: torch.Tensor,
    action: torch.Tensor | None,
    action_horizon: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return agent.get_action_and_value(
        qpos,
        image,
        action=action,
        action_horizon=action_horizon,
    )


def macro_step(
    env: gym.Env,
    action_chunk: np.ndarray,
    stats: dict[str, Any],
    internal_step_count: int,
    max_episode_steps: int,
    video_frames: list[np.ndarray] | None = None,
) -> tuple[dict[str, Any], float, bool, bool, bool, int]:
    total_reward = 0.0
    success = False
    terminal = False
    done = False
    next_obs = None

    for action_norm in action_chunk:
        act_action = postprocess_action(action_norm, stats)
        env_action = action_to_env_action(act_action, env)
        next_obs, reward, terminated, truncated, info = env.step(env_action)
        if video_frames is not None:
            if hasattr(env, "get_debug_frame"):
                video_frames.append(env.get_debug_frame(next_obs))
            else:
                video_frames.append(get_render_frame(env))

        total_reward += scalar(reward)
        internal_step_count += 1
        success = success or info_success(info)
        terminal = terminal or flag_bool(terminated)
        timeout = flag_bool(truncated) or internal_step_count >= max_episode_steps
        done = terminal or timeout or success
        if done:
            break

    if next_obs is None:
        raise RuntimeError("macro_step executed no internal env steps")
    return next_obs, total_reward, done, terminal, success, internal_step_count


def make_draw_triangle_env_args(args: Args) -> Any:
    class EnvArgs:
        pass

    env_args = EnvArgs()
    env_args.render_mode = args.render_mode
    env_args.save_video = False
    env_args.camera_names = args.camera_names
    env_args.camera_width = args.camera_width
    env_args.camera_height = args.camera_height
    env_args.shader = args.shader
    env_args.sim_backend = args.sim_backend
    env_args.render_backend = args.render_backend
    return env_args


def maybe_wrap_dense_visual_reward(env: gym.Env, args: Args) -> gym.Env:
    if not args.use_dense_visual_reward:
        return env
    return DenseDrawTriangleRewardWrapper(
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
        ),
    )


def visual_reward_metrics(env: gym.Env) -> dict[str, float] | None:
    metrics = getattr(env, "last_metrics", None)
    if not metrics:
        return None
    return metrics


class ReplayBatch(NamedTuple):
    qpos: torch.Tensor
    images: torch.Tensor
    actions: torch.Tensor
    old_logprobs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    old_values: torch.Tensor


class DrawTrianglePPOReplayBuffer:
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


def main(args: Args) -> None:
    if args.num_envs != 1:
        raise ValueError("ppo_draw_triangle_discrete_replay.py supports only --num-envs 1")
    if args.replay_buffer_size < args.train_batch_size:
        raise ValueError("--replay-buffer-size must be >= --train-batch-size")
    if args.replay_warmup_steps < args.train_batch_size:
        raise ValueError("--replay-warmup-steps must be >= --train-batch-size")
    if args.train_steps_per_cycle <= 0:
        raise ValueError("--train-steps-per-cycle must be positive")
    if args.collect_steps_per_cycle <= 0:
        raise ValueError("--collect-steps-per-cycle must be positive")
    if args.total_timesteps <= args.replay_warmup_steps:
        raise ValueError("--total-timesteps must be > --replay-warmup-steps")
    if args.train_video_interval_episodes <= 0:
        raise ValueError("--train-video-interval-episodes must be positive")
    if args.success_rate_window_size <= 0:
        raise ValueError("--success-rate-window-size must be positive")

    estimated_optimizer_steps = ceil(
        (args.total_timesteps - args.replay_warmup_steps) / args.collect_steps_per_cycle
    ) * args.train_steps_per_cycle

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    output_dir = Path(args.output_dir or "/data/lcx_workspace/outputs/rl/draw_triangle_discrete/ppo_finetune_discrete_replay")
    run_dir = output_dir / "runs" / run_name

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

    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "args.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)

    writer = SummaryWriter(str(run_dir))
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

    agent, stats, chunk_size = load_act_discrete(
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
    agent.eval()

    if args.use_dense_visual_reward and args.use_render_reward and args.render_mode == "none":
        args.render_mode = "rgb_array"
    if args.train_video and args.render_mode == "none":
        args.render_mode = "rgb_array"
    env = make_env(make_draw_triangle_env_args(args))
    env = maybe_wrap_dense_visual_reward(env, args)
    if args.seed is not None:
        env.action_space.seed(args.seed)
    print("Action space:", env.action_space)
    print("Control mode:", env.unwrapped.control_mode)

    obs_raw, _ = env.reset(seed=args.seed, options=dict(reconfigure=True))
    next_qpos, next_image = obs_to_tensors(obs_raw, camera_names, stats, device)
    qpos_dim = next_qpos.shape[0]
    image_shape = tuple(next_image.shape)
    action_dim = len(stats["action_mean"])

    replay_buffer = DrawTrianglePPOReplayBuffer(
        args.replay_buffer_size,
        qpos_dim=qpos_dim,
        image_shape=image_shape,
        replan_interval=args.replan_interval,
        action_dim=action_dim,
        device=device,
    )

    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    global_step = 0
    start_time = time.time()
    next_done = torch.zeros((), device=device)
    episode_id = 0
    episode_return = 0.0
    episode_macro_len = 0
    episode_internal_len = 0
    episode_success = False
    success_count = 0
    success_window: deque[int] = deque(maxlen=args.success_rate_window_size)
    optimizer_step = 0
    latest_episodic_return: float | None = None
    latest_success: float | None = None
    latest_success_rate: float | None = None
    latest_window_success_rate: float | None = None
    latest_episodic_macro_length: int | None = None
    latest_episodic_internal_length: int | None = None
    latest_episode_count = 0
    train_video_dir = Path(args.train_video_dir) if args.train_video_dir else output_dir / "train_videos" / run_name

    def should_record_episode(current_episode_id: int) -> bool:
        return args.train_video and current_episode_id % args.train_video_interval_episodes == 0

    episode_video_frames: list[np.ndarray] | None = [] if should_record_episode(episode_id) else None

    pg_loss = torch.tensor(0.0, device=device)
    v_loss = torch.tensor(0.0, device=device)
    entropy_loss = torch.tensor(0.0, device=device)
    old_approx_kl = torch.tensor(0.0, device=device)
    approx_kl = torch.tensor(0.0, device=device)

    def collect_rollout(num_steps: int) -> int:
        nonlocal global_step
        nonlocal obs_raw, next_qpos, next_image, next_done
        nonlocal episode_id, episode_return, episode_macro_len, episode_internal_len, episode_success
        nonlocal success_count, episode_video_frames
        nonlocal latest_episodic_return, latest_success, latest_success_rate, latest_window_success_rate
        nonlocal latest_episodic_macro_length, latest_episodic_internal_length
        nonlocal latest_episode_count

        rollout_qpos = []
        rollout_images = []
        rollout_actions = []
        rollout_logprobs = []
        rollout_rewards = []
        rollout_dones = []
        rollout_values = []

        for step in range(num_steps):
            global_step += 1
            rollout_qpos.append(next_qpos.clone())
            rollout_images.append(next_image.clone())
            rollout_dones.append(next_done.clone())

            with torch.no_grad():
                action, logprob_elem, _, value = evaluate_action_elements(
                    agent,
                    next_qpos.unsqueeze(0),
                    next_image.unsqueeze(0),
                    action=None,
                    action_horizon=args.replan_interval,
                )
                rollout_values.append(value.flatten()[0])
            rollout_actions.append(action.squeeze(0).clone())
            rollout_logprobs.append(logprob_elem.squeeze(0).clone())

            if global_step == 1:
                assert rollout_actions[-1].shape == (args.replan_interval, action_dim)
                assert rollout_logprobs[-1].shape == (args.replan_interval, action_dim)

            next_obs_raw, reward, done, terminal, success, episode_internal_len = macro_step(
                env,
                rollout_actions[-1].detach().cpu().numpy(),
                stats,
                episode_internal_len,
                args.max_episode_steps,
                video_frames=episode_video_frames,
            )
            rollout_rewards.append(float(reward))
            next_done = torch.tensor(float(done), device=device)
            metrics = visual_reward_metrics(env)
            if metrics is not None:
                writer.add_scalar("charts/visual_reward", metrics["reward"], global_step)
                writer.add_scalar("charts/coverage", metrics["coverage"], global_step)
                writer.add_scalar("charts/overflow", metrics["overflow"], global_step)
                writer.add_scalar("charts/overflow_paint_ratio", metrics["overflow_paint_ratio"], global_step)
                writer.add_scalar("charts/visual_score", metrics["score"], global_step)

            episode_return += reward
            episode_macro_len += 1
            episode_success = episode_success or success

            if done:
                success_count += int(episode_success)
                success_window.append(int(episode_success))
                total_episodes = episode_id + 1
                success_rate = success_count / total_episodes
                window_success_rate = sum(success_window) / len(success_window)
                latest_episodic_return = episode_return
                latest_success = float(episode_success)
                latest_success_rate = success_rate
                latest_window_success_rate = window_success_rate
                latest_episodic_macro_length = episode_macro_len
                latest_episodic_internal_length = episode_internal_len
                latest_episode_count = total_episodes
                print(
                    f"global_step={global_step}, episode={episode_id}, "
                    f"return={episode_return:.3f}, macro_len={episode_macro_len}, "
                    f"internal_len={episode_internal_len}, terminal={terminal}, "
                    f"success={episode_success}, success_rate={success_rate:.3f} "
                    f"({success_count}/{total_episodes}), "
                    f"window_success_rate={window_success_rate:.3f} "
                    f"({sum(success_window)}/{len(success_window)})"
                )
                writer.add_scalar("charts/episodic_return", episode_return, global_step)
                writer.add_scalar("charts/episodic_macro_length", episode_macro_len, global_step)
                writer.add_scalar("charts/episodic_internal_length", episode_internal_len, global_step)
                writer.add_scalar("charts/success", float(episode_success), global_step)
                writer.add_scalar("charts/success_rate", success_rate, global_step)
                writer.add_scalar("charts/window_success_rate", window_success_rate, global_step)
                writer.add_scalar("charts/episode_count", total_episodes, global_step)

                if episode_video_frames is not None:
                    video_path = train_video_dir / f"episode_{episode_id:06d}_step_{global_step}.mp4"
                    save_mp4(episode_video_frames, video_path, args.train_video_fps)
                    writer.add_text("charts/train_video", str(video_path), global_step)

                episode_id += 1
                episode_return = 0.0
                episode_macro_len = 0
                episode_internal_len = 0
                episode_success = False
                episode_video_frames = [] if should_record_episode(episode_id) else None
                seed = None if args.seed is None else args.seed + episode_id
                obs_raw, _ = env.reset(seed=seed, options=dict(reconfigure=True))
            else:
                obs_raw = next_obs_raw

            next_qpos, next_image = obs_to_tensors(obs_raw, camera_names, stats, device)

        with torch.no_grad():
            next_value = agent.get_value(next_qpos.unsqueeze(0), next_image.unsqueeze(0)).reshape(-1)[0]

        rollout_qpos_t = torch.stack(rollout_qpos)
        rollout_images_t = torch.stack(rollout_images)
        rollout_actions_t = torch.stack(rollout_actions)
        rollout_logprobs_t = torch.stack(rollout_logprobs)
        rollout_rewards_t = torch.tensor(rollout_rewards, device=device, dtype=torch.float32)
        rollout_dones_t = torch.stack(rollout_dones)
        rollout_values_t = torch.stack(rollout_values)
        advantages = torch.zeros_like(rollout_rewards_t)
        lastgaelam = torch.zeros((), device=device)
        for t in reversed(range(num_steps)):
            if t == num_steps - 1:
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
        writer.add_scalar("charts/replay_buffer_size", replay_buffer.size(), global_step)
        return num_steps

    print(f"warming up replay buffer with {args.replay_warmup_steps} macro steps")
    collect_rollout(args.replay_warmup_steps)

    def train_replay_batch(cycle: int, cycle_train_step: int) -> bool:
        nonlocal optimizer_step

        if args.anneal_lr:
            frac = 1.0 - optimizer_step / max(estimated_optimizer_steps, 1)
            optimizer.param_groups[0]["lr"] = max(frac, 0.0) * args.learning_rate

        data = replay_buffer.sample(args.train_batch_size)
        _, newlogprob_elem, entropy_elem, newvalue = evaluate_action_elements(
            agent,
            data.qpos,
            data.images,
            action=data.actions,
            action_horizon=args.replan_interval,
        )
        logratio = newlogprob_elem - data.old_logprobs
        ratio = logratio.exp()
        if optimizer_step == 0:
            assert ratio.shape[1:] == (args.replan_interval, action_dim)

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
            writer.add_scalar("optimizer_step/skipped_target_kl", 1.0, optimizer_step + 1)
            return False
        else:
            mb_advantages = data.advantages
            if args.norm_adv:
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                    mb_advantages.std(unbiased=False) + 1e-8
                )

            adv = mb_advantages.unsqueeze(1).unsqueeze(2)
            if optimizer_step == 0:
                assert adv.shape == (args.train_batch_size, 1, 1)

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
            if optimizer_step == 1 or optimizer_step % 10 == 0:
                print(
                    f"cycle={cycle}, cycle_train_step={cycle_train_step}, "
                    f"optimizer_step={optimizer_step}, global_step={global_step}, "
                    f"replay_size={replay_buffer.size()}, pg_loss={pg_loss.item():.6f}, "
                    f"v_loss={v_loss.item():.6f}, entropy_loss={entropy_loss.item():.6f}, "
                    f"approx_kl={approx_kl.item():.6f}"
                )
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
                writer.add_scalar("optimizer_step/success", latest_success, optimizer_step)
                writer.add_scalar("optimizer_step/success_rate", latest_success_rate, optimizer_step)
                writer.add_scalar("optimizer_step/window_success_rate", latest_window_success_rate, optimizer_step)
                writer.add_scalar("optimizer_step/episodic_macro_length", latest_episodic_macro_length, optimizer_step)
                writer.add_scalar("optimizer_step/episodic_internal_length", latest_episodic_internal_length, optimizer_step)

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
    while global_step < args.total_timesteps:
        cycle += 1
        for cycle_train_step in range(1, args.train_steps_per_cycle + 1):
            train_replay_batch(cycle, cycle_train_step)

        steps_to_collect = min(args.collect_steps_per_cycle, args.total_timesteps - global_step)
        if steps_to_collect > 0:
            collect_rollout(steps_to_collect)

        sps = int(global_step / (time.time() - start_time))
        print("SPS:", sps)
        writer.add_scalar("charts/SPS", sps, global_step)

    if args.save_model:
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = output_dir / f"{args.exp_name}.pt"
        torch.save(agent.state_dict(), model_path)
        print(f"model saved to {model_path}")

    env.close()
    writer.close()


if __name__ == "__main__":
    main(tyro.cli(Args))
