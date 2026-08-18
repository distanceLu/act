# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/sac/#sac_continuous_actionpy
import argparse
from collections import deque
import os
import random
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.transforms as transforms
try:
    from torch.utils.tensorboard import SummaryWriter
    _TENSORBOARD_AVAILABLE = True
except ModuleNotFoundError:
    _TENSORBOARD_AVAILABLE = False

    class SummaryWriter:
        def __init__(self, *args, **kwargs):
            pass

        def add_text(self, *args, **kwargs):
            pass

        def add_scalar(self, *args, **kwargs):
            pass

        def close(self):
            pass

try:
    import tyro
except ModuleNotFoundError:
    import argparse

    def _str_to_bool(value):
        if isinstance(value, bool):
            return value
        value = value.lower()
        if value in {"true", "1", "yes", "y"}:
            return True
        if value in {"false", "0", "no", "n"}:
            return False
        raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")

    class _TyroFallback:
        @staticmethod
        def cli(args_cls):
            parser = argparse.ArgumentParser()
            for field in fields(args_cls):
                default = field.default
                option = f"--{field.name.replace('_', '-')}"
                alias = f"--{field.name}"
                kwargs = {"default": default}
                if isinstance(default, bool):
                    kwargs["type"] = _str_to_bool
                elif default is None:
                    kwargs["type"] = str
                else:
                    kwargs["type"] = type(default)
                parser.add_argument(option, alias, **kwargs)
            return args_cls(**vars(parser.parse_args()))

    tyro = _TyroFallback()

try:
    import gymnasium as gym
except ModuleNotFoundError:
    class _Env:
        metadata = {}

        def reset(self, *, seed=None, options=None):
            return None

    class _Box:
        def __init__(self, low, high, shape=None, dtype=np.float32):
            self.low = np.asarray(low, dtype=dtype)
            self.high = np.asarray(high, dtype=dtype)
            self.shape = shape if shape is not None else self.low.shape
            self.dtype = dtype
            self.np_random = np.random.default_rng()

            if self.low.shape == ():
                self.low = np.full(self.shape, self.low, dtype=dtype)
            if self.high.shape == ():
                self.high = np.full(self.shape, self.high, dtype=dtype)

        def seed(self, seed=None):
            self.np_random = np.random.default_rng(seed)

        def sample(self):
            return self.np_random.uniform(self.low, self.high).astype(self.dtype)

    class _RecordEpisodeStatistics:
        def __init__(self, env):
            self.env = env
            self.action_space = env.action_space
            self.observation_space = env.observation_space
            self.return_so_far = 0.0
            self.length_so_far = 0

        def reset(self, **kwargs):
            self.return_so_far = 0.0
            self.length_so_far = 0
            return self.env.reset(**kwargs)

        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.return_so_far += float(reward)
            self.length_so_far += 1
            if terminated or truncated:
                info = dict(info)
                info["episode"] = {"r": self.return_so_far, "l": self.length_so_far}
            return obs, reward, terminated, truncated, info

        def render(self):
            return self.env.render()

        def close(self):
            return self.env.close()

    class _RecordVideo:
        def __init__(self, env, video_folder):
            self.env = env
            self.action_space = env.action_space
            self.observation_space = env.observation_space

        def reset(self, **kwargs):
            return self.env.reset(**kwargs)

        def step(self, action):
            return self.env.step(action)

        def render(self):
            return self.env.render()

        def close(self):
            return self.env.close()

    class _SyncVectorEnv:
        def __init__(self, env_fns):
            self.envs = [env_fn() for env_fn in env_fns]
            self.num_envs = len(self.envs)
            self.single_observation_space = self.envs[0].observation_space
            self.single_action_space = self.envs[0].action_space

        def reset(self, seed=None):
            observations = []
            for idx, env in enumerate(self.envs):
                env_seed = None if seed is None else seed + idx
                obs, _ = env.reset(seed=env_seed)
                observations.append(obs)
            return np.stack(observations), {}

        def step(self, actions):
            observations = []
            rewards = []
            terminations = []
            truncations = []
            final_infos = [None] * self.num_envs
            final_observations = [None] * self.num_envs

            for idx, (env, action) in enumerate(zip(self.envs, actions)):
                obs, reward, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    final_infos[idx] = info
                    final_observations[idx] = obs
                    obs, _ = env.reset()

                observations.append(obs)
                rewards.append(reward)
                terminations.append(terminated)
                truncations.append(truncated)

            infos = {}
            if any(info is not None for info in final_infos):
                infos["final_info"] = final_infos
                infos["final_observation"] = final_observations

            return (
                np.stack(observations),
                np.asarray(rewards, dtype=np.float32),
                np.asarray(terminations, dtype=bool),
                np.asarray(truncations, dtype=bool),
                infos,
            )

        def close(self):
            for env in self.envs:
                env.close()

    gym = SimpleNamespace(
        Env=_Env,
        spaces=SimpleNamespace(Box=_Box),
        wrappers=SimpleNamespace(
            RecordEpisodeStatistics=_RecordEpisodeStatistics,
            RecordVideo=_RecordVideo,
        ),
        vector=SimpleNamespace(SyncVectorEnv=_SyncVectorEnv),
    )



class SameStepSyncVectorEnv:
    """Small vector env with explicit same-step autoreset semantics.

    Gymnasium's default vector autoreset mode differs across versions.  This
    class keeps rollout accounting stable by returning final_info and
    final_observation on the done step, then immediately resetting that env.
    """

    def __init__(self, env_fns):
        self.envs = [env_fn() for env_fn in env_fns]
        self.num_envs = len(self.envs)
        self.single_observation_space = self.envs[0].observation_space
        self.single_action_space = self.envs[0].action_space

    def reset(self, seed=None):
        observations = []
        for idx, env in enumerate(self.envs):
            env_seed = None if seed is None else seed + idx
            obs, _ = env.reset(seed=env_seed)
            observations.append(obs)
        return np.stack(observations), {}

    def step(self, actions):
        observations = []
        rewards = []
        terminations = []
        truncations = []
        final_infos = [None] * self.num_envs
        final_observations = [None] * self.num_envs

        for idx, (env, action) in enumerate(zip(self.envs, actions)):
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                final_infos[idx] = info
                final_observations[idx] = obs
                obs, _ = env.reset()

            observations.append(obs)
            rewards.append(reward)
            terminations.append(terminated)
            truncations.append(truncated)

        infos = {}
        if any(info is not None for info in final_infos):
            infos["final_info"] = final_infos
            infos["final_observation"] = final_observations

        return (
            np.stack(observations),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(terminations, dtype=bool),
            np.asarray(truncations, dtype=bool),
            infos,
        )

    def close(self):
        for env in self.envs:
            env.close()


try:
    from cleanrl_utils.buffers import ReplayBuffer
except ModuleNotFoundError:
    class ReplayBuffer:
        def __init__(
            self,
            buffer_size,
            observation_space,
            action_space,
            device,
            n_envs=1,
            handle_timeout_termination=False,
        ):
            self.buffer_size = int(buffer_size)
            self.n_envs = n_envs
            self.device = device
            self.pos = 0
            self.full = False
            self.observations = np.zeros(
                (self.buffer_size, n_envs) + observation_space.shape,
                dtype=np.float32,
            )
            self.next_observations = np.zeros_like(self.observations)
            self.actions = np.zeros(
                (self.buffer_size, n_envs) + action_space.shape,
                dtype=np.float32,
            )
            self.rewards = np.zeros((self.buffer_size, n_envs), dtype=np.float32)
            self.dones = np.zeros((self.buffer_size, n_envs), dtype=np.float32)

        def add(self, obs, next_obs, actions, rewards, dones, infos):
            self.observations[self.pos] = obs
            self.next_observations[self.pos] = next_obs
            self.actions[self.pos] = actions
            self.rewards[self.pos] = rewards
            self.dones[self.pos] = dones
            self.pos = (self.pos + 1) % self.buffer_size
            self.full = self.full or self.pos == 0

        def sample(self, batch_size):
            upper = self.buffer_size if self.full else self.pos
            batch_indices = np.random.randint(0, upper, size=batch_size)
            env_indices = np.random.randint(0, self.n_envs, size=batch_size)

            return SimpleNamespace(
                observations=torch.as_tensor(
                    self.observations[batch_indices, env_indices],
                    dtype=torch.float32,
                    device=self.device,
                ),
                next_observations=torch.as_tensor(
                    self.next_observations[batch_indices, env_indices],
                    dtype=torch.float32,
                    device=self.device,
                ),
                actions=torch.as_tensor(
                    self.actions[batch_indices, env_indices],
                    dtype=torch.float32,
                    device=self.device,
                ),
                rewards=torch.as_tensor(
                    self.rewards[batch_indices, env_indices],
                    dtype=torch.float32,
                    device=self.device,
                ),
                dones=torch.as_tensor(
                    self.dones[batch_indices, env_indices],
                    dtype=torch.float32,
                    device=self.device,
                ),
            )

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# sim_env renders camera observations even when the policy uses only state.
# In headless terminals MuJoCo must select an offscreen backend before dm_control imports.
if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

from constants import START_ARM_POSE
from sim_env import BOX_POSE, make_sim_env
from utils import sample_box_pose, sample_insertion_pose
from policy import ACTPolicy
from detr.models.backbone import build_backbone
from detr.models.transformer import (
    TransformerEncoder, TransformerEncoderLayer,
)

# State feature dim: qpos(14) + qvel(14) + env_state(7) = 35
STATE_DIM = 35


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances (check out `videos` folder)"""
    tensorboard: bool = True
    """whether to record TensorBoard metrics"""
    tensorboard_log_dir: str = "runs"
    """directory for TensorBoard event files"""

    # Algorithm specific arguments
    env_id: str = "sim_transfer_cube"
    """the sim_env task name; supported values include sim_transfer_cube and sim_insertion"""
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
    num_envs: int = 1
    """the number of parallel game environments"""
    buffer_size: int = 1000
    """the replay memory buffer size (smaller to fit image obs in RAM; ~7 GB at 1000)"""
    gamma: float = 0.99
    """the discount factor gamma"""
    tau: float = 0.005
    """target smoothing coefficient (default: 0.005)"""
    batch_size: int = 32
    """the batch size of sample from the reply memory"""
    learning_starts: int = 1000
    """MDP steps to collect before learning starts"""
    train_period: int = 1
    """train once every train_period MDP steps after learning_starts"""
    policy_lr: float = 3e-4
    """the learning rate of the policy network optimizer"""
    q_lr: float = 1e-3
    """the learning rate of the Q network network optimizer"""
    policy_frequency: int = 2
    """the frequency of training policy (delayed)"""
    target_network_frequency: int = 1  # Denis Yarats' implementation delays this by 2.
    """the frequency of updates for the target nerworks"""
    alpha: float = 0.2
    """Entropy regularization coefficient."""
    autotune: bool = True
    """automatic tuning of the entropy coefficient"""
    episode_len: int = 400
    """maximum rollout length per episode for sim_env"""
    action_joint_delta: float = 0.25
    """joint action range around START_ARM_POSE, in radians"""

    # Checkpoint arguments
    ckpt_dir: str = "/data/lcx_workspace/outputs/checkpoint/rl"
    """directory to save and load checkpoints"""
    load_checkpoint: str = '/media/shugen/LcxDisk/checkpoint/policy_epoch_1000_seed_0.ckpt'
    """path to a checkpoint to load for evaluation or continued training"""
    eval: bool = False
    """evaluation mode: load checkpoint and run rollouts without training"""
    save_frequency: int = 10000
    """save checkpoint every N timesteps during training (<=0 to disable)"""
    num_eval_episodes: int = 10
    """number of evaluation episodes"""
    episode_stats_window: int = 20
    """number of recent completed episodes used for training log window stats"""

    # ACT model architecture arguments
    hidden_dim: int = 512
    """transformer hidden dimension"""
    enc_layers: int = 4
    """number of transformer encoder layers"""
    dec_layers: int = 7
    """number of transformer decoder layers"""
    nheads: int = 8
    """number of attention heads"""
    dim_feedforward: int = 3200
    """transformer feedforward dimension"""
    chunk_size: int = 100
    """number of action queries (chunk_size)"""
    act_infer_interval: int = 30
    """steps to execute from each ACT chunk before re-querying during ACT checkpoint rollout"""
    backbone: str = "resnet18"
    """image backbone name"""
    lr_backbone: float = 1e-5
    """learning rate for backbone parameters"""
    dropout: float = 0.0
    """transformer dropout rate"""
    image_height: int = 480
    """camera image height"""
    image_width: int = 640
    """camera image width"""


class SimEnvGymWrapper(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, task_name: str, episode_len: int, action_joint_delta: float, seed: int,
                 image_height: int = 480, image_width: int = 640):
        super().__init__()
        self.task_name = task_name
        self.episode_len = episode_len
        self.action_joint_delta = action_joint_delta
        self.image_height = image_height
        self.image_width = image_width
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.env = make_sim_env(task_name)
        self.max_reward = self.env.task.max_reward

        self.action_space = self._build_action_space(action_joint_delta)
        self._set_object_pose()
        ts = self.env.reset()
        obs = self._flatten_observation(ts.observation)
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=obs.shape,
            dtype=np.float32,
        )

    @staticmethod
    def _build_action_space(action_joint_delta: float) -> gym.spaces.Box:
        left_start = np.array(START_ARM_POSE[:6], dtype=np.float32)
        right_start = np.array(START_ARM_POSE[8:14], dtype=np.float32)

        low = np.zeros(14, dtype=np.float32)
        high = np.zeros(14, dtype=np.float32)
        low[:6] = left_start - action_joint_delta
        high[:6] = left_start + action_joint_delta
        low[6] = 0.0
        high[6] = 1.0
        low[7:13] = right_start - action_joint_delta
        high[7:13] = right_start + action_joint_delta
        low[13] = 0.0
        high[13] = 1.0
        return gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def _flatten_observation(self, observation: dict) -> np.ndarray:
        state = np.concatenate(
            [
                np.asarray(observation["qpos"], dtype=np.float32),
                np.asarray(observation["qvel"], dtype=np.float32),
                np.asarray(observation["env_state"], dtype=np.float32),
            ]
        )
        image = np.asarray(observation["images"]["top"], dtype=np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))  # HWC → CHW before flattening
        return np.concatenate([state, image.flatten()])

    def _set_object_pose(self) -> None:
        if "sim_transfer_cube" in self.task_name:
            BOX_POSE[0] = sample_box_pose()
        elif "sim_insertion" in self.task_name:
            BOX_POSE[0] = np.concatenate(sample_insertion_pose())
        else:
            raise ValueError(f"Unsupported sim_env task: {self.task_name}")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.action_space.seed(seed)

        self._set_object_pose()
        self.step_count = 0
        ts = self.env.reset()
        return self._flatten_observation(ts.observation), {}

    def step(self, action):
        self.step_count += 1
        action = np.asarray(action, dtype=np.float32)
        ts = self.env.step(action)

        obs = self._flatten_observation(ts.observation)
        reward = float(ts.reward)
        success = reward >= self.env.task.max_reward
        # terminated = bool(ts.last()) or success
        terminated = bool(ts.last())
        truncated = self.step_count >= self.episode_len
        info = {"is_success": success}
        return obs, reward * 0.001, terminated, truncated, info

    def render(self):
        return self.env._physics.render(height=480, width=640, camera_id="angle")

    def close(self):
        pass


def make_env(env_id, seed, idx, capture_video, run_name, episode_len, action_joint_delta,
             image_height=480, image_width=640):
    def thunk():
        env = SimEnvGymWrapper(
            task_name=env_id,
            episode_len=episode_len,
            action_joint_delta=action_joint_delta,
            seed=seed,
            image_height=image_height,
            image_width=image_width,
        )
        if capture_video and idx == 0:
            env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)
        return env

    return thunk


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _build_policy_config(args):
    """Build policy_config dict compatible with ACTPolicy."""
    return {
        'lr': args.lr_backbone,  # not used for inference, but required
        'num_queries': args.chunk_size,
        'kl_weight': 10,         # not used for inference
        'hidden_dim': args.hidden_dim,
        'dim_feedforward': args.dim_feedforward,
        'lr_backbone': args.lr_backbone,
        'backbone': args.backbone,
        'enc_layers': args.enc_layers,
        'dec_layers': args.dec_layers,
        'nheads': args.nheads,
        'camera_names': ['top'],
        'state_dim': 14,
    }


def _split_obs(obs_tensor, image_height, image_width):
    """Split flat observation tensor into state features and image.

    Returns image as (batch, num_cameras=1, C, H, W) to match DETRVAE's
    expected input format (camera dimension indexed by ``image[:, cam_id]``).
    """
    state = obs_tensor[:, :STATE_DIM]
    image_size = 3 * image_height * image_width
    image_flat = obs_tensor[:, -image_size:]
    image = image_flat.view(-1, 3, image_height, image_width).unsqueeze(1)
    return state, image


# ---------------------------------------------------------------------------
# ACT-based Actor for SAC
# ---------------------------------------------------------------------------


LOG_STD_MAX = 2
LOG_STD_MIN = -5


class ACTActorForSAC(nn.Module):
    """SAC Actor that wraps ACTPolicy.

    Reuses the pretrained ACT model (backbone + transformer decoder + action_head)
    as the mean predictor.  Adds a separate log-std head for stochastic SAC policy.
    Uses the first query output (chunk[0]) as the single-step action.
    """

    def __init__(self, policy_config):
        super().__init__()
        self.policy = ACTPolicy(policy_config)
        hidden_dim = policy_config['hidden_dim']
        action_dim = policy_config['state_dim']  # 14
        self.action_head_log_std = nn.Linear(hidden_dim, action_dim)
        self._normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
        )
        # action rescaling buffers (set by caller after env creation)
        self.register_buffer("action_scale", torch.ones(action_dim))
        self.register_buffer("action_bias", torch.zeros(action_dim))
        # dataset stats for matching ACT checkpoint preprocessing/postprocessing
        self.register_buffer("qpos_stats_mean", torch.zeros(action_dim))
        self.register_buffer("qpos_stats_std", torch.ones(action_dim))
        self.register_buffer("action_stats_mean", torch.zeros(action_dim))
        self.register_buffer("action_stats_std", torch.ones(action_dim))
        self._has_action_stats = False

    def set_action_space(self, action_space):
        device = self.action_scale.device
        self.action_scale.copy_(
            torch.tensor((action_space.high - action_space.low) / 2.0,
                         dtype=torch.float32, device=device))
        self.action_bias.copy_(
            torch.tensor((action_space.high + action_space.low) / 2.0,
                         dtype=torch.float32, device=device))

    def load_dataset_stats(self, stats):
        """Load stats used by ACT evaluation for qpos/action normalization."""
        device = self.action_stats_mean.device
        self.qpos_stats_mean.copy_(
            torch.tensor(stats["qpos_mean"], dtype=torch.float32, device=device))
        self.qpos_stats_std.copy_(
            torch.tensor(stats["qpos_std"], dtype=torch.float32, device=device))
        self.action_stats_mean.copy_(
            torch.tensor(stats["action_mean"], dtype=torch.float32, device=device))
        self.action_stats_std.copy_(
            torch.tensor(stats["action_std"], dtype=torch.float32, device=device))
        self._has_action_stats = True
        print(f"Loaded dataset stats: qpos mean shape={self.qpos_stats_mean.shape}, "
              f"action mean shape={self.action_stats_mean.shape}")

    def preprocess_qpos(self, state):
        qpos = state[:, :14]
        if self._has_action_stats:
            return (qpos - self.qpos_stats_mean) / self.qpos_stats_std
        return qpos

    def postprocess_action(self, raw_action):
        if self._has_action_stats:
            return raw_action * self.action_stats_std + self.action_stats_mean
        return torch.tanh(raw_action) * self.action_scale + self.action_bias

    def clip_action(self, action):
        return torch.clamp(
            action,
            min=-self.action_scale + self.action_bias,
            max=self.action_scale + self.action_bias,
        )

    def forward(self, qpos, image):
        """Return (mean, log_std) for the first action query."""
        model = self.policy.model
        bs = qpos.shape[0]
        qpos_14 = self.preprocess_qpos(qpos)

        # ImageNet normalisation (same as ACTPolicy.__call__)
        image = self._normalize(image)

        # CVAE inference: latent = 0
        latent_sample = torch.zeros([bs, model.latent_dim],
                                    dtype=torch.float32, device=qpos.device)
        latent_input = model.latent_out_proj(latent_sample)

        # Image backbone
        all_cam_features, all_cam_pos = [], []
        for cam_id in range(len(model.camera_names)):
            features, pos = model.backbones[0](image[:, cam_id])
            features, pos = features[0], pos[0]
            all_cam_features.append(model.input_proj(features))
            all_cam_pos.append(pos)

        # Proprio + transformer decoder
        proprio_input = model.input_proj_robot_state(qpos_14)
        src = torch.cat(all_cam_features, axis=3)
        pos = torch.cat(all_cam_pos, axis=3)
        hs = model.transformer(
            src, None, model.query_embed.weight, pos,
            latent_input, proprio_input, model.additional_pos_embed.weight,
        )[0]  # (bs, num_queries, hidden_dim)

        # First query output
        h0 = hs[:, 0]
        mean = model.action_head(h0)
        log_std = self.action_head_log_std(h0)
        log_std = torch.tanh(log_std)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)
        return mean, log_std

    def get_act_chunk(self, state, image):
        """Return denormalized ACT action chunks, matching eval_act_policy.py."""
        qpos = self.preprocess_qpos(state)
        raw_actions = self.policy(qpos, image)
        return self.postprocess_action(raw_actions)

    def get_action(self, state, image):
        """Sample action.

        With dataset stats loaded: denormalise to absolute joint positions, clip.
        Without stats: standard tanh-squashed Gaussian (from-scratch SAC).
        """
        mean, log_std = self(state, image)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()

        if self._has_action_stats:
            action = self.clip_action(self.postprocess_action(x_t))
            mean_action = self.clip_action(self.postprocess_action(mean))
            log_prob = normal.log_prob(x_t).sum(1, keepdim=True)
            return action, log_prob, mean_action
        else:
            y_t = torch.tanh(x_t)
            action = y_t * self.action_scale + self.action_bias
            log_prob = normal.log_prob(x_t)
            log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
            log_prob = log_prob.sum(1, keepdim=True)
            mean = torch.tanh(mean) * self.action_scale + self.action_bias
            return action, log_prob, mean


# ---------------------------------------------------------------------------
# ACT-based Q-Network for SAC
# ---------------------------------------------------------------------------


class ACTSoftQNetwork(nn.Module):
    """Q-network using ResNet18 backbone + Transformer Encoder (ACT style)."""

    def __init__(self, act_model_args):
        super().__init__()
        self.hidden_dim = act_model_args.hidden_dim
        action_dim = act_model_args.state_dim

        # ResNet18 image backbone (shared architecture with actor)
        backbone = build_backbone(act_model_args)
        self.image_backbone = backbone
        self.image_input_proj = nn.Conv2d(backbone.num_channels,
                                          self.hidden_dim, kernel_size=1)
        self.image_pool = nn.AdaptiveAvgPool2d((4, 4))
        img_feat_dim = self.hidden_dim * 4 * 4
        self.image_proj = nn.Linear(img_feat_dim, self.hidden_dim)

        # State and action projections
        self.state_proj = nn.Linear(STATE_DIM, self.hidden_dim)
        self.action_proj = nn.Linear(action_dim, self.hidden_dim)

        # CLS token + positional embeddings
        self.cls_embed = nn.Embedding(1, self.hidden_dim)
        self.pos_embed = nn.Embedding(4, self.hidden_dim)  # CLS+state+action+image

        # Transformer encoder (same config as ACT CVAE encoder)
        encoder_layer = TransformerEncoderLayer(
            self.hidden_dim, act_model_args.nheads,
            act_model_args.dim_feedforward, act_model_args.dropout,
            "relu", False)
        encoder_norm = nn.LayerNorm(self.hidden_dim)
        self.q_encoder = TransformerEncoder(
            encoder_layer, act_model_args.enc_layers, encoder_norm)
        self.q_head = nn.Linear(self.hidden_dim, 1)

        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
        )

    def forward(self, state, image, action):
        bs = state.shape[0]
        image = self.normalize(image[:, 0])  # squeeze camera dim: (bs,3,H,W)

        # Image features
        img_features, _ = self.image_backbone(image)
        img_features = img_features[0]
        img_features = self.image_input_proj(img_features)
        img_features = self.image_pool(img_features)
        img_features = img_features.flatten(1)
        img_features = self.image_proj(img_features)  # (bs, hidden)

        state_embed = self.state_proj(state)     # (bs, hidden)
        action_embed = self.action_proj(action)   # (bs, hidden)
        cls = self.cls_embed.weight.unsqueeze(0).expand(bs, -1, -1)  # (bs,1,hidden)

        seq = torch.cat([cls,
                         state_embed.unsqueeze(1),
                         action_embed.unsqueeze(1),
                         img_features.unsqueeze(1)], dim=1)  # (bs, 4, hidden)
        seq = seq.permute(1, 0, 2)  # (4, bs, hidden)
        pos = self.pos_embed.weight.unsqueeze(1).repeat(1, bs, 1)

        out = self.q_encoder(seq, pos=pos)
        return self.q_head(out[0])  # CLS → Q-value


# ---------------------------------------------------------------------------
# Checkpoint utilities
# ---------------------------------------------------------------------------


def save_checkpoint(path, actor, qf1, qf2, qf1_target, qf2_target,
                    global_step, log_alpha=None):
    """Save SAC models and training state."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    checkpoint = {
        "actor": actor.state_dict(),
        "qf1": qf1.state_dict(),
        "qf2": qf2.state_dict(),
        "qf1_target": qf1_target.state_dict(),
        "qf2_target": qf2_target.state_dict(),
        "global_step": global_step,
    }
    if log_alpha is not None:
        checkpoint["log_alpha"] = log_alpha.data
    torch.save(checkpoint, path)
    print(f"Saved checkpoint: {path}")


def load_checkpoint(path, actor, qf1, qf2, qf1_target, qf2_target,
                    device, log_alpha=None):
    """Load checkpoint.  Supports both SAC checkpoints (full) and ACT
    policy checkpoints (partial – actor weights only, backbone copied to Q-nets)."""
    checkpoint = torch.load(path, map_location=device)

    if "actor" in checkpoint:
        # SAC checkpoint – full load
        actor.load_state_dict(checkpoint["actor"])
        qf1.load_state_dict(checkpoint["qf1"])
        qf2.load_state_dict(checkpoint["qf2"])
        qf1_target.load_state_dict(checkpoint["qf1_target"])
        qf2_target.load_state_dict(checkpoint["qf2_target"])
        if log_alpha is not None and "log_alpha" in checkpoint:
            log_alpha.data = checkpoint["log_alpha"].to(device)
        saved_step = checkpoint.get("global_step", 0)
        print(f"Loaded SAC checkpoint: {path} (global_step={saved_step})")
        return saved_step

    # ACT policy checkpoint – partial load into actor.policy
    # ACTPolicy state_dict keys match the checkpoint's "model.*" keys directly.
    print(f"Loading ACT policy checkpoint: {path}")
    loading_status = actor.policy.load_state_dict(checkpoint, strict=False)
    n_loaded = len(checkpoint) - len(loading_status.unexpected_keys)
    print(f"  Loaded {n_loaded}/{len(checkpoint)} params into actor.policy"
          f" ({len(loading_status.missing_keys)} missing,"
          f" {len(loading_status.unexpected_keys)} unexpected)")

    # Copy backbone weights from actor to Q-networks
    actor_bb = {k.replace("policy.model.backbones.0.", ""): v
                for k, v in actor.state_dict().items()
                if k.startswith("policy.model.backbones.0.")}
    for qf in [qf1, qf2, qf1_target, qf2_target]:
        qf_bb = {k.replace("image_backbone.", ""): v
                 for k, v in qf.state_dict().items()
                 if k.startswith("image_backbone.")}
        loadable = {k: v for k, v in actor_bb.items() if k in qf_bb}
        if loadable:
            qf.load_state_dict(
                {f"image_backbone.{k}": v for k, v in loadable.items()},
                strict=False)
        print(f"  Loaded {len(loadable)} backbone params into Q-network")

    return 0


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _unwrap_vector_env(envs):
    env = envs.envs[0]
    while hasattr(env, "env") and not hasattr(env, "max_reward"):
        env = env.env
    return env


def _select_act_chunk_actions(actor, obs, device, image_height, image_width,
                              chunk_cache, chunk_offsets, infer_interval):
    """Select ACT actions, re-querying after infer_interval chunk steps."""
    num_envs = obs.shape[0]
    num_queries = actor.policy.model.num_queries
    action_dim = actor.action_scale.numel()
    rollout_horizon = min(max(1, infer_interval), num_queries)

    if chunk_cache is None:
        chunk_cache = torch.empty(
            (num_envs, num_queries, action_dim), dtype=torch.float32, device=device)
        chunk_offsets = np.full(num_envs, rollout_horizon, dtype=np.int64)

    need_query = chunk_offsets >= rollout_horizon
    if np.any(need_query):
        obs_t = torch.as_tensor(obs[need_query], dtype=torch.float32, device=device)
        state, image = _split_obs(obs_t, image_height, image_width)
        query_indices = torch.as_tensor(np.flatnonzero(need_query), device=device)
        with torch.no_grad():
            chunk_cache[query_indices] = actor.get_act_chunk(state, image)
        chunk_offsets[need_query] = 0

    env_indices = torch.arange(num_envs, device=device)
    offset_indices = torch.as_tensor(chunk_offsets, dtype=torch.long, device=device)
    actions = chunk_cache[env_indices, offset_indices].detach().cpu().numpy()
    chunk_offsets = chunk_offsets + 1
    return actions, chunk_cache, chunk_offsets


def evaluate_policy(actor, envs, device, num_episodes, episode_len,
                    image_height, image_width, act_infer_interval):
    """Run evaluation rollouts and report success rate and average return."""
    actor.eval()
    successes, returns = [], []
    env_max_reward = _unwrap_vector_env(envs).max_reward

    for ep in range(num_episodes):
        obs, _ = envs.reset()
        chunk_cache, chunk_offsets = None, None
        ep_return = 0.0
        ep_highest_reward = 0.0
        for t in range(episode_len):
            if actor._has_action_stats:
                actions, chunk_cache, chunk_offsets = _select_act_chunk_actions(
                    actor, obs, device, image_height, image_width,
                    chunk_cache, chunk_offsets, act_infer_interval)
            else:
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
                state, image = _split_obs(obs_t, image_height, image_width)
                with torch.no_grad():
                    _, _, mean_actions = actor.get_action(state, image)
                    actions = mean_actions.cpu().numpy()
            next_obs, rewards, terminations, truncations, infos = envs.step(actions)
            ep_return += float(rewards[0])
            ep_highest_reward = max(ep_highest_reward, float(rewards[0]))
            obs = next_obs
            if terminations[0] or truncations[0]:
                break
        ep_success = ep_highest_reward >= env_max_reward
        successes.append(ep_success)
        returns.append(ep_return)
        print(f"Eval episode {ep+1}/{num_episodes}: "
              f"return={ep_return:.2f}, max_reward={ep_highest_reward:.0f}/{env_max_reward}, "
              f"success={ep_success}")

    actor.train()
    success_rate = sum(successes) / len(successes)
    avg_return = sum(returns) / len(returns)
    print(f"\nEvaluation results: success_rate={success_rate:.2%}, "
          f"avg_return={avg_return:.2f}")
    return success_rate, avg_return


if __name__ == "__main__":

    args = tyro.cli(Args)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    if args.tensorboard and not _TENSORBOARD_AVAILABLE:
        raise ModuleNotFoundError(
            "TensorBoard logging is enabled by default, but torch.utils.tensorboard "
            "could not be imported. Install tensorboard or run with --tensorboard false."
        )
    tb_log_path = os.path.join(args.tensorboard_log_dir, run_name)
    writer = SummaryWriter(tb_log_path) if args.tensorboard else SummaryWriter()
    if args.tensorboard:
        print(f"TensorBoard logging to: {tb_log_path}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # env setup
    envs = SameStepSyncVectorEnv(
        [
            make_env(
                args.env_id,
                args.seed + i,
                i,
                args.capture_video,
                run_name,
                args.episode_len,
                args.action_joint_delta,
                image_height=args.image_height,
                image_width=args.image_width,
            )
            for i in range(args.num_envs)
        ]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    max_action = float(envs.single_action_space.high[0])

    # Build ACT-style models
    policy_config = _build_policy_config(args)
    actor = ACTActorForSAC(policy_config).to(device)
    actor.set_action_space(envs.single_action_space)
    # Q-networks still use argparse.Namespace for their own architecture
    qf_args = argparse.Namespace(
        backbone=args.backbone, dilation=False, position_embedding="sine",
        camera_names=['top'], state_dim=14,
        enc_layers=args.enc_layers, dec_layers=args.dec_layers,
        dim_feedforward=args.dim_feedforward, hidden_dim=args.hidden_dim,
        dropout=args.dropout, nheads=args.nheads, num_queries=args.chunk_size,
        pre_norm=False, masks=False, lr_backbone=args.lr_backbone,
    )
    qf1 = ACTSoftQNetwork(qf_args).to(device)
    qf2 = ACTSoftQNetwork(qf_args).to(device)
    qf1_target = ACTSoftQNetwork(qf_args).to(device)
    qf2_target = ACTSoftQNetwork(qf_args).to(device)
    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())

    # Parameter groups: backbone uses lr_backbone, rest uses default lr
    def _q_params_with_lr(qf, default_lr, backbone_lr):
        backbone_params, other_params = [], []
        for name, p in qf.named_parameters():
            if "image_backbone" in name:
                backbone_params.append(p)
            else:
                other_params.append(p)
        return [
            {"params": other_params, "lr": default_lr},
            {"params": backbone_params, "lr": backbone_lr},
        ]

    q_param_groups = _q_params_with_lr(qf1, args.q_lr, args.lr_backbone)
    q_param_groups += _q_params_with_lr(qf2, args.q_lr, args.lr_backbone)
    q_optimizer = optim.Adam(q_param_groups)

    actor_backbone_params, actor_other_params = [], []
    for name, p in actor.named_parameters():
        if "backbones" in name:
            actor_backbone_params.append(p)
        else:
            actor_other_params.append(p)
    actor_optimizer = optim.Adam([
        {"params": actor_other_params, "lr": args.policy_lr},
        {"params": actor_backbone_params, "lr": args.lr_backbone},
    ])

    # Automatic entropy tuning
    if args.autotune:
        target_entropy = -torch.prod(torch.Tensor(envs.single_action_space.shape).to(device)).item()
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha = log_alpha.exp().item()
        a_optimizer = optim.Adam([log_alpha], lr=args.q_lr)
    else:
        alpha = args.alpha
        log_alpha = None

    envs.single_observation_space.dtype = np.float32
    rb = ReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        n_envs=args.num_envs,
        handle_timeout_termination=False,
    )
    start_time = time.time()

    # Load checkpoint if specified
    if args.load_checkpoint:
        load_checkpoint(
            args.load_checkpoint, actor, qf1, qf2, qf1_target, qf2_target,
            device, log_alpha=log_alpha,
        )
        # Load dataset normalisation stats so the ACT checkpoint's normalised
        # action outputs are properly converted to absolute joint positions.
        _stats_dir = os.path.dirname(args.load_checkpoint)
        _stats_path = os.path.join(_stats_dir, "dataset_stats.pkl")
        if os.path.exists(_stats_path):
            import pickle as _pkl
            with open(_stats_path, "rb") as _f:
                _stats = _pkl.load(_f)
            actor.load_dataset_stats(_stats)
        else:
            print(f"Warning: dataset_stats.pkl not found at {_stats_path}. "
                  "ACT checkpoint qpos/actions will NOT match eval preprocessing.")

    # Evaluation mode
    if args.eval:
        if not args.load_checkpoint:
            raise ValueError("--eval requires --load_checkpoint to be set")
        evaluate_policy(actor, envs, device, args.num_eval_episodes, args.episode_len,
                        args.image_height, args.image_width, args.act_infer_interval)
        envs.close()
        writer.close()
        exit()

    # TRY NOT TO MODIFY: start the game
    obs, _ = envs.reset(seed=args.seed)
    # When an ACT checkpoint and dataset_stats.pkl are loaded, collect warmup
    # trajectories by re-querying ACT every act_infer_interval steps.
    use_act_checkpoint_policy = args.load_checkpoint is not None and actor._has_action_stats
    act_chunk_cache, act_chunk_offsets = None, None
    episode_highest_rewards = np.zeros(args.num_envs, dtype=np.float32)
    episode_successes = np.zeros(args.num_envs, dtype=bool)
    episode_returns = np.zeros(args.num_envs, dtype=np.float32)
    episode_lengths = np.zeros(args.num_envs, dtype=np.int32)
    env_max_reward = _unwrap_vector_env(envs).max_reward
    episode_stats_window = max(1, args.episode_stats_window)
    episode_return_window = deque(maxlen=episode_stats_window)
    episode_success_window = deque(maxlen=episode_stats_window)
    episode_length_window = deque(maxlen=episode_stats_window)
    mdp_interval = min(max(1, args.act_infer_interval), actor.policy.model.num_queries)
    train_period = max(1, args.train_period)
    env_step = 0
    mdp_step = 0
    train_updates = 0
    last_save_step = 0
    while env_step < args.total_timesteps:
        transition_obs = obs.copy()
        mdp_rewards = np.zeros(args.num_envs, dtype=np.float32)
        mdp_terminations = np.zeros(args.num_envs, dtype=bool)
        mdp_truncations = np.zeros(args.num_envs, dtype=bool)
        mdp_infos = {}
        transition_action = None

        # ALGO LOGIC: choose one high-level action per MDP step.
        # One MDP step spans mdp_interval low-level env steps.
        if mdp_step < args.learning_starts and not use_act_checkpoint_policy:
            transition_action = np.array(
                [envs.single_action_space.sample() for _ in range(envs.num_envs)]
            )
            action_mode = "repeat"
        elif use_act_checkpoint_policy and mdp_step < args.learning_starts:
            actor.eval()
            action_mode = "act_chunk"
        else:
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            state, image = _split_obs(obs_t, args.image_height, args.image_width)
            actions, _, _ = actor.get_action(state, image)
            transition_action = actions.detach().cpu().numpy()
            action_mode = "repeat"

        low_level_steps = min(mdp_interval, args.total_timesteps - env_step)
        next_obs = obs
        for _ in range(low_level_steps):
            if action_mode == "act_chunk":
                actions, act_chunk_cache, act_chunk_offsets = _select_act_chunk_actions(
                    actor, obs, device, args.image_height, args.image_width,
                    act_chunk_cache, act_chunk_offsets, mdp_interval)
                if transition_action is None:
                    transition_action = actions.copy()
            else:
                actions = transition_action

            next_obs, rewards, terminations, truncations, infos = envs.step(actions)
            env_step += 1
            mdp_rewards += rewards
            mdp_terminations = np.logical_or(mdp_terminations, terminations)
            mdp_truncations = np.logical_or(mdp_truncations, truncations)
            episode_returns += rewards
            episode_lengths += 1
            episode_highest_rewards = np.maximum(episode_highest_rewards, rewards)
            episode_successes = np.logical_or(episode_successes, rewards >= env_max_reward)
            if "is_success" in infos:
                episode_successes = np.logical_or(episode_successes, np.asarray(infos["is_success"], dtype=bool))

            if "final_info" in infos:
                mdp_infos = infos

            # Record completed episodes. Some Gymnasium versions expose final_info,
            # others only expose vector termination masks here, so keep local stats.
            for idx, done in enumerate(np.logical_or(terminations, truncations)):
                if not done:
                    continue

                highest_reward = float(episode_highest_rewards[idx])
                episodic_return = float(episode_returns[idx])
                episodic_length = int(episode_lengths[idx])
                info = None
                if "final_info" in infos and infos["final_info"][idx] is not None:
                    info = infos["final_info"][idx]
                    if "episode" in info:
                        episodic_return = float(info["episode"]["r"])
                        episodic_length = int(info["episode"]["l"])
                is_success = bool(episode_successes[idx] or highest_reward >= env_max_reward)
                episode_return_window.append(episodic_return)
                episode_success_window.append(float(is_success))
                episode_length_window.append(episodic_length)
                window_count = len(episode_return_window)
                window_success_count = int(sum(episode_success_window))
                window_success_rate = window_success_count / window_count
                window_avg_return = sum(episode_return_window) / window_count
                window_avg_length = sum(episode_length_window) / window_count
                print(f"env_step={env_step}, mdp_step={mdp_step}, "
                      f"episodic_return={episodic_return:.1f}, "
                      f"max_reward={highest_reward:.0f}/{env_max_reward}, success={is_success}, "
                      f"window={window_count}, window_success={window_success_rate:.1%} "
                      f"({window_success_count}/{window_count}), "
                      f"window_return={window_avg_return:.1f}, "
                      f"window_len={window_avg_length:.1f}")
                writer.add_scalar("charts/episodic_return", episodic_return, env_step)
                writer.add_scalar("charts/episodic_length", episodic_length, env_step)
                writer.add_scalar("charts/window_success_rate", window_success_rate, env_step)
                writer.add_scalar("charts/window_avg_return", window_avg_return, env_step)
                writer.add_scalar("charts/window_avg_length", window_avg_length, env_step)
                writer.add_scalar("charts/episode_success", float(is_success), env_step)
                writer.add_scalar("charts/episode_highest_reward", highest_reward, env_step)
                episode_highest_rewards[idx] = 0.0
                episode_successes[idx] = False
                episode_returns[idx] = 0.0
                episode_lengths[idx] = 0
                if act_chunk_offsets is not None:
                    act_chunk_offsets[idx] = mdp_interval

            obs = next_obs
            if np.any(terminations) or np.any(truncations):
                break

        if action_mode == "act_chunk":
            actor.train()

        # Save one replay transition per high-level MDP step.
        real_next_obs = next_obs.copy()
        if "final_observation" in mdp_infos:
            for idx, done in enumerate(np.logical_or(mdp_terminations, mdp_truncations)):
                if done and mdp_infos["final_observation"][idx] is not None:
                    real_next_obs[idx] = mdp_infos["final_observation"][idx]
        rb.add(transition_obs, real_next_obs, transition_action, mdp_rewards, mdp_terminations, mdp_infos)
        mdp_step += 1

        # Save checkpoint periodically by low-level environment steps.
        if (args.save_frequency > 0 and mdp_step > args.learning_starts
                and env_step - last_save_step >= args.save_frequency):
            ckpt_path = os.path.join(args.ckpt_dir, f"sac_step_{env_step}_seed_{args.seed}.ckpt")
            save_checkpoint(ckpt_path, actor, qf1, qf2, qf1_target, qf2_target, env_step, log_alpha=log_alpha)
            last_save_step = env_step

        # ALGO LOGIC: training.
        should_train = mdp_step > args.learning_starts and mdp_step % train_period == 0
        if should_train:
            data = rb.sample(args.batch_size)
            # Split observations into state + image
            obs_state, obs_image = _split_obs(data.observations, args.image_height, args.image_width)
            next_obs_state, next_obs_image = _split_obs(data.next_observations, args.image_height, args.image_width)

            with torch.no_grad():
                next_state_actions, next_state_log_pi, _ = actor.get_action(next_obs_state, next_obs_image)
                qf1_next_target = qf1_target(next_obs_state, next_obs_image, next_state_actions)
                qf2_next_target = qf2_target(next_obs_state, next_obs_image, next_state_actions)
                min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - alpha * next_state_log_pi
                next_q_value = data.rewards.flatten() + (1 - data.dones.flatten()) * args.gamma * (min_qf_next_target).view(-1)

            qf1_a_values = qf1(obs_state, obs_image, data.actions).view(-1)
            qf2_a_values = qf2(obs_state, obs_image, data.actions).view(-1)
            qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
            qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
            qf_loss = qf1_loss + qf2_loss

            # optimize the model
            q_optimizer.zero_grad()
            qf_loss.backward()
            q_optimizer.step()

            train_updates += 1
            actor_loss = None
            alpha_loss = None
            if train_updates % args.policy_frequency == 0:  # TD 3 Delayed update support
                for _ in range(
                    args.policy_frequency
                ):  # compensate for the delay by doing 'actor_update_interval' instead of 1
                    pi, log_pi, _ = actor.get_action(obs_state, obs_image)
                    qf1_pi = qf1(obs_state, obs_image, pi)
                    qf2_pi = qf2(obs_state, obs_image, pi)
                    min_qf_pi = torch.min(qf1_pi, qf2_pi)
                    actor_loss = ((alpha * log_pi) - min_qf_pi).mean()

                    actor_optimizer.zero_grad()
                    actor_loss.backward()
                    actor_optimizer.step()

                    if args.autotune:
                        with torch.no_grad():
                            _, log_pi, _ = actor.get_action(obs_state, obs_image)
                        alpha_loss = (-log_alpha.exp() * (log_pi + target_entropy)).mean()

                        a_optimizer.zero_grad()
                        alpha_loss.backward()
                        a_optimizer.step()
                        alpha = log_alpha.exp().item()

            # update the target networks
            if train_updates % args.target_network_frequency == 0:
                for param, target_param in zip(qf1.parameters(), qf1_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)
                for param, target_param in zip(qf2.parameters(), qf2_target.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

            if train_updates % 100 == 0:
                writer.add_scalar("losses/qf1_values", qf1_a_values.mean().item(), env_step)
                writer.add_scalar("losses/qf2_values", qf2_a_values.mean().item(), env_step)
                writer.add_scalar("losses/qf1_loss", qf1_loss.item(), env_step)
                writer.add_scalar("losses/qf2_loss", qf2_loss.item(), env_step)
                writer.add_scalar("losses/qf_loss", qf_loss.item() / 2.0, env_step)
                if actor_loss is not None:
                    writer.add_scalar("losses/actor_loss", actor_loss.item(), env_step)
                writer.add_scalar("losses/alpha", alpha, env_step)
                print("SPS:", int(env_step / (time.time() - start_time)))
                writer.add_scalar(
                    "charts/SPS",
                    int(env_step / (time.time() - start_time)),
                    env_step,
                )
                if args.autotune and alpha_loss is not None:
                    writer.add_scalar("losses/alpha_loss", alpha_loss.item(), env_step)

    # Save final checkpoint
    final_ckpt_path = os.path.join(args.ckpt_dir, f"sac_final_seed_{args.seed}.ckpt")
    save_checkpoint(final_ckpt_path, actor, qf1, qf2, qf1_target, qf2_target, args.total_timesteps, log_alpha=log_alpha)

    envs.close()
    writer.close()
