# docs and experiment results can be found at https://docs.cleanrl.dev/rl-algorithms/sac/#sac_continuous_actionpy
import argparse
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
except ModuleNotFoundError:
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
from detr.models.detr_vae import DETRVAE, build_encoder
from detr.models.backbone import build_backbone
from detr.models.transformer import (
    TransformerEncoder, TransformerEncoderLayer, build_transformer,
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
    """timestep to start learning"""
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
    ckpt_dir: str = "/media/shugen/LcxDisk/checkpoint"
    """directory to save and load checkpoints"""
    load_checkpoint: str = None
    """path to a checkpoint to load for evaluation or continued training"""
    eval: bool = False
    """evaluation mode: load checkpoint and run rollouts without training"""
    save_frequency: int = 10000
    """save checkpoint every N timesteps during training (<=0 to disable)"""
    num_eval_episodes: int = 10
    """number of evaluation episodes"""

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
    backbone: str = "resnet18"
    """image backbone name"""
    lr_backbone: float = 1e-5
    """learning rate for backbone parameters"""
    dropout: float = 0.1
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
        terminated = bool(ts.last())
        truncated = self.step_count >= self.episode_len
        info = {"is_success": reward >= self.env.task.max_reward}
        return obs, reward, terminated, truncated, info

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


def _build_act_model_args(args):
    """Build argparse.Namespace for ACT model builder functions."""
    return argparse.Namespace(
        backbone=args.backbone,
        dilation=False,
        position_embedding="sine",
        camera_names=["top"],
        state_dim=14,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        dim_feedforward=args.dim_feedforward,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        nheads=args.nheads,
        num_queries=args.chunk_size,
        pre_norm=False,
        masks=False,
        lr_backbone=args.lr_backbone,
    )


def _split_obs(obs_tensor, image_height, image_width):
    """Split flat observation tensor into state features and image."""
    state = obs_tensor[:, :STATE_DIM]
    image_flat = obs_tensor[:, STATE_DIM:]
    image = image_flat.view(-1, 3, image_height, image_width)
    return state, image


# ---------------------------------------------------------------------------
# ACT-based Actor for SAC
# ---------------------------------------------------------------------------


LOG_STD_MAX = 2
LOG_STD_MIN = -5


class ACTActorForSAC(DETRVAE):
    """SAC Actor based on ACT (DETRVAE) CVAE architecture.

    Reuses the pretrained DETRVAE backbone, transformer decoder, and action_head
    (as mean predictor).  Adds a separate log-std head for stochastic SAC policy.
    Uses the first query output (chunk[0]) as the single-step action.
    """

    def __init__(self, act_model_args):
        backbones = [build_backbone(act_model_args)]
        transformer = build_transformer(act_model_args)
        encoder = build_encoder(act_model_args)
        super().__init__(
            backbones, transformer, encoder,
            state_dim=act_model_args.state_dim,
            num_queries=act_model_args.num_queries,
            camera_names=act_model_args.camera_names,
        )
        # action_head (inherited, Linear(hidden_dim, state_dim)) serves as mean head
        # Keep its name so ACT checkpoint keys match exactly.
        hidden_dim = self.transformer.d_model
        self.action_head_log_std = nn.Linear(hidden_dim, self.action_head.out_features)
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225],
        )
        # action rescaling buffers (set by caller after env creation)
        self.register_buffer("action_scale", torch.ones(14))
        self.register_buffer("action_bias", torch.zeros(14))

    def set_action_space(self, action_space):
        device = self.action_scale.device
        self.action_scale.copy_(
            torch.tensor((action_space.high - action_space.low) / 2.0,
                         dtype=torch.float32, device=device))
        self.action_bias.copy_(
            torch.tensor((action_space.high + action_space.low) / 2.0,
                         dtype=torch.float32, device=device))

    def forward(self, qpos, image):
        """Return (mean, log_std) for the first action query.

        *qpos* may be the full state vector (≥14 dims); only the first 14
        (joint positions) are passed to ``input_proj_robot_state`` to stay
        compatible with the original ACT checkpoint layout.
        """
        bs = qpos.shape[0]
        qpos_14 = qpos[:, :14]  # ACT only uses joint positions
        image = self.normalize(image)

        # --- CVAE inference: latent = 0 (same as DETRVAE inference) ---
        latent_sample = torch.zeros([bs, self.latent_dim],
                                    dtype=torch.float32, device=qpos.device)
        latent_input = self.latent_out_proj(latent_sample)

        # --- Image backbone ---
        all_cam_features, all_cam_pos = [], []
        features, pos = self.backbones[0](image)
        features, pos = features[0], pos[0]
        all_cam_features.append(self.input_proj(features))
        all_cam_pos.append(pos)

        # --- Proprio + transformer decoder ---
        proprio_input = self.input_proj_robot_state(qpos_14)
        src = torch.cat(all_cam_features, axis=3)
        pos = torch.cat(all_cam_pos, axis=3)
        hs = self.transformer(
            src, None, self.query_embed.weight, pos,
            latent_input, proprio_input, self.additional_pos_embed.weight,
        )[0]  # (batch, num_queries, hidden_dim)

        # Take first query output
        h0 = hs[:, 0]
        mean = self.action_head(h0)
        log_std = self.action_head_log_std(h0)
        log_std = torch.tanh(log_std)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)
        return mean, log_std

    def get_action(self, state, image):
        """Sample action via reparameterisation + tanh squashing."""
        mean, log_std = self(state, image)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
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
        image = self.normalize(image)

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

    # ACT policy checkpoint – partial load
    # ACTPolicy wraps DETRVAE as self.model, so keys have a "model." prefix.
    has_prefix = any(k.startswith("model.") for k in checkpoint)
    if has_prefix:
        act_sd = {k[len("model."):]: v for k, v in checkpoint.items()
                  if k.startswith("model.")}
    else:
        act_sd = checkpoint

    print(f"Loading ACT policy checkpoint: {path}")
    missing, unexpected = actor.load_state_dict(act_sd, strict=False)
    n_loaded = len(act_sd) - len(unexpected)
    print(f"  Loaded {n_loaded}/{len(act_sd)} params into actor"
          f" ({len(missing)} missing, {len(unexpected)} unexpected)")

    # Copy backbone weights from actor to Q-networks
    actor_bb = {k.replace("backbones.0.", ""): v
                for k, v in actor.state_dict().items()
                if k.startswith("backbones.0.")}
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


def evaluate_policy(actor, envs, device, num_episodes, episode_len,
                    image_height, image_width):
    """Run evaluation rollouts and report success rate and average return."""
    actor.eval()
    successes, returns = [], []

    for ep in range(num_episodes):
        obs, _ = envs.reset()
        ep_return = 0.0
        ep_success = False
        for t in range(episode_len):
            obs_t = torch.Tensor(obs).to(device)
            state, image = _split_obs(obs_t, image_height, image_width)
            with torch.no_grad():
                actions, _, _ = actor.get_action(state, image)
                actions = actions.cpu().numpy()
            next_obs, rewards, terminations, truncations, infos = envs.step(actions)
            ep_return += float(rewards[0])
            if "final_info" in infos and infos["final_info"][0] is not None:
                fi = infos["final_info"][0]
                if "is_success" in fi:
                    ep_success = ep_success or bool(fi["is_success"])
            obs = next_obs
            if terminations[0] or truncations[0]:
                break
        successes.append(ep_success)
        returns.append(ep_return)
        print(f"Eval episode {ep+1}/{num_episodes}: "
              f"return={ep_return:.2f}, success={ep_success}")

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
    writer = SummaryWriter(f"runs/{run_name}")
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
    envs = gym.vector.SyncVectorEnv(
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
    act_args = _build_act_model_args(args)
    actor = ACTActorForSAC(act_args).to(device)
    actor.set_action_space(envs.single_action_space)
    qf1 = ACTSoftQNetwork(act_args).to(device)
    qf2 = ACTSoftQNetwork(act_args).to(device)
    qf1_target = ACTSoftQNetwork(act_args).to(device)
    qf2_target = ACTSoftQNetwork(act_args).to(device)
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

    # Evaluation mode
    if args.eval:
        if not args.load_checkpoint:
            raise ValueError("--eval requires --load_checkpoint to be set")
        evaluate_policy(actor, envs, device, args.num_eval_episodes, args.episode_len,
                        args.image_height, args.image_width)
        envs.close()
        writer.close()
        exit()

    # TRY NOT TO MODIFY: start the game
    obs, _ = envs.reset(seed=args.seed)
    for global_step in range(args.total_timesteps):
        # ALGO LOGIC: put action logic here
        if global_step < args.learning_starts:
            actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
        else:
            obs_t = torch.Tensor(obs).to(device)
            state, image = _split_obs(obs_t, args.image_height, args.image_width)
            actions, _, _ = actor.get_action(state, image)
            actions = actions.detach().cpu().numpy()

        # TRY NOT TO MODIFY: execute the game and log data.
        next_obs, rewards, terminations, truncations, infos = envs.step(actions)

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        if "final_info" in infos:
            for info in infos["final_info"]:
                if info is not None:
                    print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                    writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                    writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
                    break

        # TRY NOT TO MODIFY: save data to reply buffer; handle `final_observation`
        real_next_obs = next_obs.copy()
        for idx, trunc in enumerate(truncations):
            if trunc:
                real_next_obs[idx] = infos["final_observation"][idx]
        rb.add(obs, real_next_obs, actions, rewards, terminations, infos)

        # TRY NOT TO MODIFY: CRUCIAL step easy to overlook
        obs = next_obs

        # Save checkpoint periodically
        if args.save_frequency > 0 and global_step > args.learning_starts and global_step % args.save_frequency == 0:
            ckpt_path = os.path.join(args.ckpt_dir, f"sac_step_{global_step}_seed_{args.seed}.ckpt")
            save_checkpoint(ckpt_path, actor, qf1, qf2, qf1_target, qf2_target, global_step, log_alpha=log_alpha)

        # ALGO LOGIC: training.
        if global_step > args.learning_starts:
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

            if global_step % args.policy_frequency == 0:  # TD 3 Delayed update support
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
                writer.add_scalar("losses/alpha", alpha, global_step)
                print("SPS:", int(global_step / (time.time() - start_time)))
                writer.add_scalar(
                    "charts/SPS",
                    int(global_step / (time.time() - start_time)),
                    global_step,
                )
                if args.autotune:
                    writer.add_scalar("losses/alpha_loss", alpha_loss.item(), global_step)

    # Save final checkpoint
    final_ckpt_path = os.path.join(args.ckpt_dir, f"sac_final_seed_{args.seed}.ckpt")
    save_checkpoint(final_ckpt_path, actor, qf1, qf2, qf1_target, qf2_target, args.total_timesteps, log_alpha=log_alpha)

    envs.close()
    writer.close()
