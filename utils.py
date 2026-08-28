import numpy as np
import torch
import os
import h5py
from torch.utils.data import DataLoader

import IPython
e = IPython.embed


def _validate_min_delta_xyz_m(min_delta_xyz_m):
    """Return non-negative XYZ action thresholds in metres."""
    if min_delta_xyz_m is None:
        values = np.zeros(3, dtype=np.float32)
    else:
        values = np.asarray(min_delta_xyz_m, dtype=np.float32).reshape(-1)
    if values.shape != (3,):
        raise ValueError(
            f'min_delta_xyz_m must contain exactly 3 values, got shape {values.shape}'
        )
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(f'min_delta_xyz_m must be finite and non-negative, got {values}')
    return values


def xyz_action_valid_mask(actions, min_delta_xyz_m):
    """Keep an action when any translation axis reaches its own threshold.

    Rotation dimensions never participate in this decision. The returned mask
    has the action leading dimensions, i.e. [T] for an action array [T, D].
    """
    actions = np.asarray(actions)
    if actions.ndim < 2 or actions.shape[-1] < 3:
        raise ValueError(f'actions must have shape [..., D] with D >= 3, got {actions.shape}')
    thresholds = _validate_min_delta_xyz_m(min_delta_xyz_m)
    return np.any(np.abs(actions[..., :3]) >= thresholds, axis=-1)


class EpisodicDataset(torch.utils.data.Dataset):
    def __init__(self, episode_ids, dataset_dir, camera_names, norm_stats,
                 max_episode_len=None, action_offset=None, no_qpos=False,
                 min_delta_xyz_m=None):
        super(EpisodicDataset).__init__()
        self.episode_ids = episode_ids
        self.dataset_dir = dataset_dir
        self.camera_names = camera_names
        self.norm_stats = norm_stats
        self.max_episode_len = max_episode_len
        self.action_offset = action_offset
        self.no_qpos = bool(no_qpos)
        self.min_delta_xyz_m = _validate_min_delta_xyz_m(min_delta_xyz_m)
        self.is_sim = None
        self.__getitem__(0) # initialize self.is_sim

    def __len__(self):
        return len(self.episode_ids)

    def __getitem__(self, index):
        sample_full_episode = False # hardcode

        episode_id = self.episode_ids[index]
        dataset_path = os.path.join(self.dataset_dir, f'episode_{episode_id}.hdf5')
        with h5py.File(dataset_path, 'r') as root:
            is_sim = root.attrs['sim']
            task_id = int(root.attrs['task_id']) if 'task_id' in root.attrs else 0
            original_action_shape = root['/action'].shape
            episode_len = original_action_shape[0]
            action_dim = original_action_shape[1]
            max_episode_len = self.max_episode_len or episode_len
            if sample_full_episode:
                start_ts = 0
            else:
                start_ts = np.random.choice(episode_len)
            # get observation at start_ts only
            qpos = root['/observations/qpos'][start_ts]
            # qvel is unused by ACT training; tolerate datasets that omit it
            # (e.g. command-delta packs that only store images + qpos + action).
            if 'qvel' in root['/observations']:
                _ = root['/observations/qvel'][start_ts]
            image_dict = dict()
            for cam_name in self.camera_names:
                image_dict[cam_name] = root[f'/observations/images/{cam_name}'][start_ts]
            # get all actions after and including start_ts
            if self.action_offset is None:
                action_offset = 0 if is_sim else -1 # old real-robot data used a one-step alignment hack
            else:
                action_offset = self.action_offset
            action_start = max(0, start_ts + action_offset)
            action = root['/action'][action_start:]
            action_len = min(len(action), max_episode_len)

        self.is_sim = is_sim
        padded_action = np.zeros((max_episode_len, action_dim), dtype=np.float32)
        padded_action[:action_len] = action[:action_len]
        is_pad = np.zeros(max_episode_len)
        is_pad[action_len:] = 1
        if action_len > 0:
            # Keep the complete timeline, but mask a translation only when all
            # three axes are below their own thresholds.
            xyz_valid = xyz_action_valid_mask(
                padded_action[:action_len], self.min_delta_xyz_m
            )
            is_pad[:action_len] = ~xyz_valid

        # new axis for different cameras
        all_cam_images = []
        for cam_name in self.camera_names:
            all_cam_images.append(image_dict[cam_name])
        all_cam_images = np.stack(all_cam_images, axis=0)

        # construct observations
        image_data = torch.from_numpy(all_cam_images)
        qpos_data = torch.from_numpy(qpos).float()
        action_data = torch.from_numpy(padded_action).float()
        is_pad = torch.from_numpy(is_pad).bool()

        # channel last
        image_data = torch.einsum('k h w c -> k c h w', image_data)

        # normalize image and change dtype to float
        image_data = image_data / 255.0
        # Discrete ACT uses physical actions + bin table; skip action normalization.
        if self.norm_stats.get("normalize_action", True):
            action_data = (action_data - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]
        if self.no_qpos:
            # Keep ACT state_dim / Linear shape, but withhold TCP proprio from the network.
            qpos_data = torch.zeros_like(qpos_data)
        else:
            qpos_data = (qpos_data - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]

        task_id_data = torch.tensor(task_id, dtype=torch.long)

        return image_data, qpos_data, action_data, is_pad, task_id_data


def compute_per_dim_action_bin_bounds(all_action_data, pad_frac=0.05, min_abs=1e-6):
    """Per-dim physical bin bounds from raw actions: symmetric ±(abs_max * (1+pad)).

    all_action_data: torch.Tensor [N, D]
    Returns (lower_list, upper_list) length D.
    """
    if all_action_data.ndim != 2:
        raise ValueError(f"expected [N, D] actions, got shape {tuple(all_action_data.shape)}")
    amax = all_action_data.abs().amax(dim=0)
    amax = torch.clamp(amax, min=float(min_abs))
    scale = amax * (1.0 + float(pad_frac))
    lower = (-scale).detach().cpu().tolist()
    upper = scale.detach().cpu().tolist()
    for i, (lo, hi) in enumerate(zip(lower, upper)):
        if not (lo < hi):
            raise ValueError(f"invalid bin bound at dim {i}: [{lo}, {hi}]")
    return lower, upper


def load_action_bin_table(path):
    """Load 2x6 action bin bounds CSV (physical units for discrete ACT).

    Expected format (comment lines starting with # ignored):
        dx,dy,dz,drx,dry,drz
        <min...>,...     # lower row
        <max...>,...     # upper row
    """
    from pathlib import Path

    table_path = Path(path)
    if not table_path.is_file():
        raise FileNotFoundError(f"action bin table not found: {table_path}")

    rows = []
    with table_path.open(encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            try:
                values = [float(p) for p in parts]
            except ValueError:
                continue
            if len(values) != 6:
                raise ValueError(
                    f"{table_path}: expected 6 columns per data row, got {len(values)} in: {line}"
                )
            rows.append(values)

    if len(rows) != 2:
        raise ValueError(
            f"{table_path}: expected exactly 2 numeric rows (lower, upper), got {len(rows)}"
        )
    lower, upper = rows[0], rows[1]
    for i, (lo, hi) in enumerate(zip(lower, upper)):
        if lo >= hi:
            raise ValueError(f"{table_path}: lower[{i}]={lo} must be < upper[{i}]={hi}")
    return lower, upper


def save_action_bin_table(path, lower, upper, source_note=""):
    """Write 2x6 physical action bin bounds CSV (usually next to the checkpoint)."""
    from pathlib import Path

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    note = source_note.strip()
    lines = [
        "# Discrete ACT physical action bin bounds (per-dim).",
        "# Row1 = lower bound (action_bin_min), Row2 = upper bound (action_bin_max)",
        "# Columns: dx, dy, dz, drx, dry, drz",
        "# Units: raw action (meters for xyz, radians for rpy); no action normalization.",
    ]
    if note:
        lines.append(f"# Source: {note}")
    lines.append("dx,dy,dz,drx,dry,drz")
    lines.append(",".join(f"{float(v):.10g}" for v in lower))
    lines.append(",".join(f"{float(v):.10g}" for v in upper))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(out_path)


def resolve_action_denorm_stats(stats):
    """Return (action_mean, action_std, normalize_action) for post-process.

    Discrete ACT is physical-only: always identity denorm (mean=0, std=1).
    Continuous ACT still uses dataset action_mean/std.
    """
    action_type = str(stats.get("action_type", "continuous"))
    if action_type == "discrete":
        if stats.get("normalize_action", False) is True:
            raise RuntimeError(
                "离散权重要求 normalize_action=False（物理 action 空间）。"
                "请使用当前 RUN_BRUSH/03_train_discrete.sh 重新训练。"
            )
        ref = stats.get("action_bin_min", stats.get("action_mean", [0.0] * 6))
        dim = int(np.asarray(ref, dtype=np.float64).reshape(-1).shape[0])
        return (
            np.zeros((dim,), dtype=np.float32),
            np.ones((dim,), dtype=np.float32),
            False,
        )

    action_mean = np.asarray(stats["action_mean"], dtype=np.float32)
    action_std = np.asarray(stats["action_std"], dtype=np.float32)
    return action_mean, action_std, True


def resolve_discrete_bin_bounds(ckpt_dir, stats, cli_min=None, cli_max=None, require_csv=True):
    """Resolve per-dim physical bin bounds for discrete ACT.

    Priority:
      1) explicit CLI min/max (both set)
      2) {ckpt_dir}/action_bin_bounds.csv  (required by default)
      3) stats action_bin_min/max only if require_csv=False
    Returns (lower, upper, source_str).
    """
    from pathlib import Path

    if cli_min is not None and cli_max is not None:
        return cli_min, cli_max, "cli --action_bin_min/max"

    ckpt_path = Path(ckpt_dir)
    table_path = ckpt_path / "action_bin_bounds.csv"
    if table_path.is_file():
        lower, upper = load_action_bin_table(table_path)
        return lower, upper, str(table_path)

    if require_csv:
        raise FileNotFoundError(
            f"离散推理/评估需要物理范围表: {table_path}\n"
            f"请用 RUN_BRUSH/03_train_discrete.sh 训练（会自动写入该文件）。"
        )

    if "action_bin_min" in stats and "action_bin_max" in stats:
        return stats["action_bin_min"], stats["action_bin_max"], str(ckpt_path / "dataset_stats.pkl")

    raise FileNotFoundError(
        f"No discrete bin bounds under {ckpt_path} "
        f"(need action_bin_bounds.csv or action_bin_min/max in dataset_stats.pkl)"
    )


def get_norm_stats(dataset_dir, num_episodes, action_bin_pad_frac=0.05,
                   min_delta_xyz_m=None):
    min_delta_xyz_m = _validate_min_delta_xyz_m(min_delta_xyz_m)
    all_qpos_data = []
    all_action_data = []
    episode_lens = []
    for episode_idx in range(num_episodes):
        dataset_path = os.path.join(dataset_dir, f'episode_{episode_idx}.hdf5')
        with h5py.File(dataset_path, 'r') as root:
            qpos = root['/observations/qpos'][()]
            action = root['/action'][()]
        all_qpos_data.append(torch.from_numpy(qpos))
        all_action_data.append(torch.from_numpy(action))
        episode_lens.append(action.shape[0])
    all_qpos_data = torch.cat(all_qpos_data, dim=0)
    all_action_data = torch.cat(all_action_data, dim=0)

    action_valid_np = xyz_action_valid_mask(all_action_data.numpy(), min_delta_xyz_m)
    action_valid = torch.from_numpy(action_valid_np)
    action_total_count = int(all_action_data.shape[0])
    action_retained_count = int(action_valid.sum().item())
    action_filtered_count = action_total_count - action_retained_count
    if action_retained_count == 0:
        thresholds_mm = (min_delta_xyz_m * 1000.0).tolist()
        raise ValueError(
            'XYZ action filtering removed every action; lower the thresholds. '
            f'min_delta_xyz_mm={thresholds_mm}'
        )
    filtered_action_data = all_action_data[action_valid]

    # Stats and discrete bin bounds use retained actions only.
    action_mean = filtered_action_data.mean(dim=0, keepdim=True)
    action_std = filtered_action_data.std(dim=0, keepdim=True, unbiased=False)
    action_std = torch.clip(action_std, 1e-2, np.inf) # clipping

    # normalize qpos data
    qpos_mean = all_qpos_data.mean(dim=0, keepdim=True)
    qpos_std = all_qpos_data.std(dim=0, keepdim=True, unbiased=False)
    qpos_std = torch.clip(qpos_std, 1e-2, np.inf) # clipping

    # Physical per-dim bin bounds for discrete ACT (same timing as mean/std).
    action_bin_min, action_bin_max = compute_per_dim_action_bin_bounds(
        filtered_action_data, pad_frac=action_bin_pad_frac
    )

    stats = {"action_mean": action_mean.numpy().squeeze(), "action_std": action_std.numpy().squeeze(),
             "qpos_mean": qpos_mean.numpy().squeeze(), "qpos_std": qpos_std.numpy().squeeze(),
             "action_bin_min": action_bin_min, "action_bin_max": action_bin_max,
             "action_bin_pad_frac": float(action_bin_pad_frac),
             "min_delta_xyz_m": min_delta_xyz_m.astype(np.float64),
             "min_delta_xyz_mm": (min_delta_xyz_m * 1000.0).astype(np.float64),
             "action_filter_rule": "keep_if_any_abs_xyz_gte_own_threshold",
             "action_filter_total_count": action_total_count,
             "action_filter_retained_count": action_retained_count,
             "action_filter_filtered_count": action_filtered_count,
             "action_filter_retained_percent": 100.0 * action_retained_count / action_total_count,
             "action_filter_filtered_percent": 100.0 * action_filtered_count / action_total_count,
             "example_qpos": qpos, "episode_lens": episode_lens, "max_episode_len": max(episode_lens)}

    return stats


def load_data(dataset_dir, num_episodes, camera_names, batch_size_train, batch_size_val,
              max_episode_len=None, action_offset=None, no_qpos=False,
              normalize_action=True, min_delta_xyz_m=None):
    print(f'\nData from: {dataset_dir}\n')
    # obtain train test split
    train_ratio = 0.8
    shuffled_indices = np.random.permutation(num_episodes)
    train_indices = shuffled_indices[:int(train_ratio * num_episodes)]
    val_indices = shuffled_indices[int(train_ratio * num_episodes):]

    # obtain normalization stats for qpos and action (+ physical bin bounds)
    min_delta_xyz_m = _validate_min_delta_xyz_m(min_delta_xyz_m)
    norm_stats = get_norm_stats(
        dataset_dir, num_episodes, min_delta_xyz_m=min_delta_xyz_m
    )
    norm_stats["normalize_action"] = bool(normalize_action)
    if max_episode_len is None:
        max_episode_len = norm_stats["max_episode_len"]
    if no_qpos:
        print('no_qpos=1: network state input will be zeros (TCP proprio withheld)')
    if not normalize_action:
        print('normalize_action=0: dataset returns raw physical actions (discrete bin space)')
    thresholds_mm = norm_stats['min_delta_xyz_mm']
    print(
        'XYZ action filter: keep when '
        f'|dx|>={thresholds_mm[0]:.3f} mm OR '
        f'|dy|>={thresholds_mm[1]:.3f} mm OR '
        f'|dz|>={thresholds_mm[2]:.3f} mm'
    )
    print(
        'XYZ action filter counts: '
        f"retained={norm_stats['action_filter_retained_count']}/"
        f"{norm_stats['action_filter_total_count']} "
        f"({norm_stats['action_filter_retained_percent']:.2f}%), "
        f"filtered={norm_stats['action_filter_filtered_count']} "
        f"({norm_stats['action_filter_filtered_percent']:.2f}%)"
    )

    # construct dataset and dataloader
    train_dataset = EpisodicDataset(
        train_indices, dataset_dir, camera_names, norm_stats, max_episode_len,
        action_offset, no_qpos=no_qpos, min_delta_xyz_m=min_delta_xyz_m
    )
    val_dataset = EpisodicDataset(
        val_indices, dataset_dir, camera_names, norm_stats, max_episode_len,
        action_offset, no_qpos=no_qpos, min_delta_xyz_m=min_delta_xyz_m
    )
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size_train, shuffle=True, pin_memory=True, num_workers=1, prefetch_factor=1)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size_val, shuffle=True, pin_memory=True, num_workers=1, prefetch_factor=1)

    return train_dataloader, val_dataloader, norm_stats, train_dataset.is_sim


### env utils

def sample_box_pose():
    x_range = [0.0, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    cube_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    cube_quat = np.array([1, 0, 0, 0])
    return np.concatenate([cube_position, cube_quat])

def sample_insertion_pose():
    # Peg
    x_range = [0.1, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    peg_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    peg_quat = np.array([1, 0, 0, 0])
    peg_pose = np.concatenate([peg_position, peg_quat])

    # Socket
    x_range = [-0.2, -0.1]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    socket_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    socket_quat = np.array([1, 0, 0, 0])
    socket_pose = np.concatenate([socket_position, socket_quat])

    return peg_pose, socket_pose

### helper functions

def compute_dict_mean(epoch_dicts):
    result = {k: None for k in epoch_dicts[0]}
    num_items = len(epoch_dicts)
    for k in result:
        value_sum = 0
        for epoch_dict in epoch_dicts:
            value_sum += epoch_dict[k]
        result[k] = value_sum / num_items
    return result

def detach_dict(d):
    new_d = dict()
    for k, v in d.items():
        new_d[k] = v.detach()
    return new_d

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
