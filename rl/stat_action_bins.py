"""
Summarize action ranges for choosing discrete ACT bin limits.

Example:
    python rl/stat_action_bins.py --task-name draw_triangle_motionplanning
    python rl/stat_action_bins.py --dataset-dir /path/to/act_hdf5 --percentiles 1 99
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def count_contiguous_episodes(dataset_dir: Path) -> int:
    count = 0
    while (dataset_dir / f"episode_{count}.hdf5").exists():
        count += 1
    return count


def load_actions(dataset_dir: Path, num_episodes: int | None = None) -> np.ndarray:
    if num_episodes is None:
        num_episodes = count_contiguous_episodes(dataset_dir)
    if num_episodes <= 0:
        raise FileNotFoundError(f"No episode_*.hdf5 files found in {dataset_dir}")

    actions = []
    for episode_id in range(num_episodes):
        episode_path = dataset_dir / f"episode_{episode_id}.hdf5"
        if not episode_path.exists():
            raise FileNotFoundError(f"Missing contiguous episode file: {episode_path}")
        with h5py.File(episode_path, "r") as root:
            actions.append(root["/action"][()])
    return np.concatenate(actions, axis=0).astype(np.float64)


def get_dataset_dir(task_name: str | None, dataset_dir: str | None) -> Path:
    if dataset_dir is not None:
        return Path(dataset_dir)
    if task_name is None:
        raise ValueError("Provide either --dataset-dir or --task-name")

    from constants import TASK_CONFIGS, SIM_TASK_CONFIGS

    if task_name in TASK_CONFIGS:
        return Path(TASK_CONFIGS[task_name]["dataset_dir"])
    if task_name in SIM_TASK_CONFIGS:
        return Path(SIM_TASK_CONFIGS[task_name]["dataset_dir"])
    raise KeyError(f"Unknown task_name: {task_name}")


def clipped_std(actions: np.ndarray) -> np.ndarray:
    return np.clip(actions.std(axis=0, keepdims=True), 1e-2, np.inf)


def summarize(name: str, actions: np.ndarray, percentiles: tuple[float, float]) -> None:
    low_p, high_p = percentiles
    mins = actions.min(axis=0)
    maxs = actions.max(axis=0)
    lows = np.percentile(actions, low_p, axis=0)
    highs = np.percentile(actions, high_p, axis=0)

    print(f"\n{name}")
    print("dim | min | p{:.3g} | p{:.3g} | max".format(low_p, high_p))
    print("----|-----|--------|--------|-----")
    for dim, (min_v, low_v, high_v, max_v) in enumerate(zip(mins, lows, highs, maxs)):
        print(f"{dim:>3} | {min_v: .6f} | {low_v: .6f} | {high_v: .6f} | {max_v: .6f}")

    print(
        "all | "
        f"{actions.min(): .6f} | "
        f"{np.percentile(actions, low_p): .6f} | "
        f"{np.percentile(actions, high_p): .6f} | "
        f"{actions.max(): .6f}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-name", default="draw_triangle_motionplanning")
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--percentiles", type=float, nargs=2, default=(1.0, 99.0))
    return parser


def main(args: argparse.Namespace) -> None:
    dataset_dir = get_dataset_dir(args.task_name, args.dataset_dir)
    actions = load_actions(dataset_dir, args.num_episodes)
    action_mean = actions.mean(axis=0, keepdims=True)
    action_std = clipped_std(actions)
    normalized_actions = (actions - action_mean) / action_std

    print(f"Dataset: {dataset_dir}")
    print(f"Transitions: {actions.shape[0]}, action_dim: {actions.shape[1]}")
    summarize("Raw action", actions, tuple(args.percentiles))
    summarize("Normalized action", normalized_actions, tuple(args.percentiles))


if __name__ == "__main__":
    main(build_parser().parse_args())
