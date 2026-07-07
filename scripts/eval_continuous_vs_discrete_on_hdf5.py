#!/usr/bin/env python3
"""Compare continuous ACT and discrete ACT checkpoints on offline HDF5 trajectories.

This script does not execute a robot or simulator. It replays recorded HDF5
observations through both policies and compares predicted action chunks against
recorded actions. Metrics are reported overall and per task_id when available.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
RL_DIR = REPO_ROOT / "rl"
for path in (REPO_ROOT, RL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from actor_critic import load_act, parse_camera_names  # noqa: E402
from actor_critic_discrete import load_act_discrete  # noqa: E402


@dataclass
class MetricAccumulator:
    count: int = 0
    norm_l1_sum: float = 0.0
    norm_mse_sum: float = 0.0
    denorm_l1_sum: float = 0.0
    denorm_mse_sum: float = 0.0
    first_step_l1_sum: float = 0.0
    xyz_l2_sum: float = 0.0
    rot_l2_sum: float = 0.0
    bin_top1_sum: float = 0.0
    bin_top5_sum: float = 0.0
    per_dim_abs_sum: np.ndarray | None = None

    def add(
        self,
        pred_norm: np.ndarray,
        gt_norm: np.ndarray,
        pred_denorm: np.ndarray,
        gt_denorm: np.ndarray,
        valid_mask: np.ndarray,
        gt_bins: np.ndarray | None = None,
        pred_logits: np.ndarray | None = None,
    ) -> None:
        valid = valid_mask.astype(bool)
        if valid.ndim != 1:
            raise ValueError(f"valid_mask must be 1-D, got {valid_mask.shape}")
        if not valid.any():
            return

        pred_norm_v = pred_norm[valid]
        gt_norm_v = gt_norm[valid]
        pred_denorm_v = pred_denorm[valid]
        gt_denorm_v = gt_denorm[valid]
        n = int(pred_norm_v.shape[0])
        action_dim = int(pred_norm_v.shape[-1])

        norm_diff = pred_norm_v - gt_norm_v
        denorm_diff = pred_denorm_v - gt_denorm_v
        abs_denorm = np.abs(denorm_diff)

        self.count += n
        self.norm_l1_sum += float(np.abs(norm_diff).mean(axis=-1).sum())
        self.norm_mse_sum += float((norm_diff**2).mean(axis=-1).sum())
        self.denorm_l1_sum += float(abs_denorm.mean(axis=-1).sum())
        self.denorm_mse_sum += float((denorm_diff**2).mean(axis=-1).sum())
        self.first_step_l1_sum += float(np.abs(pred_denorm_v[0] - gt_denorm_v[0]).mean())

        if action_dim >= 3:
            self.xyz_l2_sum += float(np.linalg.norm(denorm_diff[:, :3], axis=-1).sum())
        if action_dim >= 6:
            self.rot_l2_sum += float(np.linalg.norm(denorm_diff[:, 3:6], axis=-1).sum())

        per_dim = abs_denorm.sum(axis=0)
        self.per_dim_abs_sum = per_dim if self.per_dim_abs_sum is None else self.per_dim_abs_sum + per_dim

        if gt_bins is not None and pred_logits is not None:
            gt_bins_v = gt_bins[valid]
            logits_v = pred_logits[valid]
            pred_bins = logits_v.argmax(axis=-1)
            self.bin_top1_sum += float((pred_bins == gt_bins_v).mean(axis=-1).sum())
            k = min(5, logits_v.shape[-1])
            topk = np.argpartition(logits_v, -k, axis=-1)[..., -k:]
            topk_hit = (topk == gt_bins_v[..., None]).any(axis=-1)
            self.bin_top5_sum += float(topk_hit.mean(axis=-1).sum())

    def summary(self) -> dict[str, Any]:
        if self.count == 0:
            return {"count": 0}
        out: dict[str, Any] = {
            "count": self.count,
            "norm_l1": self.norm_l1_sum / self.count,
            "norm_mse": self.norm_mse_sum / self.count,
            "denorm_l1": self.denorm_l1_sum / self.count,
            "denorm_mse": self.denorm_mse_sum / self.count,
            "first_step_denorm_l1_mean_per_sample": self.first_step_l1_sum / self.count,
        }
        if self.xyz_l2_sum:
            out["xyz_l2"] = self.xyz_l2_sum / self.count
        if self.rot_l2_sum:
            out["rot_l2"] = self.rot_l2_sum / self.count
        if self.bin_top1_sum:
            out["bin_top1_acc"] = self.bin_top1_sum / self.count
        if self.bin_top5_sum:
            out["bin_top5_acc"] = self.bin_top5_sum / self.count
        if self.per_dim_abs_sum is not None:
            out["per_dim_abs"] = (self.per_dim_abs_sum / self.count).tolist()
        return out


@dataclass
class ModelEvalState:
    name: str
    policy: torch.nn.Module
    stats: dict[str, Any]
    chunk_size: int
    is_discrete: bool
    accum: MetricAccumulator = field(default_factory=MetricAccumulator)
    by_task: dict[int, MetricAccumulator] = field(default_factory=lambda: defaultdict(MetricAccumulator))


def load_stats(ckpt_dir: str | Path) -> dict[str, Any]:
    with (Path(ckpt_dir) / "dataset_stats.pkl").open("rb") as handle:
        return pickle.load(handle)


def np_stats(stats: dict[str, Any], key: str) -> np.ndarray:
    return np.asarray(stats[key], dtype=np.float32).reshape(-1)


def normalize_qpos(qpos: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    return (qpos.astype(np.float32) - np_stats(stats, "qpos_mean")) / np_stats(stats, "qpos_std")


def normalize_action(action: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    return (action.astype(np.float32) - np_stats(stats, "action_mean")) / np_stats(stats, "action_std")


def denormalize_action(action_norm: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    return action_norm.astype(np.float32) * np_stats(stats, "action_std") + np_stats(stats, "action_mean")


def make_image_tensor(images_by_camera: list[np.ndarray], device: torch.device) -> torch.Tensor:
    images = []
    for image in images_by_camera:
        arr = image[..., :3].astype(np.float32)
        if arr.max(initial=0) > 1.0:
            arr = arr / 255.0
        images.append(np.transpose(arr, (2, 0, 1)))
    return torch.from_numpy(np.stack(images, axis=0)).float().unsqueeze(0).to(device)


def contiguous_episode_paths(dataset_dir: Path, max_episodes: int | None) -> list[Path]:
    paths = []
    idx = 0
    while True:
        if max_episodes is not None and len(paths) >= max_episodes:
            break
        path = dataset_dir / f"episode_{idx}.hdf5"
        if not path.is_file():
            break
        paths.append(path)
        idx += 1
    return paths


def valid_timesteps(length: int, chunk_size: int, stride: int, max_samples: int | None) -> list[int]:
    upper = max(0, length - 1)
    timesteps = list(range(0, upper, max(1, stride)))
    if max_samples is not None:
        timesteps = timesteps[:max_samples]
    return timesteps


def action_chunk(action: np.ndarray, start: int, horizon: int, action_offset: int) -> tuple[np.ndarray, np.ndarray]:
    action_start = max(0, start + action_offset)
    chunk = np.zeros((horizon, action.shape[1]), dtype=np.float32)
    valid = np.zeros((horizon,), dtype=bool)
    end = min(action_start + horizon, action.shape[0])
    length = max(0, end - action_start)
    if length > 0:
        chunk[:length] = action[action_start:end]
        valid[:length] = True
    return chunk, valid


def discrete_gt_bins(policy: Any, gt_norm: np.ndarray, device: torch.device) -> np.ndarray:
    tensor = torch.from_numpy(gt_norm).float().unsqueeze(0).to(device)
    return policy.normalized_action_to_bins(tensor).squeeze(0).detach().cpu().numpy()


def evaluate_one_model(
    model_state: ModelEvalState,
    qpos_raw: np.ndarray,
    images_by_camera: list[np.ndarray],
    gt_action_raw: np.ndarray,
    valid: np.ndarray,
    task_id: int,
    device: torch.device,
    topk_logits: bool,
) -> dict[str, Any]:
    stats = model_state.stats
    expected_state_dim = len(np_stats(stats, "qpos_mean"))
    expected_action_dim = len(np_stats(stats, "action_mean"))
    if qpos_raw.shape[-1] < expected_state_dim:
        raise ValueError(f"qpos dim {qpos_raw.shape[-1]} < model state_dim {expected_state_dim}")
    if gt_action_raw.shape[-1] != expected_action_dim:
        raise ValueError(
            f"action dim mismatch for {model_state.name}: dataset has {gt_action_raw.shape[-1]}, "
            f"model expects {expected_action_dim}"
        )

    qpos_norm = normalize_qpos(qpos_raw[:expected_state_dim], stats)
    gt_norm = normalize_action(gt_action_raw, stats)
    qpos_tensor = torch.from_numpy(qpos_norm).float().unsqueeze(0).to(device)
    image_tensor = make_image_tensor(images_by_camera, device)

    pred_logits_np: np.ndarray | None = None
    gt_bins_np: np.ndarray | None = None
    with torch.inference_mode():
        if model_state.is_discrete:
            logits, _ = model_state.policy._heads(  # noqa: SLF001 - evaluation script needs logits
                qpos_tensor,
                image_tensor,
                action_horizon=gt_action_raw.shape[0],
            )
            pred_norm_t = model_state.policy.action_bins_to_normalized_action(logits.argmax(dim=-1))
            pred_norm = pred_norm_t.squeeze(0).detach().cpu().numpy()
            if topk_logits:
                pred_logits_np = logits.squeeze(0).detach().cpu().numpy()
                gt_bins_np = discrete_gt_bins(model_state.policy, gt_norm, device)
        else:
            pred_norm_t = model_state.policy.forward(
                qpos_tensor,
                image_tensor,
                action_horizon=gt_action_raw.shape[0],
            )
            pred_norm = pred_norm_t.squeeze(0).detach().cpu().numpy()

    pred_denorm = denormalize_action(pred_norm, stats)
    gt_denorm = gt_action_raw.astype(np.float32)
    model_state.accum.add(pred_norm, gt_norm, pred_denorm, gt_denorm, valid, gt_bins_np, pred_logits_np)
    model_state.by_task[int(task_id)].add(pred_norm, gt_norm, pred_denorm, gt_denorm, valid, gt_bins_np, pred_logits_np)

    valid_count = int(valid.sum())
    denorm_l1 = float(np.abs(pred_denorm[valid] - gt_denorm[valid]).mean()) if valid_count else float("nan")
    first_step_l1 = float(np.abs(pred_denorm[0] - gt_denorm[0]).mean()) if valid_count else float("nan")
    return {
        f"{model_state.name}_denorm_l1": denorm_l1,
        f"{model_state.name}_first_step_l1": first_step_l1,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, help="HDF5 directory containing episode_*.hdf5")
    parser.add_argument("--continuous-ckpt-dir", default="", help="continuous ACT checkpoint directory")
    parser.add_argument("--continuous-ckpt-name", default="policy_best.ckpt")
    parser.add_argument("--discrete-ckpt-dir", default="", help="discrete ACT checkpoint directory")
    parser.add_argument("--discrete-ckpt-name", default="policy_best.ckpt")
    parser.add_argument("--camera-names", default="", help="comma-separated camera names; defaults to HDF5 cameras")
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--max-samples-per-episode", type=int, default=20)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=None, help="action chunk horizon; defaults to min model chunk size")
    parser.add_argument("--action-offset", type=int, default=0, help="label action starts at t + action_offset")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-csv", default="", help="optional per-sample CSV path")
    parser.add_argument("--output-json", default="", help="optional summary JSON path")
    parser.add_argument("--no-topk", action="store_true", help="skip discrete top-k metrics")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    model_states: list[ModelEvalState] = []
    camera_names = parse_camera_names(args.camera_names) if args.camera_names else []

    if args.continuous_ckpt_dir:
        cont_stats = load_stats(args.continuous_ckpt_dir)
        if not camera_names:
            raise ValueError("--camera-names is required when evaluating checkpoints without task config")
        cont_policy, cont_loaded_stats, cont_chunk = load_act(
            args.continuous_ckpt_dir,
            args.continuous_ckpt_name,
            camera_names,
            device,
        )
        model_states.append(
            ModelEvalState("continuous", cont_policy, cont_loaded_stats or cont_stats, cont_chunk, is_discrete=False)
        )

    if args.discrete_ckpt_dir:
        if not camera_names:
            raise ValueError("--camera-names is required when evaluating checkpoints without task config")
        disc_policy, disc_stats, disc_chunk = load_act_discrete(
            args.discrete_ckpt_dir,
            args.discrete_ckpt_name,
            camera_names,
            device,
        )
        model_states.append(ModelEvalState("discrete", disc_policy, disc_stats, disc_chunk, is_discrete=True))

    if not model_states:
        raise ValueError("provide at least one of --continuous-ckpt-dir or --discrete-ckpt-dir")

    horizon = args.horizon or min(state.chunk_size for state in model_states)
    if horizon <= 0:
        raise ValueError("horizon must be positive")

    dataset_dir = Path(args.dataset_dir)
    episode_paths = contiguous_episode_paths(dataset_dir, args.num_episodes)
    if not episode_paths:
        raise FileNotFoundError(f"No episode_*.hdf5 found in {dataset_dir}")

    csv_handle = None
    csv_writer = None
    if args.output_csv:
        csv_path = Path(args.output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_handle = csv_path.open("w", newline="")
        fieldnames = ["episode", "t", "task_id", "valid_steps"]
        for state in model_states:
            fieldnames.extend([f"{state.name}_denorm_l1", f"{state.name}_first_step_l1"])
        csv_writer = csv.DictWriter(csv_handle, fieldnames=fieldnames)
        csv_writer.writeheader()

    try:
        sample_count = 0
        for episode_idx, episode_path in enumerate(episode_paths):
            with h5py.File(episode_path, "r") as root:
                task_id = int(root.attrs["task_id"]) if "task_id" in root.attrs else 0
                qpos_all = root["/observations/qpos"][()]
                action_all = root["/action"][()]
                if not camera_names:
                    camera_names = list(root["/observations/images"].keys())
                missing = [name for name in camera_names if f"/observations/images/{name}" not in root]
                if missing:
                    raise KeyError(f"{episode_path} missing camera(s): {missing}")
                image_dsets = {name: root[f"/observations/images/{name}"] for name in camera_names}
                timesteps = valid_timesteps(len(action_all), horizon, args.stride, args.max_samples_per_episode)

                for t in timesteps:
                    gt_chunk, valid = action_chunk(action_all, t, horizon, args.action_offset)
                    if not valid.any():
                        continue
                    images = [image_dsets[name][t] for name in camera_names]
                    row: dict[str, Any] = {
                        "episode": episode_idx,
                        "t": t,
                        "task_id": task_id,
                        "valid_steps": int(valid.sum()),
                    }
                    for state in model_states:
                        row.update(
                            evaluate_one_model(
                                state,
                                qpos_all[t],
                                images,
                                gt_chunk,
                                valid,
                                task_id,
                                device,
                                topk_logits=not args.no_topk,
                            )
                        )
                    if csv_writer is not None:
                        csv_writer.writerow(row)
                    sample_count += 1

            print(f"evaluated episode {episode_idx}: {episode_path.name}")
    finally:
        if csv_handle is not None:
            csv_handle.close()

    summary: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "num_episodes": len(episode_paths),
        "num_samples": sample_count,
        "camera_names": camera_names,
        "horizon": horizon,
        "stride": args.stride,
        "models": {},
    }
    for state in model_states:
        summary["models"][state.name] = {
            "overall": state.accum.summary(),
            "by_task_id": {str(task_id): acc.summary() for task_id, acc in sorted(state.by_task.items())},
        }

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.output_json:
        json_path = Path(args.output_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote summary to {json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
