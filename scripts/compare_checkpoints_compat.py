#!/usr/bin/env python3
"""Compare two ACT checkpoints structurally and optionally run a forced compatibility probe.

This script is intentionally separate from the normal evaluation scripts.

It supports two levels of comparison:

1. Checkpoint structure / weight comparison
   - parameter counts
   - state_dict key overlap
   - shape mismatches
   - cosine / relative L2 / mean absolute diff for same-name same-shape tensors

2. Forced compatibility probe on an HDF5 dataset
   This is a stress test, not a fair policy benchmark. It can run a DrawTriangle
   discrete ACT checkpoint on brush HDF5 observations by applying explicit
   adapters:

   - A continuous brush policy uses the real brush cameras and 6D qpos/action.
   - B discrete policy can be built with the brush camera names, so the same
     shared image backbone processes three real cameras even if B was trained
     with base_camera.
   - B qpos is made 7D by padding a neutral final dimension.
   - B output is mapped back to 6D brush space by reinterpreting B normalized
     first-six actions as brush-normalized first-six actions.

The compatibility metrics should be reported as "domain-transfer probe" results,
not as proof that the two policies are directly comparable.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
RL_DIR = REPO_ROOT / "rl"
for path in (REPO_ROOT, RL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from actor_critic import MODEL_DEFAULTS, infer_chunk_size, parse_camera_names, strip_policy_prefix  # noqa: E402
from actor_critic_discrete import infer_num_action_bins, load_act_discrete  # noqa: E402
from detr.models import build_ACT_model  # noqa: E402


@dataclass
class WeightCompareSummary:
    same_shape_count: int = 0
    same_shape_numel: int = 0
    compared_numel: int = 0
    cos_sum_weighted: float = 0.0
    rel_l2_sum_weighted: float = 0.0
    mean_abs_sum_weighted: float = 0.0
    top_changed: list[dict[str, Any]] = field(default_factory=list)

    def add(self, key: str, a: torch.Tensor, b: torch.Tensor) -> None:
        if not torch.is_floating_point(a) or not torch.is_floating_point(b):
            return
        av = a.detach().float().reshape(-1).cpu()
        bv = b.detach().float().reshape(-1).cpu()
        numel = int(av.numel())
        if numel == 0:
            return
        diff = av - bv
        a_norm = float(torch.linalg.vector_norm(av).item())
        diff_norm = float(torch.linalg.vector_norm(diff).item())
        b_norm = float(torch.linalg.vector_norm(bv).item())
        denom = max(a_norm, b_norm, 1e-12)
        rel_l2 = diff_norm / denom
        cos = float(torch.nn.functional.cosine_similarity(av, bv, dim=0).item()) if numel > 1 else float("nan")
        mean_abs = float(diff.abs().mean().item())

        self.compared_numel += numel
        self.cos_sum_weighted += (0.0 if math.isnan(cos) else cos) * numel
        self.rel_l2_sum_weighted += rel_l2 * numel
        self.mean_abs_sum_weighted += mean_abs * numel
        self.top_changed.append(
            {
                "key": key,
                "numel": numel,
                "shape": list(a.shape),
                "cosine": cos,
                "relative_l2": rel_l2,
                "mean_abs_diff": mean_abs,
            }
        )

    def summary(self, top_k: int) -> dict[str, Any]:
        self.top_changed.sort(key=lambda item: item["relative_l2"], reverse=True)
        if self.compared_numel == 0:
            return {"compared_float_numel": 0}
        return {
            "compared_float_numel": self.compared_numel,
            "weighted_cosine_mean": self.cos_sum_weighted / self.compared_numel,
            "weighted_relative_l2_mean": self.rel_l2_sum_weighted / self.compared_numel,
            "weighted_mean_abs_diff": self.mean_abs_sum_weighted / self.compared_numel,
            "top_changed_same_shape_tensors": self.top_changed[:top_k],
        }


@dataclass
class CompatAccumulator:
    samples: int = 0
    steps: int = 0
    a_gt_l1_sum: float = 0.0
    b_gt_l1_sum: float = 0.0
    a_b_l1_sum: float = 0.0
    a_gt_mse_sum: float = 0.0
    b_gt_mse_sum: float = 0.0
    a_b_mse_sum: float = 0.0
    first_a_gt_l1_sum: float = 0.0
    first_b_gt_l1_sum: float = 0.0
    first_a_b_l1_sum: float = 0.0
    per_dim_a_gt_abs_sum: np.ndarray | None = None
    per_dim_b_gt_abs_sum: np.ndarray | None = None
    per_dim_a_b_abs_sum: np.ndarray | None = None

    def add(self, a_pred: np.ndarray, b_pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> None:
        valid = valid.astype(bool)
        if not valid.any():
            return
        a_v = a_pred[valid]
        b_v = b_pred[valid]
        gt_v = gt[valid]
        n = int(a_v.shape[0])

        a_gt = a_v - gt_v
        b_gt = b_v - gt_v
        a_b = a_v - b_v
        self.samples += 1
        self.steps += n
        self.a_gt_l1_sum += float(np.abs(a_gt).mean(axis=-1).sum())
        self.b_gt_l1_sum += float(np.abs(b_gt).mean(axis=-1).sum())
        self.a_b_l1_sum += float(np.abs(a_b).mean(axis=-1).sum())
        self.a_gt_mse_sum += float((a_gt**2).mean(axis=-1).sum())
        self.b_gt_mse_sum += float((b_gt**2).mean(axis=-1).sum())
        self.a_b_mse_sum += float((a_b**2).mean(axis=-1).sum())
        self.first_a_gt_l1_sum += float(np.abs(a_pred[0] - gt[0]).mean())
        self.first_b_gt_l1_sum += float(np.abs(b_pred[0] - gt[0]).mean())
        self.first_a_b_l1_sum += float(np.abs(a_pred[0] - b_pred[0]).mean())

        per_a_gt = np.abs(a_gt).sum(axis=0)
        per_b_gt = np.abs(b_gt).sum(axis=0)
        per_a_b = np.abs(a_b).sum(axis=0)
        self.per_dim_a_gt_abs_sum = per_a_gt if self.per_dim_a_gt_abs_sum is None else self.per_dim_a_gt_abs_sum + per_a_gt
        self.per_dim_b_gt_abs_sum = per_b_gt if self.per_dim_b_gt_abs_sum is None else self.per_dim_b_gt_abs_sum + per_b_gt
        self.per_dim_a_b_abs_sum = per_a_b if self.per_dim_a_b_abs_sum is None else self.per_dim_a_b_abs_sum + per_a_b

    def summary(self) -> dict[str, Any]:
        if self.steps == 0:
            return {"samples": 0, "steps": 0}
        out: dict[str, Any] = {
            "samples": self.samples,
            "steps": self.steps,
            "a_vs_gt_l1": self.a_gt_l1_sum / self.steps,
            "b_compat_vs_gt_l1": self.b_gt_l1_sum / self.steps,
            "a_vs_b_compat_l1": self.a_b_l1_sum / self.steps,
            "a_vs_gt_mse": self.a_gt_mse_sum / self.steps,
            "b_compat_vs_gt_mse": self.b_gt_mse_sum / self.steps,
            "a_vs_b_compat_mse": self.a_b_mse_sum / self.steps,
            "first_step_a_vs_gt_l1": self.first_a_gt_l1_sum / self.samples,
            "first_step_b_compat_vs_gt_l1": self.first_b_gt_l1_sum / self.samples,
            "first_step_a_vs_b_compat_l1": self.first_a_b_l1_sum / self.samples,
        }
        if self.per_dim_a_gt_abs_sum is not None:
            out["per_dim_a_vs_gt_abs"] = (self.per_dim_a_gt_abs_sum / self.steps).tolist()
        if self.per_dim_b_gt_abs_sum is not None:
            out["per_dim_b_compat_vs_gt_abs"] = (self.per_dim_b_gt_abs_sum / self.steps).tolist()
        if self.per_dim_a_b_abs_sum is not None:
            out["per_dim_a_vs_b_compat_abs"] = (self.per_dim_a_b_abs_sum / self.steps).tolist()
        return out


class BrushACTInference(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1))

    def _normalize_image(self, image: torch.Tensor) -> torch.Tensor:
        return (image - self.image_mean) / self.image_std

    def forward(
        self,
        qpos: torch.Tensor,
        image: torch.Tensor,
        task_id: torch.Tensor,
        action_horizon: int | None = None,
    ) -> torch.Tensor:
        image = self._normalize_image(image)
        action_hat, _, _ = self.model(qpos, image, None, task_id=task_id)
        if action_horizon is not None:
            action_hat = action_hat[:, :action_horizon]
        return action_hat


def detect_num_tasks(state_dict: dict[str, torch.Tensor]) -> int:
    if "model.task_embed.weight" in state_dict:
        return int(state_dict["model.task_embed.weight"].shape[0])
    return 0


def load_brush_act(
    ckpt_dir: str | Path,
    ckpt_name: str,
    camera_names: list[str],
    device: torch.device,
) -> tuple[BrushACTInference, dict[str, Any], int, int]:
    ckpt_path = Path(ckpt_dir) / ckpt_name
    stats_path = Path(ckpt_dir) / "dataset_stats.pkl"
    state_dict = torch.load(ckpt_path, map_location=device)
    with stats_path.open("rb") as handle:
        stats = pickle.load(handle)

    chunk_size = infer_chunk_size(state_dict)
    state_dim = stats_dim(stats, "qpos_mean")
    num_tasks = detect_num_tasks(state_dict)
    policy_config = argparse.Namespace(
        **MODEL_DEFAULTS,
        num_queries=chunk_size,
        camera_names=camera_names,
        state_dim=state_dim,
        num_tasks=num_tasks,
    )
    model = build_ACT_model(policy_config)
    print(model.load_state_dict(strip_policy_prefix(state_dict)))
    policy = BrushACTInference(model)
    policy.to(device)
    policy.eval()
    print(
        f"Loaded brush ACT from {ckpt_path} "
        f"(chunk_size={chunk_size}, state_dim={state_dim}, num_tasks={num_tasks})"
    )
    return policy, stats, chunk_size, num_tasks


def load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def load_checkpoint(ckpt_dir: str | Path, ckpt_name: str, device: torch.device) -> dict[str, torch.Tensor]:
    ckpt_path = Path(ckpt_dir) / ckpt_name
    state = torch.load(ckpt_path, map_location=device)
    if not isinstance(state, dict):
        raise TypeError(f"Expected {ckpt_path} to contain a state_dict dict, got {type(state)!r}")
    return state


def stats_dim(stats: dict[str, Any], key: str) -> int:
    return int(np.asarray(stats[key]).reshape(-1).shape[0])


def checkpoint_metadata(
    ckpt_dir: str | Path,
    ckpt_name: str,
    state: dict[str, torch.Tensor],
    stats: dict[str, Any],
) -> dict[str, Any]:
    stripped = strip_policy_prefix(state)
    action_head_weight = state.get("model.action_head.weight")
    action_dim = stats_dim(stats, "action_mean") if "action_mean" in stats else None
    qpos_dim = stats_dim(stats, "qpos_mean") if "qpos_mean" in stats else None
    action_type = stats.get("action_type", "continuous")
    inferred_bins = None
    if action_type == "discrete" and action_dim is not None:
        try:
            inferred_bins = infer_num_action_bins(state, action_dim)
        except Exception as exc:  # noqa: BLE001 - report metadata, do not fail structure compare
            inferred_bins = f"error: {exc}"
    return {
        "ckpt_path": str(Path(ckpt_dir) / ckpt_name),
        "stats_path": str(Path(ckpt_dir) / "dataset_stats.pkl"),
        "action_type": action_type,
        "qpos_dim": qpos_dim,
        "action_dim": action_dim,
        "chunk_size": infer_chunk_size(state) if "model.query_embed.weight" in state else None,
        "num_tasks": detect_num_tasks(state) if "model.task_embed.weight" in state else 0,
        "num_action_bins": stats.get("num_action_bins", inferred_bins),
        "action_bin_min": stats.get("action_bin_min"),
        "action_bin_max": stats.get("action_bin_max"),
        "action_head_weight_shape": list(action_head_weight.shape) if action_head_weight is not None else None,
        "state_dict_keys": len(state),
        "model_parameter_tensors": len(stripped),
        "state_dict_numel": int(sum(v.numel() for v in state.values() if isinstance(v, torch.Tensor))),
        "model_numel": int(sum(v.numel() for v in stripped.values() if isinstance(v, torch.Tensor))),
        "stats_keys": sorted(stats.keys()),
    }


def compare_state_dicts(
    a_state: dict[str, torch.Tensor],
    b_state: dict[str, torch.Tensor],
    top_k: int,
) -> dict[str, Any]:
    a_keys = set(a_state)
    b_keys = set(b_state)
    common = sorted(a_keys & b_keys)
    same_shape = []
    shape_mismatch = []
    summary = WeightCompareSummary()
    for key in common:
        a = a_state[key]
        b = b_state[key]
        if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
            continue
        if tuple(a.shape) == tuple(b.shape):
            same_shape.append(key)
            summary.same_shape_count += 1
            summary.same_shape_numel += int(a.numel())
            summary.add(key, a, b)
        else:
            shape_mismatch.append(
                {
                    "key": key,
                    "a_shape": list(a.shape),
                    "b_shape": list(b.shape),
                }
            )

    return {
        "key_overlap": {
            "a_keys": len(a_keys),
            "b_keys": len(b_keys),
            "common_keys": len(common),
            "a_only_count": len(a_keys - b_keys),
            "b_only_count": len(b_keys - a_keys),
            "same_shape_count": len(same_shape),
            "shape_mismatch_count": len(shape_mismatch),
            "same_shape_numel": summary.same_shape_numel,
            "a_only_sample": sorted(a_keys - b_keys)[:top_k],
            "b_only_sample": sorted(b_keys - a_keys)[:top_k],
            "shape_mismatch_sample": shape_mismatch[:top_k],
        },
        "same_shape_weight_metrics": summary.summary(top_k),
    }


def np_stats(stats: dict[str, Any], key: str) -> np.ndarray:
    return np.asarray(stats[key], dtype=np.float32).reshape(-1)


def normalize_with_stats(x: np.ndarray, stats: dict[str, Any], mean_key: str, std_key: str) -> np.ndarray:
    return (x.astype(np.float32) - np_stats(stats, mean_key)) / np_stats(stats, std_key)


def denormalize_with_stats(x: np.ndarray, stats: dict[str, Any], mean_key: str, std_key: str) -> np.ndarray:
    return x.astype(np.float32) * np_stats(stats, std_key) + np_stats(stats, mean_key)


def image_tensor(images: list[np.ndarray], device: torch.device) -> torch.Tensor:
    arrs = []
    for image in images:
        arr = image[..., :3].astype(np.float32)
        if arr.max(initial=0) > 1.0:
            arr = arr / 255.0
        arrs.append(np.transpose(arr, (2, 0, 1)))
    return torch.from_numpy(np.stack(arrs, axis=0)).float().unsqueeze(0).to(device)


def contiguous_episode_paths(dataset_dir: Path, max_episodes: int | None) -> list[Path]:
    paths = []
    idx = 0
    while max_episodes is None or len(paths) < max_episodes:
        path = dataset_dir / f"episode_{idx}.hdf5"
        if not path.is_file():
            break
        paths.append(path)
        idx += 1
    return paths


def timesteps_for_episode(length: int, stride: int, max_samples: int | None) -> list[int]:
    steps = list(range(0, max(0, length - 1), max(1, stride)))
    return steps if max_samples is None else steps[:max_samples]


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


def pad_or_trim_vector(x: np.ndarray, dim: int, fill: float = 0.0) -> np.ndarray:
    out = np.full((dim,), fill, dtype=np.float32)
    n = min(dim, x.shape[-1])
    out[:n] = x[:n]
    return out


def pad_or_trim_chunk(x: np.ndarray, dim: int, fill: float = 0.0) -> np.ndarray:
    out = np.full((x.shape[0], dim), fill, dtype=np.float32)
    n = min(dim, x.shape[-1])
    out[:, :n] = x[:, :n]
    return out


def make_b_qpos_norm(qpos_raw: np.ndarray, a_stats: dict[str, Any], b_stats: dict[str, Any], mode: str) -> np.ndarray:
    b_dim = stats_dim(b_stats, "qpos_mean")
    if mode == "standardized-pad":
        a_norm = normalize_with_stats(qpos_raw[: stats_dim(a_stats, "qpos_mean")], a_stats, "qpos_mean", "qpos_std")
        return pad_or_trim_vector(a_norm, b_dim, fill=0.0)
    if mode == "b-stats-raw-pad":
        b_mean = np_stats(b_stats, "qpos_mean")
        raw = pad_or_trim_vector(qpos_raw, b_dim, fill=0.0)
        if qpos_raw.shape[-1] < b_dim:
            raw[qpos_raw.shape[-1] :] = b_mean[qpos_raw.shape[-1] :]
        return normalize_with_stats(raw, b_stats, "qpos_mean", "qpos_std")
    raise ValueError(f"Unsupported b qpos mode: {mode}")


def map_b_output_to_a_space(b_pred_norm: np.ndarray, a_stats: dict[str, Any], b_stats: dict[str, Any], mode: str) -> np.ndarray:
    a_dim = stats_dim(a_stats, "action_mean")
    if mode == "reinterpret-norm-to-a-stats":
        return denormalize_with_stats(b_pred_norm[:, :a_dim], a_stats, "action_mean", "action_std")
    if mode == "b-stats-denorm-first-dims":
        b_denorm = denormalize_with_stats(b_pred_norm, b_stats, "action_mean", "action_std")
        return b_denorm[:, :a_dim]
    raise ValueError(f"Unsupported b output mode: {mode}")


def run_compat_probe(args: argparse.Namespace, device: torch.device) -> dict[str, Any]:
    a_cameras = parse_camera_names(args.a_camera_names)
    dataset_cameras = parse_camera_names(args.dataset_camera_names or args.a_camera_names)
    b_model_cameras = parse_camera_names(args.b_model_camera_names or args.a_camera_names)
    if not a_cameras:
        raise ValueError("--a-camera-names is required for compatibility probe")
    if not dataset_cameras:
        raise ValueError("--dataset-camera-names or --a-camera-names is required")
    if not b_model_cameras:
        raise ValueError("--b-model-camera-names or --a-camera-names is required")

    a_policy, a_stats, a_chunk, a_num_tasks = load_brush_act(args.a_ckpt_dir, args.a_ckpt_name, a_cameras, device)
    b_policy, b_stats, b_chunk = load_act_discrete(args.b_ckpt_dir, args.b_ckpt_name, b_model_cameras, device)
    horizon = int(args.horizon or min(a_chunk, b_chunk))
    a_dim = stats_dim(a_stats, "action_mean")

    dataset_dir = Path(args.dataset_dir)
    episodes = contiguous_episode_paths(dataset_dir, args.num_episodes)
    if not episodes:
        raise FileNotFoundError(f"No episode_*.hdf5 found in {dataset_dir}")

    overall = CompatAccumulator()
    by_task: dict[int, CompatAccumulator] = defaultdict(CompatAccumulator)
    csv_handle = None
    csv_writer = None
    if args.output_csv:
        csv_path = Path(args.output_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_handle = csv_path.open("w", newline="")
        csv_writer = csv.DictWriter(
            csv_handle,
            fieldnames=[
                "episode",
                "t",
                "task_id",
                "valid_steps",
                "a_vs_gt_l1",
                "b_compat_vs_gt_l1",
                "a_vs_b_compat_l1",
            ],
        )
        csv_writer.writeheader()

    try:
        for episode_idx, episode_path in enumerate(episodes):
            with h5py.File(episode_path, "r") as root:
                task_id = int(root.attrs["task_id"]) if "task_id" in root.attrs else 0
                qpos_all = root["/observations/qpos"][()]
                action_all = root["/action"][()]
                image_root = root["/observations/images"]
                missing = [name for name in set(dataset_cameras + a_cameras) if name not in image_root]
                if missing:
                    raise KeyError(f"{episode_path} missing camera(s): {missing}")
                image_dsets = {name: image_root[name] for name in set(dataset_cameras + a_cameras)}

                for t in timesteps_for_episode(len(action_all), args.stride, args.max_samples_per_episode):
                    gt_raw, valid = action_chunk(action_all[:, :a_dim], t, horizon, args.action_offset)
                    if not valid.any():
                        continue

                    a_qpos_norm = normalize_with_stats(qpos_all[t, : stats_dim(a_stats, "qpos_mean")], a_stats, "qpos_mean", "qpos_std")
                    b_qpos_norm = make_b_qpos_norm(qpos_all[t], a_stats, b_stats, args.b_qpos_adapter)
                    a_images = [image_dsets[name][t] for name in a_cameras]
                    if args.b_image_adapter == "same-cameras":
                        b_images = [image_dsets[name][t] for name in b_model_cameras]
                    elif args.b_image_adapter == "repeat-camera":
                        if args.b_repeat_camera not in image_dsets:
                            raise KeyError(f"repeat camera {args.b_repeat_camera!r} not found in dataset")
                        b_images = [image_dsets[args.b_repeat_camera][t] for _ in b_model_cameras]
                    else:
                        raise ValueError(f"Unsupported b image adapter: {args.b_image_adapter}")

                    a_qpos_tensor = torch.from_numpy(a_qpos_norm).float().unsqueeze(0).to(device)
                    b_qpos_tensor = torch.from_numpy(b_qpos_norm).float().unsqueeze(0).to(device)
                    task_id_tensor = torch.tensor([task_id], dtype=torch.long, device=device)
                    a_image_tensor = image_tensor(a_images, device)
                    b_image_tensor = image_tensor(b_images, device)

                    with torch.inference_mode():
                        a_pred_norm = a_policy(a_qpos_tensor, a_image_tensor, task_id_tensor, action_horizon=horizon)
                        b_pred_norm = b_policy.forward(b_qpos_tensor, b_image_tensor, action_horizon=horizon)
                    a_pred_raw = denormalize_with_stats(
                        a_pred_norm.squeeze(0).detach().cpu().numpy(), a_stats, "action_mean", "action_std"
                    )
                    b_pred_raw = map_b_output_to_a_space(
                        b_pred_norm.squeeze(0).detach().cpu().numpy(), a_stats, b_stats, args.b_output_adapter
                    )
                    a_pred_raw = a_pred_raw[:, :a_dim]
                    b_pred_raw = b_pred_raw[:, :a_dim]

                    overall.add(a_pred_raw, b_pred_raw, gt_raw, valid)
                    by_task[task_id].add(a_pred_raw, b_pred_raw, gt_raw, valid)
                    if csv_writer is not None:
                        v = valid.astype(bool)
                        csv_writer.writerow(
                            {
                                "episode": episode_idx,
                                "t": t,
                                "task_id": task_id,
                                "valid_steps": int(v.sum()),
                                "a_vs_gt_l1": float(np.abs(a_pred_raw[v] - gt_raw[v]).mean()),
                                "b_compat_vs_gt_l1": float(np.abs(b_pred_raw[v] - gt_raw[v]).mean()),
                                "a_vs_b_compat_l1": float(np.abs(a_pred_raw[v] - b_pred_raw[v]).mean()),
                            }
                        )
    finally:
        if csv_handle is not None:
            csv_handle.close()

    return {
        "warning": (
            "This is a forced compatibility/domain-transfer probe. B was not trained for this "
            "input/output space, so these numbers are not a fair policy benchmark."
        ),
        "dataset_dir": str(dataset_dir),
        "episodes": len(episodes),
        "horizon": horizon,
        "a_num_tasks": a_num_tasks,
        "a_camera_names": a_cameras,
        "b_model_camera_names": b_model_cameras,
        "adapters": {
            "b_image_adapter": args.b_image_adapter,
            "b_repeat_camera": args.b_repeat_camera,
            "b_qpos_adapter": args.b_qpos_adapter,
            "b_output_adapter": args.b_output_adapter,
            "six_dim_comparison": "Only the first 6 brush action dimensions are compared; B's 7th dimension is ignored.",
        },
        "overall": overall.summary(),
        "by_task": {str(task_id): acc.summary() for task_id, acc in sorted(by_task.items())},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-ckpt-dir", required=True, help="checkpoint A directory, e.g. brush continuous ACT")
    parser.add_argument("--a-ckpt-name", default="policy_best.ckpt")
    parser.add_argument(
        "--b-ckpt-dir",
        default="/media/shugen/LcxDisk/checkpoint/draw_triangle_discrete",
        help="checkpoint B directory, e.g. DrawTriangle discrete ACT",
    )
    parser.add_argument("--b-ckpt-name", default="policy_best.ckpt")
    parser.add_argument("--top-k", type=int, default=20, help="number of keys/tensors to include in structure report")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-json", default="", help="optional JSON report path")

    parser.add_argument("--dataset-dir", default="", help="optional HDF5 directory for forced compatibility probe")
    parser.add_argument("--a-camera-names", default="", help="comma-separated cameras for A and default dataset/B cameras")
    parser.add_argument("--dataset-camera-names", default="", help="comma-separated dataset cameras; defaults to A cameras")
    parser.add_argument("--b-model-camera-names", default="", help="camera names used to build B model; defaults to A cameras")
    parser.add_argument("--b-image-adapter", choices=["same-cameras", "repeat-camera"], default="same-cameras")
    parser.add_argument("--b-repeat-camera", default="paper_aruco", help="dataset camera repeated for B when --b-image-adapter repeat-camera")
    parser.add_argument(
        "--b-qpos-adapter",
        choices=["standardized-pad", "b-stats-raw-pad"],
        default="standardized-pad",
        help="how to create B's 7D normalized qpos from brush 6D qpos",
    )
    parser.add_argument(
        "--b-output-adapter",
        choices=["reinterpret-norm-to-a-stats", "b-stats-denorm-first-dims"],
        default="reinterpret-norm-to-a-stats",
        help="how to map B's normalized 7D output back to 6D brush action space",
    )
    parser.add_argument("--num-episodes", type=int, default=None)
    parser.add_argument("--max-samples-per-episode", type=int, default=20)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--action-offset", type=int, default=0)
    parser.add_argument("--output-csv", default="", help="optional per-sample CSV path for compatibility probe")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    a_state = load_checkpoint(args.a_ckpt_dir, args.a_ckpt_name, device)
    b_state = load_checkpoint(args.b_ckpt_dir, args.b_ckpt_name, device)
    a_stats = load_pickle(Path(args.a_ckpt_dir) / "dataset_stats.pkl")
    b_stats = load_pickle(Path(args.b_ckpt_dir) / "dataset_stats.pkl")

    report: dict[str, Any] = {
        "a_metadata": checkpoint_metadata(args.a_ckpt_dir, args.a_ckpt_name, a_state, a_stats),
        "b_metadata": checkpoint_metadata(args.b_ckpt_dir, args.b_ckpt_name, b_state, b_stats),
        "structure_weight_comparison": compare_state_dicts(a_state, b_state, args.top_k),
    }

    if args.dataset_dir:
        report["compatibility_probe"] = run_compat_probe(args, device)

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
