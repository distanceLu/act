#!/usr/bin/env python3
"""Offline sensitivity test for the brush discrete ACT policy.

This script never connects to ROS and never moves the robot.  It replays
synchronized observations from an existing HDF5 episode and compares:

1. normal: each sample uses its own images and qpos;
2. image_all: qpos is fixed while all camera images change;
3. image_<camera>: qpos and other cameras are fixed while one camera changes;
4. qpos_only: images are fixed while qpos changes.

The report distinguishes changing logits from changing argmax bins, which is
important for diagnosing quantization collapse in a discrete policy.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from constants import TASK_CONFIGS  # noqa: E402
from policy import (  # noqa: E402
    ACTPolicy,
    _normalize_bin_bound,
    sync_action_bin_bounds_from_centers,
)


def parse_steps(raw: str, length: int, count: int) -> list[int]:
    if raw.strip():
        steps = [int(value.strip()) for value in raw.split(",") if value.strip()]
    else:
        steps = np.linspace(0, length - 1, min(count, length), dtype=int).tolist()
    if not steps:
        raise ValueError("No sample steps selected")
    invalid = [step for step in steps if not 0 <= step < length]
    if invalid:
        raise ValueError(f"Steps outside [0, {length}): {invalid}")
    return steps


def load_policy(
    ckpt_dir: Path,
    task_name: str,
    device: torch.device,
) -> tuple[ACTPolicy, dict[str, Any], list[str], int]:
    ckpt_path = ckpt_dir / "policy_best.ckpt"
    stats_path = ckpt_dir / "dataset_stats.pkl"
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    if not stats_path.is_file():
        raise FileNotFoundError(stats_path)

    with stats_path.open("rb") as handle:
        stats = pickle.load(handle)
    if stats.get("action_type") != "discrete":
        raise ValueError(
            f"Expected a discrete checkpoint, stats action_type={stats.get('action_type')!r}"
        )

    state_dict = torch.load(ckpt_path, map_location=device)
    task_config = TASK_CONFIGS[task_name]
    camera_names = list(task_config["camera_names"])
    state_dim = int(task_config.get("state_dim", 6))
    chunk_size = int(state_dict["model.query_embed.weight"].shape[0])
    num_tasks = int(state_dict["model.task_embed.weight"].shape[0])
    num_bins = int(stats.get("num_action_bins", 256))

    policy_config = {
        "lr": 1e-5,
        "num_queries": chunk_size,
        "kl_weight": 10,
        "hidden_dim": 512,
        "dim_feedforward": 3200,
        "lr_backbone": 1e-5,
        "backbone": "resnet18",
        "enc_layers": 4,
        "dec_layers": 7,
        "nheads": 8,
        "camera_names": camera_names,
        "state_dim": state_dim,
        "num_tasks": num_tasks,
        "action_type": "discrete",
        "num_action_bins": num_bins,
        "action_bin_min": _normalize_bin_bound(stats.get("action_bin_min", -3.0), "action_bin_min"),
        "action_bin_max": _normalize_bin_bound(stats.get("action_bin_max", 3.0), "action_bin_max"),
    }
    policy = ACTPolicy(policy_config).to(device)
    policy.load_state_dict(state_dict)
    sync_action_bin_bounds_from_centers(policy)
    policy.eval()
    return policy, stats, camera_names, chunk_size


def image_tensor(images: dict[str, np.ndarray], camera_names: list[str], device: torch.device) -> torch.Tensor:
    stacked = np.stack(
        [np.transpose(images[name].astype(np.float32) / 255.0, (2, 0, 1)) for name in camera_names],
        axis=0,
    )
    return torch.from_numpy(stacked).unsqueeze(0).to(device)


def qpos_tensor(qpos: np.ndarray, stats: dict[str, Any], device: torch.device) -> torch.Tensor:
    mean = np.asarray(stats["qpos_mean"], dtype=np.float32)
    std = np.asarray(stats["qpos_std"], dtype=np.float32)
    normalized = (qpos.astype(np.float32) - mean) / std
    return torch.from_numpy(normalized).unsqueeze(0).to(device)


def forward_result(
    policy: ACTPolicy,
    qpos: torch.Tensor,
    images: torch.Tensor,
    task_id: int,
    stats: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    task = torch.tensor([task_id], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = policy(qpos, images, task_id=task)
        probabilities = logits.softmax(dim=-1)
        top2 = probabilities.topk(2, dim=-1)
        bins = logits.argmax(dim=-1)
        decoded = policy.action_bin_centers[bins]

    action_mean = torch.as_tensor(stats["action_mean"], device=device)
    action_std = torch.as_tensor(stats["action_std"], device=device)
    physical = decoded * action_std + action_mean
    confidence = top2.values[..., 0]
    margin = top2.values[..., 0] - top2.values[..., 1]

    return {
        "logits": logits.detach().cpu(),
        "bins": bins.detach().cpu(),
        "physical": physical.detach().cpu(),
        "confidence": confidence.detach().cpu(),
        "margin": margin.detach().cpu(),
    }


def compare(reference: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    ref_logits = reference["logits"]
    logits = current["logits"]
    ref_bins = reference["bins"]
    bins = current["bins"]
    ref_physical = reference["physical"]
    physical = current["physical"]

    first_delta = physical[0, 0] - ref_physical[0, 0]
    return {
        "logit_mae": float((logits - ref_logits).abs().mean()),
        "bin_agreement": float((bins == ref_bins).float().mean()),
        "first_bins_equal": bool(torch.equal(bins[0, 0], ref_bins[0, 0])),
        "first_xyz_delta_mm": float(torch.linalg.vector_norm(first_delta[:3]) * 1000.0),
        "first_rot_delta_rad": float(torch.linalg.vector_norm(first_delta[3:])),
    }


def evaluate_mode(
    name: str,
    observations: list[dict[str, Any]],
    policy: ACTPolicy,
    stats: dict[str, Any],
    camera_names: list[str],
    task_id: int,
    device: torch.device,
    varying_camera: str | None,
    vary_qpos: bool,
) -> dict[str, Any]:
    reference_obs = observations[0]
    results: list[dict[str, Any]] = []
    raw_results: list[dict[str, Any]] = []

    for obs in observations:
        if varying_camera == "all":
            selected_images = obs["images"]
        elif varying_camera in camera_names:
            selected_images = dict(reference_obs["images"])
            selected_images[varying_camera] = obs["images"][varying_camera]
        else:
            selected_images = reference_obs["images"]

        selected_qpos = obs["qpos"] if vary_qpos else reference_obs["qpos"]
        qpos = qpos_tensor(selected_qpos, stats, device)
        images = image_tensor(selected_images, camera_names, device)
        output = forward_result(policy, qpos, images, task_id, stats, device)
        raw_results.append(output)

        per_dim_unique = [
            int(torch.unique(output["bins"][0, :, dim]).numel())
            for dim in range(output["bins"].shape[-1])
        ]
        results.append(
            {
                "step": int(obs["step"]),
                "qpos_norm_max_abs": float(qpos.abs().max().detach().cpu()),
                "first_bins": output["bins"][0, 0].tolist(),
                "first_action": output["physical"][0, 0].tolist(),
                "chunk_unique_bins_per_dim": per_dim_unique,
                "top1_confidence_mean": float(output["confidence"].mean()),
                "top1_top2_margin_mean": float(output["margin"].mean()),
            }
        )

    reference = raw_results[0]
    for idx, output in enumerate(raw_results):
        results[idx].update(compare(reference, output))

    non_reference = results[1:]
    summary = {
        "name": name,
        "samples": results,
        "mean_logit_mae_vs_first": float(np.mean([row["logit_mae"] for row in non_reference]))
        if non_reference
        else 0.0,
        "mean_bin_agreement_vs_first": float(np.mean([row["bin_agreement"] for row in non_reference]))
        if non_reference
        else 1.0,
        "all_first_bins_equal": all(row["first_bins_equal"] for row in non_reference),
        "max_first_xyz_delta_mm": max((row["first_xyz_delta_mm"] for row in non_reference), default=0.0),
    }
    return summary


def print_mode(report: dict[str, Any]) -> None:
    print(f"\n=== {report['name']} ===")
    print(
        "summary: "
        f"logit_mae={report['mean_logit_mae_vs_first']:.6g}, "
        f"bin_agreement={report['mean_bin_agreement_vs_first']:.6f}, "
        f"all_first_bins_equal={report['all_first_bins_equal']}, "
        f"max_first_xyz_delta={report['max_first_xyz_delta_mm']:.3f}mm"
    )
    for row in report["samples"]:
        action = ", ".join(f"{value:.6f}" for value in row["first_action"])
        print(
            f"step={row['step']:4d} qpos|z|max={row['qpos_norm_max_abs']:.3f} "
            f"logit_mae={row['logit_mae']:.6g} bins_agree={row['bin_agreement']:.4f} "
            f"first_bins={row['first_bins']} first_action=[{action}] "
            f"chunk_unique={row['chunk_unique_bins_per_dim']} "
            f"conf={row['top1_confidence_mean']:.4f} margin={row['top1_top2_margin_mean']:.4f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt-dir",
        type=Path,
        default=Path("/media/shugen/LcxDisk/checkpoint/brush_policy_3cam_2026_07_21_task_discrete_b1"),
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-07-21_task"),
    )
    parser.add_argument("--task-name", default="brush_tool_pose_2026_07_21")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--steps", default="", help="Comma-separated timesteps; default uses evenly spaced samples")
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; pass --device cpu")

    policy, stats, camera_names, chunk_size = load_policy(
        args.ckpt_dir, args.task_name, device
    )
    episode_path = args.dataset_dir / f"episode_{args.episode}.hdf5"
    if not episode_path.is_file():
        raise FileNotFoundError(episode_path)

    with h5py.File(episode_path, "r") as episode:
        length = int(episode["/observations/qpos"].shape[0])
        steps = parse_steps(args.steps, length, args.num_samples)
        task_id = int(episode.attrs.get("task_id", 0))
        observations = []
        for step in steps:
            observations.append(
                {
                    "step": step,
                    "qpos": episode["/observations/qpos"][step],
                    "images": {
                        name: episode[f"/observations/images/{name}"][step]
                        for name in camera_names
                    },
                }
            )

    print("Discrete ACT offline image sensitivity")
    print(f"checkpoint={args.ckpt_dir / 'policy_best.ckpt'}")
    print(f"episode={episode_path}, length={length}, task_id={task_id}, steps={steps}")
    print(f"cameras={camera_names}, chunk_size={chunk_size}, device={device}")

    mode_specs: list[tuple[str, str | None, bool]] = [
        ("normal (images + qpos vary)", "all", True),
        ("image_all (fixed qpos)", "all", False),
    ]
    mode_specs.extend(
        (f"image_{camera} (fixed qpos + other images)", camera, False)
        for camera in camera_names
    )
    mode_specs.append(("qpos_only (fixed images)", None, True))

    reports = []
    for name, varying_camera, vary_qpos in mode_specs:
        report = evaluate_mode(
            name,
            observations,
            policy,
            stats,
            camera_names,
            task_id,
            device,
            varying_camera,
            vary_qpos,
        )
        reports.append(report)
        print_mode(report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checkpoint": str(args.ckpt_dir / "policy_best.ckpt"),
            "episode": str(episode_path),
            "task_id": task_id,
            "steps": steps,
            "camera_names": camera_names,
            "chunk_size": chunk_size,
            "reports": reports,
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nJSON report: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
