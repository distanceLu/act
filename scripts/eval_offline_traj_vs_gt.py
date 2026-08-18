#!/usr/bin/env python3
"""Offline trajectory replay: predict from recorded images, compare to GT actions.

No robot / ROS required. Uses ACT HDF5 episodes (images + qpos + action).

Example:
  conda activate aloha_ms
  python3 scripts/eval_offline_traj_vs_gt.py \\
    --task_name brush_tool_pose_2026_08_05_dualpool_cmd_delta \\
    --ckpt_dir /media/shugen/LcxDisk/checkpoint/brush_policy_4cam_2026_08_05_cmd_delta_discrete_b1 \\
    --ckpt_name policy_epoch_500_seed_0.ckpt \\
    --out_dir /tmp/offline_eval_cmd_delta_ep500
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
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
    decode_discrete_bin_indices,
    sync_action_bin_bounds_from_centers,
)
from utils import resolve_action_denorm_stats, resolve_discrete_bin_bounds  # noqa: E402


DIM_NAMES = ["dx", "dy", "dz", "drx", "dry", "drz"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline ACT trajectory vs GT comparison")
    parser.add_argument(
        "--task_name",
        default="brush_tool_pose_2026_08_05_dualpool_cmd_delta",
    )
    parser.add_argument(
        "--ckpt_dir",
        default="/media/shugen/LcxDisk/checkpoint/brush_policy_4cam_2026_08_05_cmd_delta_discrete_b1",
    )
    parser.add_argument("--ckpt_name", default="policy_epoch_500_seed_0.ckpt")
    parser.add_argument("--dataset_dir", default=None, help="Override TASK_CONFIGS dataset_dir")
    parser.add_argument("--max_episodes", type=int, default=None)
    parser.add_argument("--episode_ids", default="", help="Comma list, e.g. 0,3,7; empty=all")
    parser.add_argument(
        "--random_one",
        action="store_true",
        help="Randomly pick a single episode (ignored if --episode_ids is set)",
    )
    parser.add_argument("--seed", type=int, default=None, help="RNG seed for --random_one")
    parser.add_argument("--stride", type=int, default=1, help="Sample every N frames")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--discrete_decode",
        default="expectation",
        choices=["argmax", "sample", "expectation"],
        help="离散解码：argmax / sample / expectation（与真机推理一致）",
    )
    parser.add_argument("--discrete_temperature", type=float, default=1.0)
    parser.add_argument(
        "--xyz_agree_mm",
        type=float,
        default=1.0,
        help="Consistency: xyz L2 threshold in mm for a step to count as agree",
    )
    parser.add_argument(
        "--rot_agree_rad",
        type=float,
        default=0.01,
        help="Consistency: rotation L2 threshold in rad",
    )
    parser.add_argument(
        "--print_compare",
        action="store_true",
        help="Print per-step GT delta vs pred and relative errors",
    )
    parser.add_argument(
        "--rel_eps_m",
        type=float,
        default=1e-6,
        help="Floor for xyz relative error denominator (meters)",
    )
    parser.add_argument(
        "--rel_eps_rad",
        type=float,
        default=1e-6,
        help="Floor for rotation relative error denominator (rad)",
    )
    parser.add_argument(
        "--out_dir",
        default="/data/lcx_workspace/outputs/eval/offline_eval_traj_vs_gt",
        help="Write summary.json / per_step.csv / per_episode.csv",
    )
    return parser.parse_args()


def load_stats(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return pickle.load(handle)


def as_np(stats: dict[str, Any], key: str) -> np.ndarray:
    return np.asarray(stats[key], dtype=np.float32).reshape(-1)


def load_policy(
    ckpt_dir: Path,
    ckpt_name: str,
    task_name: str,
    device: torch.device,
) -> tuple[ACTPolicy, dict[str, Any], list[str], int, int]:
    ckpt_path = ckpt_dir / ckpt_name
    stats_path = ckpt_dir / "dataset_stats.pkl"
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    if not stats_path.is_file():
        raise FileNotFoundError(stats_path)

    stats = load_stats(stats_path)
    state_dict = torch.load(ckpt_path, map_location=device)
    task_config = TASK_CONFIGS[task_name]
    camera_names = list(task_config["camera_names"])
    state_dim = int(task_config.get("state_dim", 6))
    chunk_size = int(state_dict["model.query_embed.weight"].shape[0])
    num_tasks = 0
    if "model.task_embed.weight" in state_dict:
        num_tasks = int(state_dict["model.task_embed.weight"].shape[0])

    action_type = stats.get("action_type", "discrete")
    policy_config: dict[str, Any] = {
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
        "action_type": action_type,
    }
    if action_type == "discrete":
        if stats.get("normalize_action", False) is True:
            raise RuntimeError(
                "离散离线评估要求 normalize_action=False。"
                "请用 RUN_BRUSH/03_train_discrete.sh 重训。"
            )
        policy_config["num_action_bins"] = int(stats.get("num_action_bins", 256))
        lower, upper, bound_source = resolve_discrete_bin_bounds(
            ckpt_dir, stats, require_csv=True
        )
        policy_config["action_bin_min"] = _normalize_bin_bound(lower, "action_bin_min")
        policy_config["action_bin_max"] = _normalize_bin_bound(upper, "action_bin_max")
        print(
            f"discrete physical bins from {bound_source}; normalize_action=False"
        )

    policy = ACTPolicy(policy_config).to(device)
    incompatible = policy.load_state_dict(state_dict, strict=False)
    missing = [k for k in incompatible.missing_keys if not k.endswith("_t")]
    unexpected = list(incompatible.unexpected_keys)
    if missing:
        raise RuntimeError(f"Missing unexpected keys when loading policy: {missing}")
    if unexpected:
        print(f"WARNING: unexpected keys ignored: {unexpected}")
    # Centers come from ckpt; keep discretize bounds consistent with them.
    if policy.action_type == "discrete":
        sync_action_bin_bounds_from_centers(policy)
    policy.eval()
    return policy, stats, camera_names, chunk_size, int(task_config.get("action_offset", 0))


def decode_discrete(
    logits: torch.Tensor,
    policy: ACTPolicy,
    mode: str,
    temperature: float,
) -> torch.Tensor:
    """logits: [B,T,D,bins] -> actions [B,T,D] in the training action space
    (physical m/rad when normalize_action=False; else normalized)."""
    centers = policy.action_bin_centers
    temp = float(temperature)
    scaled = logits / temp
    if mode == "argmax":
        idx = scaled.argmax(dim=-1)
        return decode_discrete_bin_indices(centers, idx)
    if mode == "sample":
        idx = torch.distributions.Categorical(logits=scaled).sample()
        return decode_discrete_bin_indices(centers, idx)
    if mode == "expectation":
        probs = torch.softmax(scaled, dim=-1)
        if centers.ndim == 1:
            return (probs * centers).sum(dim=-1)
        return (probs * centers).sum(dim=-1)
    raise ValueError(f"unsupported discrete_decode mode: {mode!r}")


def list_all_episode_ids(dataset_dir: Path) -> list[int]:
    ids = []
    idx = 0
    while (dataset_dir / f"episode_{idx}.hdf5").is_file():
        ids.append(idx)
        idx += 1
    if not ids:
        raise FileNotFoundError(f"No episode_*.hdf5 in {dataset_dir}")
    return ids


def load_episode_session_map(dataset_dir: Path) -> dict[int, dict[str, str]]:
    """Map episode_id -> {session, raw_session_dir, hdf5_path} from metadata.json if present."""
    meta_path = dataset_dir / "metadata.json"
    if not meta_path.is_file():
        return {}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    raw_dir = Path(meta.get("raw_dir") or "")
    out: dict[int, dict[str, str]] = {}
    for row in meta.get("sessions") or []:
        if "episode_id" not in row:
            continue
        eid = int(row["episode_id"])
        session = str(row.get("session") or "")
        hdf5_path = str(row.get("hdf5_path") or (dataset_dir / f"episode_{eid}.hdf5"))
        info: dict[str, str] = {"session": session, "hdf5_path": hdf5_path}
        if session and raw_dir.parts:
            info["raw_session_dir"] = str(raw_dir / session)
        out[eid] = info
    return out


def list_episodes(
    dataset_dir: Path,
    max_episodes: int | None,
    episode_ids: str,
    random_one: bool = False,
    seed: int | None = None,
) -> list[int]:
    if episode_ids.strip():
        ids = [int(x) for x in episode_ids.split(",") if x.strip()]
        for eid in ids:
            if not (dataset_dir / f"episode_{eid}.hdf5").is_file():
                raise FileNotFoundError(dataset_dir / f"episode_{eid}.hdf5")
        return ids
    all_ids = list_all_episode_ids(dataset_dir)
    if random_one:
        rng = random.Random(seed)
        return [rng.choice(all_ids)]
    if max_episodes is not None:
        return all_ids[: max(0, int(max_episodes))]
    return all_ids


def relative_error(pred: np.ndarray, gt: np.ndarray, eps: float) -> float:
    """||pred-gt|| / max(||gt||, eps)."""
    denom = max(float(np.linalg.norm(gt)), float(eps))
    return float(np.linalg.norm(pred - gt) / denom)


def print_step_comparison(
    rows: list[dict[str, Any]],
    rel_eps_m: float,
    rel_eps_rad: float,
) -> dict[str, Any]:
    """Print GT vs pred deltas and relative-error %; return aggregate stats."""
    if not rows:
        return {}

    print("\n=== STEP COMPARE: GT delta vs pred ===")
    print(
        "说明: xyz 单位 mm，rot 单位 rad；"
        f"相对误差% = 100 * |pred-gt| / max(|gt|, eps)，eps_m={rel_eps_m:g}，eps_rad={rel_eps_rad:g}"
    )

    rel_xyz_list: list[float] = []
    rel_rot_list: list[float] = []
    rel_dim_list: list[np.ndarray] = []

    for row in rows:
        gt = np.array([row[f"gt_{n}"] for n in DIM_NAMES], dtype=np.float64)
        pred = np.array([row[f"pred_{n}"] for n in DIM_NAMES], dtype=np.float64)
        rel_xyz = relative_error(pred[:3], gt[:3], rel_eps_m)
        rel_rot = relative_error(pred[3:6], gt[3:6], rel_eps_rad)
        denom = np.array(
            [
                max(abs(gt[0]), rel_eps_m),
                max(abs(gt[1]), rel_eps_m),
                max(abs(gt[2]), rel_eps_m),
                max(abs(gt[3]), rel_eps_rad),
                max(abs(gt[4]), rel_eps_rad),
                max(abs(gt[5]), rel_eps_rad),
            ],
            dtype=np.float64,
        )
        rel_dim = np.abs(pred - gt) / denom
        abs_err = np.abs(pred - gt)
        rel_xyz_pct = 100.0 * rel_xyz
        rel_rot_pct = 100.0 * rel_rot
        rel_dim_pct = 100.0 * rel_dim
        rel_xyz_list.append(rel_xyz)
        rel_rot_list.append(rel_rot)
        rel_dim_list.append(rel_dim)

        gt_xyz_mm = gt[:3] * 1000.0
        pred_xyz_mm = pred[:3] * 1000.0
        err_xyz_mm = abs_err[:3] * 1000.0
        t = int(row["t"])

        print(f"\n---------- step t={t} ----------")
        print(
            f"gt_xyz_mm:   dx={gt_xyz_mm[0]:+.4f}  dy={gt_xyz_mm[1]:+.4f}  *dz={gt_xyz_mm[2]:+.4f}"
        )
        print(
            f"pred_xyz_mm: dx={pred_xyz_mm[0]:+.4f}  dy={pred_xyz_mm[1]:+.4f}  *dz={pred_xyz_mm[2]:+.4f}"
        )
        print(
            f"err_xyz_mm:  dx={err_xyz_mm[0]:+.4f}  dy={err_xyz_mm[1]:+.4f}  dz={err_xyz_mm[2]:+.4f}"
        )
        print(f"rel_xyz:     {rel_xyz:.4f}  ({rel_xyz_pct:.2f}%)")
        print(
            f"gt_rot_rad:  rx={gt[3]:+.6f}  ry={gt[4]:+.6f}  rz={gt[5]:+.6f}"
        )
        print(
            f"pred_rot_rad: rx={pred[3]:+.6f}  ry={pred[4]:+.6f}  rz={pred[5]:+.6f}"
        )
        print(
            f"err_rot_rad: rx={abs_err[3]:+.6f}  ry={abs_err[4]:+.6f}  rz={abs_err[5]:+.6f}"
        )
        print(f"rel_rot:     {rel_rot:.4f}  ({rel_rot_pct:.2f}%)")
        print(
            f"rel_dim:     dx={rel_dim[0]:.4f}  dy={rel_dim[1]:.4f}  dz={rel_dim[2]:.4f}  "
            f"rx={rel_dim[3]:.4f}  ry={rel_dim[4]:.4f}  rz={rel_dim[5]:.4f}"
        )
        print(
            f"rel_dim_%:   dx={rel_dim_pct[0]:.2f}%  dy={rel_dim_pct[1]:.2f}%  dz={rel_dim_pct[2]:.2f}%  "
            f"rx={rel_dim_pct[3]:.2f}%  ry={rel_dim_pct[4]:.2f}%  rz={rel_dim_pct[5]:.2f}%"
        )

        row["rel_xyz"] = rel_xyz
        row["rel_rot"] = rel_rot
        row["rel_xyz_pct"] = rel_xyz_pct
        row["rel_rot_pct"] = rel_rot_pct
        for i, name in enumerate(DIM_NAMES):
            row[f"rel_{name}"] = float(rel_dim[i])
            row[f"rel_{name}_pct"] = float(rel_dim_pct[i])

    rel_dims = np.stack(rel_dim_list, axis=0)
    stats = {
        "rel_xyz_mean": float(np.mean(rel_xyz_list)),
        "rel_xyz_median": float(np.median(rel_xyz_list)),
        "rel_rot_mean": float(np.mean(rel_rot_list)),
        "rel_rot_median": float(np.median(rel_rot_list)),
        "rel_xyz_pct_mean": float(100.0 * np.mean(rel_xyz_list)),
        "rel_xyz_pct_median": float(100.0 * np.median(rel_xyz_list)),
        "rel_rot_pct_mean": float(100.0 * np.mean(rel_rot_list)),
        "rel_rot_pct_median": float(100.0 * np.median(rel_rot_list)),
        "rel_per_dim_mean": {
            name: float(np.mean(rel_dims[:, i])) for i, name in enumerate(DIM_NAMES)
        },
        "rel_per_dim_pct_mean": {
            name: float(100.0 * np.mean(rel_dims[:, i])) for i, name in enumerate(DIM_NAMES)
        },
    }
    print("\n=== RELATIVE ERROR SUMMARY (mean over steps) ===")
    print(
        f"rel_xyz_mean:   {stats['rel_xyz_mean']:.4f}  "
        f"({stats['rel_xyz_pct_mean']:.2f}%)"
    )
    print(
        f"rel_xyz_median: {stats['rel_xyz_median']:.4f}  "
        f"({stats['rel_xyz_pct_median']:.2f}%)"
    )
    print(
        f"rel_rot_mean:   {stats['rel_rot_mean']:.4f}  "
        f"({stats['rel_rot_pct_mean']:.2f}%)"
    )
    print(
        f"rel_rot_median: {stats['rel_rot_median']:.4f}  "
        f"({stats['rel_rot_pct_median']:.2f}%)"
    )
    print(
        "rel_per_dim_mean_%: "
        + "  ".join(f"{k}={v:.2f}%" for k, v in stats["rel_per_dim_pct_mean"].items())
    )
    return stats


def cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return 1.0 if na < eps and nb < eps else 0.0
    return float(np.dot(a, b) / (na * nb))


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return float("nan")
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not np.isfinite(val):
            return None
        return val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    return obj


@torch.inference_mode()
def eval_episode(
    policy: ACTPolicy,
    stats: dict[str, Any],
    camera_names: list[str],
    episode_path: Path,
    stride: int,
    device: torch.device,
    decode_mode: str,
    temperature: float,
    action_offset: int,
    xyz_agree_m: float,
    rot_agree_rad: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    qpos_mean = as_np(stats, "qpos_mean")
    qpos_std = as_np(stats, "qpos_std")
    action_mean, action_std, normalize_action = resolve_action_denorm_stats(stats)
    is_discrete = stats.get("action_type", "discrete") == "discrete"

    rows: list[dict[str, Any]] = []
    with h5py.File(episode_path, "r") as root:
        qpos_all = root["/observations/qpos"][()].astype(np.float32)
        action_all = root["/action"][()].astype(np.float32)
        image_ds = {name: root[f"/observations/images/{name}"] for name in camera_names}
        task_id = int(root.attrs.get("task_id", 0))
        t_len = int(action_all.shape[0])
        if qpos_all.shape[0] != t_len:
            raise ValueError(
                f"{episode_path}: qpos length {qpos_all.shape[0]} != action length {t_len}"
            )
        for name in camera_names:
            if image_ds[name].shape[0] != t_len:
                raise ValueError(
                    f"{episode_path}: images/{name} length {image_ds[name].shape[0]} != action length {t_len}"
                )

        for t in range(0, t_len, max(1, stride)):
            gt_idx = min(max(0, t + action_offset), t_len - 1)
            # For cmd-delta packs action_offset=0: label at t is delta for frame t.
            gt = action_all[gt_idx]
            qpos = qpos_all[t]
            if stats.get("use_qpos", not stats.get("no_qpos", False)):
                qpos_n = (qpos - qpos_mean) / qpos_std
            else:
                qpos_n = np.zeros_like(qpos, dtype=np.float32)
            cams = []
            for name in camera_names:
                # Lazy read one frame; match training: RGB uint8 -> /255 -> CHW
                img = np.asarray(image_ds[name][t], dtype=np.float32) / 255.0
                if img.ndim != 3 or img.shape[-1] != 3:
                    raise ValueError(f"{episode_path} t={t} camera={name} bad image shape {img.shape}")
                cams.append(np.transpose(img, (2, 0, 1)))
            image_t = torch.from_numpy(np.stack(cams, axis=0)).float().unsqueeze(0).to(device)
            qpos_t = torch.from_numpy(qpos_n).float().unsqueeze(0).to(device)
            task_t = None
            if getattr(policy.model, "num_tasks", 0) > 0:
                task_t = torch.tensor([task_id], dtype=torch.long, device=device)

            raw = policy(qpos_t, image_t, task_id=task_t)
            if is_discrete:
                pred_norm_chunk = decode_discrete(raw, policy, decode_mode, temperature)
                # Bin metrics always use argmax (classification accuracy), even if
                # continuous decode mode is expectation.
                pred_bins = raw.argmax(dim=-1)[0, 0].detach().cpu().numpy()
                if normalize_action:
                    gt_norm = (gt - action_mean) / action_std
                else:
                    gt_norm = gt.astype(np.float32)
                gt_bins = policy.discretize_normalized_actions(
                    torch.from_numpy(gt_norm).float().view(1, 1, -1).to(device)
                )[0, 0].detach().cpu().numpy()
                bin_exact = float((pred_bins == gt_bins).mean())
                bin_all_exact = float(np.all(pred_bins == gt_bins))
            else:
                pred_norm_chunk = raw
                pred_bins = None
                gt_bins = None
                bin_exact = float("nan")
                bin_all_exact = float("nan")

            pred_norm = pred_norm_chunk[0, 0].detach().cpu().numpy().astype(np.float32)
            pred = pred_norm * action_std + action_mean
            diff = pred - gt
            xyz_l2 = float(np.linalg.norm(diff[:3]))
            rot_l2 = float(np.linalg.norm(diff[3:6]))
            agree = float(xyz_l2 <= xyz_agree_m and rot_l2 <= rot_agree_rad)
            cos = cosine_sim(pred, gt)

            row = {
                "episode": episode_path.stem,
                "t": t,
                "gt_idx": gt_idx,
                "task_id": task_id,
                "xyz_l2_m": xyz_l2,
                "xyz_l2_mm": xyz_l2 * 1000.0,
                "rot_l2_rad": rot_l2,
                "l1_mean": float(np.mean(np.abs(diff))),
                "l2": float(np.linalg.norm(diff)),
                "cosine": cos,
                "agree": agree,
                "bin_dim_acc": bin_exact,
                "bin_all_exact": bin_all_exact,
            }
            for i, name in enumerate(DIM_NAMES):
                row[f"gt_{name}"] = float(gt[i])
                row[f"pred_{name}"] = float(pred[i])
                row[f"err_{name}"] = float(diff[i])
                if pred_bins is not None:
                    row[f"gt_bin_{name}"] = int(gt_bins[i])
                    row[f"pred_bin_{name}"] = int(pred_bins[i])
            rows.append(row)

    if not rows:
        return rows, {"episode": episode_path.stem, "n": 0}

    xyz = np.array([r["xyz_l2_m"] for r in rows], dtype=np.float64)
    rot = np.array([r["rot_l2_rad"] for r in rows], dtype=np.float64)
    cos = np.array([r["cosine"] for r in rows], dtype=np.float64)
    agree = np.array([r["agree"] for r in rows], dtype=np.float64)
    summary = {
        "episode": episode_path.stem,
        "n": len(rows),
        "consistency_rate": float(agree.mean()),
        "cosine_mean": float(cos.mean()),
        "xyz_l2_mm_mean": float(xyz.mean() * 1000.0),
        "xyz_l2_mm_median": float(np.median(xyz) * 1000.0),
        "rot_l2_rad_mean": float(rot.mean()),
        "l1_mean": float(np.mean([r["l1_mean"] for r in rows])),
    }
    bin_acc = [r["bin_dim_acc"] for r in rows if np.isfinite(r["bin_dim_acc"])]
    if bin_acc:
        summary["bin_dim_acc_mean"] = float(np.mean(bin_acc))
        summary["bin_all_exact_rate"] = float(np.mean([r["bin_all_exact"] for r in rows]))

    # trajectory-level similarity on concatenated vectors
    gt_traj = np.array([[r[f"gt_{n}"] for n in DIM_NAMES] for r in rows], dtype=np.float64)
    pred_traj = np.array([[r[f"pred_{n}"] for n in DIM_NAMES] for r in rows], dtype=np.float64)
    summary["traj_cosine"] = cosine_sim(pred_traj.reshape(-1), gt_traj.reshape(-1))
    per_dim_corr = {}
    for i, name in enumerate(DIM_NAMES):
        per_dim_corr[name] = safe_corr(pred_traj[:, i], gt_traj[:, i])
    summary["per_dim_corr"] = per_dim_corr
    return rows, summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    task_config = TASK_CONFIGS[args.task_name]
    dataset_dir = Path(args.dataset_dir or task_config["dataset_dir"])
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policy, stats, camera_names, chunk_size, action_offset = load_policy(
        ckpt_dir, args.ckpt_name, args.task_name, device
    )
    episode_ids = list_episodes(
        dataset_dir,
        args.max_episodes,
        args.episode_ids,
        random_one=args.random_one,
        seed=args.seed,
    )
    episode_session_map = load_episode_session_map(dataset_dir)
    used_trajectories = []
    for eid in episode_ids:
        info = episode_session_map.get(eid, {})
        used_trajectories.append(
            {
                "episode_id": eid,
                "hdf5_path": info.get("hdf5_path", str(dataset_dir / f"episode_{eid}.hdf5")),
                "session": info.get("session", ""),
                "raw_session_dir": info.get("raw_session_dir", ""),
            }
        )
    xyz_agree_m = args.xyz_agree_mm / 1000.0

    print(f"task={args.task_name}")
    print(f"dataset={dataset_dir}")
    print(f"ckpt={ckpt_dir / args.ckpt_name}")
    print(f"episodes={episode_ids}")
    print(f"cameras={camera_names} chunk={chunk_size} action_offset={action_offset}")
    print(
        f"decode={args.discrete_decode} agree: xyz<={args.xyz_agree_mm}mm "
        f"rot<={args.rot_agree_rad}rad"
    )
    print(
        f"action_bin_min={stats.get('action_bin_min')} "
        f"action_bin_max={stats.get('action_bin_max')}"
    )
    print(
        f"normalize_action={stats.get('normalize_action', True)} "
        f"action_bin_table={stats.get('action_bin_table')}"
    )
    if stats.get("normalize_action") is False:
        print("offline eval: GT/pred compared in physical action space (no action denorm)")

    all_rows: list[dict[str, Any]] = []
    ep_summaries: list[dict[str, Any]] = []
    for eid in episode_ids:
        ep_path = dataset_dir / f"episode_{eid}.hdf5"
        print(f"Evaluating {ep_path.name} ...")
        rows, summary = eval_episode(
            policy,
            stats,
            camera_names,
            ep_path,
            args.stride,
            device,
            args.discrete_decode,
            args.discrete_temperature,
            action_offset,
            xyz_agree_m,
            args.rot_agree_rad,
        )
        if args.print_compare:
            rel_stats = print_step_comparison(rows, args.rel_eps_m, args.rel_eps_rad)
            summary.update(rel_stats)
        all_rows.extend(rows)
        ep_summaries.append(summary)
        print(
            f"  n={summary['n']} consistency={summary.get('consistency_rate', float('nan')):.3f} "
            f"cosine={summary.get('cosine_mean', float('nan')):.3f} "
            f"xyz_mm={summary.get('xyz_l2_mm_mean', float('nan')):.3f}"
        )

    # overall
    overall: dict[str, Any] = {
        "task_name": args.task_name,
        "dataset_dir": str(dataset_dir),
        "ckpt": str(ckpt_dir / args.ckpt_name),
        "num_episodes": len(episode_ids),
        "episode_ids": episode_ids,
        "used_trajectories": used_trajectories,
        "num_steps": len(all_rows),
        "xyz_agree_mm": args.xyz_agree_mm,
        "rot_agree_rad": args.rot_agree_rad,
        "discrete_decode": args.discrete_decode,
        "episodes": ep_summaries,
    }
    if all_rows:
        overall["consistency_rate"] = float(np.mean([r["agree"] for r in all_rows]))
        overall["cosine_mean"] = float(np.mean([r["cosine"] for r in all_rows]))
        overall["xyz_l2_mm_mean"] = float(np.mean([r["xyz_l2_mm"] for r in all_rows]))
        overall["xyz_l2_mm_median"] = float(np.median([r["xyz_l2_mm"] for r in all_rows]))
        overall["rot_l2_rad_mean"] = float(np.mean([r["rot_l2_rad"] for r in all_rows]))
        overall["l1_mean"] = float(np.mean([r["l1_mean"] for r in all_rows]))
        bin_acc = [r["bin_dim_acc"] for r in all_rows if np.isfinite(r["bin_dim_acc"])]
        if bin_acc:
            overall["bin_dim_acc_mean"] = float(np.mean(bin_acc))
            overall["bin_all_exact_rate"] = float(np.mean([r["bin_all_exact"] for r in all_rows]))
        gt_traj = np.array([[r[f"gt_{n}"] for n in DIM_NAMES] for r in all_rows])
        pred_traj = np.array([[r[f"pred_{n}"] for n in DIM_NAMES] for r in all_rows])
        overall["traj_cosine"] = cosine_sim(pred_traj.reshape(-1), gt_traj.reshape(-1))
        overall["per_dim_corr"] = {
            name: safe_corr(pred_traj[:, i], gt_traj[:, i]) for i, name in enumerate(DIM_NAMES)
        }
        overall["per_dim_abs_err_mean"] = {
            name: float(np.mean(np.abs(pred_traj[:, i] - gt_traj[:, i])))
            for i, name in enumerate(DIM_NAMES)
        }
        if "rel_xyz" in all_rows[0]:
            overall["rel_xyz_mean"] = float(np.mean([r["rel_xyz"] for r in all_rows]))
            overall["rel_xyz_median"] = float(np.median([r["rel_xyz"] for r in all_rows]))
            overall["rel_rot_mean"] = float(np.mean([r["rel_rot"] for r in all_rows]))
            overall["rel_rot_median"] = float(np.median([r["rel_rot"] for r in all_rows]))
            overall["rel_xyz_pct_mean"] = 100.0 * overall["rel_xyz_mean"]
            overall["rel_xyz_pct_median"] = 100.0 * overall["rel_xyz_median"]
            overall["rel_rot_pct_mean"] = 100.0 * overall["rel_rot_mean"]
            overall["rel_rot_pct_median"] = 100.0 * overall["rel_rot_median"]
            overall["rel_per_dim_mean"] = {
                name: float(np.mean([r[f"rel_{name}"] for r in all_rows])) for name in DIM_NAMES
            }
            overall["rel_per_dim_pct_mean"] = {
                name: 100.0 * val for name, val in overall["rel_per_dim_mean"].items()
            }

    write_csv(out_dir / "per_step.csv", all_rows)
    # flatten episode summaries for csv
    ep_csv_rows = []
    for s in ep_summaries:
        flat = {k: v for k, v in s.items() if k not in ("per_dim_corr", "rel_per_dim_mean")}
        if "per_dim_corr" in s:
            for name, val in s["per_dim_corr"].items():
                flat[f"corr_{name}"] = val
        if "rel_per_dim_mean" in s:
            for name, val in s["rel_per_dim_mean"].items():
                flat[f"rel_mean_{name}"] = val
        ep_csv_rows.append(flat)
    write_csv(out_dir / "per_episode.csv", ep_csv_rows)
    (out_dir / "summary.json").write_text(
        json.dumps(json_safe(overall), indent=2), encoding="utf-8"
    )

    print("\n=== OVERALL ===")
    print("note: continuous metrics use discrete_decode; bin_* metrics always use argmax")
    for key in [
        "episode_ids",
        "num_steps",
        "consistency_rate",
        "cosine_mean",
        "traj_cosine",
        "xyz_l2_mm_mean",
        "rot_l2_rad_mean",
        "rel_xyz_mean",
        "rel_xyz_pct_mean",
        "rel_xyz_median",
        "rel_xyz_pct_median",
        "rel_rot_mean",
        "rel_rot_pct_mean",
        "rel_rot_median",
        "rel_rot_pct_median",
        "rel_per_dim_mean",
        "rel_per_dim_pct_mean",
        "bin_dim_acc_mean",
        "bin_all_exact_rate",
    ]:
        if key in overall:
            val = overall[key]
            if key == "rel_per_dim_pct_mean":
                print(
                    f"{key}: "
                    + "  ".join(f"{k}={v:.2f}%" for k, v in val.items())
                )
            elif key in (
                "rel_xyz_pct_mean",
                "rel_xyz_pct_median",
                "rel_rot_pct_mean",
                "rel_rot_pct_median",
            ):
                print(f"{key}: {val:.2f}%")
            else:
                print(f"{key}: {val}")
    print("\n=== USED TRAJECTORIES ===")
    for traj in used_trajectories:
        eid = traj["episode_id"]
        session = traj.get("session") or "(metadata.json 无 session 映射)"
        raw_dir = traj.get("raw_session_dir") or ""
        print(f"episode_{eid}.hdf5")
        print(f"  hdf5: {traj['hdf5_path']}")
        print(f"  session: {session}")
        if raw_dir:
            print(f"  raw: {raw_dir}")
    print(f"wrote: {out_dir / 'summary.json'}")
    print(f"wrote: {out_dir / 'per_step.csv'}")
    print(f"wrote: {out_dir / 'per_episode.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
