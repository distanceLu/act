#!/usr/bin/env python3
"""Random-input forward test for the brush ACT model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from constants import TASK_CONFIGS
from policy import ACTPolicy, CNNMLPPolicy


def build_policy(policy_class: str, config: dict) -> torch.nn.Module:
    if policy_class == "ACT":
        return ACTPolicy(config)
    if policy_class == "CNNMLP":
        return CNNMLPPolicy(config)
    raise NotImplementedError(f"Unsupported policy_class: {policy_class}")


def build_policy_config(args: argparse.Namespace) -> tuple[dict, list[str], int]:
    task_config = TASK_CONFIGS[args.task_name]
    camera_names = task_config["camera_names"]
    state_dim = int(task_config.get("state_dim", 14))

    if args.policy_class == "ACT":
        policy_config = {
            "lr": args.lr,
            "num_queries": args.chunk_size,
            "kl_weight": args.kl_weight,
            "hidden_dim": args.hidden_dim,
            "dim_feedforward": args.dim_feedforward,
            "lr_backbone": args.lr_backbone,
            "backbone": args.backbone,
            "enc_layers": 4,
            "dec_layers": 7,
            "nheads": 8,
            "camera_names": camera_names,
            "state_dim": state_dim,
        }
    elif args.policy_class == "CNNMLP":
        policy_config = {
            "lr": args.lr,
            "lr_backbone": args.lr_backbone,
            "backbone": args.backbone,
            "num_queries": 1,
            "camera_names": camera_names,
            "state_dim": state_dim,
        }
    else:
        raise NotImplementedError(f"Unsupported policy_class: {args.policy_class}")

    return policy_config, camera_names, state_dim


def load_checkpoint_if_requested(policy: torch.nn.Module, args: argparse.Namespace, device: torch.device) -> None:
    if not args.ckpt:
        return
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"找不到 checkpoint: {ckpt_path}")
    state_dict = torch.load(ckpt_path, map_location=device)
    status = policy.load_state_dict(state_dict)
    print(f"Loaded checkpoint: {ckpt_path}")
    print(status)


def run(args: argparse.Namespace) -> int:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请改用 --device cpu")

    torch.manual_seed(args.seed)
    policy_config, camera_names, state_dim = build_policy_config(args)
    policy = build_policy(args.policy_class, policy_config).to(device)
    load_checkpoint_if_requested(policy, args, device)
    policy.eval()

    image_shape = (
        args.batch_size,
        len(camera_names),
        3,
        args.image_height,
        args.image_width,
    )
    qpos_shape = (args.batch_size, state_dim)
    image = torch.rand(image_shape, dtype=torch.float32, device=device)
    qpos = torch.randn(qpos_shape, dtype=torch.float32, device=device)

    with torch.inference_mode():
        action = policy(qpos, image)

    expected_shape = (
        (args.batch_size, args.chunk_size, state_dim)
        if args.policy_class == "ACT"
        else (args.batch_size, state_dim)
    )

    print("Forward OK")
    print(f"task_name: {args.task_name}")
    print(f"policy_class: {args.policy_class}")
    print(f"camera_names: {camera_names}")
    print(f"qpos shape: {tuple(qpos.shape)}")
    print(f"image shape: {tuple(image.shape)}")
    print(f"output shape: {tuple(action.shape)}")
    print(f"expected shape: {expected_shape}")

    if tuple(action.shape) != expected_shape:
        raise RuntimeError(f"输出 shape 不匹配: got {tuple(action.shape)}, expected {expected_shape}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Random forward test for brush ACT/CNNMLP policy")
    parser.add_argument("--task_name", default="brush_tool_pose_2026_06_15")
    parser.add_argument("--policy_class", default="ACT", choices=["ACT", "CNNMLP"])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ckpt", default="", help="可选：加载训练好的 policy checkpoint 后再 forward")

    # Defaults intentionally match scripts/run_infer_brush_robot.sh and scripts/run_train_brush.sh.
    parser.add_argument("--chunk_size", type=int, default=30)
    parser.add_argument("--kl_weight", type=int, default=10)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dim_feedforward", type=int, default=3200)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr_backbone", type=float, default=1e-5)
    parser.add_argument("--backbone", default="resnet18")

    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--image_width", type=int, default=320)
    parser.add_argument("--image_height", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
