#!/usr/bin/env python3
"""用随机动作 rollout sim_env，验证仿真环境可正常运行。"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 无图形桌面时 MuJoCo 需要离屏渲染后端（需在 import dm_control 之前设置）
if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

from constants import DT, START_ARM_POSE
from sim_env import BOX_POSE, make_sim_env
from utils import sample_box_pose, sample_insertion_pose


def default_arm_pose() -> tuple[np.ndarray, np.ndarray]:
    """从 START_ARM_POSE 提取左右臂 6 关节初始值。"""
    left = np.array(START_ARM_POSE[:6], dtype=np.float64)
    right = np.array(START_ARM_POSE[8:14], dtype=np.float64)
    return left, right


def sample_random_action(
    rng: np.random.Generator,
    arm_noise: float,
) -> np.ndarray:
    """
    生成 14 维随机动作：
    [left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)]
  夹爪在 [0, 1]；关节在初始姿态附近加高斯噪声。
    """
    left_arm, right_arm = default_arm_pose()
    action = np.zeros(14, dtype=np.float64)
    action[:6] = left_arm + rng.normal(0.0, arm_noise, size=6)
    action[7:13] = right_arm + rng.normal(0.0, arm_noise, size=6)
    action[6] = rng.uniform(0.0, 1.0)
    action[13] = rng.uniform(0.0, 1.0)
    return action


def setup_object_pose(task_name: str, rng: np.random.Generator) -> None:
    if "sim_transfer_cube" in task_name:
        BOX_POSE[0] = sample_box_pose()
    elif "sim_insertion" in task_name:
        BOX_POSE[0] = np.concatenate(sample_insertion_pose())
    else:
        raise ValueError(f"Unsupported task: {task_name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rollout sim_env with random actions.")
    parser.add_argument(
        "--task_name",
        type=str,
        default="sim_transfer_cube",
        choices=["sim_transfer_cube", "sim_insertion"],
        help="仿真任务名（传给 make_sim_env）",
    )
    parser.add_argument(
        "--num_steps",
        type=int,
        default=100,
        help="每个 episode 的步数",
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=1,
        help="episode 数量",
    )
    parser.add_argument(
        "--arm_noise",
        type=float,
        default=0.05,
        help="关节随机噪声标准差（rad）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="随机种子",
    )
    parser.add_argument(
        "--onscreen_render",
        action="store_true",
        help="实时显示相机画面（需要 DISPLAY）",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="angle",
        choices=["top", "angle", "vis"],
        help="渲染相机名",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    print(f"Creating env: {args.task_name}")
    env = make_sim_env(args.task_name)
    max_reward = env.task.max_reward

    if args.onscreen_render:
        import matplotlib.pyplot as plt

    for ep in range(args.num_episodes):
        setup_object_pose(args.task_name, rng)
        ts = env.reset()
        rewards = []
        t0 = time.time()

        if args.onscreen_render:
            ax = plt.subplot()
            plt_img = ax.imshow(ts.observation["images"][args.camera])
            plt.ion()

        print(f"\n=== Episode {ep + 1}/{args.num_episodes} ===")
        print(f"qpos shape: {ts.observation['qpos'].shape}")
        print(f"image shape: {ts.observation['images'][args.camera].shape}")

        for step in range(args.num_steps):
            action = sample_random_action(rng, arm_noise=args.arm_noise)
            ts = env.step(action)
            rewards.append(float(ts.reward))

            if args.onscreen_render:
                plt_img.set_data(ts.observation["images"][args.camera])
                plt.pause(DT)

            if ts.last():
                print(f"  Episode ended early at step {step + 1}")
                break

        if args.onscreen_render:
            plt.close()

        rewards_arr = np.array(rewards, dtype=np.float64)
        elapsed = time.time() - t0
        highest = float(rewards_arr.max()) if len(rewards_arr) else 0.0
        total = float(rewards_arr.sum())
        success = highest >= max_reward

        print(f"  steps: {len(rewards_arr)}")
        print(f"  reward sum: {total:.1f}, max: {highest:.1f} / {max_reward}")
        print(f"  success: {success}")
        print(f"  elapsed: {elapsed:.2f}s ({len(rewards_arr) / max(elapsed, 1e-6):.1f} steps/s)")

    print("\nDone.")


if __name__ == "__main__":
    main()
