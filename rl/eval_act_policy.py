#!/usr/bin/env python3
"""
评估 ACT 策略 checkpoint 在仿真环境中的胜率。

用法示例:
  python rl/eval_act_policy.py \
      --ckpt_dir /media/shugen/LcxDisk/checkpoint \
      --ckpt_name policy_epoch_500_seed_0.ckpt \
      --task_name sim_transfer_cube_scripted \
      --num_rollouts 50 \
      --chunk_size 100 --hidden_dim 512 --dim_feedforward 3200 \
      --kl_weight 10 --lr 1e-5 --temporal_agg

训练命令参考 (README L73-78):
  python3 imitate_episodes.py \
      --task_name sim_transfer_cube_scripted \
      --ckpt_dir '/media/shugen/LcxDisk/checkpoint' \
      --policy_class ACT --kl_weight 10 --chunk_size 100 --hidden_dim 512 \
      --batch_size 32 --dim_feedforward 3200 --num_epochs 2000 --lr 1e-5 --seed 0
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from einops import rearrange

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 无图形桌面时 MuJoCo 需要离屏渲染后端
if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"

from sim_env import BOX_POSE, make_sim_env
from utils import sample_box_pose, sample_insertion_pose, set_seed


def get_image(ts, camera_names):
    """从 timestep 中提取多相机图像，返回 (1, N_cam, C, H, W) tensor。"""
    curr_images = []
    for cam_name in camera_names:
        curr_image = rearrange(ts.observation["images"][cam_name], "h w c -> c h w")
        curr_images.append(curr_image)
    curr_image = np.stack(curr_images, axis=0)
    return torch.from_numpy(curr_image / 255.0).float().cuda().unsqueeze(0)


def build_policy_config(args):
    """根据命令行参数构建 ACT policy 配置（与 imitate_episodes.py 一致）。"""
    return {
        "lr": args.lr,
        "num_queries": args.chunk_size,
        "kl_weight": args.kl_weight,
        "hidden_dim": args.hidden_dim,
        "dim_feedforward": args.dim_feedforward,
        "lr_backbone": 1e-5,
        "backbone": "resnet18",
        "enc_layers": 4,
        "dec_layers": 7,
        "nheads": 8,
        "camera_names": args.camera_names,
        "state_dim": args.state_dim,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate ACT checkpoint in sim env.")
    p.add_argument("--ckpt_dir", type=str, required=True, help="checkpoint 目录路径")
    p.add_argument("--task_name", type=str, default="sim_transfer_cube_scripted",
                   choices=["sim_transfer_cube_scripted", "sim_insertion_scripted",
                            "sim_transfer_cube_human", "sim_insertion_human"])
    # ACT 超参数（需与训练时一致）
    p.add_argument("--chunk_size", type=int, default=100)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--dim_feedforward", type=int, default=3200)
    p.add_argument("--kl_weight", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--state_dim", type=int, default=14)
    p.add_argument("--camera_names", nargs="+", default=["top"])
    # 评估参数
    p.add_argument("--num_rollouts", type=int, default=50, help="rollout 次数")
    p.add_argument("--max_timesteps", type=int, default=400, help="每个 rollout 最大步数")
    p.add_argument("--temporal_agg", action="store_true", help="启用 temporal aggregation")
    p.add_argument("--ckpt_name", type=str, default="policy_best.ckpt")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--save_video", action="store_true", help="保存 rollout 视频")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    ckpt_dir = args.ckpt_dir
    task_name = args.task_name
    camera_names = args.camera_names
    state_dim = args.state_dim
    temporal_agg = args.temporal_agg
    max_timesteps = args.max_timesteps
    num_queries = args.chunk_size
    query_frequency = num_queries if not temporal_agg else 1

    # --- 加载策略 ---
    from policy import ACTPolicy

    policy_config = build_policy_config(args)
    policy = ACTPolicy(policy_config)
    ckpt_path = os.path.join(ckpt_dir, args.ckpt_name)
    loading_status = policy.load_state_dict(torch.load(ckpt_path))
    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"Loading status: {loading_status}")
    policy.cuda()
    policy.eval()

    # --- 加载归一化统计量 ---
    stats_path = os.path.join(ckpt_dir, "dataset_stats.pkl")
    with open(stats_path, "rb") as f:
        stats = pickle.load(f)
    pre_process = lambda s_qpos: (s_qpos - stats["qpos_mean"]) / stats["qpos_std"]
    post_process = lambda a: a * stats["action_std"] + stats["action_mean"]

    # --- 创建仿真环境（与 imitate_episodes.py 完全一致）---
    env = make_sim_env(task_name)
    env_max_reward = env.task.max_reward

    # --- Rollout 评估 ---
    episode_returns = []
    highest_rewards = []
    episode_steps = []
    total_success = 0

    print(f"\n{'='*60}")
    print(f"Task: {task_name}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Rollouts: {args.num_rollouts}, Max steps: {max_timesteps}")
    print(f"Temporal aggregation: {temporal_agg}")
    print(f"{'='*60}\n")

    t_start = time.time()

    for rollout_id in range(args.num_rollouts):
        # 设置物体位姿
        if "sim_transfer_cube" in task_name:
            BOX_POSE[0] = sample_box_pose()
        elif "sim_insertion" in task_name:
            BOX_POSE[0] = np.concatenate(sample_insertion_pose())

        ts = env.reset()

        if temporal_agg:
            all_time_actions = torch.zeros(
                [max_timesteps, max_timesteps + num_queries, state_dim]
            ).cuda()

        qpos_history = torch.zeros((1, max_timesteps, state_dim)).cuda()
        rewards = []

        with torch.inference_mode():
            for t in range(max_timesteps):
                obs = ts.observation
                qpos_numpy = np.array(obs["qpos"])
                qpos = pre_process(qpos_numpy)
                qpos = torch.from_numpy(qpos).float().cuda().unsqueeze(0)
                qpos_history[:, t] = qpos
                curr_image = get_image(ts, camera_names)

                # 查询策略
                if t % query_frequency == 0:
                    all_actions = policy(qpos, curr_image)

                if temporal_agg:
                    all_time_actions[[t], t : t + num_queries] = all_actions
                    actions_for_curr_step = all_time_actions[:, t]
                    actions_populated = torch.all(actions_for_curr_step != 0, axis=1)
                    actions_for_curr_step = actions_for_curr_step[actions_populated]
                    k = 0.01
                    exp_weights = np.exp(-k * np.arange(len(actions_for_curr_step)))
                    exp_weights = exp_weights / exp_weights.sum()
                    exp_weights = torch.from_numpy(exp_weights).cuda().unsqueeze(dim=1)
                    raw_action = (actions_for_curr_step * exp_weights).sum(dim=0, keepdim=True)
                else:
                    raw_action = all_actions[:, t % query_frequency]

                # 反归一化动作
                raw_action = raw_action.squeeze(0).cpu().numpy()
                action = post_process(raw_action)

                # 执行动作
                ts = env.step(action)
                rewards.append(float(ts.reward))

                terminated = ts.last()
                truncated = (t + 1) >= max_timesteps
                if terminated or truncated:
                    break

        rewards_arr = np.array(rewards)
        episode_return = float(rewards_arr.sum())
        episode_highest = float(rewards_arr.max())
        is_success = episode_highest >= env_max_reward
        if is_success:
            total_success += 1

        episode_returns.append(episode_return)
        highest_rewards.append(episode_highest)
        episode_steps.append(len(rewards))
        completed_rollouts = rollout_id + 1
        running_success_rate = total_success / completed_rollouts
        running_avg_return = float(np.mean(episode_returns))
        running_avg_steps = float(np.mean(episode_steps))

        print(
            f"  Rollout {completed_rollouts:3d}/{args.num_rollouts} | "
            f"return={episode_return:7.1f}  max_reward={episode_highest:.0f}/{env_max_reward}  "
            f"success={'YES' if is_success else 'NO '}  steps={len(rewards)}  "
            f"cum_success={running_success_rate*100:5.1f}% "
            f"({total_success}/{completed_rollouts})  avg_return={running_avg_return:7.1f}  "
            f"avg_steps={running_avg_steps:6.1f}"
        )

    elapsed = time.time() - t_start

    # --- 汇总结果 ---
    success_rate = total_success / args.num_rollouts
    avg_return = np.mean(episode_returns)
    avg_steps = np.mean(episode_steps)

    print(f"\n{'='*60}")
    print(f"  Results Summary")
    print(f"{'='*60}")
    print(f"  Success rate:  {total_success}/{args.num_rollouts} = {success_rate*100:.1f}%")
    print(f"  Average return: {avg_return:.1f}")
    print(f"  Average steps:  {avg_steps:.1f}")
    print(f"  Elapsed: {elapsed:.1f}s ({args.num_rollouts/(elapsed+1e-6):.2f} rollouts/s)")

    # 分等级统计
    for r in range(env_max_reward + 1):
        count = sum(1 for h in highest_rewards if h >= r)
        print(f"  Reward >= {r}: {count}/{args.num_rollouts} = {count/args.num_rollouts*100:.1f}%")

    # 保存结果
    result_path = os.path.join(ckpt_dir, f"eval_result_{args.task_name}.txt")
    with open(result_path, "w") as f:
        f.write(f"Task: {task_name}\n")
        f.write(f"Checkpoint: {args.ckpt_name}\n")
        f.write(f"Temporal agg: {temporal_agg}\n")
        f.write(f"Num rollouts: {args.num_rollouts}\n\n")
        f.write(f"Success rate: {success_rate*100:.1f}%\n")
        f.write(f"Average return: {avg_return:.1f}\n")
        f.write(f"Average steps: {avg_steps:.1f}\n")
        f.write(f"Highest rewards: {highest_rewards}\n")
        f.write(f"Episode returns: {episode_returns}\n")
        f.write(f"Episode steps: {episode_steps}\n")
    print(f"\n  Results saved to: {result_path}")


if __name__ == "__main__":
    main()
