# ACT 连续/离散动作的模仿学习与强化学习训练说明

本文档说明本仓库中如何运行 **连续动作** 和 **离散动作** 的 ACT 模仿学习（SFT/BC）以及 PPO 强化学习微调。以下命令默认在 `/data/lcx_workspace/act` 目录下执行。

## 0. 基本概念

本项目里主要有两类训练：

1. **模仿学习 / SFT / Behavior Cloning**
   - 入口脚本：`imitate_episodes.py`
   - 输入：ACT 格式 HDF5 数据集，即 `episode_0.hdf5`, `episode_1.hdf5`, ...
   - 输出：`policy_best.ckpt`, `policy_last.ckpt`, `policy_epoch_*_seed_0.ckpt`, `dataset_stats.pkl`

2. **强化学习 / PPO 微调**
   - 连续动作入口：`rl/ppo_draw_triangle.py`
   - 离散动作入口：`rl/ppo_draw_triangle_discrete.py`
   - 离散动作 + replay buffer 入口：`rl/ppo_draw_triangle_discrete_replay.py`
   - 输入：模仿学习训练出的 ACT checkpoint，例如 `policy_best.ckpt`
   - 输出：TensorBoard 日志、训练视频、可选 PPO 微调后的 `.pt` 权重

连续和离散的核心区别：

| 类型 | 模型输出 | 模仿学习 loss | PPO 分布 |
| --- | --- | --- | --- |
| 连续动作 | 每个动作维度直接输出实数 | `L1 + kl_weight * KL` | Gaussian / Normal |
| 离散动作 | 每个动作维度输出 bin logits | `CE + kl_weight * KL` | Categorical |

---

## 1. 环境准备

常用环境有两个：

```bash
conda activate aloha
```

用于毛笔真机 ACT 训练脚本。

```bash
conda activate aloha_ms
```

用于 ManiSkill / DrawTriangle 相关的仿真、离散动作 PPO、PPO replay 等脚本。

建议训练前进入项目目录：

```bash
cd /data/lcx_workspace/act
```

---

## 2. 数据和任务配置

任务配置在 `constants.py` 中。

当前主要任务包括：

```python
'brush_tool_pose_2026_06_15': {
    'dataset_dir': '/media/shugen/LcxDisk/yanjie/act/brush_hdf5/task0_only_46',
    'state_dim': 6,
    'camera_names': ['pool', 'scan_2d', 'paper_aruco'],
    'num_tasks': 16,
}
```

毛笔任务是 6D 连续动作，三目输入。

```python
'draw_triangle_motionplanning': {
    'dataset_dir': '/mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning_act_hdf5',
    'state_dim': 7,
    'camera_names': ['base_camera'],
}
```

DrawTriangle 是 7D 仿真动作。旧任务 `draw_triangle_motionplanning` 保持单相机 `base_camera` 不变。

如果需要仿真多视角，可使用新增任务 `draw_triangle_motionplanning_multicam`，默认三视角：

```python
'draw_triangle_motionplanning_multicam': {
    'dataset_dir': '/mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning_act_hdf5_multicam',
    'state_dim': 7,
    'camera_names': ['base_camera', 'left_camera', 'right_camera'],
}
```

支持的 DrawTriangle 相机名包括：`base_camera`, `left_camera`, `right_camera`, `front_camera`, `top_camera`。默认旧命令仍是单相机；只有显式传 `--camera-names base_camera,left_camera,right_camera` 或使用 multicam task 时才启用多相机。

训练前请确认对应数据目录下存在：

```bash
ls /media/shugen/LcxDisk/yanjie/act/brush_hdf5/task0_only_46/episode_0.hdf5
ls /mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning_act_hdf5/episode_0.hdf5
```

---

## 3. 连续动作模仿学习

### 3.1 毛笔三目连续 ACT 训练

推荐直接使用封装脚本：

```bash
cd /data/lcx_workspace/act
bash scripts/run_train_brush.sh
```

该脚本内部调用：

```bash
python3 imitate_episodes.py \
  --task_name brush_tool_pose_2026_06_15 \
  --ckpt_dir "${CKPT_DIR}" \
  --policy_class ACT \
  --kl_weight "${BRUSH_KL_WEIGHT}" \
  --chunk_size "${BRUSH_CHUNK_SIZE}" \
  --hidden_dim "${BRUSH_HIDDEN_DIM}" \
  --batch_size "${BRUSH_BATCH_SIZE}" \
  --dim_feedforward "${BRUSH_DIM_FEEDFORWARD}" \
  --num_epochs "${BRUSH_NUM_EPOCHS}" \
  --save_every "${BRUSH_SAVE_EVERY}" \
  --num_tasks "${BRUSH_NUM_TASKS}" \
  --lr "${BRUSH_LR}" \
  --seed 0
```

默认超参在 `scripts/brush_train_defaults.sh`：

```bash
BRUSH_CHUNK_SIZE=15
BRUSH_KL_WEIGHT=10
BRUSH_BATCH_SIZE=32
BRUSH_LR=2e-5
BRUSH_NUM_EPOCHS=3000
BRUSH_SAVE_EVERY=500
BRUSH_HIDDEN_DIM=512
BRUSH_DIM_FEEDFORWARD=3200
BRUSH_NUM_TASKS=16
```

如果要指定输出目录：

```bash
export BRUSH_CKPT_DIR=/media/shugen/LcxDisk/checkpoint/brush_policy_3cam_task0_46_v3
bash scripts/run_train_brush.sh
```

训练完成后会生成：

```text
policy_best.ckpt
policy_last.ckpt
policy_epoch_*_seed_0.ckpt
dataset_stats.pkl
train_val_l1_seed_0.png
train_val_kl_seed_0.png
train_val_loss_seed_0.png
```

### 3.2 DrawTriangle 连续 ACT 训练

使用：

```bash
cd /data/lcx_workspace/act
bash rl/run_train_draw_triangle.sh
```

等价核心命令：

```bash
python3 imitate_episodes.py \
  --task_name draw_triangle_motionplanning \
  --ckpt_dir /mnt/data/lcx/act/ckpt/draw_triangle \
  --policy_class ACT \
  --kl_weight 10 \
  --chunk_size 100 \
  --hidden_dim 512 \
  --batch_size 16 \
  --dim_feedforward 3200 \
  --num_epochs 2000 \
  --save_every 500 \
  --lr 1e-5 \
  --seed 0
```

注意：该命令没有传 `--action_type discrete`，因此默认 `action_type=continuous`。

---

## 4. 离散动作模仿学习

离散 ACT 仍然使用 `imitate_episodes.py`，但需要显式传入：

```bash
--action_type discrete
--num_action_bins 256
--action_bin_min -3.0
--action_bin_max 3.0
```

### 4.1 DrawTriangle 离散 ACT 训练

推荐使用封装脚本：

```bash
cd /data/lcx_workspace/act
bash rl/run_train_draw_triangle_discrete.sh
```

该脚本使用的数据和权重目录：

```bash
DATASET_DIR=/mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning_act_hdf5
CKPT_DIR=/media/shugen/LcxDisk/checkpoint/draw_triangle_discrete
```

等价核心命令：

```bash
python3 imitate_episodes.py \
  --task_name draw_triangle_motionplanning \
  --ckpt_dir /media/shugen/LcxDisk/checkpoint/draw_triangle_discrete \
  --policy_class ACT \
  --action_type discrete \
  --num_action_bins 256 \
  --action_bin_min -3.0 \
  --action_bin_max 3.0 \
  --kl_weight 10 \
  --chunk_size 100 \
  --hidden_dim 512 \
  --batch_size 16 \
  --dim_feedforward 3200 \
  --num_epochs 2000 \
  --save_every 500 \
  --lr 1e-5 \
  --seed 0
```

### 4.2 DrawTriangle 多视角离散 ACT 训练

旧的单相机任务不变；多视角需要先把 ManiSkill 原始 `trajectory.h5` 重新渲染成包含多路图像的 ACT HDF5：

```bash
cd /data/lcx_workspace/act
conda activate aloha_ms

python3 rl/convert_draw_triangle_trajectory_to_act_hdf5.py \
  --out-dir /mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning_act_hdf5_multicam \
  --camera-names base_camera,left_camera,right_camera \
  --overwrite
```

然后训练一个新的多视角 checkpoint，避免覆盖单相机权重：

```bash
bash rl/run_train_draw_triangle_discrete_multicam.sh
```

等价核心命令：

```bash
python3 imitate_episodes.py \
  --task_name draw_triangle_motionplanning_multicam \
  --ckpt_dir /media/shugen/LcxDisk/checkpoint/draw_triangle_discrete_multicam \
  --policy_class ACT \
  --action_type discrete \
  --num_action_bins 256 \
  --action_bin_min -3.0 \
  --action_bin_max 3.0 \
  --kl_weight 10 \
  --chunk_size 100 \
  --hidden_dim 512 \
  --batch_size 16 \
  --dim_feedforward 3200 \
  --num_epochs 2000 \
  --save_every 500 \
  --lr 1e-5 \
  --seed 0
```

多视角 PPO / rollout 也需要传同样的相机列表，并加载多视角 checkpoint：

```bash
--ckpt-dir /media/shugen/LcxDisk/checkpoint/draw_triangle_discrete_multicam \
--camera-names base_camera,left_camera,right_camera
```

训练完成后同样会保存：

```text
policy_best.ckpt
policy_last.ckpt
policy_epoch_*_seed_0.ckpt
dataset_stats.pkl
```

离散 checkpoint 的 `dataset_stats.pkl` 中会额外记录：

```text
action_type = discrete
num_action_bins = 256
action_bin_min = -3.0
action_bin_max = 3.0
```

---

## 5. 模仿学习 loss 说明

loss 在 `policy.py` 的 `ACTPolicy.__call__()` 中。

### 5.1 连续动作 ACT

连续动作模型直接输出实数动作：

```text
a_hat: [batch, chunk_size, action_dim]
```

训练目标是让预测动作接近示教动作，因此 imitation loss 使用 masked L1：

```python
all_l1 = F.l1_loss(actions, a_hat, reduction='none')
l1 = (all_l1 * valid_action).mean()
loss = l1 + kl_weight * kl
```

数学形式：

```text
L = L1(a_pred, a_demo) + kl_weight * KL(q(z|obs, action) || N(0, I))
```

### 5.2 离散动作 ACT

离散动作模型把每个动作维度量化成 bin。模型输出 logits：

```text
a_hat: [batch, chunk_size, action_dim, num_action_bins]
```

真实连续动作先离散成 bin label，再用交叉熵：

```python
action_bins = discretize_normalized_actions(actions)
ce = F.cross_entropy(a_hat.reshape(-1, num_action_bins), action_bins.reshape(-1))
loss = ce + kl_weight * kl
```

数学形式：

```text
L = CE(bin_pred, bin_demo) + kl_weight * KL(q(z|obs, action) || N(0, I))
```

### 5.3 为什么要有 KL

ACT 是 CVAE 风格模型。训练时 encoder 看到未来 action chunk，产生 latent posterior：

```text
q(z | observation, action_sequence)
```

KL 项约束这个 posterior 接近标准正态先验：

```text
N(0, I)
```

这样推理时没有未来动作，也可以用 prior 或 zero latent 生成 action chunk。

---

## 6. 连续动作 PPO 强化学习

连续动作 PPO 用：

```bash
rl/ppo_draw_triangle.py
```

它会读取连续 ACT checkpoint，并在 ManiSkill `DrawTriangle-v1` 环境中做 PPO 微调。

示例：

```bash
cd /data/lcx_workspace/act
conda activate aloha_ms

CUDA_VISIBLE_DEVICES=0 python rl/ppo_draw_triangle.py \
  --ckpt-dir /mnt/data/lcx/act/ckpt/draw_triangle \
  --ckpt-name policy_best.ckpt \
  --total-timesteps 100000 \
  --num-steps 512 \
  --num-minibatches 128 \
  --update-epochs 4 \
  --render-mode none \
  --learning-rate 1e-7 \
  --save-model
```

说明：

- `--ckpt-dir` 必须包含连续 ACT 的 `policy_best.ckpt` 和 `dataset_stats.pkl`
- `--camera-names` 默认是 `base_camera`
- `--replan-interval` 默认 30，必须小于等于 checkpoint 的 `chunk_size`
- 默认输出目录是：

```text
<ckpt_dir>/ppo_finetune/
```

如果加 `--save-model`，最后保存：

```text
<output_dir>/ppo_draw_triangle.pt
```

---

## 7. 离散动作 PPO 强化学习

离散动作 PPO 有两个版本。

### 7.1 普通离散 PPO

入口：

```bash
rl/ppo_draw_triangle_discrete.py
```

示例：

```bash
cd /data/lcx_workspace/act
conda activate aloha_ms

CUDA_VISIBLE_DEVICES=2 python rl/ppo_draw_triangle_discrete.py \
  --ckpt-dir /media/shugen/LcxDisk/checkpoint/draw_triangle_discrete \
  --ckpt-name policy_best.ckpt \
  --total-timesteps 100000 \
  --num-steps 512 \
  --num-minibatches 128 \
  --update-epochs 4 \
  --learning-rate 1e-6 \
  --save-model
```

说明：

- `--ckpt-dir` 必须包含离散 ACT 的 `policy_best.ckpt` 和 `dataset_stats.pkl`
- checkpoint 中会自动读取 `num_action_bins`, `action_bin_min`, `action_bin_max`
- 默认启用 dense visual reward
- PPO 中每个动作维度使用 categorical distribution

默认输出目录：

```text
/media/shugen/LcxDisk/checkpoint/draw_triangle_discrete/ppo_finetune_discrete/
```

### 7.2 离散 PPO + replay buffer

入口：

```bash
rl/ppo_draw_triangle_discrete_replay.py
```

这是当前更常用的离散 PPO 微调脚本。它先收集 replay buffer，再进行多步训练，然后继续收集新数据。

示例：

```bash
cd /data/lcx_workspace/act
conda activate aloha_ms

CUDA_VISIBLE_DEVICES=2 python rl/ppo_draw_triangle_discrete_replay.py \
  --ckpt-dir /media/shugen/LcxDisk/checkpoint/draw_triangle_discrete \
  --ckpt-name policy_best.ckpt \
  --total-timesteps 100000 \
  --replay-warmup-steps 512 \
  --train-steps-per-cycle 128 \
  --collect-steps-per-cycle 16 \
  --train-batch-size 32 \
  --replay-buffer-size 4096 \
  --learning-rate 1e-6 \
  --save-model
```

关键参数：

| 参数 | 含义 |
| --- | --- |
| `--replay-warmup-steps` | 先收集多少 macro steps 填充 replay buffer |
| `--train-steps-per-cycle` | 每轮从 replay buffer 采样训练多少步 |
| `--collect-steps-per-cycle` | 每轮训练后再采集多少新 macro steps |
| `--train-batch-size` | 每次 PPO 更新采样多少 replay transition |
| `--replay-buffer-size` | replay buffer 最大容量 |
| `--learning-rate` | PPO 微调学习率 |

默认输出目录：

```text
/media/shugen/LcxDisk/checkpoint/draw_triangle_discrete/ppo_finetune_discrete_replay/
```

如果加 `--save-model`，最终保存：

```text
<output_dir>/ppo_draw_triangle_discrete_replay.pt
```

---

## 8. 常见路径

### 8.1 毛笔连续 ACT 权重

```text
/media/shugen/LcxDisk/checkpoint/brush_policy_3cam_task0_46_v3/
```

包含：

```text
policy_best.ckpt
dataset_stats.pkl
```

### 8.2 DrawTriangle 离散 ACT 权重

```text
/media/shugen/LcxDisk/checkpoint/draw_triangle_discrete/
```

包含：

```text
policy_best.ckpt
dataset_stats.pkl
```

### 8.3 DrawTriangle ACT HDF5 数据

```text
/mnt/data/lcx/data/maniskill/DrawTriangle-v1/motionplanning_act_hdf5/
```

### 8.4 毛笔 ACT HDF5 数据

```text
/media/shugen/LcxDisk/yanjie/act/brush_hdf5/task0_only_46/
```

---

## 9. 推荐训练顺序

### 连续动作流程

```text
HDF5 数据
  -> imitate_episodes.py 连续 ACT 模仿学习
  -> policy_best.ckpt
  -> rl/ppo_draw_triangle.py 连续 PPO 微调
```

### 离散动作流程

```text
HDF5 数据
  -> imitate_episodes.py --action_type discrete 离散 ACT 模仿学习
  -> policy_best.ckpt
  -> rl/ppo_draw_triangle_discrete_replay.py 离散 PPO replay 微调
```

---

## 10. 注意事项

1. **连续和离散 checkpoint 不能混用。**
   - 连续 `action_head` 形状是 `[action_dim, hidden_dim]`
   - 离散 `action_head` 形状是 `[action_dim * num_bins, hidden_dim]`

2. **PPO 必须使用和环境匹配的 checkpoint。**
   - DrawTriangle PPO 使用 DrawTriangle 的 ACT 权重
   - 毛笔三目真机权重不能直接拿去 DrawTriangle PPO

3. **`dataset_stats.pkl` 必须和 checkpoint 配套。**
   - 它包含 qpos/action 的 mean/std
   - 离散动作还包含 bin 配置

4. **`replan_interval` 不能大于 `chunk_size`。**
   - 例如 `chunk_size=100`，`replan_interval=30` 可以
   - 如果 `chunk_size=15`，`replan_interval=30` 会报错

5. **毛笔任务使用 task conditioning。**
   - `num_tasks=16`
   - HDF5 中 `task_id` 会传给模型

6. **PPO 保存的 `.pt` 和 SFT 的 `policy_best.ckpt` 不是完全同一语义。**
   - `policy_best.ckpt` 是模仿学习 ACT 权重
   - PPO `.pt` 是 actor-critic 包装后的权重，包含 value head / PPO 相关参数

---

## 11. 快速命令汇总

### 毛笔连续模仿学习

```bash
cd /data/lcx_workspace/act
export BRUSH_CKPT_DIR=/media/shugen/LcxDisk/checkpoint/brush_policy_3cam_task0_46_v3
bash scripts/run_train_brush.sh
```

### DrawTriangle 连续模仿学习

```bash
cd /data/lcx_workspace/act
bash rl/run_train_draw_triangle.sh
```

### DrawTriangle 离散模仿学习

```bash
cd /data/lcx_workspace/act
bash rl/run_train_draw_triangle_discrete.sh
```

### DrawTriangle 连续 PPO

```bash
cd /data/lcx_workspace/act
conda activate aloha_ms
CUDA_VISIBLE_DEVICES=0 python rl/ppo_draw_triangle.py \
  --ckpt-dir /mnt/data/lcx/act/ckpt/draw_triangle \
  --ckpt-name policy_best.ckpt \
  --total-timesteps 100000 \
  --num-steps 512 \
  --num-minibatches 128 \
  --update-epochs 4 \
  --render-mode none \
  --learning-rate 1e-7 \
  --save-model
```

### DrawTriangle 离散 PPO replay

```bash
cd /data/lcx_workspace/act
conda activate aloha_ms
CUDA_VISIBLE_DEVICES=2 python rl/ppo_draw_triangle_discrete_replay.py \
  --ckpt-dir /media/shugen/LcxDisk/checkpoint/draw_triangle_discrete \
  --ckpt-name policy_best.ckpt \
  --total-timesteps 100000 \
  --replay-warmup-steps 512 \
  --train-steps-per-cycle 128 \
  --collect-steps-per-cycle 16 \
  --train-batch-size 32 \
  --replay-buffer-size 4096 \
  --learning-rate 1e-6 \
  --save-model
```
