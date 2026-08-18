# 毛刷机械臂快捷入口

统一入口目录：`/data/lcx_workspace/act/RUN_BRUSH`

本机可写输出统一到 `/data/lcx_workspace/outputs/`：

- `data_collect/` 采集与 infer 录图
- `eval/` 离线评估
- `checkpoint/` 新训练权重
- `hdf5/` 新转的 HDF5
- `rl/` 真机 PPO

`/data/yanjie` 与 `/media/shugen/LcxDisk` 只用于读取已有数据和权重。

## 重要安全规则

- 推理与数据采集不能同时运行，否则相机会报 `device already opened`。
- 真机推理前必须先跑 `dry-run`。
- Safety Box 巡检时使用最低速度，人员离开机械臂运动范围，急停保持可用。
- 从 `dry-run` 切换到 `run` 前，先停止旧推理会话。

## 1. Safety Box 绕行

从盒子中心依次展示各轴极限（保持当前 TCP 姿态，只动 x/y/z）：

```text
center → Y max → Y min → center → X max → X min → center → Z max → Z min → center
```

默认离边界内缩 20mm，避免 z_min 贴桌面。先 dry-run，再真机逐步确认。

```bash
cd /data/lcx_workspace/act/RUN_BRUSH
./01_safety_box_loop.sh dry-run
./01_safety_box_loop.sh run
```

TCP 需要先在盒子内。可临时加大内缩：

```bash
INSET_MM=30 ./01_safety_box_loop.sh dry-run
```

## 2. 四相机 best 权重推理

先确认 `welding_collect` 已正常停止。

```bash
cd /data/lcx_workspace/act/RUN_BRUSH
./02_infer_best.sh dry-run
```

脚本会启动全部驱动，等待约 12 秒后自动加载权重并开始推理，不再使用网页控制页。观察 bridge 应最终显示：

```text
pose, pool, pool1, scan_2d, paper_aruco
```

停止 dry-run 会话：

```bash
./02_infer_best.sh kill
```

真机运行：

```bash
./02_infer_best.sh run
```

进入/停止会话：

```bash
./02_infer_best.sh attach
./02_infer_best.sh kill
```

默认使用 2026-08-04 的 `policy_best.ckpt`、`argmax`、task_id 0。超参数集中在 `02_infer_best.sh` 顶部的“可直接修改的推理参数”区域。

## 3. 离散训练

本次训练已经完成，脚本默认拒绝覆盖已有 `policy_best.ckpt`。

新目录重训：

```bash
cd /data/lcx_workspace/act/RUN_BRUSH
BRUSH_CKPT_DIR=/data/lcx_workspace/outputs/checkpoint/brush_policy_4cam_2026_08_03_rerun \
  ./03_train_discrete.sh
```

建议在独立 tmux 中运行：

```bash
tmux new -s brush_train_rerun
cd /data/lcx_workspace/act/RUN_BRUSH
BRUSH_CKPT_DIR=/data/lcx_workspace/outputs/checkpoint/brush_policy_4cam_2026_08_03_rerun \
  ./03_train_discrete.sh
```

## 4. TensorBoard

```bash
cd /data/lcx_workspace/act/RUN_BRUSH
./04_tensorboard.sh
```

浏览器打开：<http://127.0.0.1:6006>

## 5. 2026-08-04 数据一键打包并训练

数据范围：`2026-08-04/15-28-14` ～ `2026-08-04/15-52-41`，共 10 条、task_id 0。

```bash
cd /data/lcx_workspace/act/RUN_BRUSH
./05_pack_train_20260804.sh all
./05_pack_train_20260804.sh status
./05_pack_train_20260804.sh attach
```

输出：

- HDF5：`/data/lcx_workspace/outputs/hdf5/2026-08-04_dualpool_task`
- 权重：`/data/lcx_workspace/outputs/checkpoint/brush_policy_4cam_2026_08_04_dualpool_discrete_b1`

## 6. 2026-08-05 数据一键打包并训练

数据范围：`2026-08-05/14-09-53` ～ `2026-08-05/14-40-19`，共 28 条、task_id 0。  
最小改动路径：仍用 `tool_pose.csv` 的 `next_tcp_pose`（与 08-04 相同）；`robot_command_state.csv` 暂不进 HDF5。

```bash
cd /data/lcx_workspace/act/RUN_BRUSH
# 建议先停采集，避免磁盘/GPU 抢占
./05_pack_train_20260805.sh all
./05_pack_train_20260805.sh status
./05_pack_train_20260805.sh attach
```

只转 HDF5 / 只训练：

```bash
./05_pack_train_20260805.sh convert
./05_pack_train_20260805.sh train
```

输出：

- HDF5：`/data/lcx_workspace/outputs/hdf5/2026-08-05_dualpool_task`
- 权重：`/data/lcx_workspace/outputs/checkpoint/brush_policy_4cam_2026_08_05_dualpool_discrete_b1`
- TensorBoard：权重目录下的 `tensorboard/`
