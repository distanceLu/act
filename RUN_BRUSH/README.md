# 毛刷机械臂快捷入口

统一入口目录：`/home/shugen/yanjie/RUN_BRUSH`

## 重要安全规则

- 推理与数据采集不能同时运行，否则相机会报 `device already opened`。
- 真机推理前必须先跑 `dry-run`。
- Safety Box 巡检时使用最低速度，人员离开机械臂运动范围，急停保持可用。
- 从 `dry-run` 切换到 `run` 前，先停止旧推理会话。

## 1. Safety Box 绕行

当前盒子基于 2026-08-04 teach 结果，x/y 两侧各扩了 20mm：

- x local：`-194.777 .. 171.914 mm`
- y local：`-133.822 .. 207.353 mm`
- z local：`-25.350 .. 210.903 mm`
- orientation 检查关闭；位置和路径检查保持开启

先验证，不运动：

```bash
cd /home/shugen/yanjie/RUN_BRUSH
./01_safety_box_loop.sh dry-run
```

确认路点后真机绕 XY 四边一圈：

```bash
./01_safety_box_loop.sh run
```

默认距离边界 20mm，可临时调整：

```bash
INSET_MM=30 ./01_safety_box_loop.sh dry-run
```

## 2. 四相机 best 权重推理

先确认 `welding_collect` 已正常停止。

```bash
cd /home/shugen/yanjie/RUN_BRUSH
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
cd /home/shugen/yanjie/RUN_BRUSH
BRUSH_CKPT_DIR=/media/shugen/LcxDisk/checkpoint/brush_policy_4cam_2026_08_03_rerun \
  ./03_train_discrete.sh
```

建议在独立 tmux 中运行：

```bash
tmux new -s brush_train_rerun
cd /home/shugen/yanjie/RUN_BRUSH
BRUSH_CKPT_DIR=/media/shugen/LcxDisk/checkpoint/brush_policy_4cam_2026_08_03_rerun \
  ./03_train_discrete.sh
```

## 4. TensorBoard

```bash
cd /home/shugen/yanjie/RUN_BRUSH
./04_tensorboard.sh
```

浏览器打开：<http://127.0.0.1:6006>

## 5. 2026-08-04 数据一键打包并训练

数据范围：`2026-08-04/15-28-14` ～ `2026-08-04/15-52-41`，共 10 条、task_id 0。

```bash
cd /home/shugen/yanjie/RUN_BRUSH
./05_pack_train_20260804.sh all
./05_pack_train_20260804.sh status
./05_pack_train_20260804.sh attach
```

输出：

- HDF5：`/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-08-04_dualpool_task`
- 权重：`/media/shugen/LcxDisk/checkpoint/brush_policy_4cam_2026_08_04_dualpool_discrete_b1`

## 6. 2026-08-05 数据一键打包并训练

数据范围：`2026-08-05/14-09-53` ～ `2026-08-05/14-40-19`，共 28 条、task_id 0。  
最小改动路径：仍用 `tool_pose.csv` 的 `next_tcp_pose`（与 08-04 相同）；`robot_command_state.csv` 暂不进 HDF5。

```bash
cd /home/shugen/yanjie/RUN_BRUSH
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

- HDF5：`/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-08-05_dualpool_task`
- 权重：`/media/shugen/LcxDisk/checkpoint/brush_policy_4cam_2026_08_05_dualpool_discrete_b1`
- TensorBoard：权重目录下的 `tensorboard/`
