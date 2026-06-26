# ACT 三目训练与实机 Infer 流程

本文档记录当前已经跑通的三目（熔池 + 3D 2D + 纸面 ArUco）训练链路，以及实机推理链路。

> **仅做训练（按日期文件夹全部轨迹）**：见专用教程 [`TRAIN_BRUSH.md`](TRAIN_BRUSH.md)。

```text
三目训练：采集 -> HDF5 转换 -> ACT 训练 -> 前向测试
实机 Infer：ROS 观测桥 -> infer -> 安全盒 -> /mov_jog
```

权重路径约定：

```text
代码仓内软链接（便于脚本默认引用）：
  act/scripts/__pycache__/brush_policy       -> 外置硬盘旧版/双目标权重
  act/scripts/__pycache__/brush_policy_3cam  -> 外置硬盘三目权重（当前默认）

外置硬盘真实 checkpoint：
  /media/shugen/LcxDisk/checkpoint/brush_policy
  /media/shugen/LcxDisk/checkpoint/brush_policy_3cam

HDF5 数据集（外置硬盘）：
  /media/shugen/LcxDisk/yanjie/act/brush_hdf5/YYYY-MM-DD/
```

如需切换权重目录，统一使用环境变量：

```bash
export BRUSH_CKPT_DIR=/home/shugen/yanjie/act/scripts/__pycache__/brush_policy
# 或指向硬盘绝对路径
export BRUSH_CKPT_DIR=/media/shugen/LcxDisk/checkpoint/brush_policy_3cam
```

---

## A. 三目训练流程

三目输入为 `pool`（熔池）、`scan_2d`（3D 无激光 2D）、`paper_aruco`（纸面 USB 相机）。状态与动作均为 6 维 TCP 位姿 `(x, y, z, rx, ry, rz)`。

### A.1 一键采集训练数据

```bash
/home/shugen/yanjie/ros2_ws/scripts/collect_data.sh
```

进入 tmux `session` 窗口，看到 `>>>` 后：

```text
s    # 开始单条采集
x    # 停止并查看 pool / 3d_2d / paper_aruco 计数
r    # 多轮自动采集（例如连续 10 条）
```

每轮数据保存到：

```text
/home/shugen/yanjie/ros2_ws/data_collect/YYYY-MM-DD/HH-MM-SS/
  camera_pool/           熔池图
  camera_3d_2d/          3D 无激光 2D 图
  camera_paper_aruco/    纸面相机图
  paper_state/paper_aruco_pose.csv
  robot_state/tool_pose.csv
  session_meta.json
```

采集质量快速检查：停止一轮后，`3d_2d / pool` 比例应约 **0.30**，且 `3d_2d_fail=0`。若 `3d_2d=0`、`3d_2d_fail` 很高或比例明显偏低，先排查 3D 相机（见 B.10），不要直接用于训练。

`training_data_collect.py` 已改为优先使用 **`/capture_2d_image` 无投影取图服务**：驱动直接把 `Capture2D` 图像放进服务响应，采集端不再依赖 `/scan/image_raw` 新帧，也不会调用 `/scan_3d` 打开扫描光。

ROS 诊断命令前必须设置：

```bash
export ROS_DOMAIN_ID=9
```

### A.2 原始数据转 ACT HDF5

```bash
cd /home/shugen/yanjie/act
conda activate aloha

python3 scripts/convert_brush_data_to_act_hdf5.py \
  --raw_dir /home/shugen/yanjie/ros2_ws/data_collect/2026-06-23 \
  --out_dir /media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-06-23 \
  --overwrite
```

转换完成后检查：

```text
/media/shugen/LcxDisk/yanjie/act/brush_hdf5/YYYY-MM-DD/
  episode_0.hdf5 ... episode_N.hdf5
  manifest.csv
  quality_report.csv
  metadata.json
```

`metadata.json` 中应包含：

```json
"camera_names": ["pool", "scan_2d", "paper_aruco"]
```

若某条 session 的 `3d_2d_jpg` 过低或为 0，建议从 `--raw_dir` 中剔除该 session 后重新转换。

### A.3 更新训练配置

编辑 `act/constants.py`：

```python
BRUSH_RAW_DATA_DIR = '/home/shugen/yanjie/ros2_ws/data_collect/2026-06-23'
BRUSH_HDF5_DATA_DIR = '/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-06-23'

'brush_tool_pose_2026_06_15': {
    'dataset_dir': BRUSH_HDF5_DATA_DIR,
    'num_episodes': N,   # 与 episode_*.hdf5 数量一致
    'camera_names': ['pool', 'scan_2d', 'paper_aruco'],
    'state_dim': 6,
    ...
}
```

### A.4 训练三目 ACT 模型

默认使用三目权重软链接 `scripts/__pycache__/brush_policy_3cam`（指向外置硬盘）：

```bash
cd /home/shugen/yanjie/act
conda activate aloha

bash scripts/run_train_brush.sh
```

训练参数（脚本内已配置）：

```text
task_name:   brush_tool_pose_2026_06_15
policy:      ACT
chunk_size:  30
num_epochs:  2000
save_every:  500
```

checkpoint 会写入外置硬盘目录（通过软链接访问）：

```text
policy_best.ckpt
policy_last.ckpt
policy_epoch_*_seed_0.ckpt
dataset_stats.pkl
train_val_*.png
```

### A.5 训练后前向测试

```bash
cd /home/shugen/yanjie/act
conda activate aloha

bash scripts/run_test_forward_brush.sh
```

确认脚本能从 `scripts/__pycache__/brush_policy_3cam/policy_best.ckpt` 正常加载，且随机输入前向不报错。

### A.6 新建权重软链接（可选）

若在外置硬盘新建了 checkpoint 目录，在代码仓创建软链接即可：

```bash
ln -sfn /media/shugen/LcxDisk/checkpoint/brush_policy_3cam \
  /home/shugen/yanjie/act/scripts/__pycache__/brush_policy_3cam
```

旧版双目标模型：

```bash
ln -sfn /media/shugen/LcxDisk/checkpoint/brush_policy \
  /home/shugen/yanjie/act/scripts/__pycache__/brush_policy
```

---

## B. 三目实机推理运动方法

实机推理核心原则：

```text
infer 只负责推理（读三相机 + TCP，输出 target）
workspace_safety.py 负责安全过滤和执行 /mov_jog
ROS2 节点和 ACT infer 分开运行，避免 Python 版本冲突
```

推荐整体顺序：

```text
（可选）绕安全区巡检 -> dry-run 验证链路 -> 正式三目 infer 运动
```

### B.0 一键启动（推荐，最省事）

`ros2_ws/scripts/run_infer_3cam.sh` 把三目推理的全部步骤合并到一个 tmux 会话，自动按顺序启动 6 个窗口，无需手动开多个终端。

**先 dry-run 验证链路（机械臂不动）：**

```bash
/home/shugen/yanjie/ros2_ws/scripts/run_infer_3cam.sh dry-run
```

**正式执行（机械臂会动）：**

```bash
/home/shugen/yanjie/ros2_ws/scripts/run_infer_3cam.sh
```

tmux 会话 `brush_infer_3cam` 包含窗口：

| 窗口 | 作用 | 启动延时 |
|------|------|----------|
| `robot` | `robot_driver_bridge_node`，提供 `/tool_pos`、`/mov_jog` | 0s |
| `scan` | 3D 相机 `scan3d_camera.launch.py` | 3s |
| `pool` | 熔池相机 `pool_camera.launch.py` | 3s |
| `bridge` | `robot_observation_bridge.py`（含 `paper_aruco` USB 相机） | 8s |
| `safety` | `workspace_safety.py serve-zmq-filter` | 10s |
| `infer` | `run_infer_brush_robot.sh`（aloha 环境，三目 ACT） | 12s |
| `info` | 参数与使用说明 | — |

约 12 秒后 infer 自动开始。各窗口带 `sleep` 是为了等待上一级就绪，**不要手动跳过**。

tmux 操作（与采集脚本一致）：

```text
Ctrl+B 然后 D      退出但不停止
Ctrl+B 然后 W      切换窗口
```

重新进入：

```bash
/home/shugen/yanjie/ros2_ws/scripts/run_infer_3cam.sh attach
```

停止全部：

```bash
/home/shugen/yanjie/ros2_ws/scripts/run_infer_3cam.sh kill
```

常用环境变量（按需覆盖）：

```bash
INFER_MAX_TIMESTEPS=10 \
INFER_TARGET_DELTA_GAIN=5 \
INFER_MAX_AMPLIFIED_STEP=0.01 \
BRUSH_CKPT_DIR=/media/shugen/LcxDisk/checkpoint/brush_policy_3cam \
ROS_DOMAIN_ID=9 \
PAPER_CAMERA_DEVICE=/dev/video0 \
PAPER_CAMERA_HZ=15.0 \
SAFETY_MAX_STEP_M=0.15 \
INFER_RECORD_CSV=/tmp/infer_3cam.csv \
  /home/shugen/yanjie/ros2_ws/scripts/run_infer_3cam.sh
```

注意事项：

- 脚本默认 `PAPER_ARUCO_COLLECT=0`，纸面图由 bridge 提供，不会与 infer 抢 `/dev/video0`。
- dry-run 与正式执行使用**不同的 safety 窗口**；切换模式需 `kill` 后重跑，不要在同一会话内改。
- 首次务必先 `dry-run`，确认 `bridge` 出现 `observed=[pose, pool, paper_aruco, scan_2d]`、`safety` 出现 `accepted > 0`，再正式执行。
- 若 `OUT_OF_WORKSPACE` 过多，见 B.10 扩安全区或降低 `INFER_TARGET_DELTA_GAIN`。

下面 B.0.1 起是各窗口的**手动**启动方式（一键脚本内部即按此顺序执行；手动方式用于排查问题）。

### B.0.1 当前架构

```text
ACT / aloha / Python 3.8
  infer_brush_robot.py
    <- ZMQ observation: tcp://127.0.0.1:5554
    -> ZMQ target:      tcp://127.0.0.1:5555

ROS2 Jazzy / system Python 3.12
  robot_driver_bridge_node
    -> /tool_pos
    -> /mov_jog

  scan_camera_node
    -> /capture_2d
    -> /scan/image_raw

  pool_camera_node
    -> /pool_camera/image_raw

  robot_observation_bridge.py
    -> 读取 /tool_pos、/pool_camera/image_raw、/scan/image_raw
    -> 直接打开 USB /dev/video0 作为 paper_aruco（缩放为 320x256）
    -> 向 infer 提供 tcp://127.0.0.1:5554

  workspace_safety.py serve-zmq-filter
    <- 接收 infer target: tcp://127.0.0.1:5555
    -> 安全检查通过后调用 /mov_jog
```

不要混用环境：

- `infer_brush_robot.py` 在 `(aloha)` conda 环境运行。
- `robot_observation_bridge.py`、`workspace_safety.py`、ROS2 驱动节点在系统 ROS2 环境运行，不要在 `(aloha)` 里运行。

如果终端前面有 `(aloha)`，运行 ROS2 脚本前先执行：

```bash
conda deactivate
```

### B.0.2 每步推理运动在做什么

每一拍 `infer` 循环（`--max_timesteps N` 共 N 拍）：

```text
1. 向 observation bridge (5554) 请求观测，并触发 /capture_2d 刷新 scan_2d
2. bridge 返回：pose + pool + scan_2d + paper_aruco（三路相机缺一不可）
3. GPU 上 ACT 三目 forward，得到 6D TCP target
4. 可选：target_delta_gain 放大 xyz 位移（调试期常用）
5. 将 target 经 ZMQ (5555) 发给安全盒
6. 安全盒检查工作区、单步幅度后，调用 /mov_jog 驱动机械臂
7. 记录 CSV（若指定 --record_targets_csv）
```

数据流：

```text
三相机 + /tool_pos
  -> robot_observation_bridge (5554)
  -> infer_brush_robot.py (aloha)
  -> workspace_safety.py (5555)
  -> /mov_jog
  -> 机械臂运动
```

### B.0.3 （可选）infer 前绕安全区巡检

若希望先确认机械臂能在安全区内运动，可**只启动机器人驱动**后跑巡检（不需要相机、bridge、infer）：

```bash
cd /home/shugen/yanjie/ros2_ws
conda deactivate
source /opt/ros/jazzy/setup.bash
source install/local_setup.bash

# 先确认驱动已启动，/tool_pos 和 /mov_jog 可用

# 仅校验路径（不运动）
python3 scripts/workspace_safety.py run-inspection \
  --workspace scripts/workspace_limits.json \
  --waypoints scripts/workspace_inspection_waypoints.csv \
  --skip-current-check

# 实机沿安全区关键点运动（示教器低速、急停就绪）
python3 scripts/workspace_safety.py run-inspection \
  --workspace scripts/workspace_limits.json \
  --waypoints scripts/workspace_inspection_waypoints.csv \
  --service /mov_jog \
  --allow-entry-from-raw \
  --entry-tolerance-mm 1 \
  --execute
```

巡检结束后机械臂会停在最后一个 waypoint；若与训练轨迹起点相差较大，建议先回到接近训练起点的位姿，再启动三目 infer。

巡检与 infer **不要同时占用运动通道**：巡检直连 `/mov_jog`，infer 走 `serve-zmq-filter`。

## B.1 启动机器人驱动

新开 ROS2 终端：

```bash
cd /home/shugen/yanjie/ros2_ws
conda deactivate
source /opt/ros/jazzy/setup.bash
source /home/shugen/Documents/auto_welding/install/local_setup.bash
source install/local_setup.bash

ros2 run welding_runtime robot_driver_bridge_node --ros-args -p robot_type:=duco
```

另开终端检查：

```bash
cd /home/shugen/yanjie/ros2_ws
conda deactivate
source /opt/ros/jazzy/setup.bash
source /home/shugen/Documents/auto_welding/install/local_setup.bash
source install/local_setup.bash

ros2 topic echo --once /tool_pos
ros2 service list | grep mov_jog
```

必须确认：

```text
/tool_pos 有 x/y/z/rx/ry/rz
/mov_jog 存在
```

如果 `welding_runtime` 找不到，重新编译：

```bash
cd /home/shugen/Documents/auto_welding
conda deactivate
source /opt/ros/jazzy/setup.bash

colcon build --packages-select common_interface welding_runtime
source install/local_setup.bash
```

如果刚改过 `robot_driver_bridge_node.cpp` 里的 `quit_distance_m`，也需要重新编译 `welding_runtime`。

## B.2 启动 3D 相机

新开 ROS2 终端：

```bash
cd /home/shugen/yanjie/ros2_ws
conda deactivate
source /opt/ros/jazzy/setup.bash
source /home/shugen/Documents/auto_welding/install/local_setup.bash
source install/local_setup.bash

ros2 launch welding_scan3d_camera_driver scan3d_camera.launch.py
```

保持该终端运行。正常触发时应能看到类似：

```text
Capture2D image ready ...
Capture2D image published
```

当前已经验证过：直接使用 `/capture_2d` 比通过 `/camera_capture/capture_once_3d_2d` 包装服务更稳定。因此实机 infer 流程使用 `/capture_2d`。

## B.3 启动熔池相机

新开 ROS2 终端：

```bash
cd /home/shugen/yanjie/ros2_ws
conda deactivate
source /opt/ros/jazzy/setup.bash
source /home/shugen/Documents/auto_welding/install/local_setup.bash
source install/local_setup.bash

ros2 launch welding_pool_camera_driver pool_camera.launch.py
```

正常应看到：

```text
pool camera node ready
```

## B.4 启动 Observation Bridge

新开 ROS2 终端：

```bash
cd /home/shugen/yanjie/ros2_ws
conda deactivate
source /opt/ros/jazzy/setup.bash
source /home/shugen/Documents/auto_welding/install/local_setup.bash
source install/local_setup.bash

python3 scripts/robot_observation_bridge.py \
  --bind tcp://127.0.0.1:5554 \
  --max-observation-age-sec 30.0 \
  --capture-scan \
  --capture-2d-service /capture_2d \
  --capture-service-timeout-sec 5.0 \
  --capture-timeout-sec 10.0 \
  --camera-names pool scan_2d paper_aruco \
  --paper-camera-device /dev/video0 \
  --paper-camera-hz 15.0
```

注意：

- 必须加 `--capture-scan`，否则 bridge 不会主动触发 `/capture_2d`。
- 三目 infer 需要 `paper_aruco`，bridge 会直接打开 USB 纸面相机并把画面缩放为训练用的 `320x256` 后通过 ZMQ 返回。
- 三目 infer 时不要再让 `run_infer_brush_robot.sh` 旁路启动纸面相机采集，否则会和 bridge 抢占 `/dev/video0`。
- 当前脚本版本不支持 `--scan-refresh-period-sec` 和 `--executor-threads`，不要加这两个参数。
- 如果状态里只有 `observed=['pool']`，但还没有 infer 请求，这是正常的。
- infer 开始请求后，应能看到 `observed` 包含 `pose`、`pool`、`scan_2d`、`paper_aruco`，并且不再报 `MISSING_OBSERVATION`。

如果 infer 报：

```text
MISSING_OBSERVATION: pose
```

说明缺 `/tool_pos`，回到 B.1 检查机器人驱动。

## B.5 启动安全盒子 Dry-Run

先用 dry-run 验证安全过滤，不让机械臂运动。

新开 ROS2 终端：

```bash
cd /home/shugen/yanjie/ros2_ws
conda deactivate
source /opt/ros/jazzy/setup.bash
source /home/shugen/Documents/auto_welding/install/local_setup.bash
source install/local_setup.bash

python3 scripts/workspace_safety.py serve-zmq-filter \
  --workspace scripts/workspace_limits.json \
  --pose-topic /tool_pos \
  --real-service /mov_jog \
  --zmq-bind tcp://127.0.0.1:5555 \
  --max-step-m 0.15 \
  --max-target-age-sec 2.0 \
  --block \
  --dry-run
```

说明：

- `5555` 是 infer 发送 target 的端口。
- `--dry-run` 只检查安全，不调用真实 `/mov_jog`。
- `--max-step-m 0.011` 对应最大单步约 `11 mm`，用于配合 `--max_amplified_step_m 0.01`。
- 每次重新跑 infer 前，建议重启安全盒子，避免旧 `seq` 导致 `OLD_SEQ`。

## B.6 运行 Infer Dry-Run

新开 ACT 终端：

```bash
cd /home/shugen/yanjie/act
conda activate aloha

# 默认加载 scripts/__pycache__/brush_policy_3cam（三目权重软链接）
PAPER_ARUCO_COLLECT=0 bash scripts/run_infer_brush_robot.sh \
  --io_backend zmq \
  --observation_zmq tcp://127.0.0.1:5554 \
  --target_zmq tcp://127.0.0.1:5555 \
  --max_timesteps 10 \
  --device cuda \
  --capture_scan \
  --observation_timeout_sec 20 \
  --debug_chunk \
  --target_delta_gain 10 \
  --max_amplified_step_m 0.01 \
  --record_targets_csv /tmp/infer_targets_gain10.csv
```

运行 `scripts/run_infer_brush_robot.sh` 时，脚本默认会同时启动工控机 USB 相机的纸张 ArUco 数据采集。**三目实机 infer 时必须关闭这个旁路采集**，因为 `robot_observation_bridge.py` 已经直接打开同一个 `/dev/video0` 给模型提供 `paper_aruco` 图像：

```bash
PAPER_ARUCO_COLLECT=0 bash scripts/run_infer_brush_robot.sh ...
```

如果只是想旁路记录纸面相机图像，而不让 bridge 使用纸面相机，才保持默认采集开启。旁路采集结果按训练数据格式保存到：

```text
/home/shugen/yanjie/ros2_ws/data_collect/YYYY-MM-DD/HH-MM-SS/
  camera_paper_aruco/        原始纸张相机图像
  paper_state/
    paper_aruco_pose.csv     每张图对应的检测状态
  paper_aruco_meta.json      采集参数
```

`camera_paper_aruco` 的图片文件名格式与熔池相机、3D 相机 2D 图一致：

```text
当天微秒时间戳.计数.jpg
```

常用可调参数：

```bash
PAPER_ARUCO_DEVICE=/dev/video0
PAPER_ARUCO_HZ=2.0
PAPER_ARUCO_WIDTH=3840
PAPER_ARUCO_HEIGHT=2160
PAPER_ARUCO_WARMUP_FRAMES=30
```

如果安全盒子显示：

```text
dry-run 安全通过
accepted=...
rejected=0
```

说明：

```text
相机 -> observation bridge -> infer -> ZMQ target -> 安全盒子
```

这条链路已经正常。

## B.7 正式实机执行

确认 dry-run 正常后，停止 dry-run 安全盒子，重新启动不带 `--dry-run` 的安全盒子：

```bash
cd /home/shugen/yanjie/ros2_ws
conda deactivate
source /opt/ros/jazzy/setup.bash
source /home/shugen/Documents/auto_welding/install/local_setup.bash
source install/local_setup.bash

python3 scripts/workspace_safety.py serve-zmq-filter \
  --workspace scripts/workspace_limits.json \
  --pose-topic /tool_pos \
  --real-service /mov_jog \
  --zmq-bind tcp://127.0.0.1:5555 \
  --max-step-m 0.15 \
  --max-target-age-sec 2.0 \
  --block
```

然后在 ACT 终端运行 infer。

### B.7.1 推荐实机命令（三目，已验证可运动）

第一次正式执行建议 `--max_timesteps 10`；确认方向与幅度合理后，再用下面这条较长运行：

```bash
cd /home/shugen/yanjie/act
conda activate aloha

export BRUSH_CKPT_DIR=/media/shugen/LcxDisk/checkpoint/brush_policy_3cam

PAPER_ARUCO_COLLECT=0 bash scripts/run_infer_brush_robot.sh \
  --io_backend zmq \
  --observation_zmq tcp://127.0.0.1:5554 \
  --target_zmq tcp://127.0.0.1:5555 \
  --max_timesteps 50 \
  --device cuda \
  --capture_scan \
  --observation_timeout_sec 20 \
  --debug_chunk \
  --target_delta_gain 5 \
  --max_amplified_step_m 0.01 \
  --record_targets_csv /tmp/infer_3cam_real.csv
```

验收标准：

```text
infer 终端：相机: ['pool', 'scan_2d', 'paper_aruco']，逐步打印 target
bridge 终端：observed 含 pose, pool, scan_2d, paper_aruco
安全盒终端：已转发安全目标；accepted 持续增加
机械臂：有可见位移，方向合理
```

参数含义见 **B.8**。

## B.8 Infer 参数说明

### B.8.1 Shell 环境变量

| 变量 | 推荐值 | 含义 |
|------|--------|------|
| `PAPER_ARUCO_COLLECT` | `0` | 关闭 infer 旁路纸面采集，避免与 bridge 抢 `/dev/video0` |
| `BRUSH_CKPT_DIR` | `.../brush_policy_3cam` | 三目权重目录 |

### B.8.2 常用 infer 参数

| 参数 | 示例 | 含义 |
|------|------|------|
| `--io_backend` | `zmq` | 经 ZMQ 读观测、发 target，不在 aloha 里跑 ROS2 |
| `--observation_zmq` | `tcp://127.0.0.1:5554` | observation bridge 地址 |
| `--target_zmq` | `tcp://127.0.0.1:5555` | 安全盒地址；设置后 infer 不直接调 `/mov_jog` |
| `--max_timesteps` | `10` / `50` | 推理并发送的步数 |
| `--device` | `cuda` | GPU 推理 |
| `--capture_scan` | 开启 | 每步触发 `/capture_2d` 刷新 `scan_2d` |
| `--observation_timeout_sec` | `20` | 等待 pose + 三相机图的最长时间（秒） |
| `--debug_chunk` | 开启 | 打印 ACT 输出的 action chunk 空间跨度 |
| `--target_delta_gain` | `5` | 放大相对第一步的 xyz 位移（姿态不放大） |
| `--max_amplified_step_m` | `0.01` | gain 后相邻两步 xyz 最大 10 mm |
| `--record_targets_csv` | `/tmp/...csv` | 记录每步最终 target |

脚本 `run_infer_brush_robot.sh` 还会默认带上（须与训练一致）：

```text
--task_name brush_tool_pose_2026_06_15
--ckpt_dir brush_policy_3cam
--policy_class ACT
--chunk_size 30
--kl_weight 10 --hidden_dim 512 --dim_feedforward 3200
```

### B.8.3 关于 target_delta_gain

当前模型原始 action chunk 很小，通常单步只有 `1 mm` 以内。调试期使用：

```bash
--target_delta_gain 5
--max_amplified_step_m 0.01
```

含义：

- 只放大 `x/y/z`，`rx/ry/rz` 不放大。
- 以第一步 target 为 anchor，后续步放大相对位移。
- 相邻两步 xyz 最多 10 mm；安全盒还会用 workspace 和 `--max-step-m` 再过滤。

看到 infer 输出 `DEBUG target_delta_gain: gain=5.00` 说明放大生效。

效果稳定后逐步降低：`10 -> 5 -> 2 -> 1`，最终尽量不用 gain。

## B.9 如何确认三目都在参与推理

| 检查项 | 期望 |
|--------|------|
| infer 启动日志 | `相机: ['pool', 'scan_2d', 'paper_aruco']` |
| bridge 状态 | `observed=['pose', 'pool', 'paper_aruco', 'scan_2d']` |
| infer 能连续出 target | 缺任一路会报 `MISSING_OBSERVATION` 并停止 |
| 离线前向 | `image shape: (1, 3, 3, 256, 320)`（中间 `3` 为相机数） |

**Ablation 验证（最强）：** infer 运行时遮住纸面 USB 相机，应出现 `MISSING_OBSERVATION: paper_aruco` 或 observation 超时；放开后恢复。

**一次性抓取 ZMQ 三路图：**

```bash
cd /home/shugen/yanjie/act && conda activate aloha
python3 - <<'PY'
import zmq, cv2, numpy as np
s = zmq.Context().socket(zmq.REQ)
s.connect("tcp://127.0.0.1:5554")
s.send_json({"capture_scan": True})
r = s.recv_pyobj()
print("ok:", r.get("ok"), r.get("message"))
for name in ["pool", "scan_2d", "paper_aruco"]:
    img = r["images"][name]
    h, w = img["height"], img["width"]
    bgr = np.frombuffer(bytes(img["data"]), np.uint8).reshape(h, w, 3)
    cv2.imwrite(f"/tmp/zmq_{name}.jpg", bgr)
    print(name, h, "x", w, "-> /tmp/zmq_{}.jpg".format(name))
PY
```

注意：`training_data_collect` 里 `paper_aruco=0` 是**采集会话**计数，与 infer 无关；三目 infer 时 `PAPER_ARUCO_COLLECT=0`，纸面图由 bridge 供给模型。

## B.10 安全区与 OUT_OF_WORKSPACE

若安全盒频繁报：

```text
丢弃 infer 目标: OUT_OF_WORKSPACE: z_local below ...
```

说明模型 target 超出 `scripts/workspace_limits.json` 的有效范围。可编辑 `position_limits`，各轴向外扩 **0.03 m（3 cm）**，例如 z：

```json
"z": [-0.169019, 0.105017]
```

（在原 `[-0.139019, 0.075017]` 基础上各扩 3 cm。）

改完后**重启** `serve-zmq-filter`（不热加载）。验证：

```bash
python3 scripts/workspace_safety.py describe --workspace scripts/workspace_limits.json
```

同时可适当降低 `--target_delta_gain`，减轻模型往边界外推的趋势。

## B.11 运行顺序总表

建议按以下终端顺序启动：

```text
终端 1: robot_driver_bridge_node
终端 2: scan_camera_node
终端 3: pool_camera_node
终端 4: robot_observation_bridge.py
终端 5: workspace_safety.py serve-zmq-filter
终端 6: infer_brush_robot.py
```

正式执行前最低检查：

```bash
ros2 topic echo --once /tool_pos
ros2 service list | grep mov_jog
```

并确认 dry-run 安全盒子通过：

```text
accepted > 0
rejected = 0
```

## B.12 常见问题

### `ModuleNotFoundError: rclpy._rclpy_pybind11`

原因：在 `(aloha)` Python 3.8 里运行了 ROS2 Jazzy 的 Python 3.12 脚本。

解决：

```bash
conda deactivate
source /opt/ros/jazzy/setup.bash
source /home/shugen/Documents/auto_welding/install/local_setup.bash
source /home/shugen/yanjie/ros2_ws/install/local_setup.bash
```

### `MISSING_OBSERVATION: pose`

缺 `/tool_pos`。检查机器人驱动：

```bash
ros2 topic echo --once /tool_pos
ros2 service list | grep mov_jog
```

### `MISSING_OBSERVATION: scan_2d`

检查 3D 相机和 observation bridge。诊断前必须：

```bash
export ROS_DOMAIN_ID=9
source /opt/ros/jazzy/setup.bash
source /home/shugen/Documents/auto_welding/install/local_setup.bash
source /home/shugen/yanjie/ros2_ws/install/local_setup.bash
```

```bash
ros2 service call /capture_2d std_srvs/srv/Trigger {}
```

若一直 `waiting for service to become available`，通常是 **ROS 域不一致**（采集节点在 `ROS_DOMAIN_ID=9`，诊断终端未设置）。

若服务成功但采集时 `3d_2d=0`，与训练采集是同一类问题：重启相机栈后重试：

```bash
/home/shugen/yanjie/ros2_ws/scripts/collect_data.sh kill
/home/shugen/yanjie/ros2_ws/scripts/collect_data.sh
```

`robot_observation_bridge.py` 必须使用：

```bash
--capture-scan
--capture-2d-service /capture_2d
```

### `MISSING_OBSERVATION: paper_aruco`

纸面 USB 相机未接入 bridge 或被占用。检查：

- bridge 启动参数含 `--camera-names pool scan_2d paper_aruco`
- bridge 日志有 `paper_aruco camera started`
- infer 使用 `PAPER_ARUCO_COLLECT=0`，不要与 `paper_aruco_localize.py --collect` 同时抢 `/dev/video0`

### `OUT_OF_WORKSPACE`

见 **B.10**。可扩 workspace 或降低 `target_delta_gain`。

### `Address already in use`

ZMQ 端口被旧进程占用。停止旧的 `robot_observation_bridge.py` 或 `workspace_safety.py` 后重试。

### `OLD_SEQ`

安全盒子收到旧 infer 序号。重启 `workspace_safety.py serve-zmq-filter` 后重新跑 infer。

### `STEP_TOO_LARGE`

目标点相对当前 TCP 单步太大。处理方式：

- 减小 `--target_delta_gain`。
- 减小 `--max_amplified_step_m`。
- 或确认当前 TCP 是否处于正确安全区和正确工具坐标系。

### 机械臂几乎不动

可能原因：

- 模型原始 target 很小。
- `robot_driver_bridge_node` 的到达阈值过大。
- 安全盒子 dry-run 正常但真实安全盒子没有启动。

当前调试可使用：

```bash
--target_delta_gain 10
--max_amplified_step_m 0.01
```

并确认真实安全盒子日志出现：

```text
已转发安全目标
```

## B.13 后续训练建议

当前流程已经证明模型可以通过 ZMQ 和安全盒子驱动实机运动。下一步如果要提升模型本身效果，建议优先检查训练数据目标定义。

如果训练时使用：

```text
action[t] = qpos[t + 1]
```

模型学到的单步位移可能天然很小。可以考虑改为更远的监督目标：

```text
action[t] = qpos[t + 5]
action[t] = qpos[t + 10]
```

或者训练相对位移：

```text
delta_pose = qpos[t + k] - qpos[t]
```

训练前先保留当前已经跑通的推理链路，不要同时大改安全节点、相机节点和模型结构。