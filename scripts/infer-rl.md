# ACT 实机 Infer 最终流程

本文档记录当前已经跑通的 ACT 实机推理流程。核心原则是：

```text
infer 只负责推理
workspace_safety.py 负责安全过滤和执行 /mov_jog
ROS2 节点和 ACT infer 分开运行，避免 Python 版本冲突
```

## 0. 当前架构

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

## 1. 启动机器人驱动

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

## 2. 启动 3D 相机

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

## 3. 启动熔池相机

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

## 4. 启动 Observation Bridge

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
  --capture-timeout-sec 10.0
```

注意：

- 必须加 `--capture-scan`，否则 bridge 不会主动触发 `/capture_2d`。
- 当前脚本版本不支持 `--scan-refresh-period-sec` 和 `--executor-threads`，不要加这两个参数。
- 如果状态里只有 `observed=['pool']`，但还没有 infer 请求，这是正常的。
- infer 开始请求后，应能看到 `observed` 包含 `pool`、`scan_2d`，并且不再报 `MISSING_OBSERVATION: pose`。

如果 infer 报：

```text
MISSING_OBSERVATION: pose
```

说明缺 `/tool_pos`，回到第 1 步检查机器人驱动。

## 5. 启动安全盒子 Dry-Run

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
  --max-step-m 0.06 \
  --max-target-age-sec 2.0 \
  --block \
  --dry-run
```

说明：

- `5555` 是 infer 发送 target 的端口。
- `--dry-run` 只检查安全，不调用真实 `/mov_jog`。
- `--max-step-m 0.011` 对应最大单步约 `11 mm`，用于配合 `--max_amplified_step_m 0.01`。
- 每次重新跑 infer 前，建议重启安全盒子，避免旧 `seq` 导致 `OLD_SEQ`。

## 6. 运行 Infer Dry-Run

新开 ACT 终端：

```bash
cd /home/shugen/yanjie/act
conda activate aloha

bash scripts/run_infer_brush_robot.sh \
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

运行 `scripts/run_infer_brush_robot.sh` 时，脚本会默认同时启动工控机 USB 相机的纸张 ArUco 数据采集。采集结果按训练数据格式保存到：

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

如果本次 infer 不需要纸张相机采集，可以关闭：

```bash
PAPER_ARUCO_COLLECT=0 bash scripts/run_infer_brush_robot.sh ...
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

## 7. 正式实机执行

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
  --max-step-m 0.06 \
  --max-target-age-sec 2.0 \
  --block
```

然后在 ACT 终端运行 infer。第一次正式执行建议仍只跑 `10` 步：

```bash
cd /home/shugen/yanjie/act
conda activate aloha

bash scripts/run_infer_brush_robot.sh \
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
  --record_targets_csv /tmp/infer_targets_gain10_real.csv
```

确认机械臂运动安全、方向合理、位移可见后，再把 `--max_timesteps` 增加到 `100（一般五十步足够完成一次运行）` 或更多。

## 8. 关于 target_delta_gain

当前模型原始 action chunk 很小，通常单步只有 `1 mm` 以内。为了确认完整链路和机械臂执行能力，短期调试使用：

```bash
--target_delta_gain 10
--max_amplified_step_m 0.01
```

这表示：

- 只放大 `x/y/z` 位置偏移。
- 姿态 `rx/ry/rz` 不按该参数放大。
- 放大后的最大单步被限制在 `10 mm`。
- 安全盒子仍会用 `--max-step-m 0.011` 和 workspace 检查最终目标。

看到 infer 输出：

```text
DEBUG target_delta_gain: gain=10.00
```

说明放大逻辑正在生效。

正式收敛后，建议逐步降低：

```text
10 -> 5 -> 2 -> 1
```

最终应尽量不用 debug 放大，而通过更合理的数据和模型训练得到可执行幅度。

## 9. 运行顺序总表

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

## 10. 常见问题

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

检查 3D 相机和 observation bridge：

```bash
ros2 service call /capture_2d std_srvs/srv/Trigger {}
```

`robot_observation_bridge.py` 必须使用：

```bash
--capture-scan
--capture-2d-service /capture_2d
```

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

## 11. 后续训练建议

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