熔池相机设置
在相机采集时有时会出现曝光过强，屏闪，以及失焦问题时，最好在企业微信中联系对方，相机的细节参数是写在相机当中的，一般无法自己更改，只有焦距能够通过机械设备进行调整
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
- 真机推理必须先运行 `dry-run`，确认模型、观测、Safety Filter 和活动配置均正常。
- 从 `dry-run` 切换到 `run` 前，先停止旧推理会话。
- 平面采集器只读取 `/tool_pos`，不会主动移动机械臂；采点时仍需最低速度、可用急停和人工监护。
- 软件安全区不能保证绝对防撞，不能替代控制器原生安全功能、制动距离、碰撞检测和硬件急停。
- 当前新平面配置只保护 TCP 点，尚未覆盖刷头外壳、杆身、法兰、相机、线缆和机械臂连杆。

## 1. 安全区：五平面模式与旧盒子回退

### 1.1 当前默认：五个固定环境平面

`02_infer_discrete.sh` 当前默认使用：

```text
SAFETY_MODE=planes
/data/lcx_workspace/ros2_ws/scripts/workspace_planes_active.json
```

活动配置由实测点拟合出五个固定在机器人 `base` 坐标系中的平面：

- 桌面：5 个点。
- 左面：使用第 2、3、4 点；异常的第 1 点保留在原始记录中并标记排除。
- 右面、前面、后面：各 4 个点。
- 按要求不设置顶部平面，因此新安全区向上开放，没有 Z 上限。

每个安全面使用以下半空间约束：

```text
normal_base · point_base + d_m >= 工具点半径 + 5 mm 安全余量
```

环境平面不会跟随工具姿态旋转。运行时会根据候选 TCP 姿态，把工具坐标系中的每个危险点变换到 `base` 坐标系，再检查它是否位于全部安全半空间内。

运行时同时检查：

- 当前位姿和目标位姿。
- 起点到目标之间的中间路径。
- 平移路径每 2 mm 至少采样一次。
- 姿态变化每 2° 至少采样一次。
- 中间姿态使用四元数球面插值，因此仅旋转、不平移的动作也会被检查。

活动配置只有一个危险点：

```text
name = contact_point
offset_tool_m = [0, 0, 0]
radius_m = 0
```

这表示目前只保护活动 TCP。由于零偏置点绕自身旋转后位置不变，当前配置不能防止长刷具、夹具或法兰因姿态变化而扫到桌面或侧墙。代码已经支持非零危险点随姿态旋转，但必须取得真实且经过验证的工具几何偏置后才能配置，不能估算。

### 1.2 当前标定与质量结论

活动配置来源：

```text
/data/lcx_workspace/act/RUN_BRUSH/workspace_plane_capture/20260821_150614/
```

主要验证结果：

- 五个平面的采样稳定性、二维覆盖、拟合质量和安全侧参考点均通过。
- 桌面最大拟合残差约 0.719 mm。
- 三姿态同点角度差为 18.6°、21.9°、16.2°，均超过 15°要求。
- 三姿态换算后的同点最大偏差约 0.024 mm。
- 某些墙面采样点超出相邻“无限平面”的现象保留为警告，不改变最终五个半空间的实际拦截条件。
- 活动配置已标记为 `PASS` 并显式激活；未通过质量检查或未激活的候选文件会被运行时拒绝加载。

文件位置：

- 活动配置：`/data/lcx_workspace/ros2_ws/scripts/workspace_planes_active.json`
- 原始采集：`workspace_plane_capture/20260821_150614/workspace_planes_raw.json`
- 拟合报告：`workspace_plane_capture/20260821_150614/workspace_planes_report.txt`
- 三视图：`workspace_plane_capture/20260821_150614/workspace_planes_views.png`

### 1.3 使用新平面或回退旧盒子

使用新五平面配置进行 dry-run：

```bash
cd /data/lcx_workspace/act/RUN_BRUSH
./02_infer_discrete.sh kill
SAFETY_MODE=planes ./02_infer_discrete.sh dry-run
```

确认 Safety 窗口显示加载 `workspace_planes_active.json`，并持续返回安全检查结果后，才能真机运行：

```bash
./02_infer_discrete.sh kill
SAFETY_MODE=planes ./02_infer_discrete.sh run
```

新方案出现问题时，显式回退旧轴对齐 Safety Box：

```bash
./02_infer_discrete.sh kill
SAFETY_MODE=legacy ./02_infer_discrete.sh dry-run
```

确认后真机回退：

```bash
./02_infer_discrete.sh kill
SAFETY_MODE=legacy ./02_infer_discrete.sh run
```

旧配置文件为：

```text
/data/lcx_workspace/ros2_ws/scripts/workspace_limits.json
```

注意：`02_infer_discrete.sh` 默认是 `planes`；公共 launcher 单独运行时仍默认旧盒子。指定的安全配置不存在、不是 PASS 或未显式激活时，新平面模式会拒绝启动，不会静默换成其他配置。

### 1.4 旧 Safety Box 巡检脚本

`01_safety_box_loop.sh` 仍固定读取旧的 `workspace_limits.json`，仅用于旧盒子的中心十字巡检，不会展示或验证新五平面配置。

巡检顺序：

```text
center → Y max → Y min → center → X max → X min → center → Z max → Z min → center
```

只查看规划点，不执行机械臂运动：

```bash
cd /data/lcx_workspace/act/RUN_BRUSH
./01_safety_box_loop.sh dry-run
```

真机巡检会产生大跨度运动，只能在最低速度和人工监护下执行：

```bash
INSET_MM=30 ./01_safety_box_loop.sh run
```

该巡检只证明旧盒子的 TCP 目标点检查正常，不能证明新五平面、工具外形或真实关节运动扫掠一定安全。

### 1.5 重新采集、分析与激活平面

采集器只订阅位姿，不发布速度、不调用运动服务。活动 TCP 位于刚性接触尖端时：

```bash
cd /data/lcx_workspace
./act/RUN_BRUSH/00_collect_workspace_planes.sh tcp
```

若接触点不在 TCP 原点，必须提供准确的工具坐标偏置：

```bash
./act/RUN_BRUSH/00_collect_workspace_planes.sh tool-offset \
  --contact-offset-m X Y Z
```

采集内容为桌面 5 点、左/右/前/后各 4 点、内部安全参考点，以及同一物理点的三种姿态验证。采集结果必须先检查报告和三视图；`FAIL` 文件不能激活。

重新分析已有原始数据：

```bash
./act/RUN_BRUSH/00_collect_workspace_planes.sh analyze \
  --raw /path/to/workspace_planes_raw.json
```

激活带真实工具危险点的 PASS 配置：

```bash
./act/RUN_BRUSH/00_collect_workspace_planes.sh activate \
  --fit /path/to/workspace_planes_fit.json \
  --danger-point NAME X_OFFSET_M Y_OFFSET_M Z_OFFSET_M RADIUS_MM
```

`--danger-point` 可重复使用。若配置中只有 TCP 原点，激活器默认拒绝；只有明确接受“仅保护 TCP”时才能使用 `--allow-tcp-only`。

## 2. 三相机离散 ACT 推理

先确认 `welding_collect` 已正常停止，然后启动 dry-run：

```bash
cd /data/lcx_workspace/act/RUN_BRUSH
./02_infer_discrete.sh dry-run
```

脚本使用 `pool pool1 paper_aruco` 三路图像，启动驱动、观测 bridge、Safety Filter 和推理进程。当前默认安全模式为新五平面，dry-run 中安全目标只检查、不转发给机械臂。

进入或停止 tmux 会话：

```bash
./02_infer_discrete.sh attach
./02_infer_discrete.sh kill
```

确认 dry-run 正常后再运行：

```bash
./02_infer_discrete.sh kill
./02_infer_discrete.sh run
```

若长时间停在“启动第 1 轮推理”，先观察 Safety 的 accepted/rejected 是否仍为 0。若 infer 进程处于 `D` 状态，通常是 checkpoint 所在磁盘发生 I/O 等待，不代表平面安全检查拒绝。避免在推理加载权重时对 `/data` 执行大范围 `rg`、`find`、数据复制或打包。

## 3. 离散训练

历史训练已经完成，脚本默认拒绝覆盖已有 `policy_best.ckpt`。本次新增的
XYZ 小位移过滤版本尚未启动正式的 1000-epoch 训练。

### 3.1 XYZ 小位移过滤（2026-08-28）

训练默认对平移量使用三个独立阈值，当前均为 `0.5 mm`：

```text
keep = |dx| >= threshold_x
    OR |dy| >= threshold_y
    OR |dz| >= threshold_z
```

具体规则：

- XYZ 任一轴达到（含等于）自己的阈值，就保留该时间步。
- 一旦保留，该时间步完整的 `dx/dy/dz` 都参与训练，不只训练达标轴。
- 只有 XYZ 三轴都低于各自阈值时，才把该时间步加入 `is_pad` loss 掩码。
- 不删除 action、图像或时间步，原始 action 数值、顺序和时间轴保持不变。
- `drx/dry/drz` 完全不参与是否保留的判断；仅旋转较大不能触发保留。
- action 均值、标准差以及离散 bin 范围只根据保留动作计算。
- 若一个 batch 没有有效动作，CE/L1 返回可反传的零损失，避免 NaN；训练日志中记录 `valid_action_steps`。
- 如果整套数据没有任何动作通过过滤，会直接报错并提示降低阈值。

相关实现：

- `../utils.py`：联合过滤、训练掩码、过滤后统计量和 bin 范围。
- `../policy.py`：空掩码保护及 `valid_action_steps`。
- `../imitate_episodes.py`：三个独立的命令行阈值参数及参数校验。
- `03_train_discrete.sh`：默认阈值、数据目录和参数传递。

阈值参数的单位均为毫米：

```text
--min_delta_x_mm
--min_delta_y_mm
--min_delta_z_mm
```

训练生成的 `dataset_stats.pkl` 会保存：

- `min_delta_xyz_m`、`min_delta_xyz_mm`
- `action_filter_rule`
- action 总数、保留数、过滤数
- 保留比例和过滤比例

默认数据集为本机现有的 156-episode 数据集：

```text
/data/lcx_workspace/outputs/hdf5/2026-08-19_20_dualpool_paper_cmd_delta_20260821_095857
```

也可以通过 `DATASET_DIR` 环境变量覆盖。

使用默认 `0.5/0.5/0.5 mm` 过滤直接训练：

```bash
cd /data/lcx_workspace/act/RUN_BRUSH
./03_train_discrete.sh
```

自定义三个轴的阈值：

```bash
MIN_DELTA_X_MM=0.3 \
MIN_DELTA_Y_MM=0.5 \
MIN_DELTA_Z_MM=0.8 \
  ./03_train_discrete.sh
```

不过滤的 A/B 对照组必须把三个阈值全部设为 `0`：

```bash
MIN_DELTA_X_MM=0 \
MIN_DELTA_Y_MM=0 \
MIN_DELTA_Z_MM=0 \
  ./03_train_discrete.sh
```

为不同实验显式指定数据和输出目录：

```bash
DATASET_DIR=/path/to/hdf5_dataset \
BRUSH_CKPT_DIR=/data/lcx_workspace/outputs/checkpoint/brush_xyz_filter_exp \
  ./03_train_discrete.sh
```

当前默认数据集的复查统计（156 个 episode，共 62,035 个 action）：

- 保留 32,216 个（51.93%）
- 过滤 29,819 个（48.07%）

已验证 Bash 语法、Python 编译、阈值边界、任一轴触发、旋转不触发、独立阈值、
部分/整批全过滤的有限损失，以及真实 84.67M 参数 ACT 模型在真实数据上的一次
GPU 前向和反向传播。抽查 episode 0 的 662 个 action，其数值和顺序完全不变，
仅训练掩码发生变化。测试中的 torchvision `pretrained` 弃用警告与本次过滤无关。

### 3.2 常规重训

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
