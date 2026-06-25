# 毛笔 ACT 训练教程（按日期文件夹）

本文档说明如何用 **`data_collect/YYYY-MM-DD/` 下全部轨迹** 训练三目 ACT 模型（熔池 + 3D 2D + 纸面相机）。

完整实机推理流程见 [`infer-rl.md`](infer-rl.md)；采集说明见 [`ros2_ws/scripts/readme.md`](../../ros2_ws/scripts/readme.md)。

---

## 0. 路径约定

| 用途 | 路径 |
| --- | --- |
| 原始采集（软链接，真实数据在外置盘） | `/home/shugen/yanjie/ros2_ws/data_collect/YYYY-MM-DD/` |
| 外置盘真实路径（等价） | `/media/shugen/LcxDisk/yanjie/data_collect/YYYY-MM-DD/` |
| HDF5 输出 | `/media/shugen/LcxDisk/yanjie/act/brush_hdf5/YYYY-MM-DD/` |
| 训练权重 | `/media/shugen/LcxDisk/checkpoint/brush_policy_3cam/` |

`data_collect` 若已软链接到外置盘，程序写 `/home/shugen/yanjie/ros2_ws/data_collect/...` 即等于写移动硬盘。

---

## 1. 确认原始轨迹

以 `2026-06-23` 为例，列出该日全部 session：

```bash
ls -1 /home/shugen/yanjie/ros2_ws/data_collect/2026-06-23
```

每个子目录 `HH-MM-SS/` 对应一条轨迹，应包含：

```text
camera_pool/
camera_3d_2d/
camera_paper_aruco/      # 若启用纸面相机
robot_state/tool_pose.csv
session_meta.json
```

采集停止后快速自检：`3d_2d / pool` 比例约 **0.30**，且 `3d_2d_fail=0`。若某条 `camera_3d_2d/` 为空或极少，建议先剔除再训练（见第 3 步）。

---

## 2. 转换全部轨迹为 HDF5

```bash
cd /home/shugen/yanjie/act
conda activate aloha

python3 scripts/convert_brush_data_to_act_hdf5.py \
  --raw_dir /home/shugen/yanjie/ros2_ws/data_collect/2026-06-23 \
  --out_dir /media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-06-23 \
  --overwrite
```

说明：

- **不加 `--max_sessions`**：会按目录名排序，转换 `--raw_dir` 下**全部** session。
- **中断后续跑**：加 `--start_episode N`，跳过前 N 条（`episode_0` … `episode_{N-1}`），不重复转换。
- 输出目录会生成 `episode_0.hdf5` … `episode_N.hdf5`，以及 `manifest.csv`、`quality_report.csv`、`metadata.json`。

---

## 3. 检查转换质量（重要）

```bash
column -t -s, /media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-06-23/quality_report.csv | less -S
```

重点字段：

| 字段 | 建议 |
| --- | --- |
| `pool_jpg` | > 0 |
| `scan_2d_jpg` | 与 `pool_jpg` 比例约 0.30；为 0 的 session 不可用 |
| `paper_aruco_jpg` | 若训练三目，应 > 0 |
| `T` | HDF5 帧数，应与 pool 对齐后的有效长度一致 |

若有个别坏 session，有两种处理方式：

**方式 A（推荐）**：把坏 session 移到备份目录后重新 `--overwrite` 转换。

```bash
mkdir -p /media/shugen/LcxDisk/yanjie/data_collect_bad/2026-06-23
mv /home/shugen/yanjie/ros2_ws/data_collect/2026-06-23/17-xx-xx \
   /media/shugen/LcxDisk/yanjie/data_collect_bad/2026-06-23/
# 再执行第 2 步转换命令
```

**方式 B**：只转换部分 session（调试用）：

```bash
python3 scripts/convert_brush_data_to_act_hdf5.py \
  --raw_dir ... --out_dir ... --max_sessions 10 --overwrite
```

**方式 C（中断后续跑）**：已生成 `episode_0` … `episode_11`，从第 12 条继续，**不要加 `--overwrite`**：

```bash
python3 scripts/convert_brush_data_to_act_hdf5.py \
  --raw_dir /home/shugen/yanjie/ros2_ws/data_collect/2026-06-23 \
  --out_dir /media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-06-23 \
  --start_episode 12
```

---

## 4. 更新 `constants.py`

编辑 [`act/constants.py`](../constants.py)：

```python
BRUSH_RAW_DATA_DIR = '/home/shugen/yanjie/ros2_ws/data_collect/2026-06-23'
BRUSH_HDF5_DATA_DIR = '/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-06-23'

'brush_tool_pose_2026_06_15': {
    'dataset_dir': BRUSH_HDF5_DATA_DIR,
    'raw_dataset_dir': BRUSH_RAW_DATA_DIR,
    'num_episodes': N,   # 必须与 episode_*.hdf5 数量一致
    'camera_names': ['pool', 'scan_2d', 'paper_aruco'],
    'state_dim': 6,
    ...
}
```

**`num_episodes` 不要手数**，转换完成后从 `metadata.json` 读取：

```bash
python3 -c "import json; m=json.load(open('/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-06-23/metadata.json')); print('num_episodes =', m['num_episodes']); print('camera_names =', m['camera_names'])"
```

确认 `camera_names` 含三项：`pool`, `scan_2d`, `paper_aruco`。

---

## 5. 启动训练

```bash
cd /home/shugen/yanjie/act
conda activate aloha

# 可选：指定权重输出目录（默认三目 checkpoint 软链接）
export BRUSH_CKPT_DIR=/media/shugen/LcxDisk/checkpoint/brush_policy_3cam

bash scripts/run_train_brush.sh
```

脚本默认参数：`chunk_size=30`，`num_epochs=2000`，`batch_size=16`，每 500 epoch 存盘。

训练产物（在外置盘）：

```text
policy_best.ckpt
policy_last.ckpt
policy_epoch_*_seed_0.ckpt
dataset_stats.pkl
train_val_*.png
```

实机数据建议训练更久（loss 平台期后再多训 3–4 倍 epoch），见 [ACT tuning tips](https://docs.google.com/document/d/1FVIZfoALXg_ZkYKaYVh-qOlaXveq5CtvJHXkY25eYhs/edit?usp=sharing)。

---

## 6. 训练后前向测试

```bash
cd /home/shugen/yanjie/act
conda activate aloha

export BRUSH_CKPT_DIR=/media/shugen/LcxDisk/checkpoint/brush_policy_3cam
bash scripts/run_test_forward_brush.sh
```

期望输出包含三相机，`image shape` 类似 `(1, 3, 3, 256, 320)`（batch, 相机数, 通道, 高, 宽）。

---

## 7. 一键命令汇总（2026-06-23 全部轨迹）

```bash
# 转换
cd /home/shugen/yanjie/act && conda activate aloha
python3 scripts/convert_brush_data_to_act_hdf5.py \
  --raw_dir /home/shugen/yanjie/ros2_ws/data_collect/2026-06-23 \
  --out_dir /media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-06-23 \
  --overwrite

# 查看 episode 数量（写入 constants.py 的 num_episodes）
python3 -c "import json; print(json.load(open('/media/shugen/LcxDisk/yanjie/act/brush_hdf5/2026-06-23/metadata.json'))['num_episodes'])"

# 训练（先改好 constants.py）
export BRUSH_CKPT_DIR=/media/shugen/LcxDisk/checkpoint/brush_policy_3cam
bash scripts/run_train_brush.sh

# 前向测试
bash scripts/run_test_forward_brush.sh
```

---

## 相关文件

| 文件 | 作用 |
| --- | --- |
| `scripts/convert_brush_data_to_act_hdf5.py` | 原始 session → ACT HDF5 |
| `scripts/run_train_brush.sh` | 训练入口 |
| `scripts/run_test_forward_brush.sh` | 加载 checkpoint 做随机前向 |
| `constants.py` | 数据路径、`num_episodes`、`camera_names` |
| `scripts/infer-rl.md` | 训练 + 实机 infer 完整链路 |
