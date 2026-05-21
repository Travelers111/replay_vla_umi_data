# rerun_ftumi

`rerun_ftumi` 是一个用于 UMI / FTUMI HDF5 数据回放、可视化和数据质量处理的工具集。它可以把采集得到的 `collection_*.hdf5` 复刻成 Rerun 中的 3D 机械臂运动过程，并同步显示多路相机图像、夹爪开合、TCP 轨迹、力/力矩和 Xense 触觉信息。

更完整的项目流程说明见：[rerun_ftumi项目技术说明.md](./rerun_ftumi项目技术说明.md)。

## 功能概览

- 读取 `ftumi_motor`、老版双臂 `umi`、`umi_qpos` 三类 HDF5 数据。
- 自动识别数据格式，并选择对应相机、URDF、TCP offset 和颜色通道。
- 用 Rerun 显示 3D 夹爪模型、tracker/TCP 坐标系、TCP 轨迹和多路图像。
- 对 FTUMI 多传感器异步数据做时间戳最近邻对齐。
- 支持 raw / gravity-compensated wrench 力/力矩箭头显示。
- 支持 Xense 触觉增强可视化。
- 提供图像压缩、完整性检查、重力补偿检查、轨迹质量过滤和坏文件诊断工具。

## 环境准备

建议在项目目录下运行，因为 URDF 路径是相对路径：

```bash
cd /home/eai/Share_file/rerun_ftumi
```

安装基础依赖：

```bash
pip install -r requirements.txt
```

`requirements.txt` 包含：

```text
numpy
opencv-python
h5py
rerun-sdk
```

部分工具还需要额外依赖：

- `scipy`：轨迹质量过滤相关脚本需要。
- `xensesdk`：只有 `visualize_umi_tracker_tactile.py` 的 Xense 触觉力场可视化需要。

## 快速开始

### 播放单个 HDF5

```bash
python visualize_umi_tracker.py \
    --hdf5-file "/your-data-path/collection_xxx.hdf5"
```

只播放前 300 帧：

```bash
python visualize_umi_tracker.py \
    --hdf5-file "/your-data-path/collection_xxx.hdf5" \
    --max-frames 300
```

显示重力补偿后的力/力矩：

```bash
python visualize_umi_tracker.py \
    --hdf5-file "/your-data-path/collection_xxx.hdf5" \
    --wrench-type calib
```

### 播放目录

```bash
python visualize_umi_tracker.py \
    --data-dir "/your-data-path/demo0" \
    --file-index 0
```

目录模式会扫描 `collection_*.hdf5`，并打开 Tk 文件选择窗口。切换文件时会清空旧的 Rerun world 并重新加载新文件。

### 触觉增强可视化

```bash
python visualize_umi_tracker_tactile.py \
    --hdf5-file "/your-data-path/collection_xxx.hdf5"
```

如需指定 Xense runtime config：

```bash
python visualize_umi_tracker_tactile.py \
    --hdf5-file "/your-data-path/collection_xxx.hdf5" \
    --xense-runtime-left "Docs/xense_configure/xense/runtime_OG000231" \
    --xense-runtime-right "Docs/xense_configure/xense/runtime_OG000231"
```

### 只检查图像

```bash
python image_only_replay.py \
    --hdf5-file "/your-data-path/collection_xxx.hdf5"
```

该脚本只显示相机图像，并统计每路相机的 `total / repeated / unique`，适合检查图像卡帧、损坏和重复。

### 检查原始 tracker 轨迹

```bash
python raw_tracker.py \
    --hdf5-file "/your-data-path/collection_xxx.hdf5" \
    --arm right
```

主可视化按 `cam_high` 时间线播放；`raw_tracker.py` 按 tracker 原始时间戳播放，适合排查 tracker 本身的抖动、gap 和跳点。

## 项目 Pipeline

可视化 pipeline：

```text
collection_xxx.hdf5
  -> 自动识别数据格式
  -> 选择相机 / arm / URDF / TCP offset / gripper scale 配置
  -> 创建 DataLoader
  -> 对 FTUMI 做时间戳最近邻对齐
  -> 每帧读取 tracker、gripper、camera、wrench
  -> tracker pose 转 TCP pose
  -> 用 TCP pose 驱动 URDF 夹爪模型
  -> 写入 Rerun 时间线
```

数据处理 pipeline：

```text
collection_*.hdf5
  -> 完整性检查
  -> 图像 JPEG 压缩
  -> 重力补偿残差检查
  -> 轨迹质量评分
  -> clamp 修复局部跳点
  -> COPY / CLAMPED / DROP
```

## 一个机械臂是怎么显示出来的

HDF5 里保存的是运动数据，不是机械臂模型。机械臂外观来自 `URDF_model/urdf/*.urdf` 和对应 mesh。

可视化的核心关系是：

```text
HDF5 tracker 位姿  +  TCP offset  +  URDF 模型  ->  Rerun 里的运动夹爪
```

每一帧会做：

```text
1. 读取 tracker 位姿和 gripper 开合
2. rot6d 姿态转 rotation matrix
3. TCP pose = tracker pose @ tracker_to_tcp
4. 把 URDF 夹爪模型放到 TCP pose
5. 用 gripper * gripper_scale 更新夹爪关节
6. 把 TCP 位置追加到轨迹
7. 同步显示相机图像和 wrench 箭头
```

因此，复刻轨迹的本质是：每一帧都根据 HDF5 中真实采集到的 tracker 数据，重新摆放一次 URDF 夹爪模型。

## 支持的数据格式

| 格式 | 说明 | 识别 key |
| --- | --- | --- |
| `ftumi_motor` | 新版单臂 FTUMI，包含 tracker、wrench、gripper、Xense 图像 | `state/tracker/right_rot6d` |
| `umi` | 老版双臂 UMI | `state/6d_rot/left` |
| `umi_qpos` | qpos 格式双臂数据 | `observations/qpos` |

数据格式识别由 `utils/utils.py` 中的 `detect_hdf5_format()` 完成。

## 关键模块

| 模块 | 作用 |
| --- | --- |
| `visualize_umi_tracker.py` | 主可视化入口。 |
| `visualize_umi_tracker_tactile.py` | Xense 触觉增强可视化入口。 |
| `image_only_replay.py` | 图像-only 回放与重复帧统计。 |
| `raw_tracker.py` | tracker 原始频率轨迹回放和 gap / spike 检查。 |
| `compare_trajectories.py` | 两条轨迹对比和 cross-track error。 |
| `utils/utils.py` | HDF5 loader、格式识别、URDF loader。 |
| `utils/vis_rerun.py` | Rerun 可视化配置和逐帧 log 主逻辑。 |
| `utils/transform_3d.py` | rot6d、四元数、SE(3) 相关工具。 |
| `utils/timestamps.py` | 时间戳 gap、位置 spike 和轨迹 stitching。 |
| `utils/xense_solver.py` | Xense 离线 solver 封装。 |

## 数据处理工具

### 完整性检查

轻量检查：

```bash
python check_data.py "/path/to/file_or_dir"
```

更完整的 FTUMI 批量检查：

```bash
python process-data/check_data.py \
    --data-dir "/path/to/data" \
    --non-interactive
```

检查内容包括：

- HDF5 是否能打开。
- 必需字段是否存在。
- timestamp 和 data 长度是否一致。
- timestamp 是否倒退。
- 可选字段是否缺失。
- wrench 重力补偿残差是否过大。

### 图像压缩

```bash
bash process-data/compress_images.sh "/path/to/data"
```

该流程会先检查数据，再把 `observations/images/*` 下的 RGB 图像压缩成 JPEG。depth 图不会被压缩。

压缩脚本会写临时 HDF5，校验帧数和抽样解码后再替换原文件。

### 轨迹质量过滤

```bash
python process-data/filter_quality.py \
    --data-dir "/path/to/demo" \
    --dst-dir "/path/to/demo_smoothed" \
    --non-interactive
```

输出类型：

| 结果 | 含义 |
| --- | --- |
| `COPY` | 原轨迹合格，直接复制。 |
| `CLAMPED` | 有局部跳点，已修复后写入输出目录。 |
| `DROP` | 抖动或跳点严重，不写入输出目录。 |
| `SKIP` | 缺字段或样本太少，不处理。 |

轨迹质量主要通过速度方向反转比例、位置跳点残差、旋转 SLERP 残差判断。

### 坏文件诊断

```bash
python process-data/diagnose_corrupted.py
```

该脚本读取 `process-data/corrupted-files-path` 中的路径，输出坏文件原因和是否可能修复。

## 检查数据时重点看什么

1. 3D 轨迹是否连续、平滑，是否有明显瞬移或高频抖动。
2. tracker / TCP 坐标轴方向是否合理，TCP 是否贴近夹爪末端。
3. URDF 夹爪模型是否和相机中的真实夹爪位置一致。
4. 夹爪开合是否和图像一致。
5. 相机图像是否黑屏、损坏、缺帧或大量重复。
6. `--wrench-type calib` 下，未接触物体时力模长是否接近 0。
7. Xense 图像和 marker 是否稳定，触觉接触区域是否合理。

## 常见问题定位

| 问题 | 推荐工具 |
| --- | --- |
| 相机卡帧、重复、损坏 | `image_only_replay.py` |
| tracker 原始轨迹抖动 | `raw_tracker.py` |
| 主可视化轨迹异常 | 先看 `visualize_umi_tracker.py`，再用 `raw_tracker.py` 定位 |
| 两条轨迹差异 | `compare_trajectories.py` |
| 批量 HDF5 结构问题 | `process-data/check_data.py` |
| 轨迹质量批量过滤 | `process-data/filter_quality.py` |
| 坏文件原因分析 | `process-data/diagnose_corrupted.py` |

## 注意事项

- 推荐从 `rerun_ftumi` 目录运行脚本，避免 URDF 相对路径找不到。
- 主可视化使用 `cam_high` 作为时间线；看到的不是 tracker 原始频率。
- 检查 tracker 原始问题时使用 `raw_tracker.py`。
- FTUMI 图像通常需要 BGR 转 RGB，项目配置里已处理。
- `visualize_umi_tracker_tactile.py` 需要 `xensesdk` 和匹配的 runtime config。
- `compress_images_accel.py` 是原地压缩，虽然有临时文件和校验，仍建议确认数据可恢复。
- `filter_quality.py` 不覆盖源数据，会输出到新的 smoothed 目录。

## 更多说明

项目完整流程和处理逻辑见：

- [rerun_ftumi项目技术说明.md](./rerun_ftumi项目技术说明.md)
- [Docs/Format_of_data.md](./Docs/Format_of_data.md)
- [Docs/Data_Integrity_And_Force_Check.md](./Docs/Data_Integrity_And_Force_Check.md)
- [Docs/Shake_Detection_Logic.md](./Docs/Shake_Detection_Logic.md)
- [Docs/xense_replay.md](./Docs/xense_replay.md)
