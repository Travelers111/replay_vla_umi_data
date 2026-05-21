# rerun_ftumi 项目技术说明

本文档说明 `rerun_ftumi` 项目的整体流程、运行 pipeline、核心处理逻辑，以及一条 HDF5 采集数据是如何被复刻成 Rerun 里的机械臂轨迹可视化的。

文档重点不是逐行讲代码，而是把项目“怎么跑起来、数据怎么流动、每一步做什么处理、为什么要这么处理”讲清楚。

## 1. 项目一句话说明

`rerun_ftumi` 是一个面向 UMI / FTUMI 机器人采集数据的离线可视化与数据质量处理项目。

它读取 `collection_*.hdf5` 文件，把里面保存的：

- tracker 位姿
- 夹爪开合
- 多路相机图像
- 力/力矩传感器
- Xense 触觉图像
- 标定参数

统一到同一条时间线上，然后用 Rerun 复刻出真实采集时的机械臂运动过程。

最终你能在 Rerun 里看到：

- 3D 机械臂夹爪模型在空间中运动
- TCP 轨迹
- tracker 坐标系和 TCP 坐标系
- 多路同步相机图像
- 力和力矩箭头
- 触觉增强模式下的 Xense taxel 力场

除了可视化，项目还提供批量数据处理工具：

- HDF5 完整性检查
- 图像 JPEG 压缩
- 重力补偿残差检查
- tracker 轨迹质量判断
- 局部跳点 clamp 修复
- 坏数据诊断与过滤

## 2. 项目总 pipeline

从一份原始 HDF5 到可视化结果，完整流程可以理解为：

```text
collection_xxx.hdf5
        |
        v
识别 HDF5 数据格式
        |
        v
选择对应配置
  - 相机列表
  - 机械臂列表
  - URDF 模型
  - TCP offset
  - 夹爪比例
  - 图像颜色通道
        |
        v
创建 DataLoader
        |
        v
读取并对齐传感器数据
  - tracker
  - gripper
  - camera
  - wrench
  - xense
        |
        v
每帧计算机械臂状态
  - rot6d -> rotation matrix
  - tracker pose -> TCP pose
  - gripper raw -> URDF joint value
        |
        v
写入 Rerun
  - URDF mesh
  - Transform3D
  - trajectory
  - camera image
  - force / torque arrows
        |
        v
Rerun 时间线播放
```

从数据处理角度看，项目有两条主要 pipeline：

```text
可视化 pipeline
HDF5 -> DataLoader -> 时间戳对齐 -> TCP 位姿 -> URDF/Rerun -> 人工检查

清洗处理 pipeline
HDF5 -> 完整性检查 -> 图像压缩 -> 轨迹质量评分 -> clamp 修复 / DROP -> 输出干净目录
```

## 3. 项目目录结构和文件职责

```text
rerun_ftumi/
├── visualize_umi_tracker.py
├── visualize_umi_tracker_tactile.py
├── image_only_replay.py
├── raw_tracker.py
├── compare_trajectories.py
├── check_data.py
├── requirements.txt
├── readme.md
│
├── utils/
│   ├── utils.py
│   ├── vis_rerun.py
│   ├── transform_3d.py
│   ├── timestamps.py
│   ├── cross_track.py
│   └── xense_solver.py
│
├── process-data/
│   ├── compress_images.sh
│   ├── compress_images_accel.py
│   ├── check_data.py
│   ├── filter_quality.py
│   ├── trajectory_quality.py
│   ├── diagnose_corrupted.py
│   ├── align_coordinate.py
│   └── logs/
│
├── URDF_model/
│   ├── urdf/
│   └── meshes/
│
└── Docs/
    ├── Format_of_data.md
    ├── Data_Integrity_And_Force_Check.md
    ├── Shake_Detection_Logic.md
    ├── Timestamps_padding.md
    ├── spike_detction.md
    └── xense_replay.md
```

### 3.1 顶层脚本

| 文件 | 职责 |
| --- | --- |
| `visualize_umi_tracker.py` | 主可视化入口。负责启动 Rerun、识别 HDF5 格式、加载 URDF、逐帧显示轨迹、图像、夹爪、力/力矩。 |
| `visualize_umi_tracker_tactile.py` | 触觉增强入口。在主可视化基础上增加 Xense taxel 力场显示。 |
| `image_only_replay.py` | 只显示图像，不显示机械臂，用来检查图像缺失、重复帧、解码和颜色通道。 |
| `raw_tracker.py` | 按 tracker 原始频率播放轨迹，不跟 `cam_high` 对齐，用来检查 tracker 本身是否有抖动、gap、spike。 |
| `compare_trajectories.py` | 对比两个 HDF5 的轨迹，计算点到折线的 cross-track error，并在 Rerun 里显示两条轨迹和误差曲线。 |
| `check_data.py` | 顶层轻量 HDF5 检查工具，检查必需字段、长度匹配和时间戳递增。 |

### 3.2 `utils/`

| 文件 | 职责 |
| --- | --- |
| `utils.py` | HDF5 格式识别、DataLoader、图像读取、wrench 读取、URDF 模型加载。 |
| `vis_rerun.py` | Rerun 可视化主逻辑：配置、每帧 log、相机显示、轨迹显示、触觉显示、Tk 文件选择窗口。 |
| `transform_3d.py` | 3D 位姿数学：rot6d 转旋转矩阵、矩阵转四元数、pose 转 SE(3)。 |
| `timestamps.py` | tracker 原始时间戳 gap 检测、位置 spike 检测、缺口补点与轨迹拼接。 |
| `cross_track.py` | 两条轨迹的 cross-track error 计算。 |
| `xense_solver.py` | Xense 离线 solver 封装，把触觉图像转成 taxel force grid 和 marker。 |

### 3.3 `process-data/`

| 文件 | 职责 |
| --- | --- |
| `compress_images.sh` | 压缩 pipeline 的 shell 入口。先检查数据，再调用 Python 压缩。 |
| `compress_images_accel.py` | 多进程/多线程 HDF5 图像 JPEG 压缩。 |
| `check_data.py` | 更完整的 FTUMI HDF5 完整性检查和重力补偿残差检查。 |
| `filter_quality.py` | 批量轨迹质量过滤，对可修复跳点做 clamp，严重坏轨迹 DROP。 |
| `trajectory_quality.py` | 轨迹质量指标计算器：抖动、跳变、残差、速度反转等。 |
| `diagnose_corrupted.py` | 对坏文件列表做详细诊断，判断是否可能修复。 |
| `align_coordinate.py` | 将 tracker pose 归一化到首帧右手 tracker 坐标系。 |

## 4. 运行方式

### 4.1 环境准备

基础依赖：

```bash
cd /home/eai/Share_file/rerun_ftumi
pip install -r requirements.txt
```

`requirements.txt` 里是：

```text
numpy
opencv-python
h5py
rerun-sdk
```

实际使用中还有两个常见额外依赖：

- `scipy`：轨迹质量过滤工具需要。
- `xensesdk`：只有触觉可视化需要。

推荐从 `rerun_ftumi` 项目目录运行，因为 URDF 路径是相对路径：

```bash
cd /home/eai/Share_file/rerun_ftumi
```

### 4.2 播放单个 HDF5

```bash
python visualize_umi_tracker.py \
    --hdf5-file "/your-data-path/collection_xxx.hdf5"
```

限制帧数：

```bash
python visualize_umi_tracker.py \
    --hdf5-file "/your-data-path/collection_xxx.hdf5" \
    --max-frames 300
```

显示重力补偿后的力：

```bash
python visualize_umi_tracker.py \
    --hdf5-file "/your-data-path/collection_xxx.hdf5" \
    --wrench-type calib
```

### 4.3 播放一个目录

```bash
python visualize_umi_tracker.py \
    --data-dir "/your-data-path/demo0" \
    --file-index 0
```

目录模式会扫描：

```text
collection_*.hdf5
```

然后打开 Tk 文件选择窗口。你可以双击切换文件；切换时程序会清空 Rerun 中旧世界，再重新加载新文件。

### 4.4 播放触觉力场

```bash
python visualize_umi_tracker_tactile.py \
    --hdf5-file "/your-data-path/collection_xxx.hdf5"
```

如果有左右传感器对应的 runtime config：

```bash
python visualize_umi_tracker_tactile.py \
    --hdf5-file "/your-data-path/collection_xxx.hdf5" \
    --xense-runtime-left "Docs/xense_configure/xense/runtime_OG000231" \
    --xense-runtime-right "Docs/xense_configure/xense/runtime_OG000231"
```

### 4.5 只检查图像

```bash
python image_only_replay.py \
    --hdf5-file "/your-data-path/collection_xxx.hdf5"
```

这个脚本不会显示机械臂，只显示相机，并统计每路相机重复帧。

### 4.6 检查原始 tracker

```bash
python raw_tracker.py \
    --hdf5-file "/your-data-path/collection_xxx.hdf5" \
    --arm right
```

它不以 `cam_high` 为时间线，而是按 tracker 自己的原始时间戳播放。

### 4.7 批量压缩图像

```bash
bash rerun_ftumi/process-data/compress_images.sh /path/to/data
```

### 4.8 批量过滤轨迹质量

```bash
python rerun_ftumi/process-data/filter_quality.py \
    --data-dir /path/to/demo \
    --dst-dir /path/to/demo_smoothed \
    --non-interactive
```

父目录批量处理：

```bash
python rerun_ftumi/process-data/filter_quality.py \
    --root-dir /path/to/root \
    --dst-root-dir /path/to/output_root \
    --non-interactive
```

## 5. HDF5 数据格式

项目兼容三类 HDF5。

| 格式 | 说明 | 识别 key |
| --- | --- | --- |
| `ftumi_motor` | 新版单臂 FTUMI，包含 right tracker、wrench、gripper、Xense 图像等 | `state/tracker/right_rot6d` |
| `umi` | 老版双臂 UMI，左右臂状态存在 `state/6d_rot` | `state/6d_rot/left` |
| `umi_qpos` | qpos 格式双臂数据，左右臂状态拼在 `observations/qpos` | `observations/qpos` |

格式识别只看 HDF5 内部 key，不看文件名。

### 5.1 FTUMI 文件主要结构

FTUMI 是项目里最复杂、也是处理最多的格式。典型结构：

```text
/
├── observations/
│   ├── images/
│   │   ├── cam_high
│   │   ├── cam_high_depth
│   │   ├── cam_fisheye
│   │   ├── cam_xense_left
│   │   └── cam_xense_right
│   └── timestamps/
│       ├── cam_high
│       ├── cam_fisheye
│       ├── cam_xense_left
│       ├── cam_xense_right
│       ├── tracker_head
│       ├── tracker_right
│       ├── wrench
│       └── gripper
│
├── state/
│   ├── tracker/
│   │   ├── head
│   │   ├── head_rot6d
│   │   ├── right
│   │   └── right_rot6d
│   ├── wrench/
│   │   └── raw
│   ├── gripper/
│   │   ├── cur_width
│   │   ├── cmd_width
│   │   ├── tau
│   │   └── alpha
│   ├── xense_left/
│   └── xense_right/
│
├── calib/
│   └── wrench/
│       ├── m
│       ├── c
│       ├── f0
│       └── t0
│
├── motor_ctrl_infos/
└── subtask
```

### 5.2 关键字段含义

| 字段 | 含义 |
| --- | --- |
| `observations/images/*` | 多路相机图像。可能是原始数组，也可能是 JPEG 压缩字节。 |
| `observations/timestamps/*` | 每个传感器自己的时间戳。 |
| `state/tracker/right_rot6d` | 右手 tracker 位姿，格式为 `[x,y,z,rot6d]`。 |
| `state/tracker/right` | 右手 tracker 位姿，格式为 `[x,y,z,qx,qy,qz,qw]`。 |
| `state/gripper/cur_width` | 当前夹爪开合宽度。 |
| `state/wrench/raw` | 原始 6 维力/力矩。 |
| `calib/wrench/*` | 重力补偿用的质量、质心和零偏参数。 |

### 5.3 多传感器不同频率

FTUMI 的关键问题是不同传感器采样频率不同：

| 传感器 | 频率特征 |
| --- | --- |
| `cam_high` | 约 30Hz |
| `cam_fisheye` | 约 30Hz |
| `tracker_right/head` | 约 120Hz |
| `wrench` | 约 500Hz |
| `gripper` | 约 200Hz |
| `cam_xense_left/right` | 约 30Hz，但也可能和主相机不同步 |

因此不能直接用同一个 frame index 读取所有数据。项目必须先做时间戳对齐。

## 6. 数据如何被统一成机械臂状态

可视化层不直接关心 HDF5 内部具体 key。它只希望拿到统一格式：

```text
[x, y, z, rot6d(6), gripper]
```

这个统一状态由 DataLoader 负责生成。

### 6.1 `FtumiMotorDataLoader`

用于 `ftumi_motor`。

它做的事情：

```text
打开 HDF5
  -> 读取 cam_high 时间戳作为主时间线
  -> 为其他所有传感器预计算最近邻索引
  -> 预加载较小的状态数组
  -> 图像按帧读取，不一次性读入内存
```

每一帧调用 `get_state(frame_idx, "right")` 时：

```text
当前 cam_high 时间 = cam_ts[frame_idx]
  -> 找最近的 tracker_right 样本
  -> 读取 right_rot6d
  -> 找最近的 gripper 样本
  -> 读取 cur_width
  -> 拼成 [x,y,z,rot6d,gripper]
```

如果读取图像：

```text
当前 cam_high 时间 = cam_ts[frame_idx]
  -> 找对应相机最近的图像样本
  -> 如果是原始数组，直接返回
  -> 如果是 JPEG bytes，用 OpenCV 解码
```

如果读取 wrench：

```text
当前 cam_high 时间 = cam_ts[frame_idx]
  -> 找最近的 wrench 样本
  -> 根据 --wrench-type 决定返回 raw 还是 calib
```

### 6.2 `UMIDataLoader`

用于老版双臂 UMI。

这种格式更简单：

```text
state/6d_rot/left
state/6d_rot/right
```

已经按帧存好，每帧直接读取即可。

### 6.3 `UMIQposDataLoader`

用于 qpos 格式。

qpos 是 20 维：

```text
qpos[0:10]   -> left arm
qpos[10:20]  -> right arm
```

DataLoader 会根据 arm 名字切出对应的 10 维状态。

## 7. 时间戳对齐逻辑

FTUMI 可视化的核心处理之一就是时间戳对齐。

主时间线：

```text
observations/timestamps/cam_high
```

其他传感器都对齐到 `cam_high`。

对于每一个 `cam_high` 时间 `t`：

```text
tracker_right:    找离 t 最近的 tracker 时间戳
wrench:           找离 t 最近的 wrench 时间戳
gripper:          找离 t 最近的 gripper 时间戳
cam_fisheye:      找离 t 最近的 fisheye 时间戳
cam_xense_left:   找离 t 最近的 xense left 时间戳
cam_xense_right:  找离 t 最近的 xense right 时间戳
```

结果是建立一张索引映射表：

```text
cam_high frame idx -> each sensor source idx
```

播放时第 `frame_idx` 帧不再重新搜索，而是直接查这张表。

为什么这么做：

1. 多传感器不同频率，必须对齐。
2. 最近邻对齐简单稳定，适合可视化检查。
3. 预计算索引能减少逐帧开销。

需要注意：

- 主可视化看到的是对齐到 `cam_high` 后的轨迹，不是 tracker 原始 120Hz 轨迹。
- 如果怀疑 tracker 原始数据有问题，要用 `raw_tracker.py`。

## 8. 一个机械臂如何在 Rerun 里显示出来

这是项目最核心的逻辑。

### 8.1 HDF5 提供运动，URDF 提供外观

HDF5 里保存的是运动数据：

```text
每一帧 tracker 在世界坐标系下的位置和姿态
```

URDF 提供的是模型外观：

```text
夹爪有哪些 link
每个 link 用哪个 mesh
link 之间有哪些 joint
joint 怎么动
```

所以可视化不是从 HDF5 里读取“机械臂模型”，而是：

```text
用 HDF5 里的轨迹驱动项目里的 URDF 模型
```

### 8.2 tracker pose 和 TCP pose

采集时 tracker 通常安装在夹爪或相机上。tracker 位置不一定就是夹爪真正工作点。

因此项目定义了：

```text
tracker_to_tcp
```

也叫 `tcp_offset`。

每一帧都做：

```text
TCP pose = tracker pose @ tracker_to_tcp
```

得到 TCP pose 后，才把夹爪模型放到这个位置上。

### 8.3 rot6d 转旋转矩阵

HDF5 中很多姿态用 rot6d 表示。可视化不能直接用 rot6d，需要先转成 3x3 旋转矩阵。

大致过程：

```text
取 rot6d 前 3 个数作为第一行
取 rot6d 后 3 个数作为第二行
做正交化
叉乘得到第三行
组成 3x3 rotation matrix
```

然后再转成 Rerun 需要的四元数。

### 8.4 URDF 模型加载

程序启动时会加载对应 URDF：

```text
FTUMI      -> URDF_model/urdf/ftumi_motor.urdf
双臂 UMI   -> URDF_model/urdf/arx_umi.urdf
```

加载 URDF 时会解析：

- link 层级
- mesh 路径
- fixed joint
- prismatic / revolute joint
- mimic joint

固定 mesh 和固定 joint 只在开始时写入 Rerun 一次。每帧变化的是：

- 夹爪整体 Transform
- 夹爪开合 joint

### 8.5 每帧驱动模型

每一帧都会更新：

```text
world/right_arm/gripper
```

这个路径下挂着 URDF 夹爪模型。

更新内容：

```text
translation = TCP position
rotation = TCP rotation
```

这就让夹爪模型跟随采集轨迹运动起来。

### 8.6 夹爪开合

HDF5 里保存的 `gripper` 是采集系统中的夹爪量，需要转换成 URDF joint 值。

转换逻辑：

```text
joint_value = gripper * gripper_scale
```

配置里有不同 scale：

```text
FTUMI: 1.0 / 2000.0
UMI:   0.044 / 82.0
```

这样 Rerun 中的夹爪开合才会和真实图像中的夹爪动作接近。

### 8.7 轨迹显示

每一帧的 TCP position 都会加入轨迹列表：

```text
trajectory = [tcp_pos_0, tcp_pos_1, ..., tcp_pos_n]
```

Rerun 中显示为：

```text
world/right_arm/trajectory
```

这条轨迹就是夹爪末端走过的路径。

## 9. Rerun 可视化对象组织

项目把 Rerun 实体组织成类似这样的结构：

```text
world/
  origin
  right_tracker/
    arrows
  right_tcp/
    arrows
    force
    torque
    finger_left/
    finger_right/
  right_arm/
    gripper/
    trajectory

cameras/
  cam_high
  cam_fisheye
  cam_xense_left
  cam_xense_right
```

双臂 UMI 会有：

```text
world/left_arm/
world/right_arm/
world/left_tcp/
world/right_tcp/
```

Rerun 的时间线是：

```text
frame = 0, 1, 2, ...
```

每帧写入当前状态：

```text
rr.set_time("frame", sequence=frame_idx)
```

所以 Rerun 能按帧回放整条轨迹，也能拖动时间轴检查某一帧。

## 10. 主可视化 pipeline

以 `visualize_umi_tracker.py` 为例，完整运行流程如下。

### 10.1 启动阶段

```text
解析命令行参数
  -> 判断是单文件模式还是目录模式
  -> 找到目标 HDF5 文件
  -> 识别 HDF5 格式
  -> 选择对应配置
  -> 加载 URDF
  -> 创建 UMITrackerVisualizer
  -> 创建 Rerun blueprint
  -> 启动 Rerun viewer / recording
```

### 10.2 加载阶段

```text
清空 Rerun world
  -> 写入静态 URDF mesh
  -> 创建每条 arm 的 trajectory 缓存
  -> 打开 HDF5 DataLoader
  -> 读取帧数
  -> 根据 max_frames 决定播放范围
```

### 10.3 每帧阶段

对每一帧：

```text
设置 Rerun 当前 frame
  -> 如果是第一帧，画 world origin
  -> 遍历每条 arm
       -> 读取 state
       -> rot6d 转 rotation matrix
       -> 画 tracker 坐标轴
       -> 应用 tcp_offset，得到 TCP state
       -> 画 TCP 坐标轴
       -> 更新 URDF 夹爪位姿
       -> 更新夹爪开合 joint
       -> 添加轨迹点
       -> 如果有 wrench，显示 force / torque
       -> 如果是 tactile visualizer，显示触觉 taxel
  -> 显示相机图像
  -> 每 50 帧更新一次状态文本
```

### 10.4 结束阶段

```text
HDF5 文件关闭
  -> Rerun script_teardown
  -> 如果是 Tk 目录模式，等待用户选择其他文件或关闭窗口
```

## 11. 图像显示 pipeline

图像来源：

```text
observations/images/{camera_name}
```

显示流程：

```text
根据当前 frame_idx 找对应图像
  -> 如果是原始数组，直接读取
  -> 如果是 JPEG bytes，用 OpenCV 解码
  -> 如果颜色通道是 BGR，转成 RGB
  -> 写入 Rerun cameras/{camera_name}
```

FTUMI 配置里：

```text
color_channel = bgr
```

双臂 UMI 配置里：

```text
color_channel = rgb
```

对低频相机还有一个优化：

```text
如果当前 frame 对应的源图像 index 和上一帧一样
  -> 不重复写入 Rerun
```

原因是 Xense 等低频相机可能多个 `cam_high` frame 对应同一张图。重复写入会让 Rerun recording 变大。

## 12. 力/力矩显示 pipeline

wrench 数据：

```text
state/wrench/raw
```

格式：

```text
[fx, fy, fz, tx, ty, tz]
```

显示流程：

```text
当前 cam_high frame
  -> 找最近 wrench 样本
  -> 如果 --wrench-type raw，直接使用
  -> 如果 --wrench-type calib，做重力补偿
  -> force = wrench[:3]
  -> torque = wrench[3:]
  -> 转到世界坐标系
  -> 在 TCP 位置画箭头
```

重力补偿需要：

```text
calib/wrench/m
calib/wrench/c
calib/wrench/f0
calib/wrench/t0
```

处理逻辑：

```text
根据当前 tracker rotation，把世界重力转到传感器坐标系
  -> 计算重力带来的 force tare
  -> 计算重力和质心带来的 torque tare
  -> 从 raw wrench 里扣掉 tare
```

可视化检查重点：

```text
夹爪不接触物体时，补偿后的 force 模长应接近 0
```

如果明显偏大，可能是：

- wrench 零偏不对
- 质量参数不对
- 质心参数不对
- tracker 到 wrench 外参不对
- 数据本身有接触或震动

## 13. 触觉可视化 pipeline

触觉增强入口：

```text
visualize_umi_tracker_tactile.py
```

它复用主可视化流程，只在每帧右手 TCP 上额外显示 Xense taxel 力场。

流程：

```text
启动时创建 XenseTactileSolver
  -> 每帧读取 cam_xense_left / cam_xense_right 图像
  -> solver 根据 rectified image 计算 force grid 和 marker
  -> 把 35x20 taxel 网格放到左右手指位置
  -> force grid 转到世界坐标系
  -> 在 3D 里画 taxel 点和力线
  -> 在 2D 图像上画 marker 点
```

3D 放置逻辑：

```text
finger_origin = TCP position + TCP rotation @ finger_offset
taxel_world = TCP rotation @ finger_sensor_rotation @ taxel_local + finger_origin
force_world = TCP rotation @ finger_sensor_rotation @ force_local
```

这个视图主要用于检查：

- Xense 图像是否正常
- marker 是否稳定
- 接触区域是否合理
- 左右触觉传感器方向是否合理

如果没有 `xensesdk` 或 runtime config 不匹配，脚本会 warning，然后继续普通可视化，不显示 taxel 力场。

## 14. `raw_tracker.py` pipeline

主可视化以 `cam_high` 为主时间线，会把 tracker 降到相机帧率附近显示。`raw_tracker.py` 则直接播放 tracker 原始样本。

流程：

```text
打开 HDF5
  -> 读取 tracker rot6d 数据
  -> 读取 tracker 时间戳
  -> 可选做位置 spike 检测
  -> 可选删除 spike 样本
  -> 检测 timestamp gap
  -> 可选对 gap 做补点 stitching
  -> 在 Rerun 中显示 raw trajectory 和 stitched trajectory
  -> 同时显示 dt 曲线
```

它解决的问题是：

```text
主可视化看到的异常，到底是 tracker 原始数据的问题，还是 cam_high 对齐显示造成的？
```

### 14.1 spike 检测

基本思想：

```text
计算相邻位置位移 d[i]
  -> 用 running median 得到局部中位数
  -> 用 MAD 估计正常波动尺度
  -> 超过 n_sigma * MAD 的点认为是 spike
```

### 14.2 timestamp gap 检测

基本思想：

```text
dt = diff(timestamp)
nominal_period = median(dt)
如果 dt > gap_factor * nominal_period
  -> 认为这里有缺口
```

### 14.3 stitching

如果发现 gap，会插入 synthetic poses：

```text
位置：前段速度外推 + 后段速度反推 + smoothstep 混合
姿态：用 SO(3) 角速度估计 + SLERP 混合
```

Rerun 中可以对比：

```text
raw trajectory
stitched trajectory
dt_ms 曲线
```

## 15. `image_only_replay.py` pipeline

这个脚本用于纯图像检查。

流程：

```text
识别 HDF5 格式
  -> 选择对应相机列表
  -> 逐帧读取图像
  -> 计算图像 md5
  -> 和上一帧 md5 比较
  -> 如果重复，不写入 Rerun
  -> 统计 total / repeated / unique
```

适合排查：

- 相机是否卡住
- HDF5 中图像是否损坏
- 压缩后是否能解码
- 某路相机是否大量重复帧

## 16. `compare_trajectories.py` pipeline

这个脚本用于对比两条轨迹。

流程：

```text
读取 HDF5 A 的 tracker 轨迹
读取 HDF5 B 的 tracker 轨迹
  -> 各自转成 SE(3)
  -> 各自左乘首帧逆矩阵，归一化到原点
  -> 取位置序列
  -> A 到 B 计算 cross-track error
  -> B 到 A 计算 cross-track error
  -> 输出 RMSE / max / p95
  -> Rerun 显示两条轨迹和误差曲线
```

为什么要归一化首帧：

```text
这样比较的是轨迹形状，而不是两条轨迹在世界坐标里的绝对起点差异。
```

cross-track error 是点到折线的最短距离。它比逐帧相减更适合比较两条采样率不同或速度不同的轨迹。

## 17. 数据压缩 pipeline

入口：

```bash
bash rerun_ftumi/process-data/compress_images.sh /path/to/data
```

Shell 脚本做两步：

```text
1. python check_data.py --data-dir DATA_DIR
2. python compress_images_accel.py --data-dir DATA_DIR
```

### 17.1 压缩对象

只压缩：

```text
observations/images/*
dtype == uint8
ndim == 4
shape[-1] == 3
非 *_depth
```

不压缩：

- depth 图
- 非 RGB 数据
- 已经 JPEG 压缩的数据

### 17.2 压缩后 HDF5 结构

压缩前图像通常是：

```text
(N, H, W, 3) uint8
```

压缩后变成：

```text
(N,) variable length uint8
每个元素是一帧 JPEG byte buffer
```

同时写入属性：

```text
image_encoding = "jpeg"
jpeg_quality
original_shape
color_order
```

### 17.3 安全替换逻辑

压缩不是直接覆盖原文件，而是：

```text
原文件 src.hdf5
  -> 写临时文件 src.hdf5.tmp
  -> 校验帧数
  -> 抽样解码检查图像 shape
  -> 校验通过后 os.replace(tmp, src)
  -> 失败则删除 tmp，保留原文件
```

所以它是“原地压缩”，但有临时文件和校验保护。

### 17.4 并发逻辑

压缩脚本有两层并发：

```text
文件级：多个 HDF5 文件用多进程并行
单文件内：读取、JPEG 编码、写入用队列流水线
```

这样做是为了提高大量图像压缩时的吞吐量。

## 18. 完整性检查 pipeline

有两个检查脚本：

```text
rerun_ftumi/check_data.py
rerun_ftumi/process-data/check_data.py
```

顶层 `check_data.py` 更轻量。

`process-data/check_data.py` 更完整，适合批量数据清洗前检查。

### 18.1 结构检查

主要检查：

```text
HDF5 能否打开
必需字段是否存在
可选字段是否部分缺失
timestamp 和 data 第一维长度是否一致
timestamp 是否倒退
```

FTUMI 关键必需字段包括：

```text
observations/timestamps/cam_high
observations/images/cam_high
observations/images/cam_high_depth
observations/timestamps/tracker_right
state/tracker/right
state/tracker/right_rot6d
```

### 18.2 重力补偿检查

`process-data/check_data.py` 还会检查 wrench 重力补偿残差。

处理流程：

```text
读取 raw wrench
  -> wrench 时间戳对齐到 tracker 时间戳
  -> tracker rot6d 转 rotation
  -> 用 calib/wrench 参数计算重力补偿
  -> 得到补偿后的 force
  -> 计算 |force|
  -> 看低分位残差是否超过阈值
```

如果补偿后 force 在“最安静的一部分片段”仍然很大，说明标定可能有问题。

异常会追加到：

```text
process-data/logs/gravity-compensation-log
```

### 18.3 坏文件处理

交互模式下，如果发现坏文件，可以选择：

```text
1. 写坏文件路径到文本
2. 删除坏文件
q. 不做处理
```

非交互模式：

```bash
python process-data/check_data.py \
    --data-dir /path/to/data \
    --non-interactive
```

适合批处理和日志记录。

## 19. 轨迹质量过滤 pipeline

入口：

```bash
python rerun_ftumi/process-data/filter_quality.py \
    --data-dir /path/to/demo \
    --dst-dir /path/to/demo_smoothed \
    --non-interactive
```

这个 pipeline 的目标：

```text
保留干净轨迹
修复可修复的局部跳点
丢弃严重抖动或严重跳变的数据
```

它不会覆盖源目录，而是输出到新的目录。

### 19.1 每个文件的处理流程

```text
打开 HDF5
  -> 读取 tracker_right 时间戳
  -> 读取 state/tracker/right_rot6d
  -> 计算初始轨迹质量指标
  -> 如果严重抖动，DROP
  -> 如果跳点数量过多，DROP
  -> 尝试 clamp 局部位置跳点和旋转跳点
  -> 对 clamp 后轨迹重新评分
  -> 如果修复后合格，CLAMPED
  -> 如果本来就干净，COPY
  -> 如果修复后仍不合格，DROP
```

### 19.2 输出类型

| 结果 | 含义 | 输出 |
| --- | --- | --- |
| `COPY` | 原始轨迹合格，不需要修复 | 复制到输出目录 |
| `CLAMPED` | 有少量局部跳点，已修复 | 写入修复后的 HDF5 |
| `DROP` | 严重抖动或跳点过多 | 不写入输出目录 |
| `SKIP` | 缺字段或样本太少 | 不处理 |

DROP 和 CLAMPED 结果会写入：

```text
process-data/logs/trajectory-quality-log
```

### 19.3 抖动判断逻辑

抖动的核心判断是速度方向反转比例。

正常平滑运动中，相邻速度方向不会频繁反复。tracker 抖动时，位置会在小范围内来回跳，速度方向会频繁反转。

计算思路：

```text
vel[i] = pos[i+1] - pos[i]
vel_unit[i] = vel[i] / ||vel[i]||
如果 dot(vel_unit[i], vel_unit[i+1]) < 0
  -> 说明方向夹角超过 90 度
  -> 认为发生一次 reversal
reversal_rate = reversal 次数 / 有效速度对数量
```

然后转成 score：

```text
reversal_score = min(reversal_rate / 0.30, 1.0)
```

分数越高，说明轨迹越抖。

### 19.4 局部跳点判断

局部跳点分两类：

```text
位置跳点
旋转跳点
```

位置跳点思路：

```text
当前点如果明显偏离前后点中点
  -> 认为它可能是孤立异常点
```

旋转跳点思路：

```text
用前后帧姿态做 SLERP，预测当前帧应该是什么姿态
如果真实当前姿态和预测姿态差太多
  -> 认为当前帧旋转突变
```

### 19.5 clamp 修复逻辑

位置跳点：

```text
如果左右都有正常点
  -> 用左右点线性插值
如果只有一侧正常
  -> 用正常侧复制
```

旋转跳点：

```text
用左右正常姿态做 SLERP 插值
再写回 rot6d
```

修复后还要重新评分。只有修复后通过质量阈值，才写入输出目录。

## 20. 坏文件诊断 pipeline

`diagnose_corrupted.py` 用来分析已经记录下来的坏文件列表。

它会读取：

```text
process-data/corrupted-files-path
```

然后对每个文件输出：

- 文件是否存在
- HDF5 能否打开
- 文件大小
- fatal 错误列表
- warning 列表
- 关键 dataset shape
- 时间戳范围
- 时间戳倒退次数
- 是否可能修复

大致分类：

| 类型 | 说明 |
| --- | --- |
| `UNOPENABLE` | HDF5 文件级损坏，通常不可修 |
| `FIXABLE` | 只有时间戳倒退或长度不一致，可能能修 |
| `NOT FIXABLE` | 缺必需字段，通常采集时没存到 |
| `MIXED` | 多种问题混合，需要人工看 |

## 21. 坐标归一化 pipeline

`align_coordinate.py` 用于把所有 tracker pose 归一化到第一帧右手 tracker 坐标系。

处理逻辑：

```text
读取第一帧 right_tracker pose
  -> 计算 T_ref
  -> 计算 inv(T_ref)
  -> 对 right/head tracker 所有帧左乘 inv(T_ref)
  -> 写入新的 HDF5
```

也就是：

```text
T_new[i] = inv(T_right_0) @ T_old[i]
```

这样处理后，轨迹起点变成统一原点，适合做相对轨迹分析。

注意：这个脚本里源路径和目标路径是写死的，使用前需要确认或修改。

## 22. 项目中的关键技术点

### 22.1 HDF5 作为数据容器

HDF5 保存了所有离线回放需要的数据：

- 多路图像
- 多路时间戳
- tracker 位姿
- 夹爪状态
- wrench
- 标定参数

项目的所有可视化和处理都围绕 HDF5 key 读取。

### 22.2 DataLoader 抽象

不同 HDF5 格式结构不同，但可视化不应该关心这些差异。

所以项目用 DataLoader 把不同格式统一成：

```text
get_num_frames()
get_state(frame_idx, arm)
get_image(frame_idx, camera)
get_wrench(frame_idx)
```

这是项目能兼容多种数据格式的关键。

### 22.3 配置表

`UMI_CONFIG`、`UMI_QPOS_CONFIG`、`FTUMI_CONFIG` 决定：

- 显示哪些 camera
- 有哪些 arm
- 用哪个 URDF
- TCP offset 是什么
- 夹爪开合比例
- 图像颜色通道

因此如果要调整可视化布局或外参，通常改配置，而不是改主流程。

### 22.4 SE(3) 位姿变换

项目里的机械臂运动本质是 3D 刚体变换：

```text
tracker pose
TCP pose
URDF root pose
```

最关键的变换是：

```text
TCP pose = tracker pose @ tracker_to_tcp
```

### 22.5 URDF

URDF 解决“机器人长什么样”的问题。

HDF5 解决“机器人每一帧在哪里”的问题。

Rerun 负责“把每一帧显示出来”。

这三个东西组合起来，就能复刻一段机械臂运动。

### 22.6 Rerun

Rerun 是可视化后端。项目写入的主要对象：

| Rerun 类型 | 用途 |
| --- | --- |
| `Asset3D` | 显示 URDF mesh |
| `Transform3D` | 更新夹爪位姿 |
| `Points3D` | 显示轨迹 |
| `Arrows3D` | 显示坐标轴、力、力矩 |
| `Image` | 显示相机图像 |
| `Scalars` | 显示时间序列指标，例如 dt 或误差 |

## 23. 一条轨迹被复刻出来的完整过程

假设运行：

```bash
python visualize_umi_tracker.py --hdf5-file collection_123.hdf5
```

完整过程是：

```text
1. 打开 collection_123.hdf5
2. 自动识别数据格式
3. 根据格式选择 FTUMI 或 UMI 配置
4. 根据配置加载 URDF 模型
5. 创建 Rerun 3D/2D 布局
6. 创建 DataLoader
7. 如果是 FTUMI，建立各传感器到 cam_high 的时间戳映射
8. 从第 0 帧开始循环
9. 读取当前帧 tracker 位姿
10. 读取当前帧 gripper 开合
11. rot6d 姿态转 rotation matrix
12. tracker pose 乘 tcp_offset 得到 TCP pose
13. 把 URDF 夹爪模型放到 TCP pose
14. 用 gripper 值驱动 URDF 夹爪关节
15. 把 TCP 位置加入轨迹
16. 读取并显示当前帧相机图像
17. 读取并显示当前帧 wrench
18. 写入 Rerun 当前 frame
19. 进入下一帧
```

所以“复刻轨迹”的本质是：

```text
每一帧都用真实采集到的 tracker 数据，重新摆放一次 URDF 夹爪模型。
```

## 24. 检查数据时怎么看

建议检查顺序：

1. **看 3D 轨迹**
   - 是否连续
   - 是否突然跳变
   - 是否高频抖动

2. **看 tracker / TCP 坐标轴**
   - tracker 坐标系是否合理
   - TCP 是否在夹爪末端
   - 坐标轴方向是否符合预期

3. **看夹爪模型**
   - 是否和相机中的真实夹爪位置一致
   - 开合是否一致
   - 左右手是否反了

4. **看相机**
   - 是否黑屏
   - 是否缺帧
   - 是否卡住重复
   - 是否颜色通道错误

5. **看 wrench**
   - 未接触时力是否接近 0
   - 力箭头方向是否合理
   - 是否持续偏置很大

6. **看 Xense**
   - 图像是否损坏
   - marker 是否稳定
   - 接触力场是否符合图像中的接触位置

如果发现问题：

| 问题 | 推荐工具 |
| --- | --- |
| 图像重复或损坏 | `image_only_replay.py` |
| tracker 原始抖动 | `raw_tracker.py` |
| 两条轨迹差异 | `compare_trajectories.py` |
| 批量结构损坏 | `process-data/check_data.py` |
| 批量轨迹质量 | `process-data/filter_quality.py` |
| 坏文件原因分析 | `diagnose_corrupted.py` |

## 25. 如果要扩展项目

### 25.1 添加新数据格式

需要做：

```text
1. 在 detect_hdf5_format 中增加识别规则
2. 写新的 DataLoader
3. 写新的 CONFIG
4. 在 visualize_umi_tracker.py 中映射格式到 CONFIG
5. 在 UMITrackerVisualizer 中映射格式到 DataLoader
```

### 25.2 添加新相机

需要做：

```text
1. 确认 HDF5 中有 observations/images/<camera>
2. 如果是异步传感器，还要有 observations/timestamps/<camera>
3. 把 camera 名字加入对应 CONFIG 的 cameras 列表
```

### 25.3 修改 TCP 外参

修改：

```text
utils/vis_rerun.py
  _UMI_TCP_OFFSET
  _FTUMI_TCP_OFFSET
```

然后重新可视化，检查 TCP 坐标轴是否贴在夹爪末端。

### 25.4 修改夹爪显示比例

修改对应 CONFIG：

```text
gripper_scale
```

用相机图像对照夹爪开合是否一致。

### 25.5 修改轨迹质量规则

相关文件：

```text
process-data/trajectory_quality.py
process-data/filter_quality.py
```

如果会影响 DROP / CLAMPED 判定，建议同步更新日志字段，方便回溯。

## 26. 常见注意事项

1. 从 `rerun_ftumi` 目录运行，避免 URDF 相对路径找不到。
2. `visualize_umi_tracker.py` 播放的是对齐到 `cam_high` 后的轨迹，不是 tracker 原始频率。
3. 检查 tracker 原始问题时使用 `raw_tracker.py`。
4. FTUMI 图像常见为 BGR，需要显示前转 RGB。
5. `visualize_umi_tracker_tactile.py` 需要 `xensesdk` 和匹配 runtime config。
6. `compress_images_accel.py` 是原地压缩，虽然有 tmp 校验，仍建议确认数据可恢复。
7. `filter_quality.py` 不覆盖源数据，会输出到新目录。
8. `align_coordinate.py` 的路径是写死的，运行前要检查。

## 27. 总结

`rerun_ftumi` 的核心逻辑可以概括为：

```text
HDF5 保存真实采集数据
DataLoader 把不同格式统一成机械臂状态
时间戳对齐让多传感器同步到同一帧
TCP offset 把 tracker 位姿变成夹爪末端位姿
URDF 提供夹爪模型
Rerun 按时间线显示模型、轨迹、图像和力
process-data 工具负责批量压缩、检查和清洗
```

也就是说，这个项目的本质是：**把真实采集到的机器人数据重新组织成可播放的 3D 时间序列，并提供一套离线工具判断这批数据是否干净、是否值得进入后续训练流程。**
