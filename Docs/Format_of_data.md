# ftumi_motor Data Format Specification

This document describes the HDF5 data format collected by `simple_ftumi_collect.py` and saved via `CommonSharedMemoryRecorder.save_ftumi_motor_h5()`, intended for data playback.

## File Naming

```
{data_path}/demo_XXXX/collection_{unix_timestamp}.hdf5
```

## Sensor Configuration

| Sensor | Description | Recording Rate |
|--------|-------------|----------------|
| RealSense D455 | Head RGB-D camera | ~30 Hz |
| Fisheye | Fisheye camera | ~30 Hz |
| Vive Tracker (head) | Mounted on D455 | ~120 Hz |
| Vive Tracker (right) | Mounted on ftumi_motor gripper | ~120 Hz |
| Xense Left (OG000241) | Left tactile sensor, only_img=False | ~30 Hz |
| Xense Right (OG000231) | Right tactile sensor, only_img=True | ~30 Hz |
| Wrench | 6-axis force/torque sensor | ~500 Hz |
| DM4310 Motor + Dynamixel | Gripper motor control | ~200 Hz |

> Each sensor is saved independently at its **native rate** with no time alignment. Interpolation based on timestamps is required during playback.

## Complete HDF5 Structure

```
/
├── observations/
│   ├── images/
│   │   ├── cam_high                 (N_d455, 720, 1280, 3)   uint8     RealSense D455 RGB
│   │   ├── cam_high_depth           (N_d455, 720, 1280)      uint16    RealSense D455 Depth
│   │   ├── cam_fisheye              (N_fish, 480, 640, 3)    uint8     Fisheye camera RGB
│   │   ├── cam_xense_left           (N_xl, 700, 400, 3)     uint8     Left Xense rectified image
│   │   └── cam_xense_right          (N_xr, 700, 400, 3)     uint8     Right Xense rectified image
│   │
│   └── timestamps/
│       ├── cam_high                 (N_d455,)                float64   ms
│       ├── cam_fisheye              (N_fish,)                float64   ms
│       ├── cam_xense_left           (N_xl,)                  float64   ms
│       ├── cam_xense_right          (N_xr,)                  float64   ms
│       ├── tracker_head             (N_head,)                float64   ms
│       ├── tracker_right            (N_right,)               float64   ms
│       ├── wrench                   (N_wr,)                  float64   ms
│       └── gripper                  (N_gr,)                  float64   ms
│
├── state/
│   ├── tracker/
│   │   ├── head                     (N_head, 7)              float64   [x, y, z, qx, qy, qz, qw]
│   │   ├── head_rot6d               (N_head, 9)              float64   [x, y, z, r1..r6]
│   │   ├── right                    (N_right, 7)             float64   [x, y, z, qx, qy, qz, qw]
│   │   └── right_rot6d              (N_right, 9)             float64   [x, y, z, r1..r6]
│   │
│   ├── wrench/
│   │   └── raw                      (N_wr, 6)                float64   [fx, fy, fz, tx, ty, tz]
│   │
│   ├── gripper/
│   │   ├── cur_width                (N_gr,)                  float64   Current gripper width (mm)
│   │   ├── cmd_width                (N_gr,)                  float64   Commanded gripper width (mm)
│   │   ├── tau                      (N_gr,)                  float64   DM motor torque (Nm)
│   │   └── alpha                    (N_gr,)                  float64   Dynamixel trigger position [0, 1]
│   │
│   ├── xense_left/                  (data present only when only_img=False)
│   │   ├── force_resultant          (N_xl, 6)                float32   6D resultant force
│   │   ├── force                    (N_xl, 2100)             float32   Tactile array raw force
│   │   └── marker2d                 (N_xl, 1400)             float32   2D marker positions
│   │
│   └── xense_right/                 (usually empty, only_img=True)
│       └── force_resultant          (N_xr, 6)                float32   Only when only_img=False
│
├── calib/
│   └── wrench/
│       ├── m                        scalar                   float64   Mass calibration coefficient
│       ├── f0                       (3,)                     float64   Force bias [Fx0, Fy0, Fz0]
│       ├── t0                       (3,)                     float64   Torque bias [Tx0, Ty0, Tz0]
│       └── c                        (3,)                     float64   Center of mass offset [cx, cy, cz]
│
├── motor_ctrl_infos/                (HDF5 group attributes)
│   ├── hz                           int       200            Control frequency (Hz)
│   ├── kp                           float     1.0            PD proportional gain
│   ├── kd                           float     0.1            PD derivative gain
│   ├── tau_max                      float     1.0            Maximum torque (Nm)
│   ├── v_limit_rad                  float     10.0           Velocity limit (rad/s)
│   ├── v_width_max                  float     300.0          Maximum gripper speed (mm/s)
│   └── type                         str       "DM4310"       Motor model
│
└── subtask                          (N_frames, 1)            int32     Subtask label (default all 0)
```

> `N_frames = max(N_d455, N_fish, 1)`

## Field Details

### Tracker Pose

- **Format**: `[x, y, z, qx, qy, qz, qw]` — position (meters) + quaternion
- **head**: Pose of the Vive Tracker 3.0 mounted on the RealSense D455
- **right**: Pose of the Vive Tracker 3.0 mounted on the ftumi_motor gripper
- **rot6d variant**: `[x, y, z, r1, r2, r3, r4, r5, r6]`, where `r1..r6` is the 6D representation of the first two columns of the rotation matrix (computed by `quaternion_2_rot6d()`)

### Coordinate Transform Relationships

```
D455 camera pose  = head_tracker_pose @ head_tracker2d455_pose
TCP pose          = right_tracker_pose @ ftumi_motor_tracker2gripper_point_pose
```

Extrinsic calibration:
- `head_tracker2d455_pose`: head tracker → D455 camera, translation [11.5, -41.13, 25] mm
- `ftumi_motor_tracker2gripper_point_pose`: right tracker → gripper TCP, translation [0, -60, 95.3] mm

### D455 Camera Intrinsics (720x1280)

```
fx = 645.78564    fy = 644.84771
cx = 639.9895     cy = 366.1162
```

The depth map scale factor is stored in `configs/camera/realsense_d455_depth_scale.txt`.  
Convert depth to meters: `depth_meters = depth_uint16 * depth_scale`

### Force/Torque Sensor (Wrench)

- **raw**: `[fx, fy, fz, tx, ty, tz]` — force (N) + torque (Nm), raw values without gravity compensation
- Gravity compensation uses calibration parameters from `/calib/wrench/` (mass `m`, force bias `f0`, torque bias `t0`, center of mass `c`)

### Gripper State

- **cur_width**: Current physical gripper width (mm), computed from DM4310 motor encoder
- **cmd_width**: Commanded target width (mm), mapped from Dynamixel trigger
- **tau**: DM4310 motor feedback torque (Nm)
- **alpha**: Dynamixel trigger dimensionless position [0=fully closed, 1=fully open]

### Xense Tactile Sensor

- **force_resultant** (6,): 6D resultant force vector
- **force** (2100,): Raw force data for each cell in the tactile array
- **marker2d** (1400,): 2D coordinates (x, y) of 700 marker points, flattened to 1400 dimensions

> The right Xense (OG000231) runs with `only_img=True` and typically contains no force data.

## Playback Example Code

```python
import h5py
import numpy as np

with h5py.File('collection_1234567890.hdf5', 'r') as f:
    # Read images
    rgb_images = f['observations/images/cam_high'][:]        # (N, 720, 1280, 3)
    depth_images = f['observations/images/cam_high_depth'][:]  # (N, 720, 1280)

    # Read timestamps
    cam_ts = f['observations/timestamps/cam_high'][:]          # (N,) ms
    gripper_ts = f['observations/timestamps/gripper'][:]       # (M,) ms

    # Read tracker poses
    head_poses = f['state/tracker/head'][:]                    # (K, 7) [x,y,z,qx,qy,qz,qw]
    right_poses = f['state/tracker/right'][:]                  # (K, 7)

    # Read gripper state
    cur_width = f['state/gripper/cur_width'][:]                # (M,) mm
    cmd_width = f['state/gripper/cmd_width'][:]                # (M,) mm
    tau = f['state/gripper/tau'][:]                             # (M,) Nm

    # Read force sensor
    wrench_raw = f['state/wrench/raw'][:]                      # (L, 6) [fx,fy,fz,tx,ty,tz]

    # Read calibration parameters
    wrench_m = f['calib/wrench/m'][()]
    wrench_f0 = f['calib/wrench/f0'][:]
    wrench_t0 = f['calib/wrench/t0'][:]
    wrench_c = f['calib/wrench/c'][:]

    # Read motor control parameters (group attributes)
    motor_hz = f['motor_ctrl_infos'].attrs['hz']
    motor_type = f['motor_ctrl_infos'].attrs['type']

    # Time alignment example: align gripper to cam_high timeline
    from scipy.interpolate import interp1d
    width_interp = interp1d(gripper_ts, cur_width, kind='nearest', fill_value='extrapolate')
    width_at_cam_ts = width_interp(cam_ts)
```