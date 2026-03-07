# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This project visualizes dual-arm UMI (Universal Manipulation Interface) robot trajectory data from HDF5 files using [Rerun](https://rerun.io/). It renders 3D gripper meshes, trajectory trails, and 3 camera feeds (overhead + wrist cameras) in a time-scrubable viewer.

## Environment & Dependencies

All scripts run inside the **Anaconda** environment named `rerun_env`:

```bash
conda run -n rerun_env python visualize_umi_data.py [args]
```

Key packages: `rerun-sdk`, `h5py`, `opencv-python`, `trimesh`, `numpy`

## Running the Visualizer

```bash
# Quick test (5 frames)
conda run -n rerun_env python visualize_umi_data.py --max-frames 5

# Full episode (first file in default data dir)
conda run -n rerun_env python visualize_umi_data.py

# Custom file, auto-launch viewer
conda run -n rerun_env python visualize_umi_data.py --hdf5-file /path/to/file.hdf5 --spawn

# Custom mesh directory
conda run -n rerun_env python visualize_umi_data.py --mesh-dir /path/to/meshes/arx_umi
```

Standard Rerun flags (`--save`, `--connect`, `--spawn`) are added via `rr.script_add_args()`.

## Data Paths

- **HDF5 data**: `/home/jqh/data/nas/compressed_data/umi/folding_skirt_sz_20260212_compressed/collection_*.hdf5`
- **Gripper meshes**: `URDF_model/gripper_model/meshes/arx_umi/` (3 STL files)
- **URDF**: `URDF_model/gripper_model/urdf/arx_umi.urdf` (parsed at runtime for `world_to_base` joint rotation)

## HDF5 Data Format

```
collection_*.hdf5
├── state/6d_rot/{left,right}     # (num_frames, 10) float64
│   # indices 0-2: xyz position
│   # indices 3-8: 6D rotation (first two rows of rotation matrix)
│   # index 9: raw gripper value (scale: * 0.044 / 82.0 to get meters)
└── observations/images/{cam_high, cam_left_wrist, cam_right_wrist}
    # (num_frames, variable) uint8  -- JPEG-compressed
```

## Code Architecture

`visualize_umi_data.py` is the primary script and contains everything:

| Component | Purpose |
|-----------|---------|
| `UMIDataLoader` | Context-manager wrapper around `h5py.File`; lazy per-frame reads |
| `GripperMeshLoader` | Loads 3 STL meshes; parses URDF for `world_to_base` rotation; composes finger positions from gripper angle |
| `rotation_6d_to_matrix()` | Gram-Schmidt orthonormalization of 6D rotation representation |
| `matrix_to_quaternion()` | Returns `(w, x, y, z)`; **must be reordered to `xyzw` for Rerun** |
| `log_frame_data()` | Logs one frame: transforms, meshes, trajectories, camera images |
| `create_blueprint()` | Rerun layout: 3D view (60%) + 3 camera views (40%) |

`test_rerun.py` is an older, more verbose version of the same script (single-file, no `log_frame_data` function).

## Critical API / Format Notes

- **Rerun time**: `rr.set_time("frame", sequence=frame_idx)` (not `rr.set_time_sequence`)
- **Rerun quaternion**: `rr.Quaternion(xyzw=(x, y, z, w))` — note the xyzw order; `matrix_to_quaternion` returns `(w, x, y, z)` so convert with `quat[1:] + (quat[0],)`
- **Mesh base rotation**: The URDF `world_to_base` joint has `rpy=(0, -π/2, -π/2)`. This rotation matrix is applied to mesh vertices (`base_rotation @ vertices.T`).T before logging so the gripper mesh aligns with the world frame.
- **Gripper angle scaling**: raw state index 9 → meters via `* 0.044 / 82.0`; clamped to `[0, 0.044]`

## Rerun Entity Path Hierarchy

```
world/
  origin                    # XYZ axes (logged once at frame 0)
  left_arm/gripper          # Transform3D (translation + quaternion)
  left_arm/gripper/mesh     # Mesh3D (inherits parent transform)
  left_arm/trajectory       # Points3D (accumulated positions, blue)
  right_arm/gripper
  right_arm/gripper/mesh
  right_arm/trajectory      # Points3D (red)
cameras/
  cam_high
  cam_left_wrist
  cam_right_wrist
```

## URDF Model Structure

`URDF_model/` contains two sub-trees:
- `gripper_model/` — minimal gripper-only URDF used at runtime by `GripperMeshLoader`
- `arx_description/` — full robot arm description with multiple gripper variants (flexiv, ftumi, arx_umi), used for reference/display only

The gripper has two prismatic joints (`arx_umi_left_joint`, `arx_umi_right_joint`). The right joint is a `mimic` of the left — finger offsets are `±gripper_angle` in Y at `X=0.08657`.
