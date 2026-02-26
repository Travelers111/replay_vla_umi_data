# Real-Time 3D Visualization with URDF - Implementation Guide

This document explains how `data_collect.py` achieves real-time 3D visualization with URDF models. Use this as a reference for implementing similar functionality in other projects.

## Overview

The system uses **Open3D** for 3D rendering and **yourdfpy** for URDF parsing. The core component is `Sequence3DVisualizer` which provides a unified API for updating various 3D elements (coordinate frames, point clouds, meshes, URDF models) in real-time.

## Dependencies

```python
import open3d as o3d      # 3D visualization and geometry
import yourdfpy           # URDF parsing and forward kinematics
import numpy as np
from typing import Dict, Optional
```

Install with:
```bash
pip install open3d yourdfpy numpy
```

## Core Class: Sequence3DVisualizer

Location: `utils/vis.py:199-410`

### Class Structure

```python
class Sequence3DVisualizer:
    def __init__(self, name='3D', width=1280, height=720, left=0, top=0):
        # Create Open3D visualizer window
        self.visualizer = o3d.visualization.Visualizer()
        self.visualizer.create_window(width=width, height=height, left=left, top=top,
                                      visible=True, window_name=name)

        # Storage for different geometry types
        self.frames = {}   # Coordinate frames (axes)
        self.arrows = {}   # Arrow geometries
        self.points = {}   # Point clouds
        self.meshs = {}    # Mesh geometries (STL, OBJ, etc.)
        self.urdfs = {}    # URDF models with articulated joints
        self.c2w = None    # Camera-to-world transform
```

### Key Methods

#### 1. `update_urdf()` - The URDF Visualization Method

This is the core method for URDF visualization:

```python
def update_urdf(self, name: str,
                path: Optional[str] = None,           # Path to .urdf file
                joints: Optional[Dict[str, float]] = None,  # Joint values
                pose: Optional[np.ndarray] = None,    # 4x4 transform matrix
                scale: Optional[float] = None,        # Scale factor
                color: Optional[np.ndarray] = None):  # RGB color tuple
```

**How it works:**

1. **First call (creation):**
   ```python
   # Load URDF using yourdfpy
   urdf = yourdfpy.URDF.load(path)

   # Set joint positions (forward kinematics)
   if joints is not None:
       urdf.update_cfg(joints)

   # Convert URDF scene to triangle mesh
   mesh = urdf.scene.to_mesh()

   # Create Open3D geometry from mesh data
   geometry = o3d.geometry.TriangleMesh()
   geometry.vertices = o3d.utility.Vector3dVector(mesh.vertices)
   geometry.triangles = o3d.utility.Vector3iVector(mesh.faces)

   # Apply transformations
   geometry.scale(scale, center=[0, 0, 0])
   geometry.transform(pose)

   # Add to visualizer
   self.visualizer.add_geometry(geometry)
   ```

2. **Subsequent calls (update):**
   ```python
   # Update joint positions and regenerate mesh
   if joints is not None:
       urdf.update_cfg(joints)
       mesh = urdf.scene.to_mesh()
       geometry.vertices = o3d.utility.Vector3dVector(mesh.vertices)
       geometry.triangles = o3d.utility.Vector3iVector(mesh.faces)

   # Update pose using relative transform
   if pose changed:
       geometry.transform(pose @ np.linalg.inv(last_pose))

   # Tell visualizer geometry changed
   self.visualizer.update_geometry(geometry)
   ```

#### 2. `update_view()` - Render the Scene

**CRITICAL**: Must be called every frame to render updates:

```python
def update_view(self, c2w: Optional[np.ndarray] = None, enforce: bool = False):
    # Optionally set camera pose
    if c2w is not None:
        view_control = self.visualizer.get_view_control()
        params = view_control.convert_to_pinhole_camera_parameters()
        params.extrinsic = np.linalg.inv(c2w)
        view_control.convert_from_pinhole_camera_parameters(params, allow_arbitrary=True)

    # Process window events and render
    self.visualizer.poll_events()
    self.visualizer.update_renderer()
```

#### 3. Other Update Methods

```python
# Coordinate frame (XYZ axes)
update_frame(name, pose, size)

# Point cloud
update_points(name, xyzs, rgbs)

# Static mesh (STL, OBJ)
update_mesh(name, path, pose, scale, color)

# Arrow geometry
update_arrow(name, offset, direction, size, color)
```

## URDF File Structure

Example URDF with articulated gripper (`model/urdf/arx_umi.urdf`):

```xml
<robot name="arx_umi">
  <!-- Base link with mesh -->
  <link name="arx_umi_base_link">
    <visual>
      <geometry>
        <mesh filename="../meshes/arx_umi/umi_arx_gripper_base.STL" />
      </geometry>
    </visual>
  </link>

  <!-- Left finger link -->
  <link name="arx_umi_left_finger_link">
    <visual>
      <geometry>
        <mesh filename="../meshes/arx_umi/umi_home_finger_left.STL" />
      </geometry>
    </visual>
  </link>

  <!-- Prismatic joint for gripper opening -->
  <joint name="arx_umi_left_joint" type="prismatic">
    <origin xyz="0.08657 0.0 0.0" />
    <parent link="arx_umi_base_link" />
    <child link="arx_umi_left_finger_link" />
    <axis xyz="0 1 0" />
    <limit lower="0" upper="0.044" />  <!-- Joint limits in meters -->
  </joint>

  <!-- Right finger mirrors left finger -->
  <joint name="arx_umi_right_joint" type="prismatic">
    <mimic joint="arx_umi_left_joint" />  <!-- Mirrors left joint -->
  </joint>
</robot>
```

**Key points:**
- Mesh paths are relative to the URDF file location
- Joint values are in meters (for prismatic) or radians (for revolute)
- `mimic` joints automatically follow another joint

## Main Loop Pattern

From `data_collect.py`:

```python
# 1. Initialize visualizer
viewer = Sequence3DVisualizer()
viewer.update_frame("world", np.eye(4), size=0.1)  # World origin

# 2. Define URDF and offset transforms
urdf_path = "./model/urdf/arx_umi.urdf"
offset_pose = xyz_rot_to_pose(np.array([0, -0.055, 0.0101]), rot_offset)

# 3. Main loop
while True:
    # Read sensor data (poses, images, joint values)
    tracker_data = tracker_recorder.read_current_data()
    encoder_data = encoder_recorder.read_current_data()

    # Convert pose format (e.g., xyzquat to 4x4 matrix)
    left_pose = xyzquat_to_mat(np.array(tracker_data['left']))

    # Apply offset to get TCP pose
    left_tcp_pose = left_pose @ offset_pose

    # Calculate gripper width from encoder
    gripper_width = encoder_data['angle'] * k + b  # Linear conversion

    # Update URDF visualization
    viewer.update_urdf("left_arx_umi", urdf_path,
                       joints={"arx_umi_left_joint": gripper_width/1000./2.},  # Convert to meters
                       pose=left_tcp_pose,
                       scale=1.0)

    # Update point cloud (optional)
    viewer.update_points("cloud", points, colors)

    # CRITICAL: Render the frame
    viewer.update_view()

    # Handle exit condition
    if keyboard.left_alt:
        break
```

## Transformation Utilities

Location: `utils/transformation.py`

### Essential Functions

```python
def xyzquat_to_mat(xyzquat: np.ndarray) -> np.ndarray:
    """
    Convert position + quaternion to 4x4 transformation matrix.

    Args:
        xyzquat: (7,) array [x, y, z, qx, qy, qz, qw]

    Returns:
        mat: (4, 4) homogeneous transformation matrix
    """
    t = xyzquat[:3]
    quat = xyzquat[3:]  # scipy uses [x, y, z, w] format
    rotmat = Rot.from_quat(quat).as_matrix()
    mat = np.eye(4)
    mat[:3, :3] = rotmat
    mat[:3, 3] = t
    return mat

def xyz_rot_to_pose(xyz: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """
    Combine position and rotation matrix into 4x4 pose.

    Args:
        xyz: (3,) position
        rot: (3, 3) rotation matrix

    Returns:
        pose: (4, 4) transformation matrix
    """
    pose = np.eye(4)
    pose[:3, 3] = xyz
    pose[:3, :3] = rot
    return pose
```

## Minimal Working Example

```python
import numpy as np
import open3d as o3d
import yourdfpy

class SimpleURDFVisualizer:
    def __init__(self):
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(width=1280, height=720)
        self.urdf = None
        self.geometry = None
        self.last_pose = np.eye(4)

    def load_urdf(self, urdf_path, initial_pose=np.eye(4)):
        """Load URDF and add to scene."""
        self.urdf = yourdfpy.URDF.load(urdf_path)
        mesh = self.urdf.scene.to_mesh()

        self.geometry = o3d.geometry.TriangleMesh()
        self.geometry.vertices = o3d.utility.Vector3dVector(mesh.vertices)
        self.geometry.triangles = o3d.utility.Vector3iVector(mesh.faces)
        self.geometry.compute_vertex_normals()
        self.geometry.transform(initial_pose)
        self.last_pose = initial_pose.copy()

        self.vis.add_geometry(self.geometry)

    def update(self, joints=None, pose=None):
        """Update joint positions and/or pose."""
        # Update joints
        if joints is not None:
            self.urdf.update_cfg(joints)
            mesh = self.urdf.scene.to_mesh()
            self.geometry.vertices = o3d.utility.Vector3dVector(mesh.vertices)
            self.geometry.triangles = o3d.utility.Vector3iVector(mesh.faces)
            self.geometry.compute_vertex_normals()
            # Re-apply current pose after joint update
            self.geometry.transform(self.last_pose)

        # Update pose
        if pose is not None and not np.allclose(pose, self.last_pose):
            self.geometry.transform(pose @ np.linalg.inv(self.last_pose))
            self.last_pose = pose.copy()

        self.vis.update_geometry(self.geometry)

    def render(self):
        """Render one frame. Call this in your main loop."""
        self.vis.poll_events()
        self.vis.update_renderer()

    def close(self):
        self.vis.destroy_window()

# Usage
if __name__ == "__main__":
    viz = SimpleURDFVisualizer()
    viz.load_urdf("path/to/robot.urdf")

    for i in range(1000):
        # Animate gripper opening
        width = 0.02 * np.sin(i * 0.05) + 0.02  # 0 to 0.04 meters

        # Animate pose
        pose = np.eye(4)
        pose[0, 3] = 0.1 * np.sin(i * 0.02)  # Oscillate in X

        viz.update(joints={"gripper_joint": width}, pose=pose)
        viz.render()

    viz.close()
```

## Performance Tips

1. **Minimize mesh regeneration**: Only call `urdf.update_cfg()` when joint values actually change
2. **Use relative transforms**: Instead of resetting geometry, apply incremental transforms
3. **Batch updates**: Update all geometries before calling `update_view()`
4. **Reduce mesh complexity**: Simplify URDF meshes if frame rate is low

## Common Issues

1. **Mesh not visible**: Check URDF mesh file paths (relative to URDF location)
2. **Wrong scale**: URDF typically uses meters; ensure your poses are in meters
3. **Inverted geometry**: Check coordinate frame conventions (yourdfpy uses Z-up)
4. **Slow updates**: Reduce mesh polygon count or lower window resolution

## File Structure for Your Project

```
your_project/
├── model/
│   └── urdf/
│       ├── robot.urdf
│       └── meshes/
│           ├── base.STL
│           ├── link1.STL
│           └── gripper.STL
├── utils/
│   ├── vis.py              # Copy Sequence3DVisualizer class
│   └── transformation.py   # Copy transformation utilities
└── main.py                 # Your application
```

## Summary

The key components are:
1. **yourdfpy**: Parses URDF and computes forward kinematics
2. **Open3D**: Provides 3D visualization window and geometry rendering
3. **Sequence3DVisualizer**: Wrapper class managing geometry lifecycle
4. **Main loop**: Continuously reads sensor data, updates geometry, and renders

The pattern is: **Load once, update incrementally, render every frame**.
