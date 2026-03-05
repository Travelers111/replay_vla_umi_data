# Rerun Visualization Script — Issues & Improvement Advice

## Overview

This document reviews `rerun_vis.py`, a dual-arm UMI robot trajectory visualizer built with Rerun. The script works but leaves significant performance and API utilization on the table.

---

## Issue 1: Per-Frame Mesh Reconstruction

**Severity: High (Performance)**

Every frame, `GripperMeshLoader.get_gripper_mesh()` performs the following:

1. Copies both finger meshes (`self.finger_left_mesh.copy()`)
2. Builds 4×4 transform matrices and calls `apply_transform` on each
3. Concatenates three meshes via `trimesh.util.concatenate`
4. Rotates **all** combined vertices through a matrix multiply: `(R @ verts.T).T`
5. Returns new `vertices` and `faces` arrays

Then `log_frame_data()` logs the entire `rr.Mesh3D(vertex_positions=..., triangle_indices=...)` every frame, re-uploading thousands of vertices and faces to Rerun each time.

**Impact:** This is the dominant bottleneck. For a gripper with ~5k vertices across three parts, the script performs ~5k×3 float multiplications, two `trimesh` deep copies, one concatenation, plus a full Rerun mesh upload — all repeated per arm, per frame.

### Recommended Fix: Static Meshes + Dynamic Transforms

Log each mesh part once as static geometry, then update only the `rr.Transform3D` per frame:

```python
# === Initialization (once) ===
# Log base mesh in its local frame (pre-rotated by world_to_base)
base_verts = (base_rotation @ base_mesh.vertices.T).T
rr.log("world/left_arm/gripper/base",
       rr.Mesh3D(vertex_positions=base_verts, triangle_indices=base_mesh.faces, ...),
       static=True)

# Same for left_finger and right_finger (in their local frames)
rr.log("world/left_arm/gripper/left_finger",  rr.Mesh3D(...), static=True)
rr.log("world/left_arm/gripper/right_finger", rr.Mesh3D(...), static=True)

# === Per frame ===
rr.set_time("frame", sequence=frame_idx)

# Gripper root transform (pose from state data)
rr.log("world/left_arm/gripper",
       rr.Transform3D(translation=pos, rotation=quat))

# Finger offsets (only translation changes with gripper angle)
rr.log("world/left_arm/gripper/left_finger",
       rr.Transform3D(translation=[0.08657, +joint_pos, 0]))
rr.log("world/left_arm/gripper/right_finger",
       rr.Transform3D(translation=[0.08657, -joint_pos, 0]))
```

This eliminates all per-frame vertex computation, mesh copying, and mesh re-upload. GPU-side, only a 4×4 model matrix is updated.

---

## Issue 2: Redundant Transform + Vertex Baking

**Severity: Medium (Correctness / Wasted Work)**

The script already logs a `rr.Transform3D` on the gripper entity:

```python
rr.log("world/left_arm/gripper", rr.Transform3D(translation=left_pos, rotation=...))
```

But the mesh vertices returned by `get_gripper_mesh()` are in the **gripper-local frame** (only `base_rotation` is applied, not the world pose). The `Transform3D` on the parent entity is supposed to handle the world-space positioning, and it does — so the two mechanisms are consistent. However, since the mesh is re-logged every frame anyway, the `Transform3D` is doing useful work that could replace the mesh re-logging entirely, making the current approach wasteful.

### Recommended Fix

Leverage the existing `Transform3D` hierarchy properly by logging meshes as `static=True` children, as described above.

---

## Issue 3: Not Using Rerun's Native URDF Support

**Severity: Medium (Maintainability / Feature Gap)**

Rerun supports loading URDF robot descriptions natively via `rr.URDFFromPath` or the `rr.AssetVideo` / asset pipeline. This would:

- Automatically build the kinematic tree (joint hierarchy)
- Allow updating joint angles directly, letting Rerun compute forward kinematics
- Eliminate the manual STL loading, URDF parsing, and transform math

The current script manually parses the URDF XML for `world_to_base` RPY and hardcodes mesh filenames and joint offsets — all of which is fragile and duplicates what Rerun can do out of the box.

### Recommended Fix

```python
# Log the URDF once
rr.log("world/left_arm", rr.URDFFromPath(urdf_path))

# Per frame: just update joint positions
rr.set_time("frame", sequence=frame_idx)
rr.log("world/left_arm", rr.Transform3D(translation=pos, rotation=quat))
# Update joint angles via the URDF joint interface
```

> **Note:** Check the Rerun version for exact API — `URDFFromPath` availability depends on the SDK version. If not available, the static mesh + transform approach from Issue 1 is the pragmatic alternative.

---

## Issue 4: Trajectory Logged as Full Point Cloud Every Frame

**Severity: Low-Medium (Performance)**

Each frame, the trajectory is appended and the **entire history** is re-logged:

```python
trajectory_left.append(left_pos.copy())
if len(trajectory_left) > 1:
    rr.log("world/left_arm/trajectory", rr.Points3D(np.array(trajectory_left), ...))
```

At frame N, this uploads N points. Over a 500-frame episode, that's 1+2+3+...+500 = 125,250 cumulative point uploads.

### Recommended Fix: Log Incrementally or Use LineStrips

Option A — log only the new segment each frame:

```python
rr.log("world/left_arm/trajectory",
       rr.LineStrips3D([np.array(trajectory_left)], colors=[0, 0, 255]))
```

Rerun's `LineStrips3D` with timeline will accumulate the path. Alternatively, log the full trajectory once at the end if real-time display is not needed.

Option B — batch all frames and log once:

```python
# After loading all states
all_left_pos = left_states[:, :3]
rr.log("world/left_arm/trajectory",
       rr.LineStrips3D([all_left_pos], colors=[0, 0, 255]), static=True)
```

---

## Issue 5: Image Decoding with OpenCV (Unnecessary Dependency)

**Severity: Low (Simplicity)**

The script uses `cv2.imdecode` + `cv2.cvtColor(BGR2RGB)` for JPEG decoding. Since the only consumer is `rr.Image`, this adds an unnecessary OpenCV dependency.

### Recommended Fix

Use PIL (already a common dependency) or pass raw JPEG bytes directly:

```python
# Option 1: Rerun can accept JPEG bytes directly
rr.log("cameras/cam_high", rr.ImageEncoded(contents=jpeg_bytes))

# Option 2: PIL if numpy array is needed
from PIL import Image
img = np.array(Image.open(io.BytesIO(jpeg_bytes)))
```

`rr.ImageEncoded` avoids decoding entirely — Rerun handles it internally, which is faster and simpler.

---

## Summary

| # | Issue | Severity | Fix |
|---|-------|----------|-----|
| 1 | Per-frame mesh reconstruction | High | Static meshes + `Transform3D` updates |
| 2 | Redundant transform + vertex baking | Medium | Leverage existing transform hierarchy |
| 3 | No native URDF support used | Medium | Use `rr.URDFFromPath` or equivalent |
| 4 | Full trajectory re-upload each frame | Low-Med | `LineStrips3D` or batch logging |
| 5 | Unnecessary OpenCV for JPEG decode | Low | `rr.ImageEncoded` with raw bytes |

The biggest win comes from Issue 1 — switching to static geometry with per-frame transform updates should yield a **10–20× speedup** in the mesh rendering path, matching what was discussed for the Open3D version.