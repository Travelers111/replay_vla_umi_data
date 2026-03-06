# Visualization Advice for UMI Data

This document describes how to visualize UMI robot trajectory data using Rerun,
based on the logic extracted from the original `visualize_umi_data.py`.

## Dependencies

```python
import rerun as rr
import rerun.blueprint as rrb
```

## Blueprint Layout

Create a layout with a 3D workspace view on top (60%) and three camera views below (40%):

```python
def create_blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Spatial3DView(name="Robot Workspace", origin="/world"),
            rrb.Horizontal(
                rrb.Spatial2DView(name="Overhead Camera", origin="/cameras/cam_high"),
                rrb.Spatial2DView(name="Left Wrist", origin="/cameras/cam_left_wrist"),
                rrb.Spatial2DView(name="Right Wrist", origin="/cameras/cam_right_wrist"),
            ),
            row_shares=[3, 2],
        ),
        rrb.TimePanel(state="expanded"),
    )
```

## Per-Frame Logging

For each frame, set the timeline and log all entities:

```python
rr.set_time("frame", sequence=frame_idx)
```

### Arm State to Transform

Extract position and rotation from the state vector, then log a `Transform3D`:

```python
state = loader.get_state(frame_idx, arm)  # shape (10,)
pos = state[:3]
rot_6d = state[3:9]
gripper_angle = state[9] * 0.044 / 82.0   # scale raw value to meters

rot_matrix = rotation_6d_to_matrix(rot_6d)
w, x, y, z = matrix_to_quaternion(rot_matrix)

rr.log(
    f"world/{arm}_arm/gripper",
    rr.Transform3D(
        translation=pos,
        rotation=rr.Quaternion(xyzw=(x, y, z, w)),
    ),
)
```

### Gripper Mesh

Log the composed gripper mesh as a child of the gripper transform.
Left arm uses blue tint `[200, 200, 255, 255]`, right arm uses red tint `[255, 200, 200, 255]`:

```python
vertices, faces = mesh_loader.get_gripper_mesh(gripper_angle)
colors = np.tile(color_rgba, (len(vertices), 1)).astype(np.uint8)

rr.log(
    f"world/{arm}_arm/gripper/mesh",
    rr.Mesh3D(
        vertex_positions=vertices,
        triangle_indices=faces,
        vertex_colors=colors,
    ),
)
```

### Trajectory Trail

Accumulate positions across frames and log as a point cloud:

```python
trajectory.append(pos.copy())
if len(trajectory) > 1:
    rr.log(
        f"world/{arm}_arm/trajectory",
        rr.Points3D(np.array(trajectory), colors=trail_color),
    )
```

Use `colors=[0, 0, 255]` for left arm, `colors=[255, 0, 0]` for right arm.

### World Origin Axes

Log once at frame 0:

```python
if frame_idx == 0:
    rr.log(
        "world/origin",
        rr.Arrows3D(
            origins=[[0, 0, 0], [0, 0, 0], [0, 0, 0]],
            vectors=[[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
        ),
    )
```

### Camera Images

```python
for camera_name in ["cam_high", "cam_left_wrist", "cam_right_wrist"]:
    img = loader.get_image(frame_idx, camera_name)
    if img is not None:
        rr.log(f"cameras/{camera_name}", rr.Image(img))
```

## Rerun Init and Teardown

```python
blueprint = create_blueprint()
rr.script_setup(args, "umi_trajectory_visualization", default_blueprint=blueprint)

# ... log all frames ...

rr.script_teardown(args)
```

Use `rr.script_add_args(parser)` to add standard Rerun CLI arguments
(e.g. `--save`, `--connect`, `--spawn`).

## Entity Path Convention

```
world/
  origin                  # XYZ axes arrows
  left_arm/
    gripper               # Transform3D
    gripper/mesh          # Mesh3D (child of transform, inherits pose)
    trajectory            # Points3D (accumulated positions)
  right_arm/
    gripper
    gripper/mesh
    trajectory
cameras/
  cam_high
  cam_left_wrist
  cam_right_wrist
```
