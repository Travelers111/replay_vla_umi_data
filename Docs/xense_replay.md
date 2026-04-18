# Xense Offline Replay: Image to Tactile Data

Convert saved rectified PNG images back into tactile data (depth, force, etc.) without a physical sensor, using `Sensor.createSolver()`.

## Prerequisites

- `xensesdk` installed (`conda activate ftumi`)
- Runtime config file exported during data collection (e.g., `configs/xense/runtime_OG000231`)
- Saved rectified tactile images (PNG, 700x400x3, uint8)

## Quick Start

```python
from xensesdk import Sensor
import cv2
import numpy as np
from pathlib import Path

SAVE_DIR = Path("your/data/dir")
sensor_id = "OG000231"

# 1. Create solver from runtime config (no physical sensor needed, runs on CPU)
sensor_solver = Sensor.createSolver(SAVE_DIR / f"runtime_{sensor_id}")

# 2. Loop over saved images and extract tactile data
for png_file in sorted(SAVE_DIR.glob("*.png")):
    img = cv2.imread(str(png_file), cv2.IMREAD_UNCHANGED)  # (700, 400, 3) uint8

    depth, force, diff = sensor_solver.selectSensorInfo(
        Sensor.OutputType.Depth,
        Sensor.OutputType.Force,
        Sensor.OutputType.Difference,
        rectify_image=img  # REQUIRED for solver
    )

    # Visualize depth
    depth_vis = np.clip(depth * 200, 0, 255).astype(np.uint8)
    cv2.imwrite(str(SAVE_DIR / f"{png_file.stem}_depth.png"), depth_vis)

# 3. Release
sensor_solver.release()
```

## API Reference

### `Sensor.createSolver(runtime_path)`

Creates an offline solver that can compute tactile outputs from rectified images.

- **`runtime_path`** (`str | Path`): Path to the runtime config file, previously exported via `sensor.exportRuntimeConfig()`.
- **Returns**: `SensorSolver` instance (uses CPU inference, no GPU required).

### `solver.selectSensorInfo(*OutputTypes, rectify_image=img)`

Computes tactile data from a rectified image.

- **`*OutputTypes`**: One or more `Sensor.OutputType` values specifying desired outputs.
- **`rectify_image`** (`np.ndarray`): The rectified tactile image (700, 400, 3) uint8. **Mandatory for solver** — omitting it raises `'rectify_image' must be provided for solver'`.
- **Returns**: Single array if one OutputType requested, tuple of arrays if multiple.

## Available OutputTypes

| OutputType | Shape | Dtype | Description |
|---|---|---|---|
| `Depth` | (700, 400) | float32 | Depth map |
| `Force` | (35, 20, 3) | float64 | 3D force distribution per taxel |
| `ForceResultant` | (6,) | float64 | Total force/torque [Fx, Fy, Fz, Tx, Ty, Tz] |
| `Difference` | (700, 400, 3) | uint8 | Difference image from baseline |
| `Marker2D` | (26, 14, 2) | float32 | 2D marker positions |
| `Mesh3D` | (35, 20, 3) | float64 | Deformed surface mesh vertices |
| `Mesh3DInit` | (35, 20, 3) | float64 | Initial (undeformed) mesh vertices |
| `Mesh3DFlow` | (35, 20, 3) | float64 | Mesh displacement vectors |
| `ForceNorm` | (35, 20) | float32 | Force magnitude per taxel |

## Runtime Config Files

Runtime configs are binary calibration files generated during live capture:

```python
sensor = Sensor.create("OG000231")
sensor.exportRuntimeConfig("./configs/xense")  # creates configs/xense/runtime_OG000231
```

Existing configs in this repo:
- `configs/xense/runtime_OG000231`
- `configs/xense/runtime_OG000241`

**Important**: The solver must use the same runtime config that was active when the images were captured. If you collected data with sensor OG000241, use `runtime_OG000241`.

## Full Example: Batch Replay with All Outputs

```python
from xensesdk import Sensor
import cv2
import numpy as np
from pathlib import Path

SAVE_DIR = Path("data/demo_001")
sensor_id = "OG000231"

solver = Sensor.createSolver(SAVE_DIR / f"runtime_{sensor_id}")

results = []
for png_file in sorted(SAVE_DIR.glob("*.png")):
    img = cv2.imread(str(png_file), cv2.IMREAD_UNCHANGED)

    depth, force, res_force, marker, diff = solver.selectSensorInfo(
        Sensor.OutputType.Depth,
        Sensor.OutputType.Force,
        Sensor.OutputType.ForceResultant,
        Sensor.OutputType.Marker2D,
        Sensor.OutputType.Difference,
        rectify_image=img
    )

    results.append({
        "file": png_file.name,
        "depth": depth,                # (700, 400) float32
        "force": force,                # (35, 20, 3) float64
        "force_resultant": res_force,  # (6,) float64
        "marker2d": marker,            # (26, 14, 2) float32
        "difference": diff,            # (700, 400, 3) uint8
    })

    print(f"{png_file.name}: force_norm={np.linalg.norm(res_force[:3]):.4f} N")

solver.release()
```

## Notes

- `createSolver` vs `create`: Use `create` for live sensor capture, `createSolver` for offline replay from saved images.
- The input images must be **rectified** images (the `Rectify` output from `selectSensorInfo` during live capture). Raw camera frames will not work correctly.
- The solver runs on CPU only — no GPU needed for replay.
