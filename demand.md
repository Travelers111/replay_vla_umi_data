# visualize my onw data with rerun 
read the hdf5 data and render the mesh with trajectory. Complete a simple version to test.
## anaconda env 
   rerun_env
## crucial path 
   hdf5 path: /home/jqh/data/nas/compressed_data/umi/folding_skirt_sz_20260129_compressed
   urdf file in : gripper_model/urdf/arx_umi.urdf
## hdf5 data format 
**File Pattern**: `collection_*.hdf5`

**HDF5 Structure**:

```
collection_*.hdf5
├── compress_len: (3, num_frames) float32
├── observations/
│   ├── images/
│   │   ├── cam_high: (num_frames, variable) uint8  # JPEG compressed
│   │   ├── cam_left_wrist: (num_frames, variable) uint8
│   │   └── cam_right_wrist: (num_frames, variable) uint8
│   └── timestamps/
│       ├── cam_high: (num_frames,) float64
│       ├── cam_left_wrist: (num_frames,) float64
│       ├── cam_right_wrist: (num_frames,) float64
│       ├── encoder_left: (num_frames,) float64
│       ├── encoder_right: (num_frames,) float64
│       ├── tracker_left: (num_frames,) float64
│       └── tracker_right: (num_frames,) float64
├── state/
│   ├── 6d_rot/
│   │   ├── left: (num_frames, 10) float64
│   │   └── right: (num_frames, 10) float64
│   └── joint_position/
│       ├── left: (num_frames, 10) float64
│       └── right: (num_frames, 10) float64
└── subtask: (num_frames, 1) int32
```

**State Vector Format** (`state/6d_rot/left` and `state/6d_rot/right`):
- Shape: (num_frames, 10)
- Indices 0-2: x, y, z position
- Indices 3-8: 6D rotation representation (first two columns of rotation matrix)
- Index 9: gripper angle

**6D Rotation Representation**:
- Uses first two columns of rotation matrix (6 values total)
- Third column computed as cross product of first two
- Requires Gram-Schmidt orthonormalization for numerical stability

**Camera Names**:
| Camera | Description |
|--------|-------------|
| cam_high | Overhead/high angle camera |
| cam_left_wrist | Left arm wrist-mounted camera |
| cam_right_wrist | Right arm wrist-mounted camera |

**Notes**:
- Dual-arm robot system (left and right arms)
- Images are JPEG compressed, stored as variable-length uint8 arrays
- Typical episode length: ~73 frames
- Dataset contains 453 collection files

## Implementation: visualize_umi_data.py

**Script Location**: `umi/visualize_umi_data.py`

### Core Logic Flow

1. **Data Loading** (UMIDataLoader class)
   - Opens HDF5 file using h5py context manager
   - Lazy-loads frames on-demand (no memory pre-allocation)
   - Extracts state vectors: positions, 6D rotations, gripper angles
   - Decodes JPEG images: `cv2.imdecode()` + BGR→RGB conversion

2. **Rotation Conversion**
   - **6D→3×3 Matrix**: Gram-Schmidt orthonormalization
     - Normalize first column
     - Orthogonalize second column against first
     - Cross product for third column
   - **Matrix→Quaternion**: Convert to (w, x, y, z) format
   - **URDF Correction**: Apply base rotation `rpy=(0, -π/2, -π/2)` before quaternion conversion
   - **Quaternion Format for Rerun**: Convert (w, x, y, z) to xyzw=(x, y, z, w)

3. **Gripper Mesh Composition** (GripperMeshLoader class)
   - Loads 3 STL meshes: base, left finger, right finger
   - Positions fingers using URDF joint transforms:
     - Left finger Y-offset: +gripper_angle
     - Right finger Y-offset: -gripper_angle (mimic joint)
     - Both at X=0.08657 (joint origin from URDF line 86)
   - Clamps gripper_angle to [0, 0.044] meters
   - Merges meshes and returns vertices + face indices

4. **Rerun Logging** (log_frame_data function)
   - **Timeline**: `rr.set_time("frame", sequence=frame_idx)`
   - **Left Arm** (Blue visualization):
     - Transform3D: translation + quaternion rotation
     - Mesh3D: vertices + faces + blue colors
     - Points3D: accumulated trajectory points
   - **Right Arm** (Red visualization):
     - Same structure with red colors
   - **World Origin**: Coordinate frame axes (RGB for XYZ)
   - **Cameras**: RGB images logged to paths matching camera names

5. **Viewer Layout** (Blueprint)
   - Top 60%: 3D Spatial3DView centered at `/world`
   - Bottom 40%: 3 side-by-side camera views
   - TimePanel for frame navigation

### Critical Fixes Applied

1. **API Method Names**:
   - `rr.set_time()` not `rr.set_time_sequence()`
   - `rr.Quaternion()` not `rr.RotationQuat()`

2. **Quaternion Format**:
   - Function returns: (w, x, y, z)
   - Rerun expects: xyzw=(x, y, z, w)
   - Conversion: `rr.Quaternion(xyzw=quat[1:] + (quat[0],))`

3. **URDF Base Rotation**:
   - Must apply `BASE_ROTATION` AFTER 6D→matrix conversion
   - Matrix multiplication: `BASE_ROTATION @ rotation_6d_matrix`
   - This ensures gripper orientation matches world frame

### Dependencies

Install in conda environment:
```bash
conda run -n rerun_env pip install h5py opencv-python scipy trimesh numpy
# rerun should already be installed
```

### Usage

```bash
# Test with 5 frames
conda run -n rerun_env python umi/visualize_umi_data.py --max-frames 5

# Test with 20 frames
conda run -n rerun_env python umi/visualize_umi_data.py --max-frames 20

# Full dataset (638 frames for first file)
conda run -n rerun_env python umi/visualize_umi_data.py

# With custom file and viewer spawn
conda run -n rerun_env python umi/visualize_umi_data.py --hdf5-file /path/to/file.h5 --spawn
```

**Command-line Arguments**:
- `--hdf5-file`: Path to HDF5 file (default: first file in data directory)
- `--mesh-dir`: Path to gripper STL meshes (default: gripper_model/meshes/arx_umi)
- `--max-frames`: Limit frames for testing (default: all frames)
- `--spawn`: Launch viewer automatically

### Verified Working

- ✅ HDF5 file loading and frame parsing
- ✅ JPEG decoding (3 camera views)
- ✅ 6D rotation → matrix → quaternion conversion
- ✅ STL mesh loading and gripper composition
- ✅ Rerun logging with correct transforms
- ✅ Tested with 5, 20 frames; verified ~638 frames per file
- ✅ Blueprint layout with 3D view + 3 camera views

### Known Limitations & Notes

1. **Memory**: Each gripper mesh is recomposed per frame (fast enough, not a bottleneck)
2. **Image Availability**: Some frames may have empty image data (gracefully handled)
3. **First File**: Script uses first file in directory; use `--hdf5-file` for others
4. **Trajectory Accumulation**: Trajectories grow per frame (normal behavior for history)
5. **Performance**: ~638 frames on modern hardware processes in reasonable time

### Future Enhancements

- Multi-file playback across 453 collection files
- Subtask label visualization from HDF5
- Incremental mesh logging (log once, not per-frame)
- Joint position overlays as text/plots
- Velocity visualization along trajectories
