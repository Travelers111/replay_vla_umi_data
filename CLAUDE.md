# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

```bash
conda activate rerun_env          # or `rerun` per readme.md
pip install -r requirements.txt   # numpy, opencv-python, h5py, rerun-sdk
```

## Common commands

```bash
# Full playback (3D + cameras + wrench + gripper mesh). Opens a tkinter file-picker
# when --hdf5-file is omitted; loads --file-index from --data-dir.
python visualize_umi_tracker.py --hdf5-file /path/collection_*.hdf5
python visualize_umi_tracker.py --data-dir ./data/wiping_tape --file-index 0 \
    --wrench-type calib           # 'raw' (default) or 'calib' (gravity-compensated)

# Raw tracker-rate playback — no resampling, no cameras, no gripper mesh.
python raw_tracker.py --data-dir ./data/wiping_tape --file-index 0 --arm right

# Camera-only replay (reports per-camera repeated-frame counts).
python image_only_replay.py --hdf5-file /path/collection_*.hdf5

# Batch normalization: left-multiply every tracker pose by inv(right_tracker[0]).
# Edit SRC_ROOT / DST_ROOT in process_data.py before running.
python process_data.py

# Lightweight syntax check before a PR (no test suite committed).
python -m py_compile *.py utils/*.py
```

No automated tests exist. Verify changes by running one of the scripts against a representative `collection_*.hdf5` and confirming Rerun logs the expected entities without tracebacks.

## Architecture

The repo is a set of thin entry scripts over shared `utils/` modules that read robot-demonstration HDF5 files and stream them into a Rerun viewer.

**Data format dispatch** — HDF5 files come in three variants. `utils/utils.detect_hdf5_format()` inspects keys and returns `'ftumi_motor'` (single right arm + force/torque + Xense tactile, BGR images), `'umi'` (dual-arm legacy, RGB), or `'umi_qpos'`. Every entry script calls this to pick the right config + loader pair:

| Format | Loader | Config | Cameras | Color |
|--------|--------|--------|---------|-------|
| `ftumi_motor` | `FtumiMotorDataLoader` | `FTUMI_CONFIG` | cam_high, cam_fisheye, cam_xense_{left,right} | BGR |
| `umi` | `UMIDataLoader` | `UMI_CONFIG` | cam_high, cam_{left,right}_wrist | RGB |
| `umi_qpos` | `ImageOnlyDataLoader` | — | same as UMI | RGB |

`FTUMI_CONFIG` / `UMI_CONFIG` live in `utils/vis_rerun.py` and encapsulate arms, TCP offset matrix, gripper scale, and color channel — change cameras/TCP/etc. there, not in the entry scripts.

**Timestamp alignment (ftumi_motor)** — sensors record at independent native rates (cameras ~30 Hz, trackers ~120 Hz, wrench ~500 Hz, gripper ~200 Hz) with no alignment on disk. `FtumiMotorDataLoader` uses `observations/timestamps/cam_high` as the master timeline and precomputes nearest-neighbor index maps from every other sensor's timestamps in `_build_nearest_indices()`. All `get_state/get_wrench/get_image` lookups go through these index maps. `raw_tracker.py` deliberately bypasses this: it plays tracker samples at their native rate against their own timeline.

**Pose representation** — states are 10D `[x,y,z, rot6d(6), gripper]`. 6D rotation is the first two rows of the rotation matrix; `utils/transform_3d.rotation_6d_to_matrix()` applies Gram-Schmidt to recover SO(3), and `pose_9d_to_matrix()` assembles SE(3). TCP pose = tracker_pose @ tcp_offset (see `UMITrackerVisualizer.apply_tcp_offset_on_state`). `process_data.py` normalizes every pose by left-multiplying `inv(right_tracker[0])` so trajectories start at identity.

**Wrench gravity compensation** — when `--wrench-type calib`, `FtumiMotorDataLoader.get_wrench()` reads `calib/wrench/{m,c,f0,t0}` and subtracts gravity+bias in the sensor frame using the current tracker rotation. Requires `calib/wrench/*` to exist in the HDF5.

**URDF rendering** — `URDFRobotLoader` (in `utils/utils.py`) parses `URDF_model/urdf/ftumi_motor.urdf`, builds a nested Rerun entity-path tree that mirrors the URDF kinematic tree, and logs transforms **without** `parent_frame`/`child_frame` so Rerun infers hierarchy from entity nesting alone. This makes multiple instances (e.g. left/right arm) safe. Fixed joints and meshes are logged once as `static=True`; actuated and mimic joints update per-frame via `log_joint_transforms()`. Mimic joints are auto-resolved from the URDF's `<mimic>` elements.

**Visualization pipeline** — `UMITrackerVisualizer.log_all_frames()` is the main loop: for each `cam_high` frame it logs tracker arrows, TCP arrows, gripper mesh transform + joint angle, trajectory trail, optional wrench arrows (force=orange, torque=cyan), and all camera images. `FileSelectorApp` (tkinter) swaps between HDF5 files by stopping a worker thread and calling `clear_rerun_world()` before reloading.

## Conventions

- Entry scripts stay thin; reusable HDF5, transform, and visualization logic goes into `utils/`.
- Prefer CLI flags (`--hdf5-file`, `--data-dir`) over editing module defaults; don't commit machine-specific paths (several defaults like `DEFAULT_DATA_DIR` are intentionally local).
- 4-space indent, `snake_case` functions/variables, `UPPER_CASE` constants, explicit imports, NumPy arrays throughout.
- Additional format notes live in `Docs/Format_of_data.md`; Xense sensor setup in `Docs/xense_replay.md`.
