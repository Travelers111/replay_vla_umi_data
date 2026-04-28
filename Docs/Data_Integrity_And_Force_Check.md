# Data Integrity & Force Correctness Check

Reference: `simpler_ftumi_collect.py` (entry point) and `utils/data_integrity.py` (post-save validator).

Both checks run inside the serialized save worker (`_bg_save`) immediately after `save_ftumi_motor_h5` writes the episode. Neither blocks or deletes data — they print verdicts; the operator decides whether to press `delete`.

---

## 1. Trajectory Quality Check

`check_trajectory_anomaly` — `simpler_ftumi_collect.py:147-194`

Runs **before** the HDF5 write, on the in-memory tracker snapshot.

### Inputs
- `tracker_snapshot.data['right']` → poses `(N, 7)` = `(x, y, z, qx, qy, qz, qw)`
- `tracker_snapshot.data['timestamp_ms']` → seconds (after `/1000`)

### Detector
`TrajectoryDetector(DetectionConfig())` from `algos.umi_filter.trajectory_clean_pipeline` produces:
- `reversal_rate`
- `position_spike_residual`
- `rotation_spike_residual_rad`

### Derived metrics
| Metric | Formula |
|---|---|
| `reversal_score` | `min(reversal_rate / 0.30, 1.0)` |
| `pos_spike_count` | `sum(position_spike_residual > 0.015)` |
| `rot_spike_count` | `sum(rotation_spike_residual_rad > 0.15)` |
| `total_clamped` | `pos_spike_count + rot_spike_count` |

### Verdict tiers (priority order)
| Verdict | Color | Condition | Message |
|---|---|---|---|
| `DROP` | red | `reversal_score > 0.60` | 抖动严重，建议删除此 episode 然后重新标定 tracker |
| `DROP` | orange | `total_clamped > 15` | 跳变严重，建议删除此 episode 然后重新标定 tracker |
| `NEEDS_FILTER` | yellow | `reversal_score > 0.45` | 建议后处理滤波 |
| `CLEAN` | green | otherwise | 轨迹质量正常 |

**Advisory only** — does not block save or delete the file.

---

## 2. Saved-File Integrity Check

`check_saved_episode` — `utils/data_integrity.py:175-225`

Runs **after** the HDF5 write, re-opens the newest `collection_*.hdf5`.

### Fatal — `REQUIRED_DATASETS`
Missing any of these → `FAIL`, returns `False`:
- `observations/timestamps/cam_high`
- `observations/images/cam_high`
- `observations/images/cam_high_depth`
- `observations/timestamps/tracker_right`
- `state/tracker/right`
- `state/tracker/right_rot6d`

### Warn — `OPTIONAL_DATASET_GROUPS`
Partial group missing → warn `缺少可选数据组 <group>: k/n`:
- `wrench`: `observations/timestamps/wrench`, `state/wrench/raw`
- `wrench_calib`: `calib/wrench/{m, c, f0, t0}`
- `gripper`: `observations/timestamps/gripper`, `state/gripper/{cur_width, cmd_width, tau, alpha}`
- `cam_fisheye`, `cam_xense_left`, `cam_xense_right`: timestamps + images

### Warn — `SHAPE_PAIRS`
Length mismatch on axis 0 between any timestamp series and its data array → warn `长度不一致: <ts>=N, <data>=M`. Pairs include all camera streams plus tracker, wrench, and gripper datasets.

### Warn — `TIMESTAMP_KEYS` monotonicity
For each timestamp series:
- `< 2` frames → warn `时间戳过少`.
- First index where `np.diff(ts) < 0` → warn `时间戳倒退: <ts> idx i->i+1: t0 -> t1`.

Keys checked: `cam_high`, `cam_fisheye`, `cam_xense_left`, `cam_xense_right`, `tracker_right`, `wrench`, `gripper`.

### Behavior
- Result is `not fatal` but the return value is **discarded** by `_bg_save` — failures are logged, not acted on.
- File is not deleted automatically.

---

## 3. Force-Sensor Gravity-Compensation Check

`_gravity_calib_warnings` — `utils/data_integrity.py:93-157`

Invoked by `check_saved_episode` at line 220 after structural checks. Validates that the saved `calib/wrench/{m, c, f0, t0}` plus the runtime `tracker2wrench_pose` produce sensible gravity-compensated forces.

### Preconditions (silently skipped if any fail)
- All of `state/wrench/raw`, `observations/timestamps/wrench`, `state/tracker/right`, `observations/timestamps/tracker_right`, `calib/wrench/{m, c, f0, t0}` must exist.
- `n_wrench >= 20` (`GRAVITY_MIN_SAMPLES`), `n_tracker >= 2`.
- Both timestamp series must be strictly non-decreasing.

### Pipeline
1. **Time alignment** — `_nearest_indices` maps each wrench timestamp to the nearest tracker frame via `searchsorted` + side-clip.
2. **Wrench-frame rotation**
   - `tracker_rot = quat_2_rot(tracker[idx, 3:])`
   - `wrench_rot = tracker_rot @ tracker2wrench_pose[:3, :3]` (identity if `tracker2wrench_pose is None`)
3. **Gravity in wrench frame**
   `gravity = (wrench_rot.transpose() @ [0, 0, -9.8]) * m`
4. **Apply tare**
   - `force_tare = f0 + gravity`
   - `torque_tare = t0 + c × gravity`
   - `corrected = raw * WRENCH_SCALE - [force_tare, torque_tare]` where `WRENCH_SCALE = 10.0`
5. **Statistic** — `|F|` over the first three components; compute `p20` and `median`.

### Warn condition (OR)
```
force_p20    > 1.2 N   (GRAVITY_FORCE_P20_WARN_N)
force_median > 2.0 N   (GRAVITY_FORCE_MEDIAN_WARN_N)
```
Message:
```
重力补偿标定疑似不正确: 补偿后 |F| p20=…N, median=…N
(阈值 p20<=1.2N 且 median<=2.0N)
```

**Premise.** When the gripper load is approximately steady, gravity-compensated force magnitude should ride near zero. Persistently high p20/median indicates miscalibration of `m`, `c`, `f0`, `t0`, or the tracker→wrench extrinsic.

### Robustness
The whole gravity check is wrapped in `try/except` (lines 219-222); any exception becomes a warning `重力补偿标定检测失败: <exc>` and never crashes the save worker.

### What is **not** checked
- Raw force/torque clipping or saturation
- NaN / inf in `state/wrench/raw`
- Per-channel bias drift over the episode
- Timestamp gaps (only monotonicity is checked)

---

## Summary

| Check | Stage | Source data | Severity | Action on failure |
|---|---|---|---|---|
| Trajectory anomaly | pre-save, in-memory | tracker snapshot | DROP / NEEDS_FILTER / CLEAN | print only |
| Required datasets | post-save, HDF5 | structural | FAIL | print only |
| Optional groups / shapes / monotonicity | post-save, HDF5 | structural | WARN | print only |
| Gravity-comp force sanity | post-save, HDF5 | wrench + tracker + calib | WARN | print only |

All four are **non-blocking diagnostics**. The operator must press `delete` manually based on printed verdicts. There is currently no automated quarantine of bad episodes.
