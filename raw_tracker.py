#!/usr/bin/env python3
"""Visualize tracker/TCP position at raw tracker frequency (no resampling).

Unlike visualize_umi_tracker.py, this script does NOT align the tracker
stream to cam_high timestamps. It iterates every sample in
state/tracker/right_rot6d at its native rate and uses the tracker's own
timestamps as the rerun timeline. No cameras, no wrench, no gripper mesh
animation — only tracker pose, TCP pose, and the trajectory trail.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from utils.vis_rerun import (
    DEFAULT_URDF_PATH, FTUMI_CONFIG, UMI_CONFIG, log_arrows, get_hdf5_files,
)
from utils.utils import detect_hdf5_format
from utils.transform_3d import pose_9d_to_matrix
from utils.timestamps import (
    detect_timestamp_gaps, detect_position_spikes, stitch_fragments,
)

DEFAULT_DATA_DIR = "/media/jqh/Extreme/JQH/wiping_tape_debug"


def apply_tcp_offset(state9: np.ndarray, tcp_offset: np.ndarray) -> np.ndarray:
    """Compose a 9D pose with the TCP offset and return a 9D pose."""
    se3 = pose_9d_to_matrix(state9) @ tcp_offset
    out = np.empty(9, dtype=np.float64)
    out[:3] = se3[:3, 3]
    out[3:6] = se3[:3, :3][0]
    out[6:9] = se3[:3, :3][1]
    return out


def select_config(hdf5_path: str) -> dict:
    fmt = detect_hdf5_format(hdf5_path)
    if fmt == 'ftumi_motor':
        return FTUMI_CONFIG
    return UMI_CONFIG


def resolve_tracker_datasets(f: h5py.File, arm: str):
    """Return (rot6d_dataset, timestamp_dataset) for the requested arm.

    Supports both ftumi_motor (state/tracker/<arm>_rot6d) and legacy UMI
    (state/6d_rot/<arm>) layouts where available.
    """
    if f'state/tracker/{arm}_rot6d' in f:
        data = f[f'state/tracker/{arm}_rot6d']
        ts_key = f'observations/timestamps/tracker_{arm}'
        ts = f[ts_key][:] if ts_key in f else None
        return data, ts
    if f'state/6d_rot/{arm}' in f:
        return f[f'state/6d_rot/{arm}'], None
    raise KeyError(f"No tracker dataset found for arm='{arm}' in {f.filename}")


RAW_TRAIL_COLOR = (255, 60, 60)
STITCHED_TRAIL_COLOR = (0, 200, 60)


def log_raw(hdf5_path: str, arm: str, config: dict, max_samples: int = None,
            gap_factor: float = 1.5, stitch: bool = True,
            spike_detect: bool = True, spike_sigma: float = 5.0,
            spike_window: int = 5):
    tcp_offset = config['tcp_offset']

    with h5py.File(hdf5_path, 'r') as f:
        rot6d_ds, ts = resolve_tracker_datasets(f, arm)
        rot6d = np.asarray(rot6d_ds[:], dtype=np.float64)
        n = rot6d.shape[0]
        if max_samples is not None:
            n = min(n, max_samples)
        rot6d = rot6d[:n]

        print(f"Tracker samples: {rot6d_ds.shape[0]}  playing: {n}  "
              f"timestamps: {'yes' if ts is not None else 'no (sequence only)'}")

        if ts is not None:
            ts = np.asarray(ts, dtype=np.float64)[:n]

        # MAD spike detection on inter-sample displacement. Spike samples
        # are dropped so the timestamp-gap pass below turns their slots
        # into regular gaps, which stitch_fragments then bridges.
        spike_indices = np.empty(0, dtype=np.int64)
        if stitch and spike_detect and n >= 3:
            spike_indices, disp, spike_thresh = detect_position_spikes(
                rot6d, window=spike_window, n_sigma=spike_sigma)
            max_jump = float(disp.max()) if disp.size else 0.0
            print(f"Spikes detected: {len(spike_indices)}  threshold: "
                  f"{spike_thresh * 1000.0:.3f} mm  max jump: "
                  f"{max_jump * 1000.0:.3f} mm")
            if spike_indices.size > 0:
                keep = np.ones(n, dtype=bool)
                keep[spike_indices] = False
                rot6d = rot6d[keep]
                if ts is not None:
                    ts = ts[keep]
                n = rot6d.shape[0]

        dt = None
        scale_to_ms = 1.0
        gap_indices = np.empty(0, dtype=np.int64)
        nominal_period = 0.0
        t0 = 0.0
        if ts is not None:
            t0 = float(ts[0])
            dt, gap_indices, nominal_period = detect_timestamp_gaps(
                ts, gap_factor=gap_factor)
            # Auto-detect timestamp unit. rr.set_time(duration=...) expects
            # seconds, so a sub-second nominal period means the data is in
            # seconds; otherwise ms.
            scale_to_ms = 1000.0 if nominal_period < 1.0 else 1.0
            nominal_ms = nominal_period * scale_to_ms
            print(f"Timestamp gaps: {len(gap_indices)}  nominal period: "
                  f"{nominal_ms:.3f} ms  threshold: "
                  f"{nominal_ms * gap_factor:.3f} ms")

        if stitch and ts is not None and gap_indices.size > 0:
            stitched_ts, stitched_poses, is_synth = stitch_fragments(
                ts, rot6d, gap_indices, nominal_period)
            print(f"Fragments: {len(gap_indices) + 1}  "
                  f"synthetic samples inserted: {int(is_synth.sum())}")
        else:
            stitched_ts = ts if ts is not None else None
            stitched_poses = rot6d
            is_synth = np.zeros(n, dtype=bool)

        rr.log("world/origin", rr.Arrows3D(
            origins=[[0, 0, 0]] * 3,
            vectors=[[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
        ), static=True)

        trajectory_raw = []
        trajectory_stitched = []
        real_index = -1  # counts real samples consumed, for dt_ms indexing
        # Re-logging full trail arrays each step is O(N²); decimate.
        TRAIL_DECIMATE = 10

        M = stitched_poses.shape[0]
        for k in range(M):
            rr.set_time("sample", sequence=k)
            if stitched_ts is not None:
                rr.set_time("time", duration=float(stitched_ts[k] - t0))

            state9 = stitched_poses[k]
            tcp9 = apply_tcp_offset(state9, tcp_offset)
            pos = tcp9[:3].copy()
            trajectory_stitched.append(pos)

            n_st = len(trajectory_stitched)
            is_last = (k == M - 1)
            if n_st > 1 and (is_last or n_st % TRAIL_DECIMATE == 0):
                rr.log(f"world/{arm}_arm/tcp_trajectory_stitched",
                       rr.Points3D(np.asarray(trajectory_stitched),
                                   colors=list(STITCHED_TRAIL_COLOR)))

            if not is_synth[k]:
                real_index += 1
                tcp10 = np.empty(10, dtype=np.float64)
                tcp10[:9] = tcp9
                tcp10[9] = 0.0
                log_arrows(arm, tcp10, arrow_name='tcp', arrow_length=0.04)

                trajectory_raw.append(pos)
                n_raw = len(trajectory_raw)
                if n_raw > 1 and (is_last or n_raw % TRAIL_DECIMATE == 0):
                    rr.log(f"world/{arm}_arm/tcp_trajectory_raw",
                           rr.Points3D(np.asarray(trajectory_raw),
                                       colors=list(RAW_TRAIL_COLOR)))

                if ts is not None and real_index > 0:
                    dt_ms = float(dt[real_index - 1]) * scale_to_ms
                    rr.log(f"plots/{arm}/dt_ms", rr.Scalars(dt_ms))


def build_blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Spatial3DView(name="Tracker (raw frequency)", origin="/world"),
            rrb.TimeSeriesView(name="Inter-sample dt (ms)", origin="/plots"),
            row_shares=[3, 1],
        ),
        rrb.TimePanel(state="expanded"),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Play tracker/TCP pose at raw tracker frequency (no resampling).")
    rr.script_add_args(parser)
    parser.add_argument("--hdf5-file", type=str)
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR,
                        help="Directory containing collection_*.hdf5 files")
    parser.add_argument("--file-index", type=int, default=0)
    parser.add_argument("--arm", type=str, default="right",
                        help="Which tracker to play (e.g. 'right', 'head').")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--gap-factor", type=float, default=1.5,
                        help="Flag inter-sample intervals exceeding "
                             "gap_factor * median(dt) as missing-data gaps.")
    parser.add_argument("--no-stitch", action="store_true",
                        help="Skip fragment stitching; only show the raw "
                             "trajectory (A/B comparison against main).")
    parser.add_argument("--no-spike-detect", action="store_true",
                        help="Disable MAD-based position spike detection.")
    parser.add_argument("--spike-sigma", type=float, default=5.0,
                        help="MAD multiplier for spike detection on "
                             "inter-sample displacement.")
    parser.add_argument("--spike-window", type=int, default=5,
                        help="Running-median window (odd) for Hampel-style "
                             "spike detection.")
    args = parser.parse_args()

    if args.hdf5_file:
        hdf5_path = args.hdf5_file
    else:
        files = get_hdf5_files(args.data_dir)
        if not files:
            raise FileNotFoundError(f"No collection_*.hdf5 files in {args.data_dir}")
        hdf5_path = str(files[args.file_index])

    config = select_config(hdf5_path)

    rr.script_setup(args, "umi_tracker_raw", default_blueprint=build_blueprint())
    rr.send_blueprint(build_blueprint())
    print(f"File: {Path(hdf5_path).name}  arm: {args.arm}")
    log_raw(hdf5_path, args.arm, config, max_samples=args.max_samples,
            gap_factor=args.gap_factor, stitch=not args.no_stitch,
            spike_detect=not args.no_spike_detect,
            spike_sigma=args.spike_sigma, spike_window=args.spike_window)
    rr.script_teardown(args)


if __name__ == "__main__":
    main()
