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

DEFAULT_DATA_DIR = "./data/wiping_tape"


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


def log_raw(hdf5_path: str, arm: str, config: dict, max_samples: int = None,
            trail_color=(255, 0, 0)):
    tcp_offset = config['tcp_offset']

    with h5py.File(hdf5_path, 'r') as f:
        rot6d_ds, ts = resolve_tracker_datasets(f, arm)
        rot6d = rot6d_ds[:]
        n = rot6d.shape[0]
        if max_samples is not None:
            n = min(n, max_samples)

        print(f"Tracker samples: {rot6d.shape[0]}  playing: {n}  "
              f"timestamps: {'yes' if ts is not None else 'no (sequence only)'}")

        if ts is not None:
            t0 = float(ts[0])

        rr.log("world/origin", rr.Arrows3D(
            origins=[[0, 0, 0]] * 3,
            vectors=[[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
        ), static=True)

        trajectory_tracker = []
        trajectory_tcp = []

        for i in range(n):
            rr.set_time("sample", sequence=i)
            if ts is not None:
                rr.set_time("time", duration=float(ts[i] - t0))

            state9 = np.array(rot6d[i], dtype=np.float64)
            # log_arrows expects a 10D state; gripper channel is unused here.
            state10 = np.empty(10, dtype=np.float64)
            state10[:9] = state9
            state10[9] = 0.0

            log_arrows(arm, state10, arrow_name='tracker', arrow_length=0.02)

            tcp9 = apply_tcp_offset(state9, tcp_offset)
            tcp10 = np.empty(10, dtype=np.float64)
            tcp10[:9] = tcp9
            tcp10[9] = 0.0
            log_arrows(arm, tcp10, arrow_name='tcp', arrow_length=0.04)

            trajectory_tracker.append(state9[:3].copy())
            trajectory_tcp.append(tcp9[:3].copy())

            if len(trajectory_tracker) > 1:
                rr.log(f"world/{arm}_arm/tracker_trajectory",
                       rr.Points3D(np.array(trajectory_tracker),
                                   colors=[180, 180, 180]))
                rr.log(f"world/{arm}_arm/tcp_trajectory",
                       rr.Points3D(np.array(trajectory_tcp),
                                   colors=list(trail_color)))


def build_blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Spatial3DView(name="Tracker (raw frequency)", origin="/world"),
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
    log_raw(hdf5_path, args.arm, config, max_samples=args.max_samples)
    rr.script_teardown(args)


if __name__ == "__main__":
    main()
