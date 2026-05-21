#!/usr/bin/env python3
"""Overlay two tracker trajectories in Rerun and compute cross-track error.

Each trajectory is loaded from its own HDF5 file (and arm), normalized by
left-multiplying every pose by ``inv(T0)`` so both start at the world
origin, then visualized as a 3D polyline. Cross-track error per
``Docs/Cross-tracker-error.md`` is computed in both directions (A->B and
B->A) and shown as a Rerun TimeSeriesView plus an stdout summary.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from raw_tracker import resolve_tracker_datasets
from utils.cross_track import cross_track_errors, summarize
from utils.transform_3d import pose_9d_to_matrix


def load_trajectory(hdf5_path: str, arm: str,
                    max_samples: int = None) -> np.ndarray:
    """Return (N, 3) positions, normalized so frame 0 sits at the origin."""
    with h5py.File(hdf5_path, 'r') as f:
        rot6d_ds, _ = resolve_tracker_datasets(f, arm)
        rot6d = np.asarray(rot6d_ds[:], dtype=np.float64)

    if max_samples is not None:
        rot6d = rot6d[:max_samples]
    if rot6d.shape[0] < 2:
        raise ValueError(
            f"{hdf5_path} arm={arm} has only {rot6d.shape[0]} samples; "
            f"need at least 2 to form a polyline.")

    se3 = np.stack([pose_9d_to_matrix(rot6d[i]) for i in range(rot6d.shape[0])])
    T0_inv = np.linalg.inv(se3[0])
    se3_rel = T0_inv @ se3                    # broadcast (4,4) @ (N,4,4)
    return se3_rel[:, :3, 3]


def stream_playback(pos_a: np.ndarray, pos_b: np.ndarray,
                    name_a: str, name_b: str,
                    err_a_to_b: np.ndarray, err_b_to_a: np.ndarray):
    """Replay both trajectories along a shared ``frame`` timeline.

    Each step re-logs the growing polyline up to the current sample; the
    two error scalars are logged on the same timeline so they scrub in
    sync with the spatial view.
    """
    n_a, n_b = len(pos_a), len(pos_b)
    n_max = max(n_a, n_b)
    for k in range(n_max):
        rr.set_time("frame", sequence=k)

        if k < n_a:
            rr.log(f"world/traj_{name_a}/line",
                   rr.LineStrips3D([pos_a[:k + 1]],
                                   colors=[list(COLOR_A)], radii=0.0015))
            if k < len(err_a_to_b):
                rr.log("plots/err_a_to_b_m", rr.Scalars(float(err_a_to_b[k])))

        if k < n_b:
            rr.log(f"world/traj_{name_b}/line",
                   rr.LineStrips3D([pos_b[:k + 1]],
                                   colors=[list(COLOR_B)], radii=0.0015))
            if k < len(err_b_to_a):
                rr.log("plots/err_b_to_a_m", rr.Scalars(float(err_b_to_a[k])))


def build_blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Spatial3DView(name="Trajectories", origin="/world"),
            rrb.TimeSeriesView(name="Cross-track error (m)", origin="/plots"),
            row_shares=[3, 1],
        ),
        rrb.TimePanel(state="expanded"),
    )


COLOR_A = (220, 80, 60)
COLOR_B = (60, 140, 220)


def main():
    parser = argparse.ArgumentParser(
        description="Compare two tracker trajectories with cross-track error.")
    rr.script_add_args(parser)
    parser.add_argument("--hdf5-a", type=str, required=True,
                        help="Path to first HDF5 file (trajectory A / 'actual').")
    parser.add_argument("--hdf5-b", type=str, required=True,
                        help="Path to second HDF5 file (trajectory B / 'commanded').")
    parser.add_argument("--arm-a", type=str, default="right",
                        help="Arm key for trajectory A (e.g. 'right', 'head').")
    parser.add_argument("--arm-b", type=str, default="right",
                        help="Arm key for trajectory B.")
    parser.add_argument("--name-a", type=str, default="A",
                        help="Label for trajectory A in Rerun entity paths.")
    parser.add_argument("--name-b", type=str, default="B",
                        help="Label for trajectory B in Rerun entity paths.")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Truncate each trajectory to this many samples.")
    args = parser.parse_args()

    pos_a = load_trajectory(args.hdf5_a, args.arm_a, args.max_samples)
    pos_b = load_trajectory(args.hdf5_b, args.arm_b, args.max_samples)
    print(f"A: {Path(args.hdf5_a).name} arm={args.arm_a}  samples={len(pos_a)}")
    print(f"B: {Path(args.hdf5_b).name} arm={args.arm_b}  samples={len(pos_b)}")

    err_a_to_b = cross_track_errors(pos_a, pos_b)
    err_b_to_a = cross_track_errors(pos_b, pos_a)
    s_ab = summarize(err_a_to_b)
    s_ba = summarize(err_b_to_a)
    print(f"A->B (N={len(err_a_to_b)}): RMSE={s_ab['rmse']:.4f}  "
          f"max={s_ab['max']:.4f}  p95={s_ab['p95']:.4f}  (meters)")
    print(f"B->A (N={len(err_b_to_a)}): RMSE={s_ba['rmse']:.4f}  "
          f"max={s_ba['max']:.4f}  p95={s_ba['p95']:.4f}  (meters)")

    rr.script_setup(args, "compare_trajectories",
                    default_blueprint=build_blueprint())
    rr.send_blueprint(build_blueprint())

    rr.log("world/origin", rr.Arrows3D(
        origins=[[0, 0, 0]] * 3,
        vectors=[[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
        colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
    ), static=True)

    stream_playback(pos_a, pos_b, args.name_a, args.name_b,
                    err_a_to_b, err_b_to_a)

    rr.script_teardown(args)


if __name__ == "__main__":
    main()

