#!/usr/bin/env python3
"""Normalize all tracker poses relative to the first right-tracker frame.

For each HDF5 file, computes inv(se3_right_frame0) and left-multiplies it
with every tracker pose (right & head), then saves the full HDF5 to the
processed output directory.
"""

import sys
import os
import glob
import numpy as np
import h5py
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.transform_3d import pose_9d_to_matrix, matrix_to_quaternion

# ── Configuration ──────────────────────────────────────────────
SRC_ROOT = Path("/home/wenhai/data/data_ftumi")
DST_ROOT = Path("/home/wenhai/data/data_ftumi_processed")

ROT6D_KEYS = ["state/tracker/right_rot6d", "state/tracker/head_rot6d"]
QUAT_KEYS = ["state/tracker/right", "state/tracker/head"]
REFERENCE_KEY = "state/tracker/right_rot6d"


# ── Batch math helpers ─────────────────────────────────────────

def batch_pose_9d_to_se3(state: np.ndarray) -> np.ndarray:
    """(N, 9) -> (N, 4, 4) SE3 matrices. Vectorized Gram-Schmidt."""
    N = state.shape[0]
    row1 = state[:, 3:6].astype(np.float64)
    row2 = state[:, 6:9].astype(np.float64)
    row1 = row1 / (np.linalg.norm(row1, axis=1, keepdims=True) + 1e-8)
    dot = np.sum(row1 * row2, axis=1, keepdims=True)
    row2 = row2 - dot * row1
    row2 = row2 / (np.linalg.norm(row2, axis=1, keepdims=True) + 1e-8)
    row3 = np.cross(row1, row2)

    se3 = np.zeros((N, 4, 4), dtype=np.float64)
    se3[:, 0, :3] = row1
    se3[:, 1, :3] = row2
    se3[:, 2, :3] = row3
    se3[:, :3, 3] = state[:, :3]
    se3[:, 3, 3] = 1.0
    return se3


def quat_pose7_to_se3(data: np.ndarray) -> np.ndarray:
    """(N, 7) [x,y,z, qx,qy,qz,qw] -> (N, 4, 4) SE3."""
    N = data.shape[0]
    qx, qy, qz, qw = data[:, 3], data[:, 4], data[:, 5], data[:, 6]

    R = np.zeros((N, 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2 * (qy**2 + qz**2)
    R[:, 0, 1] = 2 * (qx * qy - qz * qw)
    R[:, 0, 2] = 2 * (qx * qz + qy * qw)
    R[:, 1, 0] = 2 * (qx * qy + qz * qw)
    R[:, 1, 1] = 1 - 2 * (qx**2 + qz**2)
    R[:, 1, 2] = 2 * (qy * qz - qx * qw)
    R[:, 2, 0] = 2 * (qx * qz - qy * qw)
    R[:, 2, 1] = 2 * (qy * qz + qx * qw)
    R[:, 2, 2] = 1 - 2 * (qx**2 + qy**2)

    se3 = np.zeros((N, 4, 4), dtype=np.float64)
    se3[:, :3, :3] = R
    se3[:, :3, 3] = data[:, :3]
    se3[:, 3, 3] = 1.0
    return se3


def se3_to_pose9d(se3: np.ndarray) -> np.ndarray:
    """(N, 4, 4) -> (N, 9) [x,y,z, R_row0(3), R_row1(3)]."""
    t = se3[:, :3, 3]
    row1 = se3[:, 0, :3]
    row2 = se3[:, 1, :3]
    return np.hstack([t, row1, row2])


def se3_to_pose7_quat(se3: np.ndarray) -> np.ndarray:
    """(N, 4, 4) -> (N, 7) [x,y,z, qx,qy,qz,qw]."""
    N = se3.shape[0]
    t = se3[:, :3, 3]
    quats = np.empty((N, 4), dtype=np.float64)
    for i in range(N):
        w, x, y, z = matrix_to_quaternion(se3[i, :3, :3])
        quats[i] = [x, y, z, w]  # storage order: qx,qy,qz,qw
    return np.hstack([t, quats])


# ── Core transform ─────────────────────────────────────────────

def process_hdf5(src_path: str, dst_path: str):
    """Copy full HDF5, transforming only the 4 tracker datasets."""
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)

    with h5py.File(src_path, "r") as src, h5py.File(dst_path, "w") as dst:
        # Compute T_inv from right tracker frame 0
        ref_frame = np.array(src[REFERENCE_KEY][0], dtype=np.float64)
        T_ref = pose_9d_to_matrix(ref_frame)
        T_inv = np.linalg.inv(T_ref)

        # Deep-copy entire file
        for key in src.keys():
            src.copy(key, dst)

        # Overwrite rot6d fields
        for k in ROT6D_KEYS:
            if k not in src:
                continue
            data = np.array(src[k], dtype=np.float64)
            se3_all = batch_pose_9d_to_se3(data)
            transformed = T_inv @ se3_all
            dst[k][...] = se3_to_pose9d(transformed)

        # Overwrite quaternion fields
        for k in QUAT_KEYS:
            if k not in src:
                continue
            data = np.array(src[k], dtype=np.float64)
            se3_all = quat_pose7_to_se3(data)
            transformed = T_inv @ se3_all
            dst[k][...] = se3_to_pose7_quat(transformed)


# ── Main ───────────────────────────────────────────────────────

def main():
    total = 0
    processed = 0
    skipped = []

    demo_dirs = sorted(SRC_ROOT.glob("demo*"), key=lambda p: (len(p.name), p.name))
    for src_dir in demo_dirs:
        demo = src_dir.name
        dst_dir = DST_ROOT / demo

        if not src_dir.exists():
            skipped.append(demo)
            continue

        files = sorted(glob.glob(str(src_dir / "collection_*.hdf5")))
        if not files:
            skipped.append(demo)
            continue

        for fpath in files:
            fname = os.path.basename(fpath)
            dst_path = str(dst_dir / fname)
            if os.path.exists(dst_path):
                print(f"[SKIP] {demo}/{fname} (already exists)")
                continue
            total += 1
            print(f"[{total}] {demo}/{fname} ... ", end="", flush=True)
            try:
                process_hdf5(fpath, dst_path)
                processed += 1
                print("done")
            except Exception as e:
                print(f"ERROR: {e}")

    print(f"\nFinished: {processed}/{total} files processed.")
    if skipped:
        print(f"Skipped (missing/empty): {skipped}")


if __name__ == "__main__":
    main()
