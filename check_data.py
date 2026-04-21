#!/usr/bin/env python3
"""Integrity check for ftumi_motor collection_*.hdf5 files.

Usage:
    python check_data.py <file_or_dir> [--strict]

Exits non-zero if any file is truncated or missing a REQUIRED dataset.
With --strict, also fails on WARN (missing wrench / calib / camera).
"""

import argparse
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

REQUIRED = [
    "observations/timestamps/cam_high",
    "observations/images/cam_high",
    "observations/timestamps/tracker_right",
    "state/tracker/right_rot6d",
]

OPTIONAL = [
    ("wrench",       ["observations/timestamps/wrench", "state/wrench/raw"]),
    ("wrench_calib", ["calib/wrench/m", "calib/wrench/c",
                      "calib/wrench/f0", "calib/wrench/t0"]),
    ("gripper",      ["observations/timestamps/gripper", "state/gripper/cur_width"]),
    ("cam_fisheye",  ["observations/timestamps/cam_fisheye",
                      "observations/images/cam_fisheye"]),
    ("cam_xense_left",  ["observations/timestamps/cam_xense_left",
                         "observations/images/cam_xense_left"]),
    ("cam_xense_right", ["observations/timestamps/cam_xense_right",
                         "observations/images/cam_xense_right"]),
]

# (timestamp_key, dataset_key) pairs whose first dim must match.
SHAPE_PAIRS = [
    ("observations/timestamps/tracker_right", "state/tracker/right_rot6d"),
    ("observations/timestamps/wrench",        "state/wrench/raw"),
    ("observations/timestamps/gripper",       "state/gripper/cur_width"),
    ("observations/timestamps/cam_high",      "observations/images/cam_high"),
    ("observations/timestamps/cam_fisheye",   "observations/images/cam_fisheye"),
    ("observations/timestamps/cam_xense_left",  "observations/images/cam_xense_left"),
    ("observations/timestamps/cam_xense_right", "observations/images/cam_xense_right"),
]


def check_file(path: Path) -> tuple[list[str], list[str]]:
    """Return (fatal_errors, warnings) for one HDF5 file."""
    fatal, warn = [], []
    try:
        h = h5py.File(path, "r")
    except OSError as e:
        return [f"cannot open: {e.args[0].splitlines()[0]}"], []

    with h:
        for key in REQUIRED:
            if key not in h:
                fatal.append(f"missing required: {key}")

        for group_name, keys in OPTIONAL:
            missing = [k for k in keys if k not in h]
            if missing:
                warn.append(f"no {group_name} ({len(missing)}/{len(keys)} keys missing)")

        for ts_key, data_key in SHAPE_PAIRS:
            if ts_key in h and data_key in h:
                n_ts = h[ts_key].shape[0]
                n_data = h[data_key].shape[0]
                if n_ts != n_data:
                    warn.append(f"length mismatch: {ts_key}={n_ts} vs {data_key}={n_data}")

        # Master timeline must be monotonic for nearest-neighbor lookup.
        if "observations/timestamps/cam_high" in h:
            ts = h["observations/timestamps/cam_high"][:]
            if len(ts) < 2:
                fatal.append(f"cam_high has only {len(ts)} frame(s)")
            elif np.any(np.diff(ts) <= 0):
                warn.append("cam_high timestamps not strictly increasing")

    return fatal, warn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=str, help="hdf5 file or directory")
    parser.add_argument("--strict", action="store_true",
                        help="treat warnings as failures")
    parser.add_argument("--trash", nargs="?", const="__default__", default=None,
                        metavar="DIR",
                        help="move FAIL files to DIR (default: <source>/trash/)")
    args = parser.parse_args()

    p = Path(args.path)
    if p.is_dir():
        files = sorted(p.glob("collection_*.hdf5"))
    elif p.is_file():
        files = [p]
    else:
        files = sorted(Path().glob(args.path))

    if not files:
        print(f"No files matched: {args.path}", file=sys.stderr)
        return 2

    trash_dir = None
    if args.trash is not None:
        if args.trash == "__default__":
            base = p if p.is_dir() else p.parent
            trash_dir = base / "trash"
        else:
            trash_dir = Path(args.trash)
        trash_dir.mkdir(parents=True, exist_ok=True)

    n_ok = n_warn = n_fail = 0
    failed_files: list[Path] = []
    for f in files:
        fatal, warn = check_file(f)
        if fatal:
            n_fail += 1
            failed_files.append(f)
            print(f"FAIL  {f.name}")
            for m in fatal:
                print(f"      - {m}")
            for m in warn:
                print(f"      ~ {m}")
        elif warn:
            n_warn += 1
            print(f"WARN  {f.name}")
            for m in warn:
                print(f"      ~ {m}")
        else:
            n_ok += 1
            print(f"OK    {f.name}")

    print(f"\n{len(files)} files: {n_ok} ok, {n_warn} warn, {n_fail} fail")

    if trash_dir is not None and failed_files:
        print(f"\nMoving {len(failed_files)} FAIL file(s) to {trash_dir}")
        for f in failed_files:
            dst = trash_dir / f.name
            if dst.exists():
                dst = trash_dir / f"{f.stem}_{f.stat().st_mtime_ns}{f.suffix}"
            shutil.move(str(f), str(dst))
            print(f"  {f.name} -> {dst}")

    if n_fail > 0 or (args.strict and n_warn > 0):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
