#!/usr/bin/env python3
"""Diagnose why files in corrupted-files-path failed check_data.py.

Reuses check_file() from check_data.py and additionally prints structural
metrics (dataset sizes, timestamp ranges, monotonicity stats) so we can
judge whether each file is salvageable or truly broken beyond repair.
"""
import os
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_data import (
    check_file,
    REQUIRED_DATASETS,
    SHAPE_PAIRS,
    TIMESTAMP_KEYS,
    OPTIONAL_DATASET_GROUPS,
)

LIST_FILE = Path(__file__).parent / "corrupted-files-path"


def summarize(path: str) -> dict:
    info = {"path": path, "openable": False, "size_mb": None,
            "datasets": {}, "ts_ranges": {}, "ts_backward_count": {},
            "fatal": [], "warnings": []}
    try:
        info["size_mb"] = round(os.path.getsize(path) / 1e6, 2)
    except OSError as e:
        info["fatal"].append(f"stat failed: {e!r}")
        return info

    is_bad, fatal, warns = check_file(path)
    info["fatal"] = fatal
    info["warnings"] = warns
    info["is_corrupted"] = is_bad

    try:
        f = h5py.File(path, "r")
    except Exception as e:
        info["fatal"].append(f"open failed: {e!r}")
        return info
    info["openable"] = True

    with f:
        all_keys = set()
        for key in REQUIRED_DATASETS:
            if key in f:
                all_keys.add(key)
        for grp_keys in OPTIONAL_DATASET_GROUPS.values():
            for k in grp_keys:
                if k in f:
                    all_keys.add(k)
        for ts_key, dk in SHAPE_PAIRS:
            if ts_key in f: all_keys.add(ts_key)
            if dk in f: all_keys.add(dk)
        for k in sorted(all_keys):
            try:
                info["datasets"][k] = tuple(f[k].shape)
            except Exception as e:
                info["datasets"][k] = f"err:{e!r}"

        for ts_key in TIMESTAMP_KEYS:
            if ts_key not in f:
                continue
            try:
                ts = np.asarray(f[ts_key][:]).ravel()
            except Exception as e:
                info["ts_ranges"][ts_key] = f"err:{e!r}"
                continue
            if ts.size:
                info["ts_ranges"][ts_key] = (float(ts[0]), float(ts[-1]), int(ts.size))
            if ts.size >= 2:
                d = np.diff(ts)
                bad = np.where(d < 0)[0]
                info["ts_backward_count"][ts_key] = int(bad.size)
    return info


def classify(info: dict) -> str:
    """One-line verdict on fixability."""
    if not info["openable"]:
        return "UNOPENABLE — file-level HDF5 damage; not fixable."
    if not info["is_corrupted"]:
        return "OK — passes check (already fixable / not corrupted)."

    reasons = info["fatal"]
    only_ts_backward = all("时间戳倒退" in r for r in reasons)
    only_len_mismatch = all("长度不一致" in r for r in reasons)
    only_missing = all("缺少必需" in r for r in reasons)
    mixed_ts_len = all(("时间戳倒退" in r) or ("长度不一致" in r) for r in reasons)

    if only_ts_backward:
        # check magnitude
        bad_total = sum(info["ts_backward_count"].values())
        return (f"FIXABLE — only timestamp non-monotonicity "
                f"({bad_total} backward steps total). Can be repaired by "
                f"sorting/dropping backward samples.")
    if only_len_mismatch:
        return ("FIXABLE — only timestamp/data length mismatch. Can be "
                "repaired by truncating to min length.")
    if only_missing:
        return ("NOT FIXABLE — required dataset missing; data was never "
                "recorded.")
    if mixed_ts_len:
        return ("LIKELY FIXABLE — timestamp + length issues; both can be "
                "repaired by sorting and truncation.")
    return "MIXED — see fatal list."


def main():
    paths = [ln.strip() for ln in LIST_FILE.read_text().splitlines() if ln.strip()]
    print(f"Diagnosing {len(paths)} files from {LIST_FILE}\n")

    summary_count = {"UNOPENABLE": 0, "OK": 0, "FIXABLE_TS": 0,
                     "FIXABLE_LEN": 0, "FIXABLE_MIX": 0,
                     "NOT_FIXABLE": 0, "MISSING_FILE": 0}

    for i, p in enumerate(paths, 1):
        if not os.path.exists(p):
            print(f"[{i}/{len(paths)}] MISSING ON DISK: {p}\n")
            summary_count["MISSING_FILE"] += 1
            continue
        info = summarize(p)
        verdict = classify(info)
        print(f"[{i}/{len(paths)}] {p}")
        print(f"  size: {info['size_mb']} MB, openable: {info['openable']}")
        if info["fatal"]:
            print(f"  fatal ({len(info['fatal'])}):")
            for r in info["fatal"][:6]:
                print(f"    - {r}")
            if len(info["fatal"]) > 6:
                print(f"    ... (+{len(info['fatal'])-6} more)")
        if info["warnings"]:
            print(f"  warnings: {len(info['warnings'])}")
        # show key shapes briefly
        key_shapes = {k: v for k, v in info["datasets"].items()
                      if k in {"observations/timestamps/cam_high",
                               "observations/images/cam_high",
                               "observations/timestamps/tracker_right",
                               "state/tracker/right",
                               "observations/timestamps/wrench",
                               "observations/timestamps/gripper"}}
        if key_shapes:
            print(f"  shapes: {key_shapes}")
        if info["ts_backward_count"]:
            nz = {k: v for k, v in info["ts_backward_count"].items() if v}
            if nz:
                print(f"  ts backward steps: {nz}")
        print(f"  >>> {verdict}\n")

        if not info["openable"]:
            summary_count["UNOPENABLE"] += 1
        elif not info["is_corrupted"]:
            summary_count["OK"] += 1
        else:
            v = verdict.split()[0]
            reasons = info["fatal"]
            if all("时间戳倒退" in r for r in reasons):
                summary_count["FIXABLE_TS"] += 1
            elif all("长度不一致" in r for r in reasons):
                summary_count["FIXABLE_LEN"] += 1
            elif all("缺少必需" in r for r in reasons):
                summary_count["NOT_FIXABLE"] += 1
            else:
                summary_count["FIXABLE_MIX"] += 1

    print("=" * 60)
    print("SUMMARY")
    for k, v in summary_count.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
