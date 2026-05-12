#!/usr/bin/env python3
"""Scan collection_*.hdf5 files for tracker trajectory quality.

Mirrors the on-line ``check_trajectory_anomaly`` in
``easy_devices/simpler_ftumi_collect.py``: for each episode, pull the right
tracker pose stream at its native rate and run the local
``TrajectoryDetector`` (see ``trajectory_quality.py``). A file is verdicted
as one of ``CLEAN`` / ``NEEDS_FILTER`` / ``DROP`` using the same thresholds
as the collector. ``DROP`` files are appended to
``logs/trajectory-quality-log`` and the user can optionally delete them at
the end.

Required HDF5 keys:
    observations/timestamps/tracker_right
    state/tracker/right_rot6d   # (N, 9): pos[:3] + rot6d[3:9]
"""

import argparse
import datetime as _dt
import glob
import os
import sys
from pathlib import Path

import h5py
import numpy as np

# Sibling module — no easy_devices dependency.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trajectory_quality import DetectionConfig, TrajectoryDetector


QUALITY_LOG_PATH = Path(__file__).parent / "logs" / "trajectory-quality-log"

# Verdict thresholds — kept in sync with simpler_ftumi_collect.check_trajectory_anomaly.
REVERSAL_DROP = 0.60
REVERSAL_FILTER = 0.45
RV_CAP = 0.30
POS_SPIKE_THRESH = 0.015
ROT_SPIKE_THRESH = 0.15
CLAMP_DROP = 15

REQUIRED_KEYS = [
    "observations/timestamps/tracker_right",
    "state/tracker/right_rot6d",
]


def _rotation_6d_to_matrix_batch(rot6d: np.ndarray) -> np.ndarray:
    """Vectorised Gram-Schmidt — same as utils.transform_3d.rotation_6d_to_matrix."""
    row1 = rot6d[:, :3].astype(np.float64)
    row2 = rot6d[:, 3:6].astype(np.float64)
    row1 = row1 / (np.linalg.norm(row1, axis=1, keepdims=True) + 1e-8)
    row2 = row2 - np.sum(row1 * row2, axis=1, keepdims=True) * row1
    row2 = row2 / (np.linalg.norm(row2, axis=1, keepdims=True) + 1e-8)
    row3 = np.cross(row1, row2)
    return np.stack([row1, row2, row3], axis=1)


def _matrix_to_quat_xyzw_batch(R: np.ndarray) -> np.ndarray:
    """Convert (N, 3, 3) rotation matrices to (N, 4) quaternions in [x, y, z, w]."""
    n = R.shape[0]
    q = np.empty((n, 4), dtype=np.float64)
    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]

    case0 = trace > 0
    case1 = (~case0) & (R[:, 0, 0] >= R[:, 1, 1]) & (R[:, 0, 0] >= R[:, 2, 2])
    case2 = (~case0) & (~case1) & (R[:, 1, 1] >= R[:, 2, 2])
    case3 = ~(case0 | case1 | case2)

    if np.any(case0):
        s = np.sqrt(trace[case0] + 1.0) * 2.0
        q[case0, 3] = 0.25 * s
        q[case0, 0] = (R[case0, 2, 1] - R[case0, 1, 2]) / s
        q[case0, 1] = (R[case0, 0, 2] - R[case0, 2, 0]) / s
        q[case0, 2] = (R[case0, 1, 0] - R[case0, 0, 1]) / s

    if np.any(case1):
        s = np.sqrt(1.0 + R[case1, 0, 0] - R[case1, 1, 1] - R[case1, 2, 2]) * 2.0
        q[case1, 3] = (R[case1, 2, 1] - R[case1, 1, 2]) / s
        q[case1, 0] = 0.25 * s
        q[case1, 1] = (R[case1, 0, 1] + R[case1, 1, 0]) / s
        q[case1, 2] = (R[case1, 0, 2] + R[case1, 2, 0]) / s

    if np.any(case2):
        s = np.sqrt(1.0 + R[case2, 1, 1] - R[case2, 0, 0] - R[case2, 2, 2]) * 2.0
        q[case2, 3] = (R[case2, 0, 2] - R[case2, 2, 0]) / s
        q[case2, 0] = (R[case2, 0, 1] + R[case2, 1, 0]) / s
        q[case2, 1] = 0.25 * s
        q[case2, 2] = (R[case2, 1, 2] + R[case2, 2, 1]) / s

    if np.any(case3):
        s = np.sqrt(1.0 + R[case3, 2, 2] - R[case3, 0, 0] - R[case3, 1, 1]) * 2.0
        q[case3, 3] = (R[case3, 1, 0] - R[case3, 0, 1]) / s
        q[case3, 0] = (R[case3, 0, 2] + R[case3, 2, 0]) / s
        q[case3, 1] = (R[case3, 1, 2] + R[case3, 2, 1]) / s
        q[case3, 2] = 0.25 * s

    return q / np.linalg.norm(q, axis=1, keepdims=True)


def check_trajectory(f: h5py.File, detector: TrajectoryDetector) -> tuple[str, dict]:
    """Return (verdict, info). verdict ∈ {SKIP, CLEAN, NEEDS_FILTER, DROP}."""
    info: dict = {}
    missing = [k for k in REQUIRED_KEYS if k not in f]
    if missing:
        info["reason"] = "missing: " + ", ".join(missing)
        return "SKIP", info

    try:
        ts = np.asarray(f["observations/timestamps/tracker_right"][:],
                        dtype=np.float64).ravel()
        pose9 = np.asarray(f["state/tracker/right_rot6d"][:], dtype=np.float64)
    except Exception as e:
        info["reason"] = f"read error: {e!r}"
        return "SKIP", info

    if pose9.ndim != 2 or pose9.shape[1] < 9:
        info["reason"] = f"unexpected pose shape {pose9.shape}"
        return "SKIP", info
    n = min(len(ts), pose9.shape[0])
    if n < 8:
        info["reason"] = f"too few samples ({n})"
        return "SKIP", info

    ts_sec = ts[:n] / 1000.0
    positions = pose9[:n, :3]
    rot6d = pose9[:n, 3:9]
    R = _rotation_6d_to_matrix_batch(rot6d)
    quats_xyzw = _matrix_to_quat_xyzw_batch(R)

    result = detector.analyze(ts_sec, positions, quats_xyzw)

    reversal_rate = float(result.metrics.get("reversal_rate", 0.0))
    reversal_score = min(reversal_rate / RV_CAP, 1.0)
    pos_res = result.metrics["position_spike_residual"]
    rot_res = result.metrics["rotation_spike_residual_rad"]
    pos_spikes = int(np.nansum(pos_res > POS_SPIKE_THRESH))
    rot_spikes = int(np.nansum(rot_res > ROT_SPIKE_THRESH))
    total_clamped = pos_spikes + rot_spikes

    info.update(
        n_frames=int(n),
        reversal_rate=reversal_rate,
        reversal_score=reversal_score,
        pos_spike_count=pos_spikes,
        rot_spike_count=rot_spikes,
        total_clamped=total_clamped,
    )

    if reversal_score > REVERSAL_DROP:
        info["reason"] = "reversal_score > 0.60 (抖动严重)"
        return "DROP", info
    if total_clamped > CLAMP_DROP:
        info["reason"] = f"total_clamped={total_clamped} > {CLAMP_DROP} (跳变严重)"
        return "DROP", info
    if reversal_score > REVERSAL_FILTER:
        info["reason"] = "reversal_score > 0.45 (建议后处理滤波)"
        return "NEEDS_FILTER", info
    return "CLEAN", info


_VERDICT_COLOR = {
    "DROP": "\033[91m",          # red
    "NEEDS_FILTER": "\033[93m",  # yellow
    "CLEAN": "\033[92m",         # green
    "SKIP": "\033[90m",          # grey
}
_RESET = "\033[0m"


def _fmt_line(verdict: str, info: dict) -> str:
    color = _VERDICT_COLOR.get(verdict, "")
    if verdict == "SKIP":
        return f"    · {color}SKIP{_RESET} {info.get('reason', '')}"
    return (
        f"    · {color}{verdict}{_RESET} "
        f"frames={info['n_frames']} "
        f"rev={info['reversal_rate']:.4f} "
        f"score={info['reversal_score']:.3f} "
        f"clamp={info['total_clamped']}"
    )


def scan(data_dir: Path) -> tuple[list[str], list[tuple[str, dict]], list[tuple[str, dict]]]:
    files = sorted(glob.glob(str(data_dir / "**" / "collection_*.hdf5"),
                             recursive=True))
    drop: list[tuple[str, dict]] = []
    needs_filter: list[tuple[str, dict]] = []
    if not files:
        print(f"未找到 collection_*.hdf5 文件: {data_dir}")
        return files, drop, needs_filter

    detector = TrajectoryDetector(DetectionConfig())
    print(f"扫描 {len(files)} 个文件 (目录: {data_dir}) ...")
    for i, p in enumerate(files, 1):
        rel = os.path.relpath(p, data_dir)
        try:
            with h5py.File(p, "r") as f:
                verdict, info = check_trajectory(f, detector)
        except Exception as e:
            verdict, info = "SKIP", {"reason": f"open error: {e!r}"}
        print(f"[{i}/{len(files)}] {verdict:<12} {rel}")
        print(_fmt_line(verdict, info))
        if verdict == "DROP":
            drop.append((p, info))
        elif verdict == "NEEDS_FILTER":
            needs_filter.append((p, info))
    return files, drop, needs_filter


def write_quality_log(
    drop: list[tuple[str, dict]],
    needs_filter: list[tuple[str, dict]],
    data_dir: Path,
    log_path: Path = QUALITY_LOG_PATH,
) -> None:
    if not drop and not needs_filter:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a") as fh:
        fh.write(f"# {ts} scan: {data_dir}\n")
        fh.write(
            f"# thresholds: REVERSAL_DROP={REVERSAL_DROP} REVERSAL_FILTER={REVERSAL_FILTER}"
            f" CLAMP_DROP={CLAMP_DROP} POS_SPIKE={POS_SPIKE_THRESH} ROT_SPIKE={ROT_SPIKE_THRESH}\n"
        )
        for path, info in drop:
            fh.write(
                f"DROP\t{path}\tn={info['n_frames']}"
                f"\trev={info['reversal_rate']:.4f}"
                f"\tscore={info['reversal_score']:.4f}"
                f"\tclamp={info['total_clamped']}"
                f"\tpos_spike={info['pos_spike_count']}"
                f"\trot_spike={info['rot_spike_count']}\n"
            )
        for path, info in needs_filter:
            fh.write(
                f"NEEDS_FILTER\t{path}\tn={info['n_frames']}"
                f"\trev={info['reversal_rate']:.4f}"
                f"\tscore={info['reversal_score']:.4f}"
                f"\tclamp={info['total_clamped']}\n"
            )
        fh.write("\n")
    print(
        f"轨迹质量结果已追加到: {log_path} "
        f"(DROP={len(drop)}, NEEDS_FILTER={len(needs_filter)})"
    )


def prompt_action(drop: list[tuple[str, dict]], data_dir: Path) -> None:
    if not drop:
        print("\n没有 DROP 文件 — 无需操作。")
        return

    print(f"\n发现 {len(drop)} 个 DROP 文件 (轨迹质量严重不合格):")
    for p, _ in drop:
        print(f"  - {os.path.relpath(p, data_dir)}")

    print("\n请选择操作:")
    print("  1) 记录 DROP 文件路径到文本文件")
    print("  2) 删除 DROP 文件")
    print("  q) 退出 (不做任何修改)")

    while True:
        try:
            choice = input("选择 [1/2/q]: ").strip().lower()
        except EOFError:
            print("\n非交互环境 — 退出。")
            return

        if choice in ("q", "quit", "exit", ""):
            print("已退出，未做修改。")
            return

        if choice == "1":
            default = data_dir / "low_quality_files.txt"
            try:
                out = input(f"输出路径 [{default}]: ").strip()
            except EOFError:
                out = ""
            out_path = Path(out) if out else default
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w") as fh:
                for p, _ in drop:
                    fh.write(p + "\n")
            print(f"已写入 {len(drop)} 条路径到: {out_path}")
            return

        if choice == "2":
            try:
                confirm = input(
                    f"确认删除 {len(drop)} 个文件? 输入 'DELETE' 确认: "
                ).strip()
            except EOFError:
                confirm = ""
            if confirm != "DELETE":
                print("未确认 — 取消删除。")
                continue
            removed = 0
            for p, _ in drop:
                try:
                    os.remove(p)
                    removed += 1
                    print(f"  已删除 {os.path.relpath(p, data_dir)}")
                except OSError as e:
                    print(f"  删除失败 {p}: {e!r}")
            print(f"共删除 {removed}/{len(drop)} 个文件。")
            return

        print("无效选择，请输入 1、2 或 q。")


def main():
    parser = argparse.ArgumentParser(
        description="离线扫描 collection_*.hdf5 的右臂 tracker 轨迹质量")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="只扫描并打印结果，不进入交互菜单 (用于 CI / 日志)",
    )
    args = parser.parse_args()

    if not args.data_dir.is_dir():
        print(f"目录不存在: {args.data_dir}", file=sys.stderr)
        sys.exit(1)

    _, drop, needs_filter = scan(args.data_dir)

    print(f"\n汇总: DROP={len(drop)}  NEEDS_FILTER={len(needs_filter)}")
    write_quality_log(drop, needs_filter, args.data_dir)

    if args.non_interactive:
        return
    prompt_action(drop, args.data_dir)


if __name__ == "__main__":
    main()
