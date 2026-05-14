#!/usr/bin/env python3
"""Scan collection_*.hdf5 files for tracker trajectory quality, clamp+save or drop.

Pipeline per file:

1. Initial pass with ``TrajectoryDetector`` on the raw right-tracker stream.
   ``reversal_score > REVERSAL_DROP`` or initial spike count > ``CLAMP_DROP``
   -> ``DROP`` (severely corrupt, clamping can't recover it).

2. Otherwise apply both spike repairs ported from
   ``easy-mirro/process_data/smooth_trajectory_v3.py``:
     - ``_clamp_acceleration_outliers``  (linear interp for accel spikes)
     - ``_clamp_rotation_mutations``     (SLERP-residual detect + SLERP repair)

3. Re-run the detector on the clamped trajectory.
     - post-score <= ``REVERSAL_FILTER`` and post-clamp count <= ``CLAMP_DROP``
         -> ``CLAMPED``: deep-copy source to ``<data-dir>_smoothed/<rel>.hdf5``
            and overwrite ``state/tracker/right_rot6d`` + ``state/tracker/right``.
         -> ``COPY``    : identical case but no spikes to clamp; ``shutil.copy2``.
     - otherwise -> ``DROP`` (still not clean).

DROP files are appended to ``logs/trajectory-quality-log`` and the user can
optionally delete the source files at the end (interactive prompt unchanged).

Required HDF5 keys (read):
    observations/timestamps/tracker_right
    state/tracker/right_rot6d        # (N, 9): pos[:3] + rot6d_rows[3:9]
Optional (overwritten when present):
    state/tracker/right              # (N, 7): pos[:3] + quat_xyzw[3:7]
"""

import argparse
import datetime as _dt
import glob
import os
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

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

# Clamp thresholds — from smooth_trajectory_v3.py.
ACCEL_THRESHOLD = 0.035991            # m/frame²
ROT_MUTATION_THRESHOLD = 0.15         # radians (≈ 8.6°)

REQUIRED_KEYS = [
    "observations/timestamps/tracker_right",
    "state/tracker/right_rot6d",
]


# ─── Rotation helpers ────────────────────────────────────────────────────────

def _rotation_6d_to_matrix_batch(rot6d: np.ndarray) -> np.ndarray:
    """rot6d encodes the first two ROWS of R. Vectorised Gram-Schmidt → (N, 3, 3)."""
    row1 = rot6d[:, :3].astype(np.float64)
    row2 = rot6d[:, 3:6].astype(np.float64)
    row1 = row1 / (np.linalg.norm(row1, axis=1, keepdims=True) + 1e-8)
    row2 = row2 - np.sum(row1 * row2, axis=1, keepdims=True) * row1
    row2 = row2 / (np.linalg.norm(row2, axis=1, keepdims=True) + 1e-8)
    row3 = np.cross(row1, row2)
    return np.stack([row1, row2, row3], axis=1)


def _matrix_to_quat_xyzw_batch(R_mat: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(R_mat).as_quat()  # scipy returns [x, y, z, w]


# ─── Clamp helpers (ported from smooth_trajectory_v3.py) ─────────────────────

def _clamp_acceleration_outliers(state: np.ndarray, accel_threshold: float):
    """Clamp frames whose 2-frame position acceleration exceeds the threshold.

    state: (N, 10) — pos[:3] + rot6d_rows[3:9] + gripper[9].
    Returns (clamped (N, 10), mask (N,) bool).
    """
    N = state.shape[0]
    clamped = state.copy()
    clamp_mask = np.zeros(N, dtype=bool)
    if N < 3:
        return clamped, clamp_mask

    pos = state[:, :3]
    accel = np.diff(pos, n=2, axis=0)
    accel_mag = np.linalg.norm(accel, axis=1)
    flagged = np.where(accel_mag > accel_threshold)[0] + 1  # interior indices
    if len(flagged) == 0:
        return clamped, clamp_mask

    clamp_mask[flagged] = True

    for i in sorted(flagged):
        left = i - 1
        while left >= 0 and clamp_mask[left]:
            left -= 1
        if left < 0:
            left = None
        right = i + 1
        while right < N and clamp_mask[right]:
            right += 1
        if right >= N:
            right = None

        if left is not None and right is not None:
            t = (i - left) / (right - left)
            clamped[i, :9] = (1 - t) * state[left, :9] + t * state[right, :9]
        elif left is not None:
            clamped[i, :9] = state[left, :9]
        elif right is not None:
            clamped[i, :9] = state[right, :9]
    return clamped, clamp_mask


def _clamp_rotation_mutations(state: np.ndarray, threshold: float):
    """Clamp single-frame rotation spikes via SLERP-prediction residual + SLERP repair.

    state: (N, 10), rot6d stored as first two ROWS in cols 3:9.
    Returns (clamped (N, 10), mask (N,) bool).
    """
    N = state.shape[0]
    clamped = state.copy()
    rot_mask = np.zeros(N, dtype=bool)
    if N < 3:
        return clamped, rot_mask

    matrices = _rotation_6d_to_matrix_batch(state[:, 3:9])
    quats = Rotation.from_matrix(matrices).as_quat()  # (N, 4) xyzw

    # Quaternion continuity flip (avoid sign-flip jumps that fool SLERP).
    for i in range(1, N):
        if np.dot(quats[i - 1], quats[i]) < 0:
            quats[i] = -quats[i]

    # Detect spikes
    for i in range(1, N - 1):
        key_rots = Rotation.from_quat(np.stack([quats[i - 1], quats[i + 1]]))
        slerp = Slerp([0.0, 1.0], key_rots)
        R_pred = slerp(0.5).as_matrix()
        r_rel = Rotation.from_matrix(R_pred.T @ matrices[i])
        if np.linalg.norm(r_rel.as_rotvec()) > threshold:
            rot_mask[i] = True

    flagged = np.where(rot_mask)[0]
    if len(flagged) == 0:
        return clamped, rot_mask

    # Repair flagged frames via SLERP (rotation) + linear (position).
    for i in sorted(flagged):
        left = i - 1
        while left >= 0 and rot_mask[left]:
            left -= 1
        if left < 0:
            left = None
        right = i + 1
        while right < N and rot_mask[right]:
            right += 1
        if right >= N:
            right = None

        if left is not None and right is not None:
            t = (i - left) / (right - left)
            key_rots = Rotation.from_quat(np.stack([quats[left], quats[right]]))
            slerp = Slerp([0.0, 1.0], key_rots)
            quats[i] = slerp(t).as_quat()
            clamped[i, :3] = (1 - t) * state[left, :3] + t * state[right, :3]
        elif left is not None:
            quats[i] = quats[left]
            clamped[i, :3] = state[left, :3]
        elif right is not None:
            quats[i] = quats[right]
            clamped[i, :3] = state[right, :3]

    # Write repaired rotation back as rot6d ROWS.
    repaired_R = Rotation.from_quat(quats[rot_mask]).as_matrix()
    clamped[rot_mask, 3:6] = repaired_R[:, 0, :]
    clamped[rot_mask, 6:9] = repaired_R[:, 1, :]
    return clamped, rot_mask


# ─── Quality assessment ──────────────────────────────────────────────────────

def _score_from_result(result, info_out: dict):
    reversal_rate = float(result.metrics.get("reversal_rate", 0.0))
    reversal_score = min(reversal_rate / RV_CAP, 1.0)
    pos_res = result.metrics["position_spike_residual"]
    rot_res = result.metrics["rotation_spike_residual_rad"]
    pos_spikes = int(np.nansum(pos_res > POS_SPIKE_THRESH))
    rot_spikes = int(np.nansum(rot_res > ROT_SPIKE_THRESH))
    total_clamped = pos_spikes + rot_spikes
    info_out.update(
        reversal_rate=reversal_rate,
        reversal_score=reversal_score,
        pos_spike_count=pos_spikes,
        rot_spike_count=rot_spikes,
        total_clamped=total_clamped,
    )
    return reversal_score, total_clamped


def check_and_clamp(f: h5py.File, detector: TrajectoryDetector):
    """Run the score → clamp → re-score pipeline for one file.

    Returns (verdict, info, payload) where:
        verdict ∈ {SKIP, COPY, CLAMPED, DROP}
        info    — fields used for logging
        payload — None for SKIP/DROP, {} for COPY, {'clamped_state10': (N,10)} for CLAMPED
    """
    info: dict = {}
    missing = [k for k in REQUIRED_KEYS if k not in f]
    if missing:
        info["reason"] = "missing: " + ", ".join(missing)
        return "SKIP", info, None

    try:
        ts = np.asarray(f["observations/timestamps/tracker_right"][:],
                        dtype=np.float64).ravel()
        pose9 = np.asarray(f["state/tracker/right_rot6d"][:], dtype=np.float64)
    except Exception as e:
        info["reason"] = f"read error: {e!r}"
        return "SKIP", info, None

    if pose9.ndim != 2 or pose9.shape[1] < 9:
        info["reason"] = f"unexpected pose shape {pose9.shape}"
        return "SKIP", info, None
    n = min(len(ts), pose9.shape[0])
    if n < 8:
        info["reason"] = f"too few samples ({n})"
        return "SKIP", info, None

    ts_sec = ts[:n] / 1000.0
    positions = pose9[:n, :3]
    rot6d = pose9[:n, 3:9]
    info["n_frames"] = int(n)
    info["n_source_rows"] = int(pose9.shape[0])

    # Initial scoring -----------------------------------------------------
    R_init = _rotation_6d_to_matrix_batch(rot6d)
    quats_init = _matrix_to_quat_xyzw_batch(R_init)
    result_init = detector.analyze(ts_sec, positions, quats_init)
    score_init, clamp_init = _score_from_result(result_init, info)

    if score_init > REVERSAL_DROP:
        info["reason"] = f"reversal_score {score_init:.3f} > {REVERSAL_DROP} (抖动严重)"
        return "DROP", info, None
    if clamp_init > CLAMP_DROP:
        info["reason"] = f"clamp {clamp_init} > {CLAMP_DROP} (跳变过多)"
        return "DROP", info, None

    # Clamp pass ----------------------------------------------------------
    state10 = np.hstack([positions, rot6d, np.zeros((n, 1), dtype=np.float64)])
    clamped, mask_a = _clamp_acceleration_outliers(state10, ACCEL_THRESHOLD)
    clamped, mask_r = _clamp_rotation_mutations(clamped, ROT_MUTATION_THRESHOLD)
    n_clamp_applied = int((mask_a | mask_r).sum())
    info["clamp_applied"] = n_clamp_applied

    if n_clamp_applied == 0:
        info["post_reversal_score"] = score_init
        info["post_total_clamped"] = clamp_init
        return "COPY", info, {}

    # Re-score the clamped trajectory.
    R_post = _rotation_6d_to_matrix_batch(clamped[:, 3:9])
    quats_post = _matrix_to_quat_xyzw_batch(R_post)
    result_post = detector.analyze(ts_sec, clamped[:, :3], quats_post)
    post: dict = {}
    score_post, clamp_post = _score_from_result(result_post, post)
    info["post_reversal_rate"] = post["reversal_rate"]
    info["post_reversal_score"] = score_post
    info["post_total_clamped"] = clamp_post

    if score_post > REVERSAL_FILTER or clamp_post > CLAMP_DROP:
        info["reason"] = (
            f"post-clamp score {score_post:.3f} > {REVERSAL_FILTER}"
            f" or clamp {clamp_post} > {CLAMP_DROP} — still not clean"
        )
        return "DROP", info, None
    return "CLAMPED", info, {"clamped_state10": clamped}


# ─── HDF5 writers ────────────────────────────────────────────────────────────

def _state10_to_quat7(clamped: np.ndarray) -> np.ndarray:
    """(N, 10) -> (N, 7) [x,y,z, qx,qy,qz,qw], matching state/tracker/right layout."""
    R_mat = _rotation_6d_to_matrix_batch(clamped[:, 3:9])
    quats_xyzw = Rotation.from_matrix(R_mat).as_quat()
    return np.hstack([clamped[:, :3], quats_xyzw])


def _overwrite_dataset(dst: h5py.File, key: str, data: np.ndarray) -> None:
    """Overwrite ``dst[key]`` with ``data``; recreate dataset if shape differs."""
    if key not in dst:
        dst.create_dataset(key, data=data)
        return
    if dst[key].shape == data.shape:
        dst[key][...] = data
    else:
        del dst[key]
        dst.create_dataset(key, data=data)


def write_smoothed_hdf5(src_path: str, dst_path: str, clamped: np.ndarray) -> None:
    """Deep-copy src → dst, overwriting state/tracker/right_rot6d (+ /right if present)."""
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    rot6d_data = np.hstack([clamped[:, :3], clamped[:, 3:9]]).astype(np.float64)
    quat7_data = _state10_to_quat7(clamped).astype(np.float64)
    with h5py.File(src_path, "r") as src, h5py.File(dst_path, "w") as dst:
        for key in src.keys():
            src.copy(key, dst)
        _overwrite_dataset(dst, "state/tracker/right_rot6d", rot6d_data)
        if "state/tracker/right" in dst:
            _overwrite_dataset(dst, "state/tracker/right", quat7_data)


def copy_unchanged(src_path: str, dst_path: str) -> None:
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    shutil.copy2(src_path, dst_path)


# ─── Formatting / scan ───────────────────────────────────────────────────────

_VERDICT_COLOR = {
    "DROP":    "\033[91m",   # red
    "CLAMPED": "\033[94m",   # blue
    "COPY":    "\033[92m",   # green
    "SKIP":    "\033[90m",   # grey
}
_RESET = "\033[0m"


def _fmt_line(verdict: str, info: dict) -> str:
    color = _VERDICT_COLOR.get(verdict, "")
    if verdict == "SKIP":
        return f"    · {color}SKIP{_RESET} {info.get('reason', '')}"
    if verdict == "DROP":
        post = ""
        if "post_reversal_score" in info:
            post = (f" post_score={info['post_reversal_score']:.3f}"
                    f" post_clamp={info['post_total_clamped']}")
        return (
            f"    · {color}DROP{_RESET} "
            f"frames={info.get('n_frames','?')} "
            f"score={info.get('reversal_score', float('nan')):.3f} "
            f"clamp={info.get('total_clamped','?')}{post} "
            f"reason={info.get('reason','')}"
        )
    extras = ""
    if verdict == "CLAMPED":
        extras = (f" applied={info['clamp_applied']}"
                  f" post_score={info['post_reversal_score']:.3f}"
                  f" post_clamp={info['post_total_clamped']}")
    return (
        f"    · {color}{verdict}{_RESET} "
        f"frames={info['n_frames']} "
        f"score={info['reversal_score']:.3f} "
        f"clamp={info['total_clamped']}{extras}"
    )


def scan(data_dir: Path, dst_dir: Path):
    files = sorted(glob.glob(str(data_dir / "**" / "collection_*.hdf5"),
                             recursive=True))
    drop:    list[tuple[str, dict]] = []
    clamped: list[tuple[str, dict]] = []
    copied:  list[tuple[str, dict]] = []
    if not files:
        print(f"未找到 collection_*.hdf5 文件: {data_dir}")
        return files, drop, clamped, copied

    detector = TrajectoryDetector(DetectionConfig())
    dst_dir.mkdir(parents=True, exist_ok=True)
    print(f"扫描 {len(files)} 个文件 (源: {data_dir}, 输出: {dst_dir}) ...")

    for i, p in enumerate(files, 1):
        rel = os.path.relpath(p, data_dir)
        dst_path = str(dst_dir / rel)
        try:
            with h5py.File(p, "r") as f:
                verdict, info, payload = check_and_clamp(f, detector)
        except Exception as e:
            verdict, info, payload = "SKIP", {"reason": f"open error: {e!r}"}, None
        print(f"[{i}/{len(files)}] {verdict:<8} {rel}")
        print(_fmt_line(verdict, info))

        try:
            if verdict == "DROP":
                drop.append((p, info))
            elif verdict == "COPY":
                copy_unchanged(p, dst_path)
                copied.append((p, info))
            elif verdict == "CLAMPED":
                write_smoothed_hdf5(p, dst_path, payload["clamped_state10"])
                clamped.append((p, info))
            # SKIP: do nothing
        except Exception as e:
            print(f"    · 写入失败: {e!r}")
            drop.append((p, {**info, "reason": f"write error: {e!r}"}))

    return files, drop, clamped, copied


# ─── Log ─────────────────────────────────────────────────────────────────────

def write_quality_log(
    drop: list[tuple[str, dict]],
    clamped: list[tuple[str, dict]],
    data_dir: Path,
    dst_dir: Path,
    log_path: Path = QUALITY_LOG_PATH,
) -> None:
    if not drop and not clamped:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(log_path, "a") as fh:
        fh.write(f"# {ts} scan: {data_dir} -> {dst_dir}\n")
        fh.write(
            f"# thresholds: REVERSAL_DROP={REVERSAL_DROP} "
            f"REVERSAL_FILTER={REVERSAL_FILTER} CLAMP_DROP={CLAMP_DROP} "
            f"POS_SPIKE={POS_SPIKE_THRESH} ROT_SPIKE={ROT_SPIKE_THRESH} "
            f"ACCEL={ACCEL_THRESHOLD} ROT_MUTATION={ROT_MUTATION_THRESHOLD}\n"
        )
        for path, info in drop:
            post = ""
            if "post_reversal_score" in info:
                post = (f"\tpost_score={info['post_reversal_score']:.4f}"
                        f"\tpost_clamp={info['post_total_clamped']}")
            fh.write(
                f"DROP\t{path}\tn={info.get('n_frames','?')}"
                f"\tscore={info.get('reversal_score', float('nan')):.4f}"
                f"\tclamp={info.get('total_clamped','?')}"
                f"{post}"
                f"\treason={info.get('reason','')}\n"
            )
        for path, info in clamped:
            fh.write(
                f"CLAMPED\t{path}\tn={info['n_frames']}"
                f"\tscore={info['reversal_score']:.4f}"
                f"\tclamp={info['total_clamped']}"
                f"\tapplied={info['clamp_applied']}"
                f"\tpost_score={info['post_reversal_score']:.4f}"
                f"\tpost_clamp={info['post_total_clamped']}\n"
            )
        fh.write("\n")
    print(
        f"轨迹质量结果已追加到: {log_path} "
        f"(DROP={len(drop)}, CLAMPED={len(clamped)})"
    )


# ─── DROP source-file action prompt (unchanged behavior) ─────────────────────

def prompt_action(drop: list[tuple[str, dict]], data_dir: Path) -> None:
    if not drop:
        print("\n没有 DROP 文件 — 无需操作。")
        return

    print(f"\n发现 {len(drop)} 个 DROP 文件 (轨迹质量严重不合格):")
    for p, _ in drop:
        print(f"  - {os.path.relpath(p, data_dir)}")

    print("\n请选择操作:")
    print("  1) 记录 DROP 源文件路径到文本文件")
    print("  2) 删除 DROP 源文件")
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


# ─── CLI ─────────────────────────────────────────────────────────────────────

def _process_one(data_dir: Path, dst_dir: Path, non_interactive: bool) -> tuple[int, int]:
    """Run scan + log + prompt for a single data-dir. Returns (total, DROP)."""
    files, drop, clamped, copied = scan(data_dir, dst_dir)
    total = len(files)
    print(f"\n汇总 ({data_dir.name}): TOTAL={total}  "
          f"DROP={len(drop)}  CLAMPED={len(clamped)}  COPIED={len(copied)}")
    write_quality_log(drop, clamped, data_dir, dst_dir)
    if not non_interactive:
        prompt_action(drop, data_dir)
    return total, len(drop)


def main():
    parser = argparse.ArgumentParser(
        description="离线扫描 collection_*.hdf5 的右臂 tracker 轨迹质量；"
                    "对 jumping points 做 clamp 平滑；clamp 后仍不洁净的文件标为 DROP。"
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--data-dir",
        type=Path,
        help="单个数据目录 (直接包含 collection_*.hdf5，或其子目录中包含)",
    )
    src_group.add_argument(
        "--root-dir",
        type=Path,
        help="父目录，每个一级子目录作为独立的 data-dir 处理 "
             "(各自产生 <子目录>_smoothed)",
    )
    parser.add_argument(
        "--dst-dir",
        type=Path,
        default=None,
        help="平滑后 HDF5 输出目录 (默认: 同级 <data-dir>_smoothed)。"
             "仅在 --data-dir 模式下生效。",
    )
    parser.add_argument(
        "--dst-root-dir",
        type=Path,
        default=None,
        help="root-dir 模式下的输出父目录，每个子目录在其下输出为同名子目录 "
             "(默认: 每个子目录同级生成 <子目录>_smoothed)。仅在 --root-dir 模式下生效。",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="只扫描并写入，不进入 DROP 源文件删除菜单",
    )
    args = parser.parse_args()

    if args.data_dir is not None:
        if not args.data_dir.is_dir():
            print(f"目录不存在: {args.data_dir}", file=sys.stderr)
            sys.exit(1)
        if args.dst_root_dir is not None:
            print("--dst-root-dir 在 --data-dir 模式下被忽略。", file=sys.stderr)
        dst_dir = args.dst_dir or args.data_dir.with_name(
            args.data_dir.name + "_smoothed"
        )
        _process_one(args.data_dir, dst_dir, args.non_interactive)
        return

    # --root-dir mode
    if not args.root_dir.is_dir():
        print(f"目录不存在: {args.root_dir}", file=sys.stderr)
        sys.exit(1)
    if args.dst_dir is not None:
        print("--dst-dir 在 --root-dir 模式下被忽略 "
              "(使用 --dst-root-dir 或默认 <子目录>_smoothed)。", file=sys.stderr)

    sub_dirs = sorted(p for p in args.root_dir.iterdir()
                      if p.is_dir() and not p.name.endswith("_smoothed"))
    if not sub_dirs:
        print(f"{args.root_dir} 下没有可处理的子目录。", file=sys.stderr)
        sys.exit(1)

    if args.dst_root_dir is not None:
        args.dst_root_dir.mkdir(parents=True, exist_ok=True)
        print(f"父目录: {args.root_dir} -> {args.dst_root_dir} "
              f"— 共 {len(sub_dirs)} 个子目录")
    else:
        print(f"父目录: {args.root_dir} — 共 {len(sub_dirs)} 个子目录")

    total_files = 0
    total_drop = 0
    for i, sub in enumerate(sub_dirs, 1):
        print(f"\n===== [{i}/{len(sub_dirs)}] {sub.name} =====")
        if args.dst_root_dir is not None:
            dst = args.dst_root_dir / sub.name
        else:
            dst = sub.with_name(sub.name + "_smoothed")
        n_files, n_drop = _process_one(sub, dst, args.non_interactive)
        total_files += n_files
        total_drop += n_drop
    print(f"\n全部完成: 共 {len(sub_dirs)} 个子目录, "
          f"累计 TOTAL={total_files}, DROP={total_drop}")


if __name__ == "__main__":
    main()
