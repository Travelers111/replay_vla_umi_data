#!/usr/bin/env python3
"""Scan collection_*.hdf5 files for structural corruption and let the user
record or delete the bad ones.

Implements the structural checks documented in
`Docs/Data_Integrity_And_Force_Check.md`:
  - REQUIRED_DATASETS must exist
  - SHAPE_PAIRS (timestamp / data length) must match on axis 0
  - TIMESTAMP_KEYS must be strictly non-decreasing

A file fails the integrity check if ANY of the above fail. Missing optional
groups are reported as warnings only (do not mark a file as corrupted).

A separate gravity-compensation residual check applies the same formula as
``FtumiMotorDataLoader.get_wrench`` (see ``utils/utils.py``) and flags files
where the low-percentile residual force magnitude exceeds a threshold —
indicating the ``calib/wrench/*`` parameters do not actually zero out
gravity. The ``tracker2wrench_pose`` extrinsic is not stored in the HDF5;
it defaults to identity (i.e. the wrench sensor frame is assumed to coincide
with the tracker frame) and can be overridden via ``--tracker2wrench-pose``.
Bad files are appended to ``logs/gravity-compensation-log``.
"""

import argparse
import datetime as _dt
import glob
import os
import sys
from pathlib import Path

import h5py
import numpy as np

GRAVITY_LOG_PATH = Path(__file__).parent / "logs" / "gravity-compensation-log"
DEFAULT_GRAVITY_PERCENTILE = 5.0
DEFAULT_GRAVITY_FORCE_THRESHOLD = 0.12  # 1.2 N. could over 20%  for 1 N
GRAVITY_REQUIRED_KEYS = [
    "calib/wrench/m",
    "calib/wrench/c",
    "calib/wrench/f0",
    "calib/wrench/t0",
    "state/wrench/raw",
    "observations/timestamps/wrench",
    "state/tracker/right_rot6d",
    "observations/timestamps/tracker_right",
]


REQUIRED_DATASETS = [
    "observations/timestamps/cam_high",
    "observations/images/cam_high",
    "observations/images/cam_high_depth",
    "observations/timestamps/tracker_right",
    "state/tracker/right",
    "state/tracker/right_rot6d",
]

OPTIONAL_DATASET_GROUPS = {
    "wrench": ["observations/timestamps/wrench", "state/wrench/raw"],
    "wrench_calib": [
        "calib/wrench/m",
        "calib/wrench/c",
        "calib/wrench/f0",
        "calib/wrench/t0",
    ],
    "gripper": [
        "observations/timestamps/gripper",
        "state/gripper/cur_width",
        "state/gripper/cmd_width",
        "state/gripper/tau",
        "state/gripper/alpha",
    ],
    "cam_fisheye": [
        "observations/timestamps/cam_fisheye",
        "observations/images/cam_fisheye",
    ],
    "cam_xense_left": [
        "observations/timestamps/cam_xense_left",
        "observations/images/cam_xense_left",
    ],
    "cam_xense_right": [
        "observations/timestamps/cam_xense_right",
        "observations/images/cam_xense_right",
    ],
}

# (timestamp_dataset, data_dataset) — both must share length on axis 0.
SHAPE_PAIRS = [
    ("observations/timestamps/cam_high", "observations/images/cam_high"),
    ("observations/timestamps/cam_high", "observations/images/cam_high_depth"),
    ("observations/timestamps/cam_fisheye", "observations/images/cam_fisheye"),
    ("observations/timestamps/cam_xense_left", "observations/images/cam_xense_left"),
    ("observations/timestamps/cam_xense_right", "observations/images/cam_xense_right"),
    ("observations/timestamps/tracker_right", "state/tracker/right"),
    ("observations/timestamps/tracker_right", "state/tracker/right_rot6d"),
    ("observations/timestamps/wrench", "state/wrench/raw"),
    ("observations/timestamps/gripper", "state/gripper/cur_width"),
    ("observations/timestamps/gripper", "state/gripper/cmd_width"),
    ("observations/timestamps/gripper", "state/gripper/tau"),
    ("observations/timestamps/gripper", "state/gripper/alpha"),
]

TIMESTAMP_KEYS = [
    "observations/timestamps/cam_high",
    "observations/timestamps/cam_fisheye",
    "observations/timestamps/cam_xense_left",
    "observations/timestamps/cam_xense_right",
    "observations/timestamps/tracker_right",
    "observations/timestamps/wrench",
    "observations/timestamps/gripper",
]


def _ds_len(f: h5py.File, key: str) -> int:
    return int(f[key].shape[0])


def _rotation_6d_to_matrix_batch(rot6d: np.ndarray) -> np.ndarray:
    """Vectorized version of utils.transform_3d.rotation_6d_to_matrix.

    Args: rot6d shape (N, 6) — first two rows of each rotation matrix.
    Returns: rotation matrices shape (N, 3, 3).
    """
    row1 = rot6d[:, :3].astype(np.float64)
    row2 = rot6d[:, 3:6].astype(np.float64)
    row1 = row1 / (np.linalg.norm(row1, axis=1, keepdims=True) + 1e-8)
    row2 = row2 - np.sum(row1 * row2, axis=1, keepdims=True) * row1
    row2 = row2 / (np.linalg.norm(row2, axis=1, keepdims=True) + 1e-8)
    row3 = np.cross(row1, row2)
    return np.stack([row1, row2, row3], axis=1)


def _nearest_indices(source_ts: np.ndarray, target_ts: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(source_ts, target_ts)
    idx = np.clip(idx, 0, len(source_ts) - 1)
    prev = np.clip(idx - 1, 0, len(source_ts) - 1)
    use_prev = np.abs(source_ts[prev] - target_ts) <= np.abs(source_ts[idx] - target_ts)
    return np.where(use_prev, prev, idx)


def check_gravity_compensation(
    f: h5py.File,
    tracker2wrench_pose: np.ndarray,
    percentile: float = DEFAULT_GRAVITY_PERCENTILE,
    force_threshold: float = DEFAULT_GRAVITY_FORCE_THRESHOLD,
) -> tuple[bool, dict]:
    """Apply the gravity-compensation formula and check the residual force.

    Mirrors ``FtumiMotorDataLoader.get_wrench`` with ``wrench_type='calib'``.
    The wrench sensor frame is taken to be ``R_tracker @ R_t2w`` (identity by
    default). A file is flagged bad when the ``percentile``-percentile of
    compensated |force| exceeds ``force_threshold`` — meaning even the
    quietest moments retain a large residual, so calibration did not remove
    gravity.

    Returns ``(is_bad, info)``. ``info`` always includes ``skipped`` and,
    when not skipped, residual statistics.
    """
    info: dict = {"skipped": False}
    missing = [k for k in GRAVITY_REQUIRED_KEYS if k not in f]
    if missing:
        info.update(skipped=True, reason="missing: " + ", ".join(missing))
        return False, info

    try:
        m = float(f["calib/wrench/m"][()])
        c = np.asarray(f["calib/wrench/c"][:], dtype=np.float64).ravel()
        f0 = np.asarray(f["calib/wrench/f0"][:], dtype=np.float64).ravel()
        t0 = np.asarray(f["calib/wrench/t0"][:], dtype=np.float64).ravel()
        raw_w = np.asarray(f["state/wrench/raw"][:], dtype=np.float64)
        pose9 = np.asarray(f["state/tracker/right_rot6d"][:], dtype=np.float64)
        wrench_ts = np.asarray(f["observations/timestamps/wrench"][:]).ravel()
        tracker_ts = np.asarray(f["observations/timestamps/tracker_right"][:]).ravel()
    except Exception as e:
        info.update(skipped=True, reason=f"read error: {e!r}")
        return False, info

    if c.size != 3 or f0.size != 3 or t0.size != 3:
        info.update(skipped=True, reason=f"calib shape: c={c.shape} f0={f0.shape} t0={t0.shape}")
        return False, info
    if raw_w.ndim != 2 or raw_w.shape[1] < 6:
        info.update(skipped=True, reason=f"unexpected wrench shape {raw_w.shape}")
        return False, info
    if pose9.ndim != 2 or pose9.shape[1] < 9:
        info.update(skipped=True, reason=f"unexpected pose shape {pose9.shape}")
        return False, info
    if len(wrench_ts) == 0 or len(tracker_ts) == 0:
        info.update(skipped=True, reason="empty timestamps")
        return False, info

    n = min(len(wrench_ts), raw_w.shape[0])
    nn = _nearest_indices(tracker_ts, wrench_ts[:n])
    nn = np.clip(nn, 0, pose9.shape[0] - 1)

    R_tracker = _rotation_6d_to_matrix_batch(pose9[nn, 3:9])
    R_t2w = np.asarray(tracker2wrench_pose, dtype=np.float64)[:3, :3]
    R_sensor = R_tracker @ R_t2w

    g_world = np.array([0.0, 0.0, -9.8])
    g_sensor = np.einsum("nij,j->ni", np.transpose(R_sensor, (0, 2, 1)), g_world) * m
    f_tare = f0[None, :] + g_sensor
    t_tare = t0[None, :] + np.cross(c[None, :], g_sensor)

    raw_f = raw_w[:n, :3]
    raw_t = raw_w[:n, 3:6]
    comp_f = (raw_f * 10.0 - f_tare) * 0.1
    comp_t = (raw_t * 10.0 - t_tare) * 0.1
    f_mag = np.linalg.norm(comp_f, axis=1)
    t_mag = np.linalg.norm(comp_t, axis=1)
    raw_f_mag = np.linalg.norm(raw_f, axis=1)

    p_force = float(np.percentile(f_mag, percentile))
    info.update(
        n_samples=int(n),
        percentile=float(percentile),
        threshold=float(force_threshold),
        p_force=p_force,
        median_force=float(np.median(f_mag)),
        max_force=float(np.max(f_mag)),
        p_torque=float(np.percentile(t_mag, percentile)),
        median_torque=float(np.median(t_mag)),
        raw_p_force=float(np.percentile(raw_f_mag, percentile)),
    )
    return p_force > force_threshold, info


def check_file(path: str) -> tuple[bool, list[str], list[str]]:
    """Return (is_corrupted, fatal_reasons, warnings)."""
    fatal: list[str] = []
    warnings: list[str] = []

    try:
        f = h5py.File(path, "r")
    except Exception as e:
        return True, [f"无法打开文件: {e!r}"], []

    with f:
        try:
            for key in REQUIRED_DATASETS:
                if key not in f:
                    fatal.append(f"缺少必需数据: {key}")

            for group, members in OPTIONAL_DATASET_GROUPS.items():
                present = [m for m in members if m in f]
                if 0 < len(present) < len(members):
                    warnings.append(
                        f"缺少可选数据组 {group}: {len(present)}/{len(members)}"
                    )

            for ts_key, data_key in SHAPE_PAIRS:
                if ts_key not in f or data_key not in f:
                    continue
                try:
                    n_ts = _ds_len(f, ts_key)
                    n_data = _ds_len(f, data_key)
                except Exception as e:
                    fatal.append(f"读取 shape 失败 ({ts_key}, {data_key}): {e!r}")
                    continue
                if n_ts != n_data:
                    fatal.append(f"长度不一致: {ts_key}={n_ts}, {data_key}={n_data}")

            for ts_key in TIMESTAMP_KEYS:
                if ts_key not in f:
                    continue
                try:
                    ts = np.asarray(f[ts_key][:]).ravel()
                except Exception as e:
                    fatal.append(f"读取时间戳失败 {ts_key}: {e!r}")
                    continue
                if ts.size < 2:
                    warnings.append(f"时间戳过少: {ts_key} (n={ts.size})")
                    continue
                diff = np.diff(ts)
                bad = np.where(diff < 0)[0]
                if bad.size > 0:
                    i = int(bad[0])
                    fatal.append(
                        f"时间戳倒退: {ts_key} idx {i}->{i+1}: {ts[i]} -> {ts[i+1]}"
                    )
        except (RuntimeError, OSError) as e:
            fatal.append(f"HDF5 文件元数据损坏: {e!r}")

    return (len(fatal) > 0), fatal, warnings


def scan(
    data_dir: Path,
    tracker2wrench_pose: np.ndarray,
    gravity_percentile: float,
    gravity_threshold: float,
) -> tuple[list[str], list[str], dict[str, list[str]], list[tuple[str, dict]]]:
    files = sorted(glob.glob(str(data_dir / "**" / "collection_*.hdf5"), recursive=True))
    corrupted: list[str] = []
    warnings_map: dict[str, list[str]] = {}
    bad_gravity: list[tuple[str, dict]] = []
    if not files:
        print(f"未找到 collection_*.hdf5 文件: {data_dir}")
        return files, corrupted, warnings_map, bad_gravity

    print(f"扫描 {len(files)} 个文件 (目录: {data_dir}) ...")
    for i, p in enumerate(files, 1):
        rel = os.path.relpath(p, data_dir)
        is_bad, fatal, warns = check_file(p)
        if is_bad:
            corrupted.append(p)
            print(f"[{i}/{len(files)}] FAIL  {rel}")
            for r in fatal:
                print(f"    ✗ {r}")
            for w in warns:
                print(f"    ! {w}")
        else:
            tag = "WARN" if warns else "OK  "
            print(f"[{i}/{len(files)}] {tag}  {rel}")
            for w in warns:
                print(f"    ! {w}")
        if warns:
            warnings_map[p] = warns

        if not is_bad:
            try:
                with h5py.File(p, "r") as gf:
                    grav_bad, grav_info = check_gravity_compensation(
                        gf,
                        tracker2wrench_pose=tracker2wrench_pose,
                        percentile=gravity_percentile,
                        force_threshold=gravity_threshold,
                    )
            except Exception as e:
                grav_bad, grav_info = False, {"skipped": True, "reason": f"open error: {e!r}"}
            if grav_info.get("skipped"):
                print(f"    · 重力补偿检查跳过: {grav_info.get('reason', '')}")
            elif grav_bad:
                bad_gravity.append((p, grav_info))
                print(
                    f"    ✗ 重力补偿残差过大: p{grav_info['percentile']:.0f}|f|="
                    f"{grav_info['p_force']:.3f} > {grav_info['threshold']:.3f}"
                    f" (median={grav_info['median_force']:.3f}, raw p{grav_info['percentile']:.0f}|f|"
                    f"={grav_info['raw_p_force']:.3f})"
                )
            else:
                print(
                    f"    · 重力补偿 OK: p{grav_info['percentile']:.0f}|f|="
                    f"{grav_info['p_force']:.3f} (median={grav_info['median_force']:.3f})"
                )
    return files, corrupted, warnings_map, bad_gravity


def write_gravity_log(
    bad_gravity: list[tuple[str, dict]],
    data_dir: Path,
    tracker2wrench_pose: np.ndarray,
    log_path: Path = GRAVITY_LOG_PATH,
) -> None:
    if not bad_gravity:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    is_identity = np.allclose(tracker2wrench_pose, np.eye(4))
    with open(log_path, "a") as fh:
        fh.write(f"# {ts} scan: {data_dir}\n")
        fh.write(
            f"# tracker2wrench_pose={'identity' if is_identity else 'custom (4x4)'}\n"
        )
        for path, info in bad_gravity:
            fh.write(
                f"{path}\tn={info['n_samples']}"
                f"\tp{info['percentile']:.0f}|f|={info['p_force']:.4f}"
                f"\tthreshold={info['threshold']:.4f}"
                f"\tmedian|f|={info['median_force']:.4f}"
                f"\tmax|f|={info['max_force']:.4f}"
                f"\traw_p{info['percentile']:.0f}|f|={info['raw_p_force']:.4f}"
                f"\tp{info['percentile']:.0f}|t|={info['p_torque']:.4f}\n"
            )
        fh.write("\n")
    print(f"重力补偿不良文件已追加到: {log_path} (共 {len(bad_gravity)} 条)")


def prompt_action(corrupted: list[str], data_dir: Path) -> None:
    if not corrupted:
        print("\n没有损坏文件 — 无需操作。")
        return

    print(f"\n发现 {len(corrupted)} 个损坏文件:")
    for p in corrupted:
        print(f"  - {os.path.relpath(p, data_dir)}")

    print("\n请选择操作:")
    print("  1) 记录损坏文件路径到文本文件")
    print("  2) 删除损坏文件")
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
            default = data_dir / "corrupted_files.txt"
            try:
                out = input(f"输出路径 [{default}]: ").strip()
            except EOFError:
                out = ""
            out_path = Path(out) if out else default
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w") as fh:
                for p in corrupted:
                    fh.write(p + "\n")
            print(f"已写入 {len(corrupted)} 条路径到: {out_path}")
            return

        if choice == "2":
            try:
                confirm = input(
                    f"确认删除 {len(corrupted)} 个文件? 输入 'DELETE' 确认: "
                ).strip()
            except EOFError:
                confirm = ""
            if confirm != "DELETE":
                print("未确认 — 取消删除。")
                continue
            removed = 0
            for p in corrupted:
                try:
                    os.remove(p)
                    removed += 1
                    print(f"  已删除 {os.path.relpath(p, data_dir)}")
                except OSError as e:
                    print(f"  删除失败 {p}: {e!r}")
            print(f"共删除 {removed}/{len(corrupted)} 个文件。")
            return

        print("无效选择，请输入 1、2 或 q。")


def _load_tracker2wrench_pose(path: Path | None) -> np.ndarray:
    if path is None:
        return np.eye(4)
    arr = np.load(path)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"--tracker2wrench-pose must be a 4x4 matrix, got {arr.shape}")
    return arr


def main():
    parser = argparse.ArgumentParser(description="检查 collection_*.hdf5 数据完整性")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="只扫描并打印结果，不进入交互菜单 (用于 CI / 日志)",
    )
    parser.add_argument(
        "--tracker2wrench-pose",
        type=Path,
        default=None,
        help="可选，4x4 SE(3) .npy 文件，从 tracker_right 坐标系变换到 wrench 传感器坐标系。默认 identity。",
    )
    parser.add_argument(
        "--gravity-percentile",
        type=float,
        default=DEFAULT_GRAVITY_PERCENTILE,
        help=f"重力补偿残差检查使用的低分位百分比 (默认 {DEFAULT_GRAVITY_PERCENTILE})",
    )
    parser.add_argument(
        "--gravity-threshold",
        type=float,
        default=DEFAULT_GRAVITY_FORCE_THRESHOLD,
        help=(
            "重力补偿后 |f| 的低分位阈值 (与 state/wrench/raw 同单位)，"
            f"超过则记录到 {GRAVITY_LOG_PATH.name}。默认 {DEFAULT_GRAVITY_FORCE_THRESHOLD}"
        ),
    )
    args = parser.parse_args()

    if not args.data_dir.is_dir():
        print(f"目录不存在: {args.data_dir}", file=sys.stderr)
        sys.exit(1)

    try:
        tracker2wrench_pose = _load_tracker2wrench_pose(args.tracker2wrench_pose)
    except Exception as e:
        print(f"加载 --tracker2wrench-pose 失败: {e!r}", file=sys.stderr)
        sys.exit(1)

    files, corrupted, _, bad_gravity = scan(
        args.data_dir,
        tracker2wrench_pose=tracker2wrench_pose,
        gravity_percentile=args.gravity_percentile,
        gravity_threshold=args.gravity_threshold,
    )

    print(
        f"\n汇总: 共 {len(files)} 个文件,损坏 {len(corrupted)} 个,"
        f"重力补偿不良 {len(bad_gravity)} 个。"
    )
    write_gravity_log(bad_gravity, args.data_dir, tracker2wrench_pose)

    if args.non_interactive:
        sys.exit(2 if corrupted else 0)

    prompt_action(corrupted, args.data_dir)


if __name__ == "__main__":
    main()
