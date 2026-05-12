"""Local trajectory anomaly detector.

This is a trimmed copy of ``TrajectoryDetector`` from
``easy_devices/algos/umi_filter/trajectory_clean_pipeline.py``. Only the
parts needed to compute the metrics consumed by ``filter_quality.py``
(``reversal_rate``, ``position_spike_residual``, ``rotation_spike_residual_rad``)
are kept — the full repair pipeline lives in the upstream file.

Inputs to ``TrajectoryDetector.analyze``:
    timestamps:        (N,)       seconds
    positions:         (N, 3)     metres
    quaternions_xyzw:  (N, 4)     [x, y, z, w]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as R, Slerp


# =============================================================================
# Helpers
# =============================================================================

def compute_fft_energy(signal: np.ndarray, dt: float, human_freq: float = 5.0):
    n = len(signal)
    signal = signal - np.mean(signal)
    fft = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n, d=dt)
    power = np.abs(fft) ** 2
    total_energy = np.sum(power)
    nyquist_freq = 1.0 / (2.0 * dt)
    high_freq_threshold = 0.3 * nyquist_freq
    high_freq_mask = freqs > high_freq_threshold
    high_freq_energy = np.sum(power[high_freq_mask])
    high_freq_ratio = high_freq_energy / (total_energy + 1e-10)
    return freqs, power, high_freq_ratio, total_energy


def ensure_odd_window(window: int, minimum: int = 3) -> int:
    window = max(window, minimum)
    if window % 2 == 0:
        window += 1
    return window


def quaternion_normalize(quat_xyzw: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    quat_xyzw = np.asarray(quat_xyzw, dtype=float)
    norm = np.linalg.norm(quat_xyzw, axis=-1, keepdims=True)
    norm = np.clip(norm, eps, None)
    return quat_xyzw / norm


def quaternion_norm(quat_xyzw: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(quat_xyzw, dtype=float), axis=-1)


def positions_are_finite(positions: np.ndarray) -> np.ndarray:
    return np.all(np.isfinite(np.asarray(positions, dtype=float)), axis=-1)


def quaternions_are_finite(quat_xyzw: np.ndarray) -> np.ndarray:
    return np.all(np.isfinite(np.asarray(quat_xyzw, dtype=float)), axis=-1)


def timestamps_are_finite(timestamps: np.ndarray) -> np.ndarray:
    return np.isfinite(np.asarray(timestamps, dtype=float))


def robust_mad(x: np.ndarray, eps: float = 1e-12) -> float:
    x = np.asarray(x, dtype=float)
    finite = np.isfinite(x)
    if finite.sum() == 0:
        return eps
    x = x[finite]
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return max(1.4826 * mad, eps)


def robust_zscore(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    z = np.zeros_like(x, dtype=float)
    finite = np.isfinite(x)
    if finite.sum() == 0:
        z[:] = np.inf
        return z
    med = np.median(x[finite])
    scale = robust_mad(x[finite], eps=eps)
    z[finite] = np.abs(x[finite] - med) / scale
    z[~finite] = np.inf
    return z


def contiguous_segments(mask: np.ndarray) -> List[Tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    n = len(mask)
    segments: List[Tuple[int, int]] = []
    in_seg = False
    start = 0
    for i in range(n):
        if mask[i] and not in_seg:
            start = i
            in_seg = True
        if in_seg and (i == n - 1 or not mask[i + 1]):
            segments.append((start, i))
            in_seg = False
    return segments


def merge_close_segments(segments: List[Tuple[int, int]], max_gap: int) -> List[Tuple[int, int]]:
    if not segments:
        return []
    merged = [segments[0]]
    for s, e in segments[1:]:
        ps, pe = merged[-1]
        if s - pe - 1 <= max_gap:
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def rotation_angle_between_mats(R1: np.ndarray, R2: np.ndarray) -> float:
    r_rel = R.from_matrix(R1.T @ R2)
    return float(np.linalg.norm(r_rel.as_rotvec()))


def slerp_between_two_quaternions(
    t_query: np.ndarray,
    t0: float,
    q0_xyzw: np.ndarray,
    t1: float,
    q1_xyzw: np.ndarray,
) -> np.ndarray:
    q0 = quaternion_normalize(np.asarray(q0_xyzw).reshape(1, 4))[0]
    q1 = quaternion_normalize(np.asarray(q1_xyzw).reshape(1, 4))[0]
    key_times = np.array([t0, t1], dtype=float)
    key_rots = R.from_quat(np.stack([q0, q1], axis=0))
    slerp = Slerp(key_times, key_rots)
    return slerp(np.asarray(t_query, dtype=float)).as_quat()


# =============================================================================
# Config / Result
# =============================================================================

@dataclass
class DetectionConfig:
    max_gap_factor: float = 2.5

    repeated_position_tol: float = 1e-10
    repeated_rotation_deg_tol: float = 1e-6

    position_savgol_window: int = 11
    position_savgol_polyorder: int = 2
    hf_window: int = 31

    rotation_residual_half_window: int = 2

    velocity_z_thresh: float = 5.0
    acceleration_z_thresh: float = 5.0
    jerk_z_thresh: float = 5.0
    angular_velocity_z_thresh: float = 5.0
    angular_acceleration_z_thresh: float = 5.0
    position_residual_z_thresh: float = 5.0
    rotation_residual_z_thresh: float = 5.0
    position_spike_z_thresh: float = 5.0
    rotation_spike_z_thresh: float = 5.0
    hf_energy_z_thresh: float = 5.0

    enable_hard_thresholds: bool = True
    max_translation_per_frame: float = 0.05
    max_rotation_deg_per_frame: float = 20.0

    merge_gap_for_jump: int = 2
    merge_gap_for_jitter: int = 2


@dataclass
class DetectionResult:
    timestamps: np.ndarray
    positions: np.ndarray
    quaternions_xyzw: np.ndarray
    rotations: np.ndarray

    invalid_mask: np.ndarray
    gap_mask: np.ndarray
    repeated_mask: np.ndarray

    position_spike_mask: np.ndarray
    rotation_spike_mask: np.ndarray
    position_jump_mask: np.ndarray
    rotation_jump_mask: np.ndarray
    position_jitter_mask: np.ndarray
    rotation_jitter_mask: np.ndarray

    metrics: Dict[str, np.ndarray]


# =============================================================================
# Detector
# =============================================================================

class TrajectoryDetector:
    """Detector for local trajectory quality issues."""

    def __init__(self, config: Optional[DetectionConfig] = None):
        self.cfg = config if config is not None else DetectionConfig()

    def analyze(
        self,
        timestamps: np.ndarray,
        positions: np.ndarray,
        quaternions_xyzw: np.ndarray,
    ) -> DetectionResult:
        t = np.asarray(timestamps, dtype=float).reshape(-1)
        p = np.asarray(positions, dtype=float).reshape(-1, 3)
        q_raw = np.asarray(quaternions_xyzw, dtype=float).reshape(-1, 4)

        if not (len(t) == len(p) == len(q_raw)):
            raise ValueError("timestamps, positions, quaternions must have same length")

        n = len(t)

        # Basic validity ------------------------------------------------------
        finite_t = timestamps_are_finite(t)
        finite_p = positions_are_finite(p)
        finite_q = quaternions_are_finite(q_raw)
        q_norm = quaternion_norm(q_raw)
        bad_q_norm = ~np.isfinite(q_norm) | (q_norm < 1e-8)

        invalid_mask = ~(finite_t & finite_p & finite_q) | bad_q_norm

        q = q_raw.copy()
        valid_q_idx = np.where(finite_q & ~bad_q_norm)[0]
        if len(valid_q_idx) > 0:
            q[valid_q_idx] = quaternion_normalize(q[valid_q_idx])
        else:
            q[:] = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)

        rotations = np.zeros((n, 3, 3), dtype=float)
        valid_rot_idx = np.where(~invalid_mask)[0]
        if len(valid_rot_idx) > 0:
            rotations[valid_rot_idx] = R.from_quat(q[valid_rot_idx]).as_matrix()

        # Timestamps / gap ----------------------------------------------------
        dt = np.full(n, np.nan, dtype=float)
        if n >= 2:
            dt[1:] = np.diff(t)

        timestamp_non_increasing = np.zeros(n, dtype=bool)
        if n >= 2:
            timestamp_non_increasing[1:] = dt[1:] < 0
        invalid_mask |= timestamp_non_increasing
        gap_mask = np.zeros(n, dtype=bool)
        valid_dt = dt[1:][np.isfinite(dt[1:]) & (dt[1:] > 0)]
        if len(valid_dt) > 0:
            dt_med = np.median(valid_dt)
            gap_mask[1:] = dt[1:] > self.cfg.max_gap_factor * dt_med

        # Repeated pose -------------------------------------------------------
        repeated_mask = np.zeros(n, dtype=bool)
        rot_tol_rad = np.deg2rad(self.cfg.repeated_rotation_deg_tol)
        for i in range(1, n):
            if invalid_mask[i] or invalid_mask[i - 1]:
                continue
            dp = np.linalg.norm(p[i] - p[i - 1])
            dang = rotation_angle_between_mats(rotations[i - 1], rotations[i])
            if dp <= self.cfg.repeated_position_tol and dang <= rot_tol_rad:
                repeated_mask[i] = True

        # Translation features ------------------------------------------------
        metrics: Dict[str, np.ndarray] = {}
        metrics["dt"] = dt

        dp_vec = np.zeros((n, 3), dtype=float)
        dp_norm = np.full(n, 0, dtype=float)
        for i in range(1, n):
            if invalid_mask[i] or invalid_mask[i - 1]:
                continue
            dp_vec[i] = p[i] - p[i - 1]
            dp_norm[i] = np.linalg.norm(dp_vec[i])

        # FFT-based local jitter (sliding window)
        high_freq_ratio = np.full(n, np.nan, dtype=float)
        total_energy = np.full(n, np.nan, dtype=float)
        fft_window = 15
        for i in range(n):
            if i < fft_window - 1:
                signal = dp_norm[:i + 1]
                min_window = 5
                if len(signal) < min_window:
                    pad_len = min_window - len(signal)
                    pad_value = signal[-1] if len(signal) > 0 else 0
                    signal = np.concatenate([signal, np.full(pad_len, pad_value)])
            else:
                signal = dp_norm[i - fft_window + 1: i + 1]
            if len(signal) < 3 or np.all(signal == 0):
                continue
            try:
                _, _, hf_ratio, tot_energy = compute_fft_energy(signal, np.mean(dt[1:]))
                high_freq_ratio[i] = hf_ratio
                total_energy[i] = tot_energy
            except Exception:
                continue
        metrics["high_freq_ratio"] = high_freq_ratio
        metrics["fft_total_energy"] = total_energy

        # reversal_rate
        reversal_angle = 90
        reversal_float = np.full(n, 0, dtype=float)
        reversal_rate = 0.0
        if n >= 3:
            vel = np.diff(p, axis=0)
            norms = np.linalg.norm(vel, axis=1)
            vel_unit = vel / (norms[:, None] + 1e-8)
            cos_sim = np.sum(vel_unit[:-1] * vel_unit[1:], axis=1)
            cos_thresh = np.cos(np.radians(reversal_angle))
            reversal = cos_sim < cos_thresh
            both_nonzero = (norms[:-1] > 1e-8) & (norms[1:] > 1e-8)
            if both_nonzero.any():
                reversal_rate = float(reversal[both_nonzero].mean())
            reversal_float[2:] = reversal.astype(float)
        metrics["reversal_float"] = reversal_float
        metrics["reversal_rate"] = reversal_rate

        # Velocity / acceleration / jerk (central differences)
        velocity = np.full(n, np.nan, dtype=float)
        velocity_vec = np.full((n, 3), np.nan, dtype=float)
        for i in range(1, n - 1):
            if invalid_mask[i] or invalid_mask[i - 1] or invalid_mask[i + 1]:
                continue
            dt_central = t[i + 1] - t[i - 1]
            if np.isfinite(dt_central) and dt_central > 0:
                velocity_vec[i] = (p[i + 1] - p[i - 1]) / dt_central
                velocity[i] = np.linalg.norm(velocity_vec[i])
        if n > 1 and not invalid_mask[0] and not invalid_mask[1]:
            dt_fwd = t[1] - t[0]
            if np.isfinite(dt_fwd) and dt_fwd > 0:
                velocity_vec[0] = (p[1] - p[0]) / dt_fwd
                velocity[0] = np.linalg.norm(velocity_vec[0])
        if n > 1 and not invalid_mask[-1] and not invalid_mask[-2]:
            dt_bwd = t[-1] - t[-2]
            if np.isfinite(dt_bwd) and dt_bwd > 0:
                velocity_vec[-1] = (p[-1] - p[-2]) / dt_bwd
                velocity[-1] = np.linalg.norm(velocity_vec[-1])

        acceleration = np.full(n, np.nan, dtype=float)
        acceleration_vec = np.full((n, 3), np.nan, dtype=float)
        for i in range(1, n - 1):
            if not (np.isfinite(velocity_vec[i - 1]).all() and np.isfinite(velocity_vec[i + 1]).all()):
                continue
            dt_central = t[i + 1] - t[i - 1]
            if np.isfinite(dt_central) and dt_central > 0:
                acceleration_vec[i] = (velocity_vec[i + 1] - velocity_vec[i - 1]) / dt_central
                acceleration[i] = np.linalg.norm(acceleration_vec[i])
        if n > 2 and np.isfinite(velocity_vec[0]).all() and np.isfinite(velocity_vec[1]).all():
            dt_fwd = t[1] - t[0]
            if np.isfinite(dt_fwd) and dt_fwd > 0:
                acceleration_vec[0] = (velocity_vec[1] - velocity_vec[0]) / dt_fwd
                acceleration[0] = np.linalg.norm(acceleration_vec[0])
        if n > 2 and np.isfinite(velocity_vec[-1]).all() and np.isfinite(velocity_vec[-2]).all():
            dt_bwd = t[-1] - t[-2]
            if np.isfinite(dt_bwd) and dt_bwd > 0:
                acceleration_vec[-1] = (velocity_vec[-1] - velocity_vec[-2]) / dt_bwd
                acceleration[-1] = np.linalg.norm(acceleration_vec[-1])

        jerk = np.full(n, np.nan, dtype=float)
        jerk_vec = np.full((n, 3), np.nan, dtype=float)
        for i in range(1, n - 1):
            if not (np.isfinite(acceleration_vec[i - 1]).all() and np.isfinite(acceleration_vec[i + 1]).all()):
                continue
            dt_central = t[i + 1] - t[i - 1]
            if np.isfinite(dt_central) and dt_central > 0:
                jerk_vec[i] = (acceleration_vec[i + 1] - acceleration_vec[i - 1]) / dt_central
                jerk[i] = np.linalg.norm(jerk_vec[i])
        if n > 3 and np.isfinite(acceleration_vec[0]).all() and np.isfinite(acceleration_vec[1]).all():
            dt_fwd = t[1] - t[0]
            if np.isfinite(dt_fwd) and dt_fwd > 0:
                jerk_vec[0] = (acceleration_vec[1] - acceleration_vec[0]) / dt_fwd
                jerk[0] = np.linalg.norm(jerk_vec[0])
        if n > 3 and np.isfinite(acceleration_vec[-1]).all() and np.isfinite(acceleration_vec[-2]).all():
            dt_bwd = t[-1] - t[-2]
            if np.isfinite(dt_bwd) and dt_bwd > 0:
                jerk_vec[-1] = (acceleration_vec[-1] - acceleration_vec[-2]) / dt_bwd
                jerk[-1] = np.linalg.norm(jerk_vec[-1])

        metrics["dp_norm"] = dp_norm
        metrics["velocity"] = velocity
        metrics["velocity_vec"] = velocity_vec
        metrics["acceleration"] = acceleration
        metrics["acceleration_vec"] = acceleration_vec
        metrics["jerk"] = jerk
        metrics["jerk_vec"] = jerk_vec
        metrics["dp_x"] = dp_vec[:, 0]
        metrics["dp_y"] = dp_vec[:, 1]
        metrics["dp_z"] = dp_vec[:, 2]

        # Rotation features ---------------------------------------------------
        rotation_angle_rad = np.full(n, np.nan, dtype=float)
        rotation_angle_deg = np.full(n, np.nan, dtype=float)
        angular_velocity_rad = np.full(n, np.nan, dtype=float)
        angular_velocity_deg = np.full(n, np.nan, dtype=float)
        angular_acceleration_rad = np.full(n, np.nan, dtype=float)
        angular_acceleration_deg = np.full(n, np.nan, dtype=float)

        for i in range(1, n):
            if invalid_mask[i] or invalid_mask[i - 1]:
                continue
            ang = rotation_angle_between_mats(rotations[i - 1], rotations[i])
            rotation_angle_rad[i] = ang
            rotation_angle_deg[i] = np.rad2deg(ang)

        for i in range(1, n - 1):
            if invalid_mask[i] or invalid_mask[i - 1] or invalid_mask[i + 1]:
                continue
            ang_central = rotation_angle_between_mats(rotations[i - 1], rotations[i + 1])
            dt_central = t[i + 1] - t[i - 1]
            if np.isfinite(dt_central) and dt_central > 0:
                angular_velocity_rad[i] = ang_central / dt_central
                angular_velocity_deg[i] = np.rad2deg(ang_central / dt_central)

        if n > 1 and not invalid_mask[0] and not invalid_mask[1]:
            dt_fwd = t[1] - t[0]
            if np.isfinite(rotation_angle_rad[1]) and np.isfinite(dt_fwd) and dt_fwd > 0:
                angular_velocity_rad[0] = rotation_angle_rad[1] / dt_fwd
                angular_velocity_deg[0] = np.rad2deg(angular_velocity_rad[0])
        if n > 1 and not invalid_mask[-1] and not invalid_mask[-2]:
            dt_bwd = t[-1] - t[-2]
            if np.isfinite(rotation_angle_rad[-1]) and np.isfinite(dt_bwd) and dt_bwd > 0:
                angular_velocity_rad[-1] = rotation_angle_rad[-1] / dt_bwd
                angular_velocity_deg[-1] = np.rad2deg(angular_velocity_rad[-1])

        for i in range(1, n - 1):
            if not (np.isfinite(angular_velocity_rad[i - 1]) and np.isfinite(angular_velocity_rad[i + 1])):
                continue
            dt_central = t[i + 1] - t[i - 1]
            if np.isfinite(dt_central) and dt_central > 0:
                angular_acceleration_rad[i] = (angular_velocity_rad[i + 1] - angular_velocity_rad[i - 1]) / dt_central
                angular_acceleration_deg[i] = np.rad2deg(angular_acceleration_rad[i])
        if n > 2 and np.isfinite(angular_velocity_rad[0]) and np.isfinite(angular_velocity_rad[1]):
            dt_fwd = t[1] - t[0]
            if np.isfinite(dt_fwd) and dt_fwd > 0:
                angular_acceleration_rad[0] = (angular_velocity_rad[1] - angular_velocity_rad[0]) / dt_fwd
                angular_acceleration_deg[0] = np.rad2deg(angular_acceleration_rad[0])
        if n > 2 and np.isfinite(angular_velocity_rad[-1]) and np.isfinite(angular_velocity_rad[-2]):
            dt_bwd = t[-1] - t[-2]
            if np.isfinite(dt_bwd) and dt_bwd > 0:
                angular_acceleration_rad[-1] = (angular_velocity_rad[-1] - angular_velocity_rad[-2]) / dt_bwd
                angular_acceleration_deg[-1] = np.rad2deg(angular_acceleration_rad[-1])

        metrics["rotation_angle_rad"] = rotation_angle_rad
        metrics["rotation_angle_deg"] = rotation_angle_deg
        metrics["angular_velocity_rad"] = angular_velocity_rad
        metrics["angular_velocity_deg"] = angular_velocity_deg
        metrics["angular_acceleration_rad"] = angular_acceleration_rad
        metrics["angular_acceleration_deg"] = angular_acceleration_deg

        # Position residual / spike / HF jitter -------------------------------
        position_residual = np.full(n, np.nan, dtype=float)
        position_spike_residual = np.full(n, np.nan, dtype=float)
        high_frequency_energy = np.full(n, np.nan, dtype=float)

        finite_pos_mask = ~invalid_mask
        if finite_pos_mask.sum() >= 5:
            p_for_smooth = p.copy()
            valid_idx = np.where(finite_pos_mask)[0]
            for d in range(3):
                y = p[:, d].copy()
                if len(valid_idx) >= 2:
                    interp_fn = interp1d(
                        t[valid_idx], y[valid_idx],
                        kind="linear", fill_value="extrapolate", assume_sorted=True,
                    )
                    y[~finite_pos_mask] = interp_fn(t[~finite_pos_mask])
                p_for_smooth[:, d] = y

            win = min(
                ensure_odd_window(self.cfg.position_savgol_window),
                len(p_for_smooth) if len(p_for_smooth) % 2 == 1 else max(3, len(p_for_smooth) - 1),
            )
            if win >= self.cfg.position_savgol_polyorder + 2:
                p_smooth = np.zeros_like(p_for_smooth)
                for d in range(3):
                    p_smooth[:, d] = savgol_filter(
                        p_for_smooth[:, d],
                        window_length=win,
                        polyorder=self.cfg.position_savgol_polyorder,
                        mode="interp",
                    )
                position_residual = np.linalg.norm(p_for_smooth - p_smooth, axis=1)
                position_residual[invalid_mask] = np.nan

                for i in range(1, n - 1):
                    if invalid_mask[i - 1] or invalid_mask[i] or invalid_mask[i + 1]:
                        continue
                    midpoint = 0.5 * (p[i - 1] + p[i + 1])
                    position_spike_residual[i] = np.linalg.norm(p[i] - midpoint)

                noise = np.linalg.norm(p_for_smooth - p_smooth, axis=1)
                hf_win = ensure_odd_window(self.cfg.hf_window)
                half = hf_win // 2
                for i in range(n):
                    if invalid_mask[i]:
                        continue
                    s = max(0, i - half)
                    e = min(n, i + half + 1)
                    seg = noise[s:e]
                    if len(seg) > 0:
                        high_frequency_energy[i] = np.sqrt(np.mean(seg ** 2))

        metrics["position_residual"] = position_residual
        metrics["position_spike_residual"] = position_spike_residual
        metrics["high_frequency_energy"] = high_frequency_energy

        # Rotation residual / spike residual ----------------------------------
        rotation_residual_rad = np.full(n, np.nan, dtype=float)
        rotation_residual_deg = np.full(n, np.nan, dtype=float)
        rotation_spike_residual_rad = np.full(n, np.nan, dtype=float)
        rotation_spike_residual_deg = np.full(n, np.nan, dtype=float)

        half_window = self.cfg.rotation_residual_half_window
        for i in range(n):
            left = i - half_window
            right = i + half_window
            if left < 0 or right >= n:
                continue
            if invalid_mask[left] or invalid_mask[i] or invalid_mask[right]:
                continue
            if not (t[right] > t[left]):
                continue
            q_pred = slerp_between_two_quaternions(
                t_query=np.array([t[i]], dtype=float),
                t0=t[left], q0_xyzw=q[left],
                t1=t[right], q1_xyzw=q[right],
            )[0]
            R_pred = R.from_quat(q_pred).as_matrix()
            ang = rotation_angle_between_mats(R_pred, rotations[i])
            rotation_residual_rad[i] = ang
            rotation_residual_deg[i] = np.rad2deg(ang)

        for i in range(1, n - 1):
            if invalid_mask[i - 1] or invalid_mask[i] or invalid_mask[i + 1]:
                continue
            if not (t[i + 1] > t[i - 1]):
                continue
            q_pred = slerp_between_two_quaternions(
                t_query=np.array([t[i]], dtype=float),
                t0=t[i - 1], q0_xyzw=q[i - 1],
                t1=t[i + 1], q1_xyzw=q[i + 1],
            )[0]
            R_pred = R.from_quat(q_pred).as_matrix()
            ang = rotation_angle_between_mats(R_pred, rotations[i])
            rotation_spike_residual_rad[i] = ang
            rotation_spike_residual_deg[i] = np.rad2deg(ang)

        metrics["rotation_residual_rad"] = rotation_residual_rad
        metrics["rotation_residual_deg"] = rotation_residual_deg
        metrics["rotation_spike_residual_rad"] = rotation_spike_residual_rad
        metrics["rotation_spike_residual_deg"] = rotation_spike_residual_deg

        # Robust anomaly masks ------------------------------------------------
        velocity_z = robust_zscore(velocity)
        acceleration_z = robust_zscore(acceleration)
        jerk_z = robust_zscore(jerk)
        angular_velocity_z = robust_zscore(angular_velocity_rad)
        angular_acceleration_z = robust_zscore(angular_acceleration_rad)
        position_residual_z = robust_zscore(position_residual)
        rotation_residual_z = robust_zscore(rotation_residual_rad)
        position_spike_z = robust_zscore(position_spike_residual)
        rotation_spike_z = robust_zscore(rotation_spike_residual_rad)
        hf_energy_z = robust_zscore(high_frequency_energy)

        metrics["velocity_z"] = velocity_z
        metrics["acceleration_z"] = acceleration_z
        metrics["jerk_z"] = jerk_z
        metrics["angular_velocity_z"] = angular_velocity_z
        metrics["angular_acceleration_z"] = angular_acceleration_z
        metrics["position_residual_z"] = position_residual_z
        metrics["rotation_residual_z"] = rotation_residual_z
        metrics["position_spike_z"] = position_spike_z
        metrics["rotation_spike_z"] = rotation_spike_z
        metrics["hf_energy_z"] = hf_energy_z

        position_spike_mask = position_spike_z > self.cfg.position_spike_z_thresh
        rotation_spike_mask = rotation_spike_z > self.cfg.rotation_spike_z_thresh
        position_jump_mask = (
            (velocity_z > self.cfg.velocity_z_thresh) |
            (acceleration_z > self.cfg.acceleration_z_thresh) |
            (jerk_z > self.cfg.jerk_z_thresh)
        )
        rotation_jump_mask = (
            (angular_velocity_z > self.cfg.angular_velocity_z_thresh) |
            (angular_acceleration_z > self.cfg.angular_acceleration_z_thresh)
        )
        position_jitter_mask = (
            (position_residual_z > self.cfg.position_residual_z_thresh) |
            (hf_energy_z > self.cfg.hf_energy_z_thresh)
        )
        rotation_jitter_mask = rotation_residual_z > self.cfg.rotation_residual_z_thresh

        if self.cfg.enable_hard_thresholds:
            position_jump_mask |= dp_norm > self.cfg.max_translation_per_frame
            rotation_jump_mask |= rotation_angle_deg > self.cfg.max_rotation_deg_per_frame

        position_spike_mask &= ~invalid_mask
        rotation_spike_mask &= ~invalid_mask
        position_jump_mask &= ~invalid_mask
        rotation_jump_mask &= ~invalid_mask
        position_jitter_mask &= ~invalid_mask
        rotation_jitter_mask &= ~invalid_mask

        position_jump_mask = self._merge_mask(position_jump_mask, self.cfg.merge_gap_for_jump)
        rotation_jump_mask = self._merge_mask(rotation_jump_mask, self.cfg.merge_gap_for_jump)
        position_jitter_mask = self._merge_mask(position_jitter_mask, self.cfg.merge_gap_for_jitter)
        rotation_jitter_mask = self._merge_mask(rotation_jitter_mask, self.cfg.merge_gap_for_jitter)

        return DetectionResult(
            timestamps=t,
            positions=p,
            quaternions_xyzw=q,
            rotations=rotations,
            invalid_mask=invalid_mask,
            gap_mask=gap_mask,
            repeated_mask=repeated_mask,
            position_spike_mask=position_spike_mask,
            rotation_spike_mask=rotation_spike_mask,
            position_jump_mask=position_jump_mask,
            rotation_jump_mask=rotation_jump_mask,
            position_jitter_mask=position_jitter_mask,
            rotation_jitter_mask=rotation_jitter_mask,
            metrics=metrics,
        )

    @staticmethod
    def _merge_mask(mask: np.ndarray, max_gap: int) -> np.ndarray:
        segs = contiguous_segments(mask)
        segs = merge_close_segments(segs, max_gap=max_gap)
        out = np.zeros_like(mask, dtype=bool)
        for s, e in segs:
            out[s:e + 1] = True
        return out
