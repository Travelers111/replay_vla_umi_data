"""Timestamp gap detection and fragment stitching helpers."""

import numpy as np

from utils.transform_3d import rotation_6d_to_matrix, matrix_to_quaternion


def _running_median(x: np.ndarray, window: int) -> np.ndarray:
    """Centered running median with edge shrinking. No scipy dependency."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n == 0:
        return x.copy()
    if window < 1:
        window = 1
    if window % 2 == 0:
        window += 1
    half = window // 2
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = np.median(x[lo:hi])
    return out


def detect_position_spikes(poses_9d: np.ndarray, window: int = 5,
                           n_sigma: float = 5.0):
    """Flag samples whose inter-sample displacement is a MAD outlier.

    Uses a Hampel-style test on the per-sample displacement magnitude
    ``d[i] = ||pos[i] - pos[i-1]||``: a sample is a spike when
    ``|d[i] - running_median(d)[i]| > n_sigma * 1.4826 * MAD(d)``.
    Sample 0 is never flagged (no displacement defined).

    Returns
    -------
    spike_indices : np.ndarray[int64]
        Indices into ``poses_9d`` marked as spikes.
    displacement : np.ndarray[float64]  shape (N,)
        Per-sample displacement magnitude; ``displacement[0] == 0``.
    threshold : float
        MAD threshold applied (same unit as the pose positions).
    """
    poses_9d = np.asarray(poses_9d, dtype=np.float64)
    N = poses_9d.shape[0]
    if N < 3:
        return (np.empty(0, dtype=np.int64),
                np.zeros(N, dtype=np.float64), 0.0)

    pos = poses_9d[:, :3]
    d = np.empty(N, dtype=np.float64)
    d[0] = 0.0
    d[1:] = np.linalg.norm(np.diff(pos, axis=0), axis=1)

    # Exclude the leading zero from MAD statistics so it doesn't skew
    # the median/MAD toward zero on short sequences.
    d_stat = d[1:]
    med = _running_median(d_stat, window)
    mad = float(np.median(np.abs(d_stat - med)))
    if mad < 1e-12:
        return (np.empty(0, dtype=np.int64), d, 0.0)

    threshold = n_sigma * 1.4826 * mad
    mask_stat = np.abs(d_stat - med) > threshold
    spike_indices = (np.flatnonzero(mask_stat) + 1).astype(np.int64)
    return spike_indices, d, float(threshold)


def detect_timestamp_gaps(ts: np.ndarray, gap_factor: float = 1.5):
    """Detect intervals in `ts` that exceed `gap_factor * median(dt)`.

    Returns
    -------
    dt : np.ndarray of shape (n-1,)
        Inter-sample intervals, same unit as `ts`.
    gap_indices : np.ndarray
        Indices `i` where `dt[i]` is flagged as a gap. The gap spans
        `ts[i]` (last good sample) to `ts[i+1]` (first sample after gap).
    nominal_period : float
        Median of `dt`, used as the baseline.
    """
    ts = np.asarray(ts, dtype=np.float64)
    if ts.size < 2:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64), 0.0
    dt = np.diff(ts)
    nominal_period = float(np.median(dt))
    threshold = gap_factor * nominal_period
    gap_indices = np.flatnonzero(dt > threshold).astype(np.int64)
    return dt, gap_indices, nominal_period


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Convert a (w, x, y, z) quaternion to a 3x3 rotation matrix."""
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    xx, xy, xz = s * x * x, s * x * y, s * x * z
    yy, yz, zz = s * y * y, s * y * z, s * z * z
    return np.array([
        [1.0 - (yy + zz),      xy - wz,       xz + wy],
        [     xy + wz,  1.0 - (xx + zz),      yz - wx],
        [     xz - wy,       yz + wx, 1.0 - (xx + yy)],
    ])


def _slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-path SLERP between two (w,x,y,z) quaternions."""
    q0 = np.asarray(q0, dtype=np.float64)
    q1 = np.asarray(q1, dtype=np.float64)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + alpha * (q1 - q0)
        return out / (np.linalg.norm(out) + 1e-12)
    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    theta = theta_0 * alpha
    sin_theta_0 = np.sin(theta_0)
    s0 = np.sin(theta_0 - theta) / sin_theta_0
    s1 = np.sin(theta) / sin_theta_0
    return s0 * q0 + s1 * q1


def _skew_exp(omega: np.ndarray, t: float) -> np.ndarray:
    """Rodrigues' formula: exp([omega]_x * t) as a 3x3 rotation matrix."""
    w = np.asarray(omega, dtype=np.float64) * float(t)
    theta = float(np.linalg.norm(w))
    if theta < 1e-9:
        return np.eye(3) + np.array([[0, -w[2], w[1]],
                                     [w[2], 0, -w[0]],
                                     [-w[1], w[0], 0]])
    k = w / theta
    K = np.array([[0, -k[2], k[1]],
                  [k[2], 0, -k[0]],
                  [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def _matrix_log(R: np.ndarray) -> np.ndarray:
    """SO(3) log map: rotation matrix -> axis*angle 3-vector."""
    tr = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    theta = float(np.arccos(tr))
    if theta < 1e-9:
        return np.zeros(3)
    if np.pi - theta < 1e-6:
        # Near-pi: extract axis from diag, sign ambiguity is acceptable here.
        d = np.maximum(np.diag(R) + 1.0, 0.0)
        axis = np.sqrt(d * 0.5)
        if R[2, 1] - R[1, 2] < 0:
            axis[0] = -axis[0]
        if R[0, 2] - R[2, 0] < 0:
            axis[1] = -axis[1]
        if R[1, 0] - R[0, 1] < 0:
            axis[2] = -axis[2]
        return theta * axis
    factor = theta / (2.0 * np.sin(theta))
    return factor * np.array([R[2, 1] - R[1, 2],
                              R[0, 2] - R[2, 0],
                              R[1, 0] - R[0, 1]])


def _matrix_to_6d(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> 6D (first two rows, matching rotation_6d_to_matrix)."""
    return np.concatenate([R[0], R[1]])


def _pose_from_pos_rot(pos: np.ndarray, R: np.ndarray) -> np.ndarray:
    out = np.empty(9, dtype=np.float64)
    out[:3] = pos
    out[3:9] = _matrix_to_6d(R)
    return out


def _smoothstep(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return s * s * (3.0 - 2.0 * s)


def _pose_to_mat(pose_9d: np.ndarray) -> np.ndarray:
    return rotation_6d_to_matrix(pose_9d[3:9])


def _lin_vel(p_a: np.ndarray, p_b: np.ndarray, dt: float) -> np.ndarray:
    if dt <= 1e-12:
        return np.zeros(3)
    return (p_b - p_a) / dt


def _ang_vel(R_a: np.ndarray, R_b: np.ndarray, dt: float) -> np.ndarray:
    if dt <= 1e-12:
        return np.zeros(3)
    return _matrix_log(R_b @ R_a.T) / dt


def stitch_fragments(ts: np.ndarray, poses_9d: np.ndarray,
                     gap_indices: np.ndarray, nominal_period: float):
    """Bridge each detected gap with synthetic poses using velocity
    extrapolation + smoothstep blend.

    Parameters
    ----------
    ts : (N,) float array
        Per-sample timestamps.
    poses_9d : (N, 9) float array
        Poses as [x, y, z, rot6d(6)].
    gap_indices : (G,) int array
        Indices from `detect_timestamp_gaps` — gap `i` spans
        `ts[i] -> ts[i+1]`.
    nominal_period : float
        Median inter-sample dt, used to choose synthetic-sample spacing.

    Returns
    -------
    stitched_ts : (M,) float array
    stitched_poses : (M, 9) float array
    is_synthetic : (M,) bool array
        True for inserted samples, False for the originals.
    """
    ts = np.asarray(ts, dtype=np.float64)
    poses_9d = np.asarray(poses_9d, dtype=np.float64)
    N = ts.shape[0]
    if N == 0 or gap_indices.size == 0 or nominal_period <= 0.0:
        return ts.copy(), poses_9d.copy(), np.zeros(N, dtype=bool)

    positions = poses_9d[:, :3]
    rotations = np.stack([_pose_to_mat(p) for p in poses_9d], axis=0)

    out_ts = []
    out_poses = []
    out_synth = []
    gap_set = set(int(g) for g in gap_indices.tolist())

    for i in range(N):
        out_ts.append(float(ts[i]))
        out_poses.append(poses_9d[i].copy())
        out_synth.append(False)

        if i in gap_set and i + 1 < N:
            t_a = float(ts[i])
            t_b = float(ts[i + 1])
            T = t_b - t_a
            n_syn = int(round(T / nominal_period)) - 1
            if n_syn <= 0:
                continue

            p_a = positions[i]
            p_b = positions[i + 1]
            R_a = rotations[i]
            R_b = rotations[i + 1]

            # Pre-gap velocity: from sample i-1 to i (fall back to zero at start).
            if i >= 1:
                dt_pre = float(ts[i] - ts[i - 1])
                v_pre = _lin_vel(positions[i - 1], p_a, dt_pre)
                w_pre = _ang_vel(rotations[i - 1], R_a, dt_pre)
            else:
                v_pre = np.zeros(3)
                w_pre = np.zeros(3)

            # Post-gap velocity: from sample i+1 to i+2 (fall back at end).
            if i + 2 < N:
                dt_post = float(ts[i + 2] - ts[i + 1])
                v_post = _lin_vel(p_b, positions[i + 2], dt_post)
                w_post = _ang_vel(R_b, rotations[i + 2], dt_post)
            else:
                v_post = np.zeros(3)
                w_post = np.zeros(3)

            q_a_ref = np.array(matrix_to_quaternion(R_a))
            q_b_ref = np.array(matrix_to_quaternion(R_b))

            for k in range(1, n_syn + 1):
                tau = k * T / (n_syn + 1)
                alpha = _smoothstep(tau / T)

                p_fwd = p_a + v_pre * tau
                p_bwd = p_b - v_post * (T - tau)
                p = (1.0 - alpha) * p_fwd + alpha * p_bwd

                R_fwd = _skew_exp(w_pre, tau) @ R_a
                R_bwd = _skew_exp(-w_post, T - tau) @ R_b
                q_fwd = np.array(matrix_to_quaternion(R_fwd))
                q_bwd = np.array(matrix_to_quaternion(R_bwd))
                # Keep the slerp endpoints on the same hemisphere as the
                # anchors so the blend doesn't flip halfway through.
                if np.dot(q_fwd, q_a_ref) < 0:
                    q_fwd = -q_fwd
                if np.dot(q_bwd, q_b_ref) < 0:
                    q_bwd = -q_bwd
                q = _slerp(q_fwd, q_bwd, alpha)
                R = _quat_to_matrix(q)

                out_ts.append(t_a + tau)
                out_poses.append(_pose_from_pos_rot(p, R))
                out_synth.append(True)

    return (np.asarray(out_ts, dtype=np.float64),
            np.asarray(out_poses, dtype=np.float64),
            np.asarray(out_synth, dtype=bool))
