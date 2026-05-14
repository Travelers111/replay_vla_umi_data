"""Cross-track error: shortest distance from points to a polyline.

Implements the point-to-segment metric described in
``Docs/Cross-tracker-error.md``. Vectorized with numpy so a few-thousand
sample comparison stays under a second; no scipy dependency.
"""

import numpy as np


def point_to_segment_vec(P: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Distance from every point in P to every segment [A_j, B_j].

    Args:
        P: (N, d) query points.
        A: (M, d) segment start points.
        B: (M, d) segment end points.

    Returns:
        (N, M) array of perpendicular distances, clamped to segment endpoints.
    """
    AB = B - A                                            # (M, d)
    L2 = np.einsum('ij,ij->i', AB, AB)                    # (M,)
    safe_L2 = np.where(L2 > 1e-12, L2, 1.0)
    AP = P[:, None, :] - A[None, :, :]                    # (N, M, d)
    t = np.einsum('nij,ij->ni', AP, AB) / safe_L2         # (N, M)
    t = np.clip(t, 0.0, 1.0)
    # Zero-length segments collapse to point A; the clip above already gives
    # t=0, so closest=A which is the right answer.
    closest = A[None, :, :] + t[..., None] * AB[None, :, :]
    return np.linalg.norm(P[:, None, :] - closest, axis=-1)


def cross_track_errors(P_act: np.ndarray, P_cmd: np.ndarray) -> np.ndarray:
    """For each point in P_act, shortest distance to the polyline P_cmd.

    Args:
        P_act: (N, d) actual trajectory points.
        P_cmd: (M, d) commanded polyline vertices, M >= 2.

    Returns:
        (N,) per-point cross-track errors.
    """
    if P_cmd.shape[0] < 2:
        raise ValueError("P_cmd needs at least 2 vertices to form a segment.")
    dists = point_to_segment_vec(P_act, P_cmd[:-1], P_cmd[1:])
    return dists.min(axis=1)


def summarize(errors: np.ndarray) -> dict:
    """Return RMSE, max, and 95th percentile for a 1-D error array."""
    return {
        'rmse': float(np.sqrt(np.mean(errors ** 2))),
        'max': float(errors.max()),
        'p95': float(np.percentile(errors, 95)),
    }


