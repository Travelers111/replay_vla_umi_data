import numpy as np

def se3_to_state(se3: np.ndarray, gripper_angle: np.float64) -> np.ndarray:
    result = np.empty(10, dtype=np.float64)
    result[:3] = se3[:3, 3]
    result[3:6] = se3[0, :3]
    result[6:9] = se3[1, :3]
    result[9] = gripper_angle
    return result

def rotation_6d_to_matrix(rot_6d: np.ndarray) -> np.ndarray:
    """Convert 6D rotation representation to 3x3 rotation matrix via Gram-Schmidt."""
    row1 = rot_6d[:3].astype(np.float64)
    row2 = rot_6d[3:6].astype(np.float64)
    row1 = row1 / (np.linalg.norm(row1) + 1e-8)
    row2 = row2 - np.dot(row1, row2) * row1
    row2 = row2 / (np.linalg.norm(row2) + 1e-8)
    return np.vstack([row1, row2, np.cross(row1, row2)])

def pose_9d_to_se3(state: np.ndarray) -> np.ndarray:
    """Convert 9D pose representation to SE(3) homogeneous matrices.

    Args:
        state: Array of shape (..., 9) where the last dimension is
               [0:3] XYZ translation, [3:9] 6D rotation (first two rows).

    Returns:
        SE(3) matrices of shape (..., 4, 4).
    """
    rotation = rotation_6d_to_matrix(state[..., 3:9])   # (..., 3, 3)
    translation = state[..., 0:3]                        # (..., 3)

    batch_shape = state.shape[:-1]
    se3 = np.zeros(batch_shape + (4, 4))
    se3[..., :3, :3] = rotation
    se3[..., :3, 3] = translation
    se3[..., 3, 3] = 1.0

    return se3