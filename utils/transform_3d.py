"""Pure 3D math utilities for UMI robot visualization."""

import numpy as np
from typing import Tuple


def rotation_6d_to_matrix(rot_6d: np.ndarray) -> np.ndarray:
    """Convert 6D rotation representation to 3x3 rotation matrix via Gram-Schmidt."""
    row1 = rot_6d[:3].astype(np.float64)
    row2 = rot_6d[3:6].astype(np.float64)
    row1 = row1 / (np.linalg.norm(row1) + 1e-8)
    row2 = row2 - np.dot(row1, row2) * row1
    row2 = row2 / (np.linalg.norm(row2) + 1e-8)
    return np.row_stack([row1, row2, np.cross(row1, row2)])


def matrix_to_quaternion(R: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert 3x3 rotation matrix to quaternion (w, x, y, z)."""
    trace = np.trace(R)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        return 0.25 / s, (R[2,1]-R[1,2])*s, (R[0,2]-R[2,0])*s, (R[1,0]-R[0,1])*s
    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
        s = 2.0 * np.sqrt(1.0 + R[0,0] - R[1,1] - R[2,2])
        return (R[2,1]-R[1,2])/s, 0.25*s, (R[0,1]+R[1,0])/s, (R[0,2]+R[2,0])/s
    elif R[1,1] > R[2,2]:
        s = 2.0 * np.sqrt(1.0 + R[1,1] - R[0,0] - R[2,2])
        return (R[0,2]-R[2,0])/s, (R[0,1]+R[1,0])/s, 0.25*s, (R[1,2]+R[2,1])/s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2,2] - R[0,0] - R[1,1])
        return (R[1,0]-R[0,1])/s, (R[0,2]+R[2,0])/s, (R[1,2]+R[2,1])/s, 0.25*s


def pose_9d_to_matrix(state: np.ndarray) -> np.ndarray:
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


def compute_vertex_normals(vertices, faces):
    """根据面片计算每个顶点的法线"""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)

    # 计算每个面的法线
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)

    # 累加到每个顶点
    vertex_normals = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(vertex_normals, faces[:, i], face_normals)

    # 归一化
    norms = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vertex_normals /= norms

    return vertex_normals.astype(np.float32)


def create_new_base_gripper(left_pose: np.ndarray,
                            right_pose: np.ndarray) -> np.ndarray:
    """Compute a coordinate frame aligned with the line between two grippers.

    The Y axis points from right to left gripper (projected onto XY plane),
    Z is world-up, X completes the right-hand frame.
    Returns a 4x4 transform with origin at the midpoint.
    """
    z = np.array([0., 0., 1.])
    new_y = left_pose[:3, 3] - right_pose[:3, 3]
    new_y_proj = new_y - np.dot(new_y, z) * z
    eps = 1e-12
    ny = np.linalg.norm(new_y_proj)
    y = new_y_proj / ny if ny >= eps else np.array([0., 1., 0.])
    x = np.cross(y, z)
    nx = np.linalg.norm(x)
    x = x / nx if nx >= eps else np.array([1., 0., 0.])
    R = np.stack([x, y, z], axis=1)
    t = 0.5 * (left_pose[:3, 3] + right_pose[:3, 3])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T
