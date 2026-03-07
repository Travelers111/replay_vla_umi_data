"""
Utility classes and functions for UMI robot data visualization.
"""

import h5py
import numpy as np
import cv2
import trimesh
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Tuple, Optional


class UMIDataLoader:
    """Load and parse HDF5 data from UMI robot collections."""

    def __init__(self, hdf5_path: str):
        self.hdf5_path = Path(hdf5_path)
        self.file = None
        self.num_frames = None

    def __enter__(self):
        self.file = h5py.File(self.hdf5_path, 'r')
        self.num_frames = len(self.file['state/6d_rot/left'])
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.file:
            self.file.close()

    def get_num_frames(self) -> int:
        if self.file is None:
            raise RuntimeError("HDF5 file not open. Use 'with' statement.")
        return self.num_frames

    def get_state(self, frame_idx: int, arm: str) -> np.ndarray:
        """Returns state vector (10,): [x, y, z, rot_6d (6), gripper_raw]."""
        if self.file is None:
            raise RuntimeError("HDF5 file not open. Use 'with' statement.")
        return np.array(self.file[f'state/6d_rot/{arm}'][frame_idx], dtype=np.float64)

    def get_image(self, frame_idx: int, camera: str) -> Optional[np.ndarray]:
        """Returns RGB image or None if unavailable."""
        if self.file is None:
            raise RuntimeError("HDF5 file not open. Use 'with' statement.")
        try:
            jpeg_data = self.file[f'observations/images/{camera}'][frame_idx]
            if len(jpeg_data) == 0:
                return None
            img = cv2.imdecode(np.frombuffer(jpeg_data, dtype=np.uint8), cv2.IMREAD_COLOR)
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None
        except Exception:
            return None


class GripperMeshLoader:
    """Load and compose gripper meshes from STL files."""

    def __init__(self, mesh_dir: str):
        self.mesh_dir = Path(mesh_dir)
        self.base_rotation = self._parse_urdf_base_rotation()
        self._load_meshes()

    def _parse_urdf_base_rotation(self) -> np.ndarray:
        urdf_path = self.mesh_dir.parent.parent / "urdf" / "arx_umi.urdf"
        tree = ET.parse(str(urdf_path))
        for joint in tree.getroot().findall("joint"):
            if joint.get("name") == "world_to_base":
                rpy = [float(v) for v in joint.find("origin").get("rpy").split()]
                roll, pitch, yaw = rpy
                cr, sr = np.cos(roll), np.sin(roll)
                cp, sp = np.cos(pitch), np.sin(pitch)
                cy, sy = np.cos(yaw), np.sin(yaw)
                return np.array([
                    [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                    [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                    [-sp,     cp * sr,                 cp * cr],
                ], dtype=np.float64)
        raise RuntimeError(f"world_to_base joint not found in {urdf_path}")

    def _load_meshes(self):
        self.base_mesh = trimesh.load(str(self.mesh_dir / "umi_arx_gripper_base.STL"))
        self.finger_left_mesh = trimesh.load(str(self.mesh_dir / "umi_home_finger_left.STL"))
        self.finger_right_mesh = trimesh.load(str(self.mesh_dir / "umi_home_finger_right.STL"))

    def get_gripper_mesh(self, gripper_angle: float) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (vertices, faces) for the composed gripper at the given angle (meters)."""
        gripper_angle = np.clip(float(gripper_angle), 0, 0.044)

        left_tf = np.eye(4)
        left_tf[0, 3] = 0.08657
        left_tf[1, 3] = gripper_angle

        right_tf = np.eye(4)
        right_tf[0, 3] = 0.08657
        right_tf[1, 3] = -gripper_angle

        left_finger = self.finger_left_mesh.copy()
        left_finger.apply_transform(left_tf)
        right_finger = self.finger_right_mesh.copy()
        right_finger.apply_transform(right_tf)

        combined = trimesh.util.concatenate([self.base_mesh, left_finger, right_finger])
        vertices = (self.base_rotation @ combined.vertices.T).T
        return vertices.astype(np.float32), combined.faces.astype(np.uint32)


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