"""
Utility classes and functions for UMI robot data visualization.
"""

import h5py
import numpy as np
import cv2
import trimesh
import xml.etree.ElementTree as ET
import os
import pickle
from pathlib import Path
from typing import Tuple, Optional
import pinocchio as pin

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


class UMIDataLoader_Qpos:
    """Load and parse HDF5 qpos-format data from UMI robot collections."""

    CAMERAS_ORDER = ["cam_high", "cam_left_wrist", "cam_right_wrist"]

    def __init__(self, hdf5_path: str):
        self.hdf5_path = Path(hdf5_path)
        self.file = None
        self.num_frames = None
        self._compress_len = None

    def __enter__(self):
        self.file = h5py.File(self.hdf5_path, 'r')
        self.num_frames = len(self.file['observations/qpos'])
        self._compress_len = self.file['compress_len']  # shape (3, N-1), lazy reference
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
        qpos = np.array(self.file['observations/qpos'][frame_idx], dtype=np.float64)
        if arm == 'left':
            return qpos[:10]
        elif arm == 'right':
            return qpos[10:20]
        else:
            raise ValueError(f"Unknown arm: {arm!r}. Expected 'left' or 'right'.")

    def get_tracker_state(self, frame_idx: int, arm: str) -> Optional[np.ndarray]:
        """Returns tracker coordinate state vector (10,) or None if unavailable."""
        if self.file is None:
            raise RuntimeError("HDF5 file not open. Use 'with' statement.")
        if 'tracker_coordinate/observations/qpos' not in self.file:
            return None
        qpos = np.array(self.file['tracker_coordinate/observations/qpos'][frame_idx], dtype=np.float64)
        if arm == 'left':
            return qpos[:10]
        elif arm == 'right':
            return qpos[10:20]
        else:
            raise ValueError(f"Unknown arm: {arm!r}. Expected 'left' or 'right'.")

    def get_image(self, frame_idx: int, camera: str) -> Optional[np.ndarray]:
        """Returns RGB image or None if unavailable."""
        if self.file is None:
            raise RuntimeError("HDF5 file not open. Use 'with' statement.")
        try:
            cam_idx = self.CAMERAS_ORDER.index(camera)
            actual_len = int(self._compress_len[cam_idx, frame_idx])
            if actual_len == 0:
                return None
            raw_row = self.file[f'observations/images/{camera}'][frame_idx]
            jpeg_bytes = np.array(raw_row[:actual_len], dtype=np.uint8)
            img = cv2.imdecode(jpeg_bytes, cv2.IMREAD_COLOR)
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None
        except Exception:
            return None


class EvalDataLoader:
    """Load eval trajectory pairs and images from pkl files."""

    def __init__(self, episode_dir: str):
        episode_dir = Path(episode_dir)
        with open(episode_dir / "trajectory_pairs.pkl", "rb") as f:
            traj_data = pickle.load(f)
        self.pairs = traj_data["pairs"]
        with open(episode_dir / "images.pkl", "rb") as f:
            self.images = pickle.load(f)

    def get_num_frames(self) -> int:
        return len(self.pairs)

    def get_chunk_size(self) -> int:
        return self.pairs[0]["ground_truth_chunk"].shape[0]

    def get_gt_state(self, frame_idx: int, arm: str, step_idx: int = 0) -> np.ndarray:
        """Returns (10,) GT state for the given arm at frame_idx."""
        chunk = self.pairs[frame_idx]["ground_truth_chunk"][step_idx]  # (20,)
        if arm == "left":
            return chunk[:10].astype(np.float64)
        return chunk[10:20].astype(np.float64)

    def get_pred_state(self, frame_idx: int, arm: str, step_idx: int = 0) -> np.ndarray:
        """Returns (10,) predicted state for the given arm at frame_idx."""
        chunk = self.pairs[frame_idx]["predicted_chunk"][step_idx]  # (20,)
        if arm == "left":
            return chunk[:10].astype(np.float64)
        return chunk[10:20].astype(np.float64)

    def get_image(self, frame_idx: int, camera: str) -> Optional[np.ndarray]:
        """Returns (H, W, 3) uint8 image or None."""
        try:
            return self.images[camera][frame_idx]
        except (KeyError, IndexError):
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

    def get_gripper_mesh(self, gripper_angle: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (vertices, faces, vertex_normals) for the composed gripper at the given angle (meters)."""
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
        verts = vertices.astype(np.float32)
        faces = combined.faces.astype(np.uint32)
        normals = compute_vertex_normals(verts, faces)
        return verts, faces, normals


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


class RobotModel:
    """Pinocchio-based IK solver for a robot arm."""

    def __init__(self, urdf_path: str, link_id: int = 7, dof: int = 7,
                 eps: float = 1e-4, it_max: int = 1000,
                 dt: float = 1e-1, damp: float = 1e-12):

        self._pin = pin
        self.model = pin.buildModelsFromUrdf(
            urdf_path,
            package_dirs=[os.path.dirname(os.path.abspath(urdf_path))]
        )[0]
        self.data = self.model.createData()
        self.eps = eps
        self.IT_MAX = it_max
        self.DT = dt
        self.damp = damp
        self.link_id = link_id
        self.dof = dof
        self.joint_limits_high = self.model.upperPositionLimit
        self.joint_limits_low = self.model.lowerPositionLimit

    def ik(self, pose: np.ndarray, rest_pose: Optional[np.ndarray] = None,
           verbose: bool = False) -> Tuple[np.ndarray, bool]:
        """Solve IK for a target pose (4x4 matrix). Returns (joints, success)."""
        from scipy.spatial.transform import Rotation as Rot
        pin = self._pin
        link_pos = pose[:3, 3].astype(np.float64)
        link_quat = Rot.from_matrix(pose[:3, :3]).as_quat().astype(np.float64)

        rot = Rot.from_quat(link_quat).as_matrix()
        oMdes = pin.SE3(rot, link_pos)
        q = rest_pose if rest_pose is not None else pin.neutral(self.model)
        i = 0
        JOINT_ID = self.link_id
        while True:
            pin.forwardKinematics(self.model, self.data, q)
            iMd = self.data.oMi[JOINT_ID].actInv(oMdes)
            err = pin.log(iMd).vector
            if np.linalg.norm(err) < self.eps:
                success = True
                break
            if i >= self.IT_MAX:
                success = False
                break
            J = pin.computeJointJacobian(self.model, self.data, q, JOINT_ID)
            J = -np.dot(pin.Jlog6(iMd.inverse()), J)
            v = -J.T.dot(np.linalg.solve(J.dot(J.T) + self.damp * np.eye(6), err))
            q = pin.integrate(self.model, q, v * self.DT)
            q = np.clip(q, self.joint_limits_low, self.joint_limits_high)
            if verbose and not i % 10:
                print(f"{i}: error = {err.T}")
            i += 1
        for j in range(len(q)):
            while q[j] <= self.joint_limits_low[j]:
                q[j] += 2 * np.pi
            while q[j] >= self.joint_limits_high[j]:
                q[j] -= 2 * np.pi
        return q.flatten(), success


class RobotMeshLoader:
    """Load and render robot arm meshes from a URDF using yourdfpy."""

    def __init__(self, urdf_path: str):
        import yourdfpy
        self.urdf = yourdfpy.URDF.load(urdf_path)

    def get_robot_mesh(self, pose: np.ndarray,
                       joints: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (vertices, faces, vertex_normals) for robot at given pose and joint config."""
        self.urdf.update_cfg(joints)
        mesh = self.urdf.scene.to_mesh()
        vertices = np.array(mesh.vertices, dtype=np.float32)
        faces = np.array(mesh.faces, dtype=np.uint32)
        R = pose[:3, :3]
        t = pose[:3, 3]
        vertices = (R @ vertices.T).T + t
        verts = vertices.astype(np.float32)
        normals = compute_vertex_normals(verts, faces)
        return verts, faces, normals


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


def get_two_arm_iks(
    robot_model: RobotModel,
    gripper_base_new: np.ndarray,
    left_pose: np.ndarray,
    right_pose: np.ndarray,
    prev_left: Optional[np.ndarray] = None,
    prev_right: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Solve IK for both arms independently. Returns (left_joints, right_joints).

    Each element is None on IK failure; caller should fall back to prev joints.
    """
    robot_match_pose = np.eye(4)
    robot_match_pose[:3, 3] = np.array([0.15, 0.3, 0.2])

    inv_base = np.linalg.inv(gripper_base_new)
    new_left = inv_base @ left_pose
    new_right = inv_base @ right_pose

    right_target = robot_match_pose @ new_right

    left_robot_pose = np.eye(4)
    left_robot_pose[:3, 3] = np.array([0., 0.6, 0.])
    left_target = np.linalg.inv(left_robot_pose) @ robot_match_pose @ new_left


    right_joints, right_success = robot_model.ik(right_target, rest_pose=prev_right)
    left_joints, left_success = robot_model.ik(left_target, rest_pose=prev_left)

    return (left_joints if left_success else None,
            right_joints if right_success else None)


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
