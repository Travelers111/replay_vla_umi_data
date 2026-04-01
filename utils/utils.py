"""
Utility classes and functions for UMI robot data visualization.
"""

import math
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
import rerun as rr

from utils.transform_3d import compute_vertex_normals


def detect_hdf5_format(hdf5_path: str) -> str:
    """Detect the data format of an HDF5 file.

    Returns 'ftumi_motor', 'umi', or 'umi_qpos'.
    """
    with h5py.File(hdf5_path, 'r') as f:
        if 'state/tracker/right_rot6d' in f:
            return 'ftumi_motor'
        elif 'state/6d_rot/left' in f:
            return 'umi'
        elif 'observations/qpos' in f:
            return 'umi_qpos'
    raise ValueError(f"Unknown HDF5 format: {hdf5_path}")


class FtumiMotorDataLoader:
    """Load HDF5 data in ftumi_motor format with per-sensor timestamps.

    Sensors record at independent rates. This loader uses cam_high
    timestamps as the primary timeline and finds the nearest sample
    from each other sensor for every cam_high frame.
    """

    CAMERAS = ["cam_high", "cam_fisheye", "cam_xense_left", "cam_xense_right"]

    def __init__(self, hdf5_path: str):
        self.hdf5_path = Path(hdf5_path)
        self.file = None
        self.num_frames = None
        self._cam_ts = None
        self._nearest = {}  # sensor_key -> array of nearest indices

    def __enter__(self):
        self.file = h5py.File(self.hdf5_path, 'r')
        self._cam_ts = self.file['observations/timestamps/cam_high'][:]
        self.num_frames = len(self._cam_ts)
        self._build_nearest_indices()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.file:
            self.file.close()

    @staticmethod
    def _find_nearest(target_ts: np.ndarray, source_ts: np.ndarray) -> np.ndarray:
        """For each target timestamp, find the index of the nearest value in source_ts."""
        idx = np.searchsorted(source_ts, target_ts)
        idx = np.clip(idx, 0, len(source_ts) - 1)
        prev = np.clip(idx - 1, 0, len(source_ts) - 1)
        use_prev = np.abs(source_ts[prev] - target_ts) <= np.abs(source_ts[idx] - target_ts)
        return np.where(use_prev, prev, idx)

    def _build_nearest_indices(self):
        ts_grp = self.file['observations/timestamps']
        for key in ts_grp:
            if key == 'cam_high':
                continue
            self._nearest[key] = self._find_nearest(self._cam_ts, ts_grp[key][:])

    def get_num_frames(self) -> int:
        if self.file is None:
            raise RuntimeError("HDF5 file not open. Use 'with' statement.")
        return self.num_frames

    def get_state(self, frame_idx: int, arm: str) -> Optional[np.ndarray]:
        """Return 10D state [x, y, z, rot6d(6), gripper_width_mm] or None.

        arm='right': right tracker (gripper) with gripper cur_width.
        arm='head':  head tracker (camera mount), gripper=0.
        Any other arm returns None.
        """
        if self.file is None:
            raise RuntimeError("HDF5 file not open. Use 'with' statement.")

        if arm == 'right':
            ts_key, data_key = 'tracker_right', 'state/tracker/right_rot6d'
        elif arm == 'head':
            ts_key, data_key = 'tracker_head', 'state/tracker/head_rot6d'
        else:
            return None

        if ts_key not in self._nearest:
            return None

        tracker_idx = int(self._nearest[ts_key][frame_idx])
        rot6d = np.array(self.file[data_key][tracker_idx], dtype=np.float64)

        gripper_val = 0.0
        if arm == 'right' and 'gripper' in self._nearest:
            gripper_idx = int(self._nearest['gripper'][frame_idx])
            gripper_val = float(self.file['state/gripper/cur_width'][gripper_idx])

        state = np.empty(10, dtype=np.float64)
        state[:9] = rot6d
        state[9] = gripper_val
        return state

    def get_image(self, frame_idx: int, camera: str) -> Optional[np.ndarray]:
        """Return RGB image or None."""
        if self.file is None:
            raise RuntimeError("HDF5 file not open. Use 'with' statement.")
        try:
            key = f'observations/images/{camera}'
            if key not in self.file:
                return None
            if camera == 'cam_high':
                return np.array(self.file[key][frame_idx])
            ts_key = camera
            if ts_key in self._nearest:
                idx = int(self._nearest[ts_key][frame_idx])
                return np.array(self.file[key][idx])
            return np.array(self.file[key][frame_idx])
        except Exception:
            return None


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
            raw = self.file[f'observations/images/{camera}'][frame_idx]
            if raw.ndim == 3:
                # Raw uncompressed image (H, W, 3) — already RGB uint8
                return np.array(raw)
            if len(raw) == 0:
                return None
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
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


class ImageOnlyDataLoader:
    """Load camera images from HDF5 files, auto-detecting frame count.

    Supports multiple HDF5 layouts (state/6d_rot, observations/qpos, raw image-only).
    Falls back to the first available camera dataset to determine num_frames.
    """

    CAMERAS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
    _FRAME_COUNT_KEYS = [
        "state/6d_rot/left",
        "observations/qpos",
        "observations/timestamps/cam_high",
    ]

    def __init__(self, hdf5_path: str):
        self.hdf5_path = Path(hdf5_path)
        self.file = None
        self.num_frames = None
        self._compress_len = None  # present in qpos-format files

    def __enter__(self):
        self.file = h5py.File(self.hdf5_path, 'r')
        self.num_frames = self._detect_num_frames()
        if 'compress_len' in self.file:
            self._compress_len = self.file['compress_len']
        return self

    def _detect_num_frames(self) -> int:
        for key in self._FRAME_COUNT_KEYS:
            if key in self.file:
                return len(self.file[key])
        # Fall back to first available camera dataset
        for cam in self.CAMERAS:
            key = f'observations/images/{cam}'
            if key in self.file:
                return len(self.file[key])
        raise RuntimeError(
            f"Cannot determine num_frames: none of the expected keys found in {self.hdf5_path}. "
            f"Keys present: {list(self.file.keys())}"
        )

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.file:
            self.file.close()

    def get_num_frames(self) -> int:
        if self.file is None:
            raise RuntimeError("HDF5 file not open. Use 'with' statement.")
        return self.num_frames

    def get_image(self, frame_idx: int, camera: str) -> Optional[np.ndarray]:
        """Returns RGB image or None if unavailable."""
        if self.file is None:
            raise RuntimeError("HDF5 file not open. Use 'with' statement.")
        try:
            key = f'observations/images/{camera}'
            if key not in self.file:
                return None
            raw_row = self.file[key][frame_idx]
            # Raw uncompressed image (H, W, 3) — already RGB uint8
            if raw_row.ndim == 3:
                return np.array(raw_row)
            # Handle compress_len padding (qpos-format files)
            if self._compress_len is not None:
                try:
                    cam_idx = self.CAMERAS.index(camera)
                    actual_len = int(self._compress_len[cam_idx, frame_idx])
                    raw_row = raw_row[:actual_len]
                except (ValueError, IndexError):
                    pass
            if len(raw_row) == 0:
                return None
            img = cv2.imdecode(np.frombuffer(raw_row, dtype=np.uint8), cv2.IMREAD_COLOR)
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


class URDFRobotLoader:
    """Generic URDF-based robot loader for Rerun visualization.

    Parses any URDF file, builds a nested entity-path hierarchy that mirrors
    the URDF kinematic tree, and logs transforms WITHOUT parent_frame/child_frame
    so that Rerun relies purely on entity-path nesting for transform inheritance.

    Supports arbitrary joint chains (fixed, prismatic, revolute), mimic joints
    (auto-computed), per-instance color tinting, and a composable base_transform.
    Multiple instances of the same URDF (e.g. left/right arm) are safe because
    entity paths are distinct and no global frame names are emitted.
    """

    def __init__(self, urdf_path: str):
        from rerun.urdf import UrdfTree
        self._urdf_path = Path(urdf_path)
        self._urdf_dir = self._urdf_path.parent
        self.base_transform = np.eye(4)

        # Parse URDF XML for mesh paths and mimic joints
        xml_tree = ET.parse(str(self._urdf_path))
        xml_root = xml_tree.getroot()

        self._link_meshes: dict[str, Path] = {}
        for link_elem in xml_root.findall('link'):
            link_name = link_elem.get('name')
            visual = link_elem.find('visual')
            if visual is not None:
                mesh_elem = visual.find('geometry/mesh')
                if mesh_elem is not None:
                    rel_path = mesh_elem.get('filename')
                    self._link_meshes[link_name] = (self._urdf_dir / rel_path).resolve()

        self._mimic_map: dict[str, tuple] = {}  # joint_name -> (primary, mult, offset)
        for joint_elem in xml_root.findall('joint'):
            mimic_elem = joint_elem.find('mimic')
            if mimic_elem is not None:
                self._mimic_map[joint_elem.get('name')] = (
                    mimic_elem.get('joint'),
                    float(mimic_elem.get('multiplier', '1.0')),
                    float(mimic_elem.get('offset', '0.0')),
                )

        # Parse with rerun UrdfTree for joint structure
        self._tree = UrdfTree.from_file_path(str(self._urdf_path))

        self._fixed_joints = []
        self._actuated_joints = []
        self._mimic_joints = []
        for joint in self._tree.joints():
            if joint.name in self._mimic_map:
                self._mimic_joints.append(joint)
            elif joint.joint_type == 'fixed':
                self._fixed_joints.append(joint)
            else:
                self._actuated_joints.append(joint)

        # Build link_name -> relative entity path by walking the kinematic tree
        self._link_paths = self._build_link_paths()

    def _build_link_paths(self) -> dict[str, str]:
        """Walk URDF kinematic tree to build link_name -> nested entity path."""
        root_name = self._tree.root_link().name
        children_map: dict[str, list[str]] = {}
        for joint in self._tree.joints():
            children_map.setdefault(joint.parent_link, []).append(joint.child_link)

        link_paths: dict[str, str] = {root_name: ""}
        queue = [root_name]
        while queue:
            current = queue.pop(0)
            for child in children_map.get(current, []):
                parent_path = link_paths[current]
                link_paths[child] = f"{parent_path}/{child}" if parent_path else child
                queue.append(child)
        return link_paths

    @staticmethod
    def _rpy_to_xyzw(roll: float, pitch: float, yaw: float) -> tuple:
        """Convert RPY euler angles to quaternion (x, y, z, w)."""
        cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        return (
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        )

    @staticmethod
    def _qmul(q1: tuple, q2: tuple) -> tuple:
        """Multiply two (x, y, z, w) quaternions."""
        x1, y1, z1, w1 = q1
        x2, y2, z2, w2 = q2
        return (
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2,
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
        )

    def _log_joint_transform(self, entity_path: str, joint,
                             q: float = 0.0, static: bool = False):
        """Compute and log a joint transform without parent_frame/child_frame."""
        jtype = joint.joint_type
        ox, oy, oz = joint.origin_xyz
        roll, pitch, yaw = joint.origin_rpy
        has_rot = (roll != 0.0 or pitch != 0.0 or yaw != 0.0)

        if jtype == 'fixed':
            quat = rr.Quaternion(xyzw=self._rpy_to_xyzw(roll, pitch, yaw)) if has_rot else None
            rr.log(entity_path,
                   rr.Transform3D(translation=(ox, oy, oz), rotation=quat),
                   static=static)

        elif jtype == 'prismatic':
            q = float(np.clip(q, joint.limit_lower, joint.limit_upper))
            ax, ay, az = joint.axis
            trans = (ox + ax * q, oy + ay * q, oz + az * q)
            quat = rr.Quaternion(xyzw=self._rpy_to_xyzw(roll, pitch, yaw)) if has_rot else None
            rr.log(entity_path,
                   rr.Transform3D(translation=trans, rotation=quat),
                   static=static)

        elif jtype in ('revolute', 'continuous'):
            if jtype == 'revolute':
                q = float(np.clip(q, joint.limit_lower, joint.limit_upper))
            q_origin = self._rpy_to_xyzw(roll, pitch, yaw)
            half = q / 2.0
            sh, ch = math.sin(half), math.cos(half)
            ax, ay, az = joint.axis
            q_dyn = (ax * sh, ay * sh, az * sh, ch)
            combined = self._qmul(q_origin, q_dyn)
            rr.log(entity_path,
                   rr.Transform3D(translation=(ox, oy, oz),
                                  rotation=rr.Quaternion(xyzw=combined)),
                   static=static)

    def log_static_meshes(self, entity_path_prefix: str,
                          albedo_factor: Optional[list] = None):
        """Log all visual meshes and fixed joint transforms as static entities."""
        # Only fixed joints get static transforms; actuated/mimic joints are
        # handled by log_joint_transforms() so that temporal updates take effect.
        for joint in self._fixed_joints:
            path = f"{entity_path_prefix}/{self._link_paths[joint.child_link]}"
            self._log_joint_transform(path, joint, q=0.0, static=True)

        # Meshes: log as Asset3D under each link's nested path
        for link_name, mesh_path in self._link_meshes.items():
            if link_name not in self._link_paths:
                continue
            rr.log(f"{entity_path_prefix}/{self._link_paths[link_name]}/mesh",
                   rr.Asset3D(path=str(mesh_path), albedo_factor=albedo_factor),
                   static=True)

    def log_joint_transforms(self, entity_path_prefix: str,
                             joint_values: dict):
        """Update actuated joint transforms. Mimic joints auto-computed."""
        all_values = dict(joint_values)
        for mimic_name, (primary, mult, offset) in self._mimic_map.items():
            if primary in all_values and mimic_name not in all_values:
                all_values[mimic_name] = mult * all_values[primary] + offset

        for joint in self._actuated_joints + self._mimic_joints:
            if joint.name in all_values:
                q = all_values[joint.name]
                path = f"{entity_path_prefix}/{self._link_paths[joint.child_link]}"
                self._log_joint_transform(path, joint, q=q)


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
    """Load and render robot arm meshes from a URDF using yourdfpy.

    Legacy loader kept for Docs/ test scripts. Prefer URDFRobotLoader for new code.
    """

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


# def get_two_arm_iks(
#     robot_model: RobotModel,
#     gripper_base_new: np.ndarray,
#     left_pose: np.ndarray,
#     right_pose: np.ndarray,
#     prev_left: Optional[np.ndarray] = None,
#     prev_right: Optional[np.ndarray] = None,
# ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
#     """Solve IK for both arms independently. Returns (left_joints, right_joints).

#     Each element is None on IK failure; caller should fall back to prev joints.
#     """
#     robot_match_pose = np.eye(4)
#     robot_match_pose[:3, 3] = np.array([0.15, 0.3, 0.2])

#     inv_base = np.linalg.inv(gripper_base_new)
#     new_left = inv_base @ left_pose
#     new_right = inv_base @ right_pose

#     right_target = robot_match_pose @ new_right

#     left_robot_pose = np.eye(4)
#     left_robot_pose[:3, 3] = np.array([0., 0.6, 0.])
#     left_target = np.linalg.inv(left_robot_pose) @ robot_match_pose @ new_left


#     right_joints, right_success = robot_model.ik(right_target, rest_pose=prev_right)
#     left_joints, left_success = robot_model.ik(left_target, rest_pose=prev_left)

#     return (left_joints if left_success else None,
#             right_joints if right_success else None)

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

    right_target= right_pose
    left_target = left_pose

    right_joints, right_success = robot_model.ik(right_target, rest_pose=prev_right)
    left_joints, left_success = robot_model.ik(left_target, rest_pose=prev_left)

    return (left_joints if left_success else None,
            right_joints if right_success else None)
