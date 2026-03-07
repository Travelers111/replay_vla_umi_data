#!/usr/bin/env python3
"""
UMI Robot Data Loader

Loads dual-arm UMI robot trajectory data from HDF5 files, including:
- Robot state (position, 6D rotation, gripper angle)
- Camera images (overhead + wrist cameras)
- Gripper meshes from STL files
"""

import h5py
import numpy as np
import cv2
import trimesh
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Tuple, Optional


# ============================================================================
# Section 1: HDF5 Data Loader
# ============================================================================

class UMIDataLoader:
    """Load and parse HDF5 data from UMI robot collections."""

    def __init__(self, hdf5_path: str):
        """Initialize loader with HDF5 file path."""
        self.hdf5_path = Path(hdf5_path)
        self.file = None
        self.num_frames = None

    def __enter__(self):
        """Context manager entry."""
        self.file = h5py.File(self.hdf5_path, 'r')
        self.num_frames = len(self.file['state/6d_rot/left'])
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        if self.file:
            self.file.close()

    def get_num_frames(self) -> int:
        """Get total number of frames in dataset."""
        if self.file is None:
            raise RuntimeError("HDF5 file not open. Use 'with' statement.")
        return self.num_frames

    def get_state(self, frame_idx: int, arm: str) -> np.ndarray:
        """
        Get state vector for given frame and arm.

        Args:
            frame_idx: Frame index
            arm: "left" or "right"

        Returns:
            State vector (10,): [x, y, z, rot_6d (6 values), gripper_angle]
        """
        if self.file is None:
            raise RuntimeError("HDF5 file not open. Use 'with' statement.")
        state = self.file[f'state/6d_rot/{arm}'][frame_idx]
        return np.array(state, dtype=np.float64)

    def get_image(self, frame_idx: int, camera: str) -> Optional[np.ndarray]:
        """
        Get image for given frame and camera.

        Args:
            frame_idx: Frame index
            camera: "cam_high", "cam_left_wrist", or "cam_right_wrist"

        Returns:
            RGB image array, or None if frame not available
        """
        if self.file is None:
            raise RuntimeError("HDF5 file not open. Use 'with' statement.")

        try:
            jpeg_data = self.file[f'observations/images/{camera}'][frame_idx]
            if len(jpeg_data) == 0:
                return None

            img = cv2.imdecode(np.frombuffer(jpeg_data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return None

            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        except Exception:
            return None


# ============================================================================
# Section 2: 6D Rotation Converter
# ============================================================================

def rotation_6d_to_matrix(rot_6d: np.ndarray) -> np.ndarray:
    """
    Convert 6D rotation representation to 3x3 rotation matrix.

    The 6D representation contains the first two rows of a rotation matrix.
    Uses Gram-Schmidt orthonormalization for numerical stability.

    Args:
        rot_6d: Array of shape (6,) containing first two rows of rotation matrix

    Returns:
        3x3 rotation matrix
    """
    row1 = rot_6d[:3].astype(np.float64)
    row2 = rot_6d[3:6].astype(np.float64)

    row1 = row1 / (np.linalg.norm(row1) + 1e-8)
    row2 = row2 - np.dot(row1, row2) * row1
    row2 = row2 / (np.linalg.norm(row2) + 1e-8)
    row3 = np.cross(row1, row2)

    return np.row_stack([row1, row2, row3])


def matrix_to_quaternion(rotation_matrix: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Convert 3x3 rotation matrix to quaternion (w, x, y, z).

    Args:
        rotation_matrix: 3x3 rotation matrix

    Returns:
        Quaternion (w, x, y, z)
    """
    trace = np.trace(rotation_matrix)

    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (rotation_matrix[2, 1] - rotation_matrix[1, 2]) * s
        y = (rotation_matrix[0, 2] - rotation_matrix[2, 0]) * s
        z = (rotation_matrix[1, 0] - rotation_matrix[0, 1]) * s
    elif rotation_matrix[0, 0] > rotation_matrix[1, 1] and rotation_matrix[0, 0] > rotation_matrix[2, 2]:
        s = 2.0 * np.sqrt(1.0 + rotation_matrix[0, 0] - rotation_matrix[1, 1] - rotation_matrix[2, 2])
        w = (rotation_matrix[2, 1] - rotation_matrix[1, 2]) / s
        x = 0.25 * s
        y = (rotation_matrix[0, 1] + rotation_matrix[1, 0]) / s
        z = (rotation_matrix[0, 2] + rotation_matrix[2, 0]) / s
    elif rotation_matrix[1, 1] > rotation_matrix[2, 2]:
        s = 2.0 * np.sqrt(1.0 + rotation_matrix[1, 1] - rotation_matrix[0, 0] - rotation_matrix[2, 2])
        w = (rotation_matrix[0, 2] - rotation_matrix[2, 0]) / s
        x = (rotation_matrix[0, 1] + rotation_matrix[1, 0]) / s
        y = 0.25 * s
        z = (rotation_matrix[1, 2] + rotation_matrix[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + rotation_matrix[2, 2] - rotation_matrix[0, 0] - rotation_matrix[1, 1])
        w = (rotation_matrix[1, 0] - rotation_matrix[0, 1]) / s
        x = (rotation_matrix[0, 2] + rotation_matrix[2, 0]) / s
        y = (rotation_matrix[1, 2] + rotation_matrix[2, 1]) / s
        z = 0.25 * s

    return (w, x, y, z)


# ============================================================================
# Section 3: STL Mesh Loader
# ============================================================================

class GripperMeshLoader:
    """Load and compose gripper meshes from STL files."""

    def __init__(self, mesh_dir: str):
        """
        Initialize mesh loader.

        Args:
            mesh_dir: Directory containing STL mesh files
        """
        self.mesh_dir = Path(mesh_dir)
        self.base_mesh = None
        self.finger_left_mesh = None
        self.finger_right_mesh = None
        self.base_rotation = self._parse_urdf_base_rotation()
        self._load_meshes()

    def _parse_urdf_base_rotation(self) -> np.ndarray:
        """Parse the world_to_base joint rotation from the URDF file."""
        urdf_path = self.mesh_dir.parent.parent / "urdf" / "arx_umi.urdf"
        tree = ET.parse(str(urdf_path))
        root = tree.getroot()

        for joint in root.findall("joint"):
            if joint.get("name") == "world_to_base":
                origin = joint.find("origin")
                rpy = [float(v) for v in origin.get("rpy").split()]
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
        """Load STL mesh files."""
        self.base_mesh = trimesh.load(str(self.mesh_dir / "umi_arx_gripper_base.STL"))
        self.finger_left_mesh = trimesh.load(str(self.mesh_dir / "umi_home_finger_left.STL"))
        self.finger_right_mesh = trimesh.load(str(self.mesh_dir / "umi_home_finger_right.STL"))

    def get_gripper_mesh(self, gripper_angle: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compose gripper mesh with fingers positioned based on gripper angle.

        Args:
            gripper_angle: Gripper joint angle (0 to 0.044 meters)

        Returns:
            Tuple of (vertices, faces) for composed gripper mesh
        """
        gripper_angle = np.clip(float(gripper_angle), 0, 0.044)

        left_transform = np.eye(4)
        left_transform[0, 3] = 0.08657
        left_transform[1, 3] = gripper_angle

        right_transform = np.eye(4)
        right_transform[0, 3] = 0.08657
        right_transform[1, 3] = -gripper_angle

        left_finger = self.finger_left_mesh.copy()
        left_finger.apply_transform(left_transform)

        right_finger = self.finger_right_mesh.copy()
        right_finger.apply_transform(right_transform)

        combined = trimesh.util.concatenate([self.base_mesh, left_finger, right_finger])
        vertices = (self.base_rotation @ combined.vertices.T).T

        return vertices.astype(np.float32), combined.faces.astype(np.uint32)


if __name__ == "__main__":
    import argparse
    import rerun as rr
    import rerun.blueprint as rrb

    parser = argparse.ArgumentParser(description="Visualize UMI robot trajectory data")
    rr.script_add_args(parser)
    parser.add_argument("--hdf5-file", type=str, help="Path to HDF5 file")
    parser.add_argument(
        "--mesh-dir",
        type=str,
        default="/home/jqh/code/rerun_code/umi/gripper_model/meshes/arx_umi",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    if args.hdf5_file:
        hdf5_path = args.hdf5_file
    else:
        data_dir = Path("/home/jqh/data/nas/compressed_data/umi/folding_skirt_sz_20260212_compressed")
        hdf5_files = sorted(data_dir.glob("collection_*.hdf5"))
        hdf5_path = str(hdf5_files[0])

    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Spatial3DView(name="Robot Workspace", origin="/world"),
            rrb.Horizontal(
                rrb.Spatial2DView(name="cam_high", origin="/cameras/cam_high"),
                rrb.Spatial2DView(name="cam_left_wrist", origin="/cameras/cam_left_wrist"),
                rrb.Spatial2DView(name="cam_right_wrist", origin="/cameras/cam_right_wrist"),
            ),
            row_shares=[3, 2],
        ),
        rrb.TimePanel(state="expanded"),
    )
    rr.script_setup(args, "umi_trajectory_visualization", default_blueprint=blueprint)
    #rr.send_blueprint(blueprint, make_active=True, make_default=True)


    mesh_loader = GripperMeshLoader(args.mesh_dir)

    with UMIDataLoader(hdf5_path) as loader:
        num_frames = loader.get_num_frames()
        max_frames = min(args.max_frames or num_frames, num_frames)
        print(f"Frames: {num_frames}, processing: {max_frames}")

        trajectory_left: list = []
        trajectory_right: list = []

        for frame_idx in range(max_frames):
            rr.set_time("frame", sequence=frame_idx)

            for arm, color, trajectory in [
                ("left",  [200, 200, 255, 255], trajectory_left),
                ("right", [255, 200, 200, 255], trajectory_right),
            ]:
                state = loader.get_state(frame_idx, arm)
                pos = state[:3]
                rot_6d = state[3:9]
                gripper_angle = state[9] * 0.044 / 82.0

                rot_matrix = rotation_6d_to_matrix(rot_6d)
                w, x, y, z = matrix_to_quaternion(rot_matrix)

                rr.log(
                    f"world/{arm}_arm/gripper",
                    rr.Transform3D(
                        translation=pos,
                        rotation=rr.Quaternion(xyzw=(x, y, z, w)),
                    ),
                )

                vertices, faces = mesh_loader.get_gripper_mesh(gripper_angle)
                vertex_colors = np.tile(color, (len(vertices), 1)).astype(np.uint8)
                rr.log(
                    f"world/{arm}_arm/gripper/mesh",
                    rr.Mesh3D(vertex_positions=vertices, triangle_indices=faces, vertex_colors=vertex_colors),
                )

                trajectory.append(pos.copy())
                if len(trajectory) > 1:
                    trail_color = [0, 0, 255] if arm == "left" else [255, 0, 0]
                    rr.log(
                        f"world/{arm}_arm/trajectory",
                        rr.Points3D(np.array(trajectory), colors=trail_color),
                    )

            if frame_idx == 0:
                rr.log(
                    "world/origin",
                    rr.Arrows3D(
                        origins=[[0, 0, 0]] * 3,
                        vectors=[[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
                        colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                    ),
                )

            for camera_name in ["cam_high", "cam_left_wrist", "cam_right_wrist"]:
                img = loader.get_image(frame_idx, camera_name)
                if img is not None:
                    rr.log(f"cameras/{camera_name}", rr.Image(img))

            if (frame_idx + 1) % 50 == 0:
                print(f"  {frame_idx + 1}/{max_frames}")

    rr.script_teardown(args)
