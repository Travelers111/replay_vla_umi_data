#!/usr/bin/env python3
"""
3D Trajectory Visualization Script using Open3D GUI

Fast visualization of dual-arm robot trajectory data from HDF5 files.
Uses Open3D's native gui module for unified UI with 3D scene and camera images.
"""

import argparse
from pathlib import Path
from io import BytesIO
import xml.etree.ElementTree as ET

import yourdfpy

import h5py
import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
from PIL import Image
from utils import rotation_6d_to_matrix, pose_9d_to_matrix

import pinocchio as pin
import os
from scipy.spatial.transform import Rotation as Rot


def rpy_to_rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert roll-pitch-yaw angles to rotation matrix.

    Args:
        roll: Rotation around X axis (radians)
        pitch: Rotation around Y axis (radians)
        yaw: Rotation around Z axis (radians)

    Returns:
        3x3 rotation matrix R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    """
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    # R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    return np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp,   cp*sr,            cp*cr]
    ])


def parse_gripper_urdf(urdf_path: str) -> dict:
    """Parse URDF to extract mesh paths and transforms.

    Args:
        urdf_path: Path to the URDF file

    Returns:
        dict with:
            - base_mesh: Path to base mesh file
            - left_finger_mesh: Path to left finger mesh file
            - right_finger_mesh: Path to right finger mesh file
            - world_to_base_rpy: (roll, pitch, yaw) tuple
            - finger_joint_origin: np.array([x, y, z])
            - joint_limit_upper: float
    """
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    urdf_dir = Path(urdf_path).parent

    config = {}

    # Find world_to_base joint for the fixed transform
    for joint in root.findall('joint'):
        if joint.get('name') == 'world_to_base':
            origin = joint.find('origin')
            if origin is not None:
                rpy = origin.get('rpy', '0 0 0')
                config['world_to_base_rpy'] = tuple(map(float, rpy.split()))

    # Find mesh files from link visual elements
    for link in root.findall('link'):
        name = link.get('name')
        visual = link.find('visual')
        if visual is not None:
            mesh = visual.find('geometry/mesh')
            if mesh is not None:
                mesh_path = mesh.get('filename')
                # Resolve relative path
                full_path = (urdf_dir / mesh_path).resolve()
                if 'base' in name:
                    config['base_mesh'] = full_path
                elif 'left' in name:
                    config['left_finger_mesh'] = full_path
                elif 'right' in name:
                    config['right_finger_mesh'] = full_path

    # Find finger joint parameters (use left joint as reference)
    for joint in root.findall('joint'):
        if 'left' in joint.get('name', '') and joint.get('type') == 'prismatic':
            origin = joint.find('origin')
            if origin is not None:
                xyz = origin.get('xyz', '0 0 0')
                config['finger_joint_origin'] = np.array(list(map(float, xyz.split())))
            limit = joint.find('limit')
            if limit is not None:
                config['joint_limit_upper'] = float(limit.get('upper', 0.044))
            break

    return config


class URDFRobotVisualizerFast:
    """使用yourdfpy读取urdf,根据joints更新机械臂状态并快速生成Open3D几何体的机械臂可视化类
    """
    def __init__(self, color: np.ndarray = None, urdf_path = \
                 '/home/ubuntu/Documents/urdf/arx_description/urdf/R5a.urdf', scale: float = 1.0):
        """Initialize robot using URDF.

        Args:
            color: RGB color array (0-1 range)
        """
        self.color = color if color is not None else np.array([0.5, 0.5, 0.5])
        self.URDF_PATH = Path(urdf_path)

        # Parse URDF for configuration
        self.urdf = yourdfpy.URDF.load(urdf_path)
        self.scale = scale

    def create_urdf_geometry(self, pose: np.ndarray,
                        joints: dict) -> o3d.geometry.TriangleMesh:
        """Create combined geometry for the robot.

        Args:
            robot base pose: 4x4 transformation matrix
            joints: Dictionary of joint angles

        Returns:
            Open3D TriangleMesh (combined robot + fingers), Open3D mesh
        """

        # Transform base mesh
        urdf = self.urdf
        urdf.update_cfg(joints)
        mesh = urdf.scene.to_mesh()
        geometry = o3d.geometry.TriangleMesh()
        geometry.vertices = o3d.utility.Vector3dVector(mesh.vertices)
        geometry.triangles = o3d.utility.Vector3iVector(mesh.faces)
        geometry.compute_vertex_normals()
        geometry.paint_uniform_color(self.color)
        geometry.scale(self.scale, center=[0, 0, 0])
        geometry.transform(pose)

        return geometry

class URDFGripperVisualizerFast:
    """Fast gripper visualization using URDF config + direct STL loading.

    Parses the URDF at initialization to get mesh paths, world-to-base transform,
    and joint parameters. Then uses direct STL loading and manual transforms for
    fast per-frame updates (~10-20x speedup over full URDF scene graph updates).
    """

    # URDF file path
    #URDF_PATH = Path(__file__).parent.parent / 'gripper_model' / 'urdf' / 'arx_umi.urdf'

    # Joint limits
    JOINT_LIMIT_LOWER = 0.0

    # Data gripper angle range (in degrees, empirically determined)
    DATA_GRIPPER_MIN = 0.0
    DATA_GRIPPER_MAX = 90.0

    def __init__(self, color: np.ndarray = None, urdf_path = \
                 '/home/jqh/code/foundation_model/easy-mirro/gripper_model/urdf/arx_umi.urdf'):
        """Initialize gripper with URDF-configured STL meshes.

        Args:
            color: RGB color array (0-1 range)
        """
        self.color = color if color is not None else np.array([0.5, 0.5, 0.5])
        self.URDF_PATH = Path(urdf_path)

        # Parse URDF for configuration
        config = parse_gripper_urdf(str(self.URDF_PATH))

        # Store joint parameters from URDF
        self.finger_origin = config.get('finger_joint_origin', np.array([0.08657, 0.0, 0.0]))
        self.joint_limit_upper = config.get('joint_limit_upper', 0.044)

        # Compute world-to-base rotation matrix from URDF
        rpy = config.get('world_to_base_rpy', (0, 0, 0))
        self.world_to_base_rotation = rpy_to_rotation_matrix(*rpy)

        # Load meshes from URDF-specified paths
        self.base_mesh = o3d.io.read_triangle_mesh(str(config['base_mesh']))
        self.left_finger_mesh = o3d.io.read_triangle_mesh(str(config['left_finger_mesh']))
        self.right_finger_mesh = o3d.io.read_triangle_mesh(str(config['right_finger_mesh']))

        # Pre-transform vertices by world-to-base rotation (do this once)
        self.base_vertices = (np.asarray(self.base_mesh.vertices) @ self.world_to_base_rotation.T).copy()
        self.left_vertices = (np.asarray(self.left_finger_mesh.vertices) @ self.world_to_base_rotation.T).copy()
        self.right_vertices = (np.asarray(self.right_finger_mesh.vertices) @ self.world_to_base_rotation.T).copy()

        # Also transform the finger origin by world-to-base rotation
        self.finger_origin = self.world_to_base_rotation @ self.finger_origin

        # Transform the joint axis (Y-axis in URDF base frame) to world frame
        # Left finger moves along +Y, right along -Y in base frame
        self.finger_axis = self.world_to_base_rotation @ np.array([0.0, 1.0, 0.0])

        # Cache triangles (these don't change)
        self.base_triangles = np.asarray(self.base_mesh.triangles).copy()
        self.left_triangles = np.asarray(self.left_finger_mesh.triangles).copy()
        self.right_triangles = np.asarray(self.right_finger_mesh.triangles).copy()

    def _gripper_angle_to_joint_position(self, gripper_angle: float) -> float:
        """Convert data gripper angle to URDF joint position."""
        normalized = np.clip(
            (gripper_angle - self.DATA_GRIPPER_MIN) /
            (self.DATA_GRIPPER_MAX - self.DATA_GRIPPER_MIN),
            0.0, 1.0
        )
        return self.JOINT_LIMIT_LOWER + normalized * (self.joint_limit_upper - self.JOINT_LIMIT_LOWER)

    def _transform_vertices(self, vertices: np.ndarray, position: np.ndarray,
                           rotation_matrix: np.ndarray) -> np.ndarray:
        """Apply rigid transform to vertices.

        Args:
            vertices: (N, 3) array of vertex positions
            position: (3,) translation vector
            rotation_matrix: (3, 3) rotation matrix

        Returns:
            Transformed vertices (N, 3)
        """
        # v' = R @ v + t
        return (vertices @ rotation_matrix.T) + position

    def _create_mesh_from_vertices(self, transformed_vertices: np.ndarray,
                                   triangles: np.ndarray) -> o3d.geometry.TriangleMesh:
        """Create Open3D mesh from transformed vertices."""
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(transformed_vertices)
        mesh.triangles = o3d.utility.Vector3iVector(triangles)
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color(self.color)
        return mesh

    def create_geometry(self, position: np.ndarray, rotation_matrix: np.ndarray,
                        gripper_angle: float) -> o3d.geometry.TriangleMesh:
        """Create combined geometry for the gripper.

        Args:
            position: 3D position
            rotation_matrix: 3x3 rotation matrix
            gripper_angle: Gripper angle from data

        Returns:
            Open3D TriangleMesh (combined base + fingers)
        """
        joint_pos = self._gripper_angle_to_joint_position(gripper_angle)

        # Transform base mesh
        base_transformed = self._transform_vertices(
            self.base_vertices, position, rotation_matrix
        )

        # Calculate finger positions
        # Fingers move along the transformed joint axis (originally Y-axis in URDF base frame)
        left_finger_offset = self.finger_origin + joint_pos * self.finger_axis
        right_finger_offset = self.finger_origin - joint_pos * self.finger_axis

        # Transform offsets to world frame and add base position
        left_finger_pos = position + rotation_matrix @ left_finger_offset
        right_finger_pos = position + rotation_matrix @ right_finger_offset

        # Transform finger meshes
        left_transformed = self._transform_vertices(
            self.left_vertices, left_finger_pos, rotation_matrix
        )
        right_transformed = self._transform_vertices(
            self.right_vertices, right_finger_pos, rotation_matrix
        )

        # Combine all meshes into one for efficiency
        # Concatenate vertices
        all_vertices = np.vstack([
            base_transformed,
            left_transformed,
            right_transformed
        ])

        # Adjust triangle indices for concatenated vertices
        n_base = len(self.base_vertices)
        n_left = len(self.left_vertices)

        left_triangles_offset = self.left_triangles + n_base
        right_triangles_offset = self.right_triangles + n_base + n_left

        all_triangles = np.vstack([
            self.base_triangles,
            left_triangles_offset,
            right_triangles_offset
        ])

        return self._create_mesh_from_vertices(all_vertices, all_triangles)


class RobotModel():
    # modified from pinocchio, Faster execution can be modified to c++
    def __init__(self, urdf, link_id=7, dof=7, eps = 1e-4, IT_MAX = 1000,  DT = 1e-1, damp = 1e-12):
        # init: DT = 1e-1, damp = 1e-12
        self.model = pin.buildModelsFromUrdf(urdf,package_dirs=[os.path.dirname(os.path.abspath(urdf))])[0]
        self.data = self.model.createData()
        
        self.eps = eps
        self.IT_MAX = IT_MAX
        self.DT = DT
        self.damp = damp
        self.link_id = link_id
        self.dof = dof
        
        self.joint_limits_high = self.model.upperPositionLimit
        self.joint_limits_low = self.model.lowerPositionLimit
    

    def get_all_iks(self, pose, last_joints=None, init_joints=None, sample_num: int=100):
        # TODO
        link_position = pose[:3,3].astype(np.float64)
        link_quat = Rot.from_matrix(pose[:3,:3]).as_quat().astype(np.float64)
        init_joints = np.random.rand(sample_num, self.dof) * (self.joint_limits_high - self.joint_limits_low) + self.joint_limits_low
        init_joints = init_joints.astype(np.float64)
        ik_result = []
        for i in range(sample_num):
            joint_pinocchio_one, success = self.inverse_kinematics(link_position, link_quat, rest_pose=init_joints[i])
            if success:
                ik_result.append(joint_pinocchio_one)
        

    def forward_kinematics(self, q):
        pin.forwardKinematics(self.model, self.data, q)
        # pin.updateFramePlacements(self.model, self.data)
        return self.data.oMi[self.link_id].translation, self.data.oMi[self.link_id].rotation
    
    def ik(self, pose, rest_pose=None, verbose=False):
        link_position = pose[:3,3].astype(np.float64)
        link_quat = Rot.from_matrix(pose[:3,:3]).as_quat().astype(np.float64)
        return self.inverse_kinematics(link_position, link_quat, rest_pose=rest_pose, verbose=verbose)
    
    def inverse_kinematics(self, link_pos, link_quat, rest_pose=None, verbose=False):
        rot = Rot.from_quat(link_quat).as_matrix()
        oMdes = pin.SE3(rot, link_pos)
        q = rest_pose if rest_pose is not None else pin.neutral(self.model)
        i = 0
        JOINT_ID = self.link_id
        while True:
            pin.forwardKinematics(self.model, self.data, q)
            iMd = self.data.oMi[JOINT_ID].actInv(oMdes)
            err = pin.log(iMd).vector  # in joint frame
            if np.linalg.norm(err) < self.eps:
                success = True
                break
            if i >= self.IT_MAX:
                success = False
                break
            J = pin.computeJointJacobian(self.model, self.data, q, JOINT_ID)  # in joint frame
            J = -np.dot(pin.Jlog6(iMd.inverse()), J)
            v = -J.T.dot(np.linalg.solve(J.dot(J.T) + self.damp * np.eye(6), err))
            q = pin.integrate(self.model, q, v * self.DT)
            q = np.clip(q, self.joint_limits_low, self.joint_limits_high)
            if verbose and not i % 10:
                print(f"{i}: error = {err.T}")
            i += 1
        # add 2*pi or subtract 2*pi to clip q to joint limits
        for j in range(len(q)):
            while q[j] <= self.joint_limits_low[j]:
                q[j] += 2 * np.pi
            while q[j] >= self.joint_limits_high[j]:
                q[j] -= 2 * np.pi
        return q.flatten(), success

class TrajectoryVisualizerO3D:
    """Interactive trajectory visualizer using Open3D native GUI."""

    #URDF_PATH = Path(__file__).parent.parent / 'gripper_model' / 'urdf' / 'arx_umi.urdf'

    def __init__(self, data_dir: str, use_qpos: bool = False, show_gripper: bool = True, \
                 umi_urdf_path = '/home/jqh/code/foundation_model/easy-mirro/gripper_model/urdf/arx_umi.urdf',
                 show_robot: bool = False,
                 robot_urdf_path: str = None,
                 plane_offset: np.ndarray = None,
                 tcp_offset: np.ndarray = np.identity(4)):
        self.data_dir = Path(data_dir)
        self.use_qpos = use_qpos
        self.show_gripper = show_gripper
        self.show_robot = show_robot
        self.plane_offset = plane_offset if plane_offset is not None else np.array([0.0, 0.0, 0.0])
        self.tcp_offset = tcp_offset
        self.episode_files = sorted(self.data_dir.glob("collection_*.hdf5"))

        if not self.episode_files:
            raise FileNotFoundError(f"No collection files found in {data_dir}")

        self.UMI_URDF_PATH = Path(umi_urdf_path)
        self.ROBOT_URDF_PATH = Path(robot_urdf_path) if robot_urdf_path is not None else None

        self.num_episodes = len(self.episode_files)
        self.current_episode = 0
        self.current_frame = 0

        # Data for current episode
        self.left_state = None
        self.right_state = None
        self.left_trajectory = None
        self.right_trajectory = None
        self.left_gripper = None
        self.right_gripper = None
        self.images = None
        self.num_frames = 0

        # GUI components
        self.app = None
        self.window = None
        self.widget3d = None
        self.panel = None
        self.info_label = None
        self.frame_slider = None
        self.cam_widgets = {}  # ImageWidgets for cameras
        self.is_playing = False  # Playback state
        self.playback_speed = 1.0  # Playback speed multiplier
        self.play_button = None
        self.speed_combo = None

        # Gripper visualizers
        self.left_gripper_vis = None
        self.right_gripper_vis = None
        # robot visualizers
        self.left_robot_vis = None
        self.right_robot_vis = None

        # Materials for rendering
        self.mat_line = None
        self.mat_line_abnormal = None
        self.mat_sphere_blue = None
        self.mat_sphere_orange = None
        self.mat_gripper_left = None
        self.mat_gripper_right = None
        self.mat_coord = None
        self.mat_grid = None
        self.mat_axis = None
        self.mat_floor = None

        # Annotation state
        self.current_filename = ""  # Current HDF5 filename for display
        self.episode_label = None  # None='No Label', False='Normal', True='Abnormal'
        self.abnormal_periods = []  # List of [start_frame, end_frame] pairs
        self.current_period_start = None  # None=not recording, int=recording from frame

    def load_episode(self, episode_idx: int):
        """Load dual-arm state and image data from HDF5 file."""
        self.current_episode = episode_idx
        self.current_frame = 0

        filepath = self.episode_files[episode_idx]
        self.current_filename = filepath.name

        with h5py.File(filepath, 'r') as f:
            if self.use_qpos:
                qpos = f['observations/qpos'][:]
                self.left_state = qpos[:, :10]
                self.right_state = qpos[:, 10:]
            else:
                self.left_state = f['state/6d_rot/left'][:]
                self.right_state = f['state/6d_rot/right'][:]
            self.num_frames = self.left_state.shape[0]

            # Load all images
            self.images = {
                'high': [f['observations/images/cam_high'][i] for i in range(self.num_frames)],
                'left_wrist': [f['observations/images/cam_left_wrist'][i] for i in range(self.num_frames)],
                'right_wrist': [f['observations/images/cam_right_wrist'][i] for i in range(self.num_frames)],
            }

            # Load annotations
            self.episode_label = f.attrs.get('Abnormal', None)
            if isinstance(self.episode_label, np.bool_):
                self.episode_label = bool(self.episode_label)
            if 'abnormal_frame_periods' in f:
                self.abnormal_periods = f['abnormal_frame_periods'][:].tolist()
            else:
                self.abnormal_periods = []

        # Extract trajectories and gripper angles
        self.left_trajectory = self.left_state[:, 0:3]
        self.right_trajectory = self.right_state[:, 0:3]
        self.left_gripper = self.left_state[:, 9]
        self.right_gripper = self.right_state[:, 9]

        # Reset recording state
        self.current_period_start = None

        # Update slider range if it exists
        if self.frame_slider is not None:
            self.frame_slider.set_limits(0, self.num_frames - 1)
            self.frame_slider.int_value = 0
        self.left_init_gripper_pose = pose_9d_to_matrix(self.left_state[0,:9]) @ self.tcp_offset
        self.right_init_gripper_pose = pose_9d_to_matrix(self.right_state[0,:9]) @ self.tcp_offset

        self.gripper_base_new = self.create_new_base_gripper(self.left_init_gripper_pose, self.right_init_gripper_pose)
        self.pre_joint_left = [0.0] * 6
        self.pre_joint_right = [0.0] * 6
    
    def create_new_base_gripper(self, left_pose, right_pose):
        # 计算新的坐标系，以两个gripper的连线为y轴，z轴保持不变（垂直向上），x轴通过右手系计算得到
        z = np.array([0,0.,1.])
        new_y = left_pose[:3,3] - right_pose[:3,3]
        new_y_proj = new_y - np.dot(new_y, z) * z

        # 归一化得到 y 轴
        eps = 1e-12
        ny = np.linalg.norm(new_y_proj)
        if ny < eps:
            # 退化情况：left_pose 和 right_pose 的连线几乎平行 z（或重合），无法定义平面内 y
            # 给一个默认 y（也可以换成你更合理的 fallback 逻辑）
            y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            y = new_y_proj / ny

        # 用右手系计算 x：x = y × z
        x = np.cross(y, z)
        nx = np.linalg.norm(x)
        if nx < eps:
            # 理论上 y 与 z 垂直时 x 不会退化；这里是保险
            x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            x = x / nx

        # 再用 x、y 反算一次 z，消除数值误差，保证严格正交：z = x × y
        # z_new = np.cross(x, y)

        # 组装旋转矩阵：列向量为坐标轴（x,y,z）
        R = np.stack([x, y, z], axis=1)  # shape (3,3)

        # 你如果还需要一个 4x4 的齐次变换，这里给出基坐标原点可自行定义：
        # 比如取两点中点作为新坐标系原点
        t = 0.5 * (left_pose[:3,3] + right_pose[:3,3])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R
        T[:3, 3] = t

        return T

    def decode_image(self, jpeg_bytes) -> np.ndarray:
        """Decode JPEG bytes to numpy array."""
        return np.array(Image.open(BytesIO(jpeg_bytes)))

    def _get_label_display(self) -> str:
        """Get episode label for display."""
        if self.episode_label is None:
            return "No Label"
        return "Abnormal" if self.episode_label else "Normal"

    def _get_periods_display(self) -> str:
        """Get abnormal periods count for display."""
        if self.abnormal_periods:
            return f" [{len(self.abnormal_periods)} periods]"
        return ""

    def _get_recording_indicator(self) -> str:
        """Get recording state indicator for display."""
        if self.current_period_start is not None:
            return f" [REC from {self.current_period_start}]"
        return ""

    def _setup_gui(self):
        """Initialize Open3D GUI with unified layout."""
        self.app = gui.Application.instance
        self.app.initialize()

        # Create main window (wider to accommodate 2x larger images)
        self.window = self.app.create_window('Trajectory Visualizer', 1920, 1080)

        # Create 3D scene widget
        self.widget3d = gui.SceneWidget()
        self.widget3d.scene = rendering.Open3DScene(self.window.renderer)
        self.widget3d.scene.set_background([0.9, 0.9, 0.9, 1.0])

        # Setup materials
        self._setup_materials()

        # Setup keyboard callback
        self.widget3d.set_on_key(self._on_key)

        # Create right panel
        self.panel = gui.Vert(0, gui.Margins(10, 10, 10, 10))

        # Info label
        self.info_label = gui.Label("Episode: 0/0  Frame: 0/0")
        self.panel.add_child(self.info_label)

        # Spacer
        self.panel.add_fixed(5)

        # Gripper color labels
        gripper_label_layout = gui.Horiz(5)
        left_color_label = gui.Label("\u25a0 Left Gripper (Blue)")
        left_color_label.text_color = gui.Color(0.3, 0.3, 0.8)
        right_color_label = gui.Label("\u25a0 Right Gripper (Orange)")
        right_color_label.text_color = gui.Color(0.8, 0.5, 0.2)
        gripper_label_layout.add_child(left_color_label)
        gripper_label_layout.add_fixed(15)
        gripper_label_layout.add_child(right_color_label)
        self.panel.add_child(gripper_label_layout)

        # Spacer
        self.panel.add_fixed(10)

        # Frame slider
        slider_layout = gui.Horiz()
        slider_label = gui.Label("Frame:")
        self.frame_slider = gui.Slider(gui.Slider.INT)
        self.frame_slider.set_limits(0, max(1, self.num_frames - 1))
        self.frame_slider.int_value = 0
        self.frame_slider.set_on_value_changed(self._on_slider_changed)
        slider_layout.add_child(slider_label)
        slider_layout.add_child(self.frame_slider)
        self.panel.add_child(slider_layout)

        # Spacer
        self.panel.add_fixed(10)

        # Play controls layout
        play_layout = gui.Horiz(5)

        # Play/Pause button
        self.play_button = gui.Button("Play")
        self.play_button.set_on_clicked(self._on_play_button)
        play_layout.add_child(self.play_button)

        # Speed selector
        speed_label = gui.Label("Speed:")
        play_layout.add_child(speed_label)

        self.speed_combo = gui.Combobox()
        self.speed_combo.add_item("1x")
        self.speed_combo.add_item("2x")
        self.speed_combo.add_item("4x")
        self.speed_combo.add_item("8x")
        #self.speed_combo.add_item("16x")
        self.speed_combo.selected_index = 0
        self.speed_combo.set_on_selection_changed(self._on_speed_changed)
        play_layout.add_child(self.speed_combo)

        self.panel.add_child(play_layout)

        # Spacer
        self.panel.add_fixed(15)

        # Camera image widgets
        for cam_key, cam_label in [('high', 'Camera High'),
                                    ('left_wrist', 'Camera Left Wrist'),
                                    ('right_wrist', 'Camera Right Wrist')]:
            label = gui.Label(cam_label)
            self.panel.add_child(label)

            img_widget = gui.ImageWidget()
            self.cam_widgets[cam_key] = img_widget
            self.panel.add_child(img_widget)
            self.panel.add_fixed(5)

        # Spacer to push controls up
        self.panel.add_stretch()

        # Help text
        help_text = gui.Label("Navigation: ←/→ frame, ↑/↓ episode\n"
                               "Annotation: L=label, M=mark start, K=mark end, U=undo\n"
                               "Other: Space=play/pause, R=reset, T=+10 frames, Esc=quit")
        self.panel.add_child(help_text)

        # Add widgets to window
        self.window.add_child(self.widget3d)
        self.window.add_child(self.panel)

        # Set layout callback
        self.window.set_on_layout(self._on_layout)

        # Setup 3D scene
        self._setup_3d_scene()

        # Setup camera view
        self._setup_camera()

    def _setup_materials(self):
        """Create materials for different geometry types."""
        # Line material (for trajectories) - bold lines
        self.mat_line = rendering.MaterialRecord()
        self.mat_line.shader = "unlitLine"
        self.mat_line.line_width = 5.0

        # Abnormal trajectory material (thicker lines)
        self.mat_line_abnormal = rendering.MaterialRecord()
        self.mat_line_abnormal.shader = "unlitLine"
        self.mat_line_abnormal.line_width = 8.0

        # Grid material (visible gray lines)
        self.mat_grid = rendering.MaterialRecord()
        self.mat_grid.shader = "unlitLine"
        self.mat_grid.line_width = 2.0

        # Axis material (bold colored lines for X and Y axes)
        self.mat_axis = rendering.MaterialRecord()
        self.mat_axis.shader = "unlitLine"
        self.mat_axis.line_width = 3.0

        # Floor material (solid, not transparent)
        self.mat_floor = rendering.MaterialRecord()
        self.mat_floor.shader = "defaultLitTransparency"
        self.mat_floor.base_color = [0.7, 0.7, 0.75, 0.3]

        # Sphere materials
        self.mat_sphere_blue = rendering.MaterialRecord()
        self.mat_sphere_blue.shader = "defaultLit"
        self.mat_sphere_blue.base_color = [0.0, 0.0, 1.0, 1.0]

        self.mat_sphere_orange = rendering.MaterialRecord()
        self.mat_sphere_orange.shader = "defaultLit"
        self.mat_sphere_orange.base_color = [1.0, 0.5, 0.0, 1.0]

        # Gripper materials
        self.mat_gripper_left = rendering.MaterialRecord()
        self.mat_gripper_left.shader = "defaultLit"
        self.mat_gripper_left.base_color = [0.3, 0.3, 0.8, 1.0]

        self.mat_gripper_right = rendering.MaterialRecord()
        self.mat_gripper_right.shader = "defaultLit"
        self.mat_gripper_right.base_color = [0.8, 0.5, 0.2, 1.0]

        # robot materials
        self.mat_robot_left = rendering.MaterialRecord()
        self.mat_robot_left.shader = "defaultLit"
        self.mat_robot_left.base_color = [0.47, 0.59, 0.71, 0.5]

        self.mat_robot_right = rendering.MaterialRecord()
        self.mat_robot_right.shader = "defaultLit"
        self.mat_robot_right.base_color = [0.78, 0.55, 0.31, 0.5]

        self.mat_robot_left_failure_ik = rendering.MaterialRecord()
        self.mat_robot_left_failure_ik.shader = "defaultLit"
        self.mat_robot_left_failure_ik.base_color = [0.47, 0.59, 0.71, 0.1]

        self.mat_robot_right_failure_ik = rendering.MaterialRecord()
        self.mat_robot_right_failure_ik.shader = "defaultLit"
        self.mat_robot_right_failure_ik.base_color = [0.78, 0.55, 0.31, 0.1]

        # Coordinate frame material
        self.mat_coord = rendering.MaterialRecord()
        self.mat_coord.shader = "defaultLit"

    def _setup_3d_scene(self):
        """Add static geometries to 3D scene."""
        # Add origin coordinate frame (with plane_offset)
        origin_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        origin_frame.translate(self.plane_offset)
        self.widget3d.scene.add_geometry("origin_frame", origin_frame, self.mat_coord)

        # Add ground plane grid (with plane_offset)
        ground_plane = self._create_ground_plane(size=1.0, grid_spacing=0.1)
        ground_plane.translate(self.plane_offset)
        self.widget3d.scene.add_geometry("ground_plane", ground_plane, self.mat_grid)

        # Add highlighted X and Y axes (with plane_offset)
        axis_lines = self._create_axis_lines(size=1.0)
        axis_lines.translate(self.plane_offset)
        self.widget3d.scene.add_geometry("axis_lines", axis_lines, self.mat_axis)

        # Add solid floor (with plane_offset)
        floor = self._create_floor(size=1.0)
        floor.translate(self.plane_offset)
        self.widget3d.scene.add_geometry("floor", floor, self.mat_floor)

        # Initialize gripper visualizers (using fast URDF-configured STL approach)
        if self.show_gripper and self.UMI_URDF_PATH.exists():
            self.left_gripper_vis = URDFRobotVisualizerFast(
                color=np.array([0.3, 0.3, 0.8]),
                urdf_path=str(self.UMI_URDF_PATH)
            )
            self.right_gripper_vis = URDFRobotVisualizerFast(
                color=np.array([0.8, 0.5, 0.2]),
                urdf_path=str(self.UMI_URDF_PATH)
            )
        
        if self.show_robot and self.ROBOT_URDF_PATH is not None and self.ROBOT_URDF_PATH.exists():
            # left is gray-blue, right is gray-orange
            self.left_robot_vis = URDFRobotVisualizerFast(
                color=np.array([0.47, 0.59, 0.71]),
                urdf_path=str(self.ROBOT_URDF_PATH)
            )
            self.right_robot_vis = URDFRobotVisualizerFast(
                color=np.array([0.78, 0.55, 0.31]),
                urdf_path=str(self.ROBOT_URDF_PATH)
            )
            self.robot_ik_model = RobotModel(str(self.ROBOT_URDF_PATH), link_id=6)

    def _setup_camera(self):
        """Set up initial camera view."""
        bounds = self.widget3d.scene.bounding_box
        center = bounds.get_center()
        self.widget3d.setup_camera(60.0, bounds, center)

        # Set custom view - look_at requires float32 numpy arrays
        look_center = np.array([0, 0.3, 0], dtype=np.float32)
        eye = np.array([0, -0.8, 0.6], dtype=np.float32)
        up = np.array([0, 0, 1], dtype=np.float32)
        self.widget3d.look_at(look_center, eye, up)

    def _create_ground_plane(self, size: float = 1.0, grid_spacing: float = 0.1):
        """Create a ground plane grid in the XOY (x-y) plane at z=0."""
        points = []
        lines = []
        colors = []
        line_idx = 0

        # Lines parallel to x-axis (skip y=0, will be drawn as axis)
        y = -size
        while y <= size:
            if abs(y) > 0.001:  # Skip the Y=0 line (X-axis)
                points.append([-size, y, 0])
                points.append([size, y, 0])
                lines.append([line_idx, line_idx + 1])
                colors.append([0.6, 0.6, 0.6])
                line_idx += 2
            y += grid_spacing

        # Lines parallel to y-axis (skip x=0, will be drawn as axis)
        x = -size
        while x <= size:
            if abs(x) > 0.001:  # Skip the X=0 line (Y-axis)
                points.append([x, -size, 0])
                points.append([x, size, 0])
                lines.append([line_idx, line_idx + 1])
                colors.append([0.6, 0.6, 0.6])
                line_idx += 2
            x += grid_spacing

        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector(colors)

        return line_set

    def _create_axis_lines(self, size: float = 1.0):
        """Create bold X and Y axis lines."""
        points = [
            # X-axis (red)
            [-size, 0, 0], [size, 0, 0],
            # Y-axis (green)
            [0, -size, 0], [0, size, 0],
        ]
        lines = [[0, 1], [2, 3]]
        colors = [
            [0.8, 0.2, 0.2],  # Red for X
            [0.2, 0.7, 0.2],  # Green for Y
        ]

        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector(colors)

        return line_set

    def _create_floor(self, size: float = 1.0):
        """Create a transparent floor plane."""
        # Create a thin box as floor
        floor = o3d.geometry.TriangleMesh.create_box(
            width=size * 2, height=size * 2, depth=0.001
        )
        # Center it and move to z=0
        floor.translate([-size, -size, -0.001])
        floor.compute_vertex_normals()
        floor.paint_uniform_color([0.8, 0.8, 0.85])
        return floor

    def _on_layout(self, layout_context):
        """Handle window layout."""
        rect = self.window.content_rect
        panel_width = 680  # Wider panel for 2x larger images

        # 3D scene on left
        self.widget3d.frame = gui.Rect(rect.x, rect.y,
                                        rect.width - panel_width, rect.height)
        # Panel on right
        self.panel.frame = gui.Rect(rect.get_right() - panel_width, rect.y,
                                     panel_width, rect.height)

    def _on_key(self, event):
        """Handle keyboard events."""
        if event.type == gui.KeyEvent.Type.DOWN:
            key = event.key
            # Handle arrow keys and special keys
            if key == gui.KeyName.RIGHT:
                self._next_frame()
                return gui.Widget.EventCallbackResult.HANDLED
            elif key == gui.KeyName.LEFT:
                self._prev_frame()
                return gui.Widget.EventCallbackResult.HANDLED
            elif key == gui.KeyName.UP:
                self._next_episode()
                return gui.Widget.EventCallbackResult.HANDLED
            elif key == gui.KeyName.DOWN:
                self._prev_episode()
                return gui.Widget.EventCallbackResult.HANDLED
            elif key == gui.KeyName.ESCAPE:
                self.window.close()
                return gui.Widget.EventCallbackResult.HANDLED
            # Handle character keys (check both upper and lower case)
            elif key in (ord('n'), ord('N')):
                self._next_frame()
                return gui.Widget.EventCallbackResult.HANDLED
            elif key in (ord('p'), ord('P')):
                self._prev_frame()
                return gui.Widget.EventCallbackResult.HANDLED
            elif key in (ord('r'), ord('R')):
                self._reset_episode()
                return gui.Widget.EventCallbackResult.HANDLED
            elif key in (ord('t'), ord('T')):
                self._fast_forward()
                return gui.Widget.EventCallbackResult.HANDLED
            elif key in (ord('a'), ord('A')):
                self._show_all_frames()
                return gui.Widget.EventCallbackResult.HANDLED
            elif key == ord(' '):
                self._toggle_play()
                return gui.Widget.EventCallbackResult.HANDLED
            elif key in (ord('l'), ord('L')):
                self._toggle_episode_label()
                return gui.Widget.EventCallbackResult.HANDLED
            elif key in (ord('m'), ord('M')):
                self._start_abnormal_period()
                return gui.Widget.EventCallbackResult.HANDLED
            elif key in (ord('k'), ord('K')):
                self._end_abnormal_period()
                return gui.Widget.EventCallbackResult.HANDLED
            elif key in (ord('u'), ord('U')):
                self._undo_last_period()
                return gui.Widget.EventCallbackResult.HANDLED

        return gui.Widget.EventCallbackResult.IGNORED

    def _on_slider_changed(self, value):
        """Handle slider value change."""
        new_frame = int(value)
        if new_frame != self.current_frame:
            self.current_frame = new_frame
            self._update_display_async()

    def _on_play_button(self):
        """Handle play/pause button click."""
        self._toggle_play()

    def _on_speed_changed(self, text, index):
        """Handle speed combobox selection change."""
        speed_map = {0: 1.0, 1: 2.0, 2: 4.0, 3: 8.0}# , 4: 16.0}
        self.playback_speed = speed_map.get(index, 1.0)

    def _update_display_async(self):
        """Schedule display update on main thread."""
        def update():
            self.update_display()
        gui.Application.instance.post_to_main_thread(self.window, update)
    

    def get_two_arm_iks(self, left_gripper_pose, right_gripper_pose):
        # 将gripper新的base移动到机器人坐标系下，计算机器人末端相对于gripper base的目标位姿，然后进行IK求解
        robot_match_pose = np.eye(4)
        robot_match_pose[:3,3] = np.array([0.1, 0.3, 0.2])


        new_left_gripper_pose = np.linalg.inv(self.gripper_base_new) @ left_gripper_pose
        new_right_gripper_pose = np.linalg.inv(self.gripper_base_new) @ right_gripper_pose

        right_target_tcp_ik = robot_match_pose @ new_right_gripper_pose

        left_robot_pose = np.eye(4)
        left_robot_pose[:3, 3] = np.array([0., 0.6, 0.])  # Shift left robot to the side for visibility
        left_target_tcp_ik = np.linalg.inv(left_robot_pose) @ robot_match_pose @ new_left_gripper_pose

        
        right_joints, right_success = self.robot_ik_model.ik(right_target_tcp_ik)
        left_joints, left_success = self.robot_ik_model.ik(left_target_tcp_ik)

        if right_success and left_success:
            self.pre_joint_left = left_joints
            self.pre_joint_right = right_joints
            return left_joints, right_joints
        else:
            return None, None

    def update_display(self):
        """Update all geometries for current frame."""
        frame = self.current_frame

        # Get current gripper states
        left_tracker_pose = pose_9d_to_matrix(self.left_state[frame, :9])
        right_tracker_pose = pose_9d_to_matrix(self.right_state[frame, :9])
        left_gripper_pose = left_tracker_pose @ self.tcp_offset
        right_gripper_pose = right_tracker_pose @ self.tcp_offset
        
        left_grip = self.left_gripper[frame]
        right_grip = self.right_gripper[frame]

        # Update trajectory lines
        self._update_trajectory_lines()

        # Update current position spheres
        #self._update_sphere("left_sphere", left_pos, self.mat_sphere_blue)
        #self._update_sphere("right_sphere", right_pos, self.mat_sphere_orange)

        # Update coordinate frames
        self._update_coord_frame("left_coord", left_gripper_pose[:3,3], left_gripper_pose[:3, :3])
        self._update_coord_frame("right_coord", right_gripper_pose[:3,3], right_gripper_pose[:3, :3])
        left_joints, right_joints = self.get_two_arm_iks(left_gripper_pose, right_gripper_pose)
        import time
        t0 = time.time()
        i = 0
        # left_joints, right_joints = None, None
        # while time.time() - t0 < 10:
        #     left_joints, right_joints = self.get_two_arm_iks(left_gripper_pose, right_gripper_pose)
        #     i += 1
        # print(i)
        # import pdb;pdb.set_trace()
        
        # Update gripper meshes
        if self.left_gripper_vis is not None:
            joints = {"arx_umi_left_joint": left_grip/1000./2.}
            geom = self.left_gripper_vis.create_urdf_geometry(left_gripper_pose, joints)
            self._update_geometry("left_gripper", geom, self.mat_gripper_left)

        if self.right_gripper_vis is not None:
            joints = {"arx_umi_right_joint": right_grip/1000./2.}
            geom = self.right_gripper_vis.create_urdf_geometry(right_gripper_pose, joints)
            self._update_geometry("right_gripper", geom, self.mat_gripper_right)

        # Update robot visualizers
        if self.left_robot_vis is not None:
            left_robot_pose = np.eye(4)
            left_robot_pose[:3, 3] = np.array([0., 0.6, 0.])  # Shift left robot to the side for visibility
            # joints={"joint1":0., "joint2":0., "joint3":0., "joint4":0., "joint5":0., "joint6":0., "joint7":0., "joint8":0.}
            if left_joints is None:
                left_joints = self.pre_joint_left
                mat_robot_left = self.mat_robot_left_failure_ik  # Reduce opacity to indicate IK failure
            else:
                mat_robot_left = self.mat_robot_left  # Restore normal opacity
            joints={"joint1":left_joints[0], "joint2":left_joints[1], "joint3":left_joints[2], "joint4":left_joints[3], "joint5":left_joints[4], \
                    "joint6":left_joints[5], "joint7":left_grip/1000./2, "joint8":left_grip/1000./2}
            geom = self.left_robot_vis.create_urdf_geometry(left_robot_pose, joints)
            self._update_geometry("left_robot", geom, mat_robot_left)

        if self.right_robot_vis is not None:
            right_robot_pose = np.eye(4)
            # joints={"joint1":0., "joint2":0., "joint3":0., "joint4":0., "joint5":0., "joint6":0., "joint7":0., "joint8":0.}
            if right_joints is None:
                right_joints = self.pre_joint_right
                mat_robot_right = self.mat_robot_right_failure_ik  # Reduce opacity to indicate IK failure
            else:
                mat_robot_right = self.mat_robot_right  # Restore normal opacity
            joints={"joint1":right_joints[0], "joint2":right_joints[1], "joint3":right_joints[2], "joint4":right_joints[3], "joint5":right_joints[4], \
                    "joint6":right_joints[5], "joint7":right_grip/1000./2, "joint8":right_grip/1000./2}
            # print("robot", right_grip)
            geom = self.right_robot_vis.create_urdf_geometry(right_robot_pose, joints)
            self._update_geometry("right_robot", geom, mat_robot_right)

        # Update images
        self._update_images()

        # Update info label
        self.info_label.text = (
            f"File: {self.current_filename}\n"
            f"Label: {self._get_label_display()}{self._get_periods_display()}\n"
            f"Episode: {self.current_episode}/{self.num_episodes-1}  "
            f"Frame: {self.current_frame}/{self.num_frames-1}{self._get_recording_indicator()}\n"
            f"Gripper L: {left_grip:.2f}  R: {right_grip:.2f}"
        )

        # Update slider (without triggering callback)
        if self.frame_slider.int_value != self.current_frame:
            self.frame_slider.int_value = self.current_frame

    def _update_geometry(self, name: str, geometry, material):
        """Update or add geometry to scene."""
        if self.widget3d.scene.has_geometry(name):
            self.widget3d.scene.remove_geometry(name)
        # Skip geometry with degenerate bounding box to avoid Filament AABB crash
        bbox = geometry.get_axis_aligned_bounding_box()
        if np.max(bbox.get_extent()) < 1e-10:
            return
        self.widget3d.scene.add_geometry(name, geometry, material)

    def _update_trajectory_lines(self):
        """Update trajectory line sets with abnormal highlighting."""
        frame_end = self.current_frame + 1

        def is_abnormal_frame(frame_idx):
            """Check if frame is in any abnormal period or currently recording."""
            for start, end in self.abnormal_periods:
                if start <= frame_idx <= end:
                    return True
            if self.current_period_start is not None and self.current_period_start <= frame_idx:
                return True
            return False

        for arm_name, trajectory, normal_color, abnormal_color in [
            ('left', self.left_trajectory, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            ('right', self.right_trajectory, [1.0, 0.5, 0.0], [1.0, 0.0, 1.0])
        ]:
            if frame_end > 1:
                normal_points = []
                normal_lines = []
                abnormal_points = []
                abnormal_lines = []

                for i in range(frame_end - 1):
                    segment_abnormal = is_abnormal_frame(i) or is_abnormal_frame(i + 1)

                    if segment_abnormal:
                        idx = len(abnormal_points)
                        abnormal_points.extend([trajectory[i], trajectory[i + 1]])
                        abnormal_lines.append([idx, idx + 1])
                    else:
                        idx = len(normal_points)
                        normal_points.extend([trajectory[i], trajectory[i + 1]])
                        normal_lines.append([idx, idx + 1])

                # Render normal segments
                if normal_lines:
                    line_set = o3d.geometry.LineSet()
                    line_set.points = o3d.utility.Vector3dVector(normal_points)
                    line_set.lines = o3d.utility.Vector2iVector(normal_lines)
                    line_set.colors = o3d.utility.Vector3dVector([normal_color] * len(normal_lines))
                    self._update_geometry(f"{arm_name}_trajectory", line_set, self.mat_line)
                else:
                    if self.widget3d.scene.has_geometry(f"{arm_name}_trajectory"):
                        self.widget3d.scene.remove_geometry(f"{arm_name}_trajectory")

                # Render abnormal segments (thicker)
                if abnormal_lines:
                    line_set = o3d.geometry.LineSet()
                    line_set.points = o3d.utility.Vector3dVector(abnormal_points)
                    line_set.lines = o3d.utility.Vector2iVector(abnormal_lines)
                    line_set.colors = o3d.utility.Vector3dVector([abnormal_color] * len(abnormal_lines))
                    self._update_geometry(f"{arm_name}_trajectory_abnormal", line_set, self.mat_line_abnormal)
                else:
                    if self.widget3d.scene.has_geometry(f"{arm_name}_trajectory_abnormal"):
                        self.widget3d.scene.remove_geometry(f"{arm_name}_trajectory_abnormal")
            else:
                # Clean up when no lines
                for suffix in ["", "_abnormal"]:
                    name = f"{arm_name}_trajectory{suffix}"
                    if self.widget3d.scene.has_geometry(name):
                        self.widget3d.scene.remove_geometry(name)

    def _update_sphere(self, name: str, position: np.ndarray, material):
        """Create and update a sphere at position."""
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.015)
        sphere.translate(position)
        sphere.compute_vertex_normals()
        self._update_geometry(name, sphere, material)

    def _update_coord_frame(self, name: str, position: np.ndarray, rotation_matrix: np.ndarray):
        """Update coordinate frame pose."""
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
        pose = np.eye(4)
        pose[:3, :3] = rotation_matrix
        pose[:3, 3] = position
        frame.transform(pose)
        self._update_geometry(name, frame, self.mat_coord)

    def _update_images(self):
        """Update camera images in the panel."""
        for key in ['high', 'left_wrist', 'right_wrist']:
            img = self.decode_image(self.images[key][self.current_frame])
            # Resize for display (fit in panel width) - 2x original size
            pil_img = Image.fromarray(img)
            # Calculate new size maintaining aspect ratio, max width 660 (2x of 330)
            max_width = 660
            ratio = max_width / pil_img.width
            new_size = (max_width, int(pil_img.height * ratio))
            pil_img = pil_img.resize(new_size, Image.LANCZOS)
            img_resized = np.array(pil_img)

            # Convert to Open3D image
            o3d_img = o3d.geometry.Image(img_resized)
            self.cam_widgets[key].update_image(o3d_img)

    def _next_frame(self):
        """Go to next frame."""
        if self.current_frame < self.num_frames - 1:
            self.current_frame += 1
            self.update_display()

    def _toggle_play(self):
        """Toggle play/pause state."""
        import threading
        self.is_playing = not self.is_playing
        if self.is_playing:
            # Event to synchronize with main thread rendering
            self._frame_done_event = threading.Event()
            self._frame_done_event.set()  # Initially set so first frame can proceed
            # Start playback in a background thread
            self._playback_thread = threading.Thread(target=self._playback_loop, daemon=True)
            self._playback_thread.start()

    def _playback_loop(self):
        """Playback loop running in background thread."""
        import time
        while self.is_playing and self.current_frame < self.num_frames - 1:
            # Wait for previous frame to finish rendering before proceeding
            self._frame_done_event.wait()

            if not self.is_playing:
                break

            # Sleep to control frame rate (only if speed < max)
            frame_interval = 1.0 / (60.0 * self.playback_speed)
            if frame_interval > 0.001:  # Only sleep if interval is meaningful
                time.sleep(frame_interval)

            if not self.is_playing:
                break

            # Update frame counter and post display update to main thread
            self.current_frame += int(1 * self.playback_speed)
            self.current_frame = min(self.current_frame, self.num_frames - 1)
            self._frame_done_event.clear()  # Clear before posting

            def update_and_signal():
                self.update_display()
                self._frame_done_event.set()  # Signal that frame is done

            gui.Application.instance.post_to_main_thread(self.window, update_and_signal)

        self.is_playing = False
        

    

    def _prev_frame(self):
        """Go to previous frame."""
        if self.current_frame > 0:
            self.current_frame -= 1
            self.update_display()

    def _reset_episode(self):
        """Reset to first frame of current episode."""
        self.current_frame = 0
        self.update_display()

    def _next_episode(self):
        """Load next episode."""
        if self.current_episode < self.num_episodes - 1:
            if self.current_period_start is not None:
                print("Warning: Discarding unsaved period recording")
                self.current_period_start = None
            self._clear_dynamic_geometries()
            self.load_episode(self.current_episode + 1)
            self.update_display()

    def _prev_episode(self):
        """Load previous episode."""
        if self.current_episode > 0:
            if self.current_period_start is not None:
                print("Warning: Discarding unsaved period recording")
                self.current_period_start = None
            self._clear_dynamic_geometries()
            self.load_episode(self.current_episode - 1)
            self.update_display()

    def _fast_forward(self):
        """Fast forward 10 frames."""
        self.current_frame = min(self.current_frame + 10, self.num_frames - 1)
        self.update_display()

    def _show_all_frames(self):
        """Show all frames (go to last frame)."""
        self.current_frame = self.num_frames - 1
        self.update_display()

    def _toggle_episode_label(self):
        """Toggle episode label between Normal and Abnormal."""
        # Block toggle when abnormal periods exist (they force Abnormal label)
        if self.abnormal_periods:
            print("Cannot toggle label: abnormal periods exist. Remove all periods first (U key).")
            return

        if self.episode_label is None or self.episode_label is False:
            self.episode_label = True  # Set to Abnormal
        else:
            self.episode_label = False  # Set to Normal

        self._write_episode_label()
        self.update_display()
        print(f"Episode label: {'Abnormal' if self.episode_label else 'Normal'}")

    def _write_episode_label(self):
        """Write episode label to HDF5 file."""
        filepath = self.episode_files[self.current_episode]
        try:
            with h5py.File(filepath, 'a') as f:
                f.attrs['Abnormal'] = np.bool_(self.episode_label)
            print(f"Saved to {filepath.name}")
        except Exception as e:
            print(f"Error writing label: {e}")

    def _start_abnormal_period(self):
        """Start marking an abnormal period."""
        if self.current_period_start is not None:
            print(f"Already recording from frame {self.current_period_start}. Press K to end.")
            return

        self.current_period_start = self.current_frame
        self.update_display()
        print(f"Started period at frame {self.current_frame}")

    def _end_abnormal_period(self):
        """End marking and save the abnormal period."""
        if self.current_period_start is None:
            print("No recording in progress. Press M to start.")
            return

        if self.current_frame <= self.current_period_start:
            print(f"End frame must be after start ({self.current_period_start})")
            return

        period = [self.current_period_start, self.current_frame]
        self.abnormal_periods.append(period)
        self.current_period_start = None

        # Force episode label to Abnormal when abnormal periods exist
        self.episode_label = True

        self._write_abnormal_periods()
        self.update_display()
        print(f"Added period: {period}")

    def _undo_last_period(self):
        """Remove the last marked period."""
        if not self.abnormal_periods:
            print("No periods to undo")
            return

        removed = self.abnormal_periods.pop()
        self._write_abnormal_periods()
        self.update_display()
        print(f"Removed period: {removed}")

    def _write_abnormal_periods(self):
        """Write abnormal periods to HDF5 file."""
        filepath = self.episode_files[self.current_episode]
        try:
            with h5py.File(filepath, 'a') as f:
                if 'abnormal_frame_periods' in f:
                    del f['abnormal_frame_periods']

                if self.abnormal_periods:
                    periods_array = np.array(self.abnormal_periods, dtype=np.int32)
                    f.create_dataset('abnormal_frame_periods', data=periods_array)
                    # Force episode label to Abnormal when abnormal periods exist
                    f.attrs['Abnormal'] = np.bool_(True)
            print(f"Saved {len(self.abnormal_periods)} periods")
        except Exception as e:
            print(f"Error writing periods: {e}")

    def _clear_dynamic_geometries(self):
        """Remove dynamic geometries when switching episodes."""
        dynamic_names = ["left_trajectory", "right_trajectory",
                        "left_trajectory_abnormal", "right_trajectory_abnormal",
                        "left_sphere", "right_sphere",
                        "left_coord", "right_coord",
                        "left_gripper", "right_gripper"]
        for name in dynamic_names:
            if self.widget3d.scene.has_geometry(name):
                self.widget3d.scene.remove_geometry(name)

    def run(self, start_episode: int = 0):
        """Main entry point."""
        self.load_episode(start_episode)
        self._setup_gui()
        self.update_display()

        print("\nKeyboard Controls:")
        print("Navigation:")
        print("  Right/N        Next frame")
        print("  Left/P         Previous frame")
        print("  R              Reset episode")
        print("  Up             Next episode")
        print("  Down           Previous episode")
        print("  T              Fast forward 10 frames")
        print("  A              Show all frames")
        print("\nAnnotation:")
        print("  L              Toggle episode label (Normal/Abnormal)")
        print("  M              Mark abnormal period start")
        print("  K              Mark abnormal period end")
        print("  U              Undo last period")
        print("\nPlayback:")
        print("  Space          Play/Pause")
        print("  Esc            Quit")
        print()

        # Run the application
        self.app.run()


def main():
    parser = argparse.ArgumentParser(
        description='Visualize robot trajectory data using Open3D GUI',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
            Keyboard Controls:
            Right/N        Next frame
            Left/P         Previous frame
            R              Reset episode
            Up             Next episode
            Down           Previous episode
            T              Fast forward 10 frames
            A              Show all frames
            Esc            Quit
        """
    )
    parser.add_argument(
        '--data-dir', '-d',
        # default="/media/ubuntu/ubuntu/data/umi/20260305/demo0_compressed",
        default="/home/jqh/data/nas/compressed_data/umi/folding_skirt_sz_20260212_compressed",
        help='Directory containing collection HDF5 files'
    )
    parser.add_argument(
        '--episode', '-e',
        type=int,
        default=0,
        help='Starting episode number (default: 0)'
    )
    parser.add_argument(
        '--file', '-f',
        type=str,
        default=None,
        help='Load specific file by name (e.g., collection_001.hdf5)'
    )
    parser.add_argument(
        '--qpos',
        action='store_true',
        help='Use qpos format (observations/qpos) instead of state/6d_rot format'
    )
    parser.add_argument(
        '--no-gripper',
        action='store_true',
        help='Disable gripper mesh visualization'
    )

    parser.add_argument(
        '--urdf_path',
        default= '/home/jqh/code/foundation_model/easy-mirro/gripper_model/urdf/arx_umi_vr.urdf'
        # default= '/home/ubuntu/code/my_code/easy_devices/docs/model/urdf/arx_umi.urdf'
    )

    parser.add_argument(
        '--robot_urdf_path',
        default= '/home/jqh/code/foundation_model/easy-mirro/arx_description/urdf/R5a_raw.urdf'
        # default= '/home/ubuntu/Documents/urdf/arx_description/urdf/R5a_raw.urdf'
    )

    parser.add_argument(
        '--plane_offset',
        type=float,
        nargs=3,
        default=[0, 0, -0.10],
        metavar=('X', 'Y', 'Z'),
        help='Offset for the XOY plane origin (default: 0 0 0)'
    )

    args = parser.parse_args()
    tcp_offset = np.eye(4)
    tcp_offset[:3, 3] = np.array([0, -0.055, 0.0101])  # Example TCP offset (5cm forward)
    tcp_offset[:3, :3] = np.array([[0,1,0],[0,0,1],[1,0,0]])  # No rotation offset
    visualizer = TrajectoryVisualizerO3D(
        args.data_dir,
        use_qpos=args.qpos,
        show_gripper=not args.no_gripper,
        umi_urdf_path=args.urdf_path,
        robot_urdf_path=args.robot_urdf_path,  # Set to None if no robot visualization is needed
        show_robot=True,
        plane_offset=np.array(args.plane_offset),
        tcp_offset=tcp_offset,
    )

    # Determine starting episode
    start_episode = args.episode
    if args.file:
        target_name = args.file
        for idx, filepath in enumerate(visualizer.episode_files):
            if filepath.name == target_name:
                start_episode = idx
                break
        else:
            print(f"Warning: File '{target_name}' not found, using episode {args.episode}")

    visualizer.run(start_episode=start_episode)


if __name__ == '__main__':
    main()
