"""Rerun visualization classes for UMI robot trajectory data."""

import argparse
import threading
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import tkinter as tk

from utils.utils import UMIDataLoader, FtumiMotorDataLoader, URDFRobotLoader, detect_hdf5_format
from utils.transform_3d import rotation_6d_to_matrix, matrix_to_quaternion, pose_9d_to_matrix

DEFAULT_URDF_PATH = "./URDF_model/urdf/ftumi_motor.urdf"

# --- Format-specific configurations ---

_UMI_TCP_OFFSET = np.eye(4)
_UMI_TCP_OFFSET[:3, 3] = np.array([0, -0.055, 0.0101])
_UMI_TCP_OFFSET[:3, :3] = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])

_FTUMI_TCP_OFFSET = np.eye(4)
_FTUMI_TCP_OFFSET[:3, 3] = np.array([0, -0.060, 0.0953])
_FTUMI_TCP_OFFSET[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).T

UMI_CONFIG = {
    'cameras': ["cam_high", "cam_left_wrist", "cam_right_wrist"],
    'arms': [
        ("left",  [200, 200, 255, 255], [0, 0, 255]),
        ("right", [255, 200, 200, 255], [255, 0, 0]),
    ],
    'tcp_offset': _UMI_TCP_OFFSET,
    'gripper_scale': 0.044 / 82.0,
    'color_channel': 'rgb',
}

FTUMI_CONFIG = {
    'cameras': ["cam_high", "cam_fisheye", "cam_xense_left", "cam_xense_right"],
    'arms': [
        ("right", [255, 200, 200, 255], [255, 0, 0]),
    ],
    'tcp_offset': _FTUMI_TCP_OFFSET,
    'gripper_scale': 1.0 / 2000.0,  # cur_width mm -> half-width meters
    'color_channel': 'bgr',
}


def log_arrows(arm: str, state: np.ndarray, arrow_name: str, arrow_length: float = 0.05):
    """Log RGB coordinate arrows at the given 10D state pose."""
    pos = state[:3]
    rot_matrix = rotation_6d_to_matrix(state[3:9])
    x_vec = rot_matrix @ np.array([arrow_length, 0, 0])
    y_vec = rot_matrix @ np.array([0, arrow_length, 0])
    z_vec = rot_matrix @ np.array([0, 0, arrow_length])
    rr.log(f"world/{arm}_{arrow_name}/arrows", rr.Arrows3D(
        origins=[pos, pos, pos],
        vectors=[x_vec, y_vec, z_vec],
        colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
    ))


def get_hdf5_files(data_dir: str) -> list:
    """Return sorted list of collection_*.hdf5 Paths in data_dir."""
    return sorted(Path(data_dir).glob("collection_*.hdf5"))


class UMITrackerVisualizer:
    """Wraps all frame-logging logic for UMI tracker visualization."""

    def __init__(self, urdf_loader: URDFRobotLoader, args: argparse.Namespace,
                 config: Optional[dict] = None):
        self.urdf_loader = urdf_loader
        self.args = args
        self.wrench_type = getattr(args, 'wrench_type', 'raw')
        cfg = config or UMI_CONFIG
        self.cameras = cfg['cameras']
        self.arms = cfg['arms']
        self.tcp_offset = cfg['tcp_offset']
        self.gripper_scale = cfg['gripper_scale']
        self.color_channel = cfg.get('color_channel', 'rgb')

    def create_blueprint(self) -> rrb.Blueprint:
        return rrb.Blueprint(
            rrb.Vertical(
                rrb.Spatial3DView(name="Robot Workspace", origin="/world"),
                rrb.Horizontal(*[
                    rrb.Spatial2DView(name=cam, origin=f"/cameras/{cam}")
                    for cam in self.cameras
                ]),
                row_shares=[3, 2],
            ),
            rrb.TimePanel(state="expanded"),
        )

    def apply_tcp_offset_on_state(self, state: np.ndarray) -> np.ndarray:
        state_se3 = pose_9d_to_matrix(state[:9])
        state_se3_tcp = state_se3 @ self.tcp_offset
        rot = state_se3_tcp[:3, :3]
        trans = state_se3_tcp[:3, 3]
        result = np.empty(10, dtype=np.float64)
        result[:3] = trans
        result[3:6] = rot[0]
        result[6:9] = rot[1]
        result[9] = state[9]
        return result

    def log_static_grippers(self):
        """Load URDF meshes once for each arm with distinct colors."""
        for arm, color_mesh, _ in self.arms:
            self.urdf_loader.log_static_meshes(f"world/{arm}_arm/gripper",
                                               albedo_factor=color_mesh)

    def log_arm(self, arm: str, color_mesh, color_trail,
                state: np.ndarray, trajectory: list):
        pos = state[:3]
        rot_matrix = rotation_6d_to_matrix(state[3:9])
        gripper_angle = state[9] * self.gripper_scale

        # Compose tracking pose with base_transform
        tracking_se3 = np.eye(4)
        tracking_se3[:3, :3] = rot_matrix
        tracking_se3[:3, 3] = pos
        composed = tracking_se3 @ self.urdf_loader.base_transform
        w, x, y, z = matrix_to_quaternion(composed[:3, :3])

        rr.log(f"world/{arm}_arm/gripper",
               rr.Transform3D(translation=composed[:3, 3],
                              rotation=rr.Quaternion(xyzw=(x, y, z, w))))

        self.urdf_loader.log_joint_transforms(
            f"world/{arm}_arm/gripper",
            {"ftumi_motor_joint1": gripper_angle})

        trajectory.append(pos.copy())
        if len(trajectory) > 1:
            rr.log(f"world/{arm}_arm/trajectory",
                   rr.Points3D(np.array(trajectory), colors=color_trail))

    def log_cameras(self, loader, frame_idx: int):
        for cam in self.cameras:
            img = loader.get_image(frame_idx, cam)
            if img is not None:
                if self.color_channel == 'bgr':
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                rr.log(f"cameras/{cam}", rr.Image(img))

    def log_wrench(self, arm: str, state: np.ndarray, wrench: np.ndarray,
                    force_scale: float = 1.0, torque_scale: float = 1.0):
        """Log force and torque as arrows at the tracker pose.

        wrench: [fx, fy, fz, tx, ty, tz] in sensor frame.
        Arrows are transformed to world frame using the tracker rotation.
        """
        pos = state[:3]
        rot = rotation_6d_to_matrix(state[3:9])

        force_local = wrench[:3]
        torque_local = wrench[3:]

        force_world = rot @ (force_local * force_scale)
        torque_world = rot @ (torque_local * torque_scale)

        rr.log(f"world/{arm}_tcp/force", rr.Arrows3D(
            origins=[pos],
            vectors=[force_world],
            colors=[[255, 165, 0]],  # orange
        ))
        rr.log(f"world/{arm}_tcp/torque", rr.Arrows3D(
            origins=[pos],
            vectors=[torque_world],
            colors=[[0, 200, 200]],  # cyan
        ))

    def clear_wrench(self, arm: str):
        """Clear wrench arrows for the current frame so stale samples do not persist."""
        rr.log(f"world/{arm}_tcp/force", rr.Clear(recursive=False))
        rr.log(f"world/{arm}_tcp/torque", rr.Clear(recursive=False))

    def log_world_origin(self):
        rr.log("world/origin", rr.Arrows3D(
            origins=[[0, 0, 0]] * 3,
            vectors=[[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
        ))

    def clear_rerun_world(self):
        rr.set_time("frame", sequence=0)
        rr.log("world", rr.Clear(recursive=True))
        rr.log("cameras", rr.Clear(recursive=True))

    def _open_loader(self, hdf5_path: str):
        """Return the appropriate data loader context manager for this config."""
        fmt = detect_hdf5_format(hdf5_path)
        if fmt == 'ftumi_motor':
            return FtumiMotorDataLoader(hdf5_path, wrench_type=self.wrench_type)
        return UMIDataLoader(hdf5_path)

    def log_all_frames(self, hdf5_path: str, stop_event: threading.Event,
                       status_callback):
        self.clear_rerun_world()
        self.log_static_grippers()
        trajectories = {arm: [] for arm, *_ in self.arms}

        with self._open_loader(hdf5_path) as loader:
            num_frames = loader.get_num_frames()
            max_frames = min(self.args.max_frames or num_frames, num_frames)
            status_callback(f"Loading {Path(hdf5_path).name} ({max_frames} frames)…")

            for frame_idx in range(max_frames):
                if stop_event.is_set():
                    return

                rr.set_time("frame", sequence=frame_idx)

                if frame_idx == 0:
                    self.log_world_origin()

                for arm, color_mesh, color_trail in self.arms:
                    state = loader.get_state(frame_idx, arm)
                    if state is None:
                        self.clear_wrench(arm)
                        continue
                    log_arrows(arm, state, arrow_name='tracker', arrow_length=0.02)
                    state_tcp = self.apply_tcp_offset_on_state(state)
                    log_arrows(arm, state_tcp, arrow_name='tcp')
                    self.log_arm(arm, color_mesh, color_trail, state_tcp, trajectories[arm])

                    if hasattr(loader, 'get_wrench'):
                        sensor_rot = rotation_6d_to_matrix(state[3:9])
                        wrench = loader.get_wrench(frame_idx, sensor_rotation=sensor_rot)
                        if wrench is not None:
                            self.log_wrench(arm, state_tcp, wrench)
                        else:
                            self.clear_wrench(arm)

                self.log_cameras(loader, frame_idx)

                if (frame_idx + 1) % 50 == 0:
                    status_callback(f"{Path(hdf5_path).name}: {frame_idx + 1}/{max_frames}")

        status_callback(f"Done: {Path(hdf5_path).name}")


class FileSelectorApp:
    def __init__(self, root: tk.Tk, hdf5_files: list,
                 visualizer: UMITrackerVisualizer):
        self.root = root
        self.hdf5_files = hdf5_files
        self.visualizer = visualizer

        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._loaded_index: Optional[int] = None

        root.title("UMI File Selector")
        root.geometry("700x500")
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        font = ("TkDefaultFont", 13)

        self._current_file_var = tk.StringVar(value="Current file: (none)")
        tk.Label(root, textvariable=self._current_file_var, anchor=tk.W,
                 font=("TkDefaultFont", 13, "bold"), fg="#1a5276").pack(
            fill=tk.X, padx=10, pady=(8, 2))

        color_ch = visualizer.color_channel.upper()
        tk.Label(root, text=f"Color channel: {color_ch}", anchor=tk.W,
                 font=font, fg="#666").pack(fill=tk.X, padx=10, pady=(0, 2))

        frame = tk.Frame(root)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=4)

        scrollbar = tk.Scrollbar(frame, orient=tk.VERTICAL)
        self._listbox = tk.Listbox(frame, yscrollcommand=scrollbar.set,
                                   selectmode=tk.SINGLE, width=50, font=font)
        scrollbar.config(command=self._listbox.yview)
        self._listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        for f in hdf5_files:
            self._listbox.insert(tk.END, f.name)

        self._listbox.bind("<Double-Button-1>", lambda _e: self._on_file_selected())

        btn = tk.Button(root, text="Load Selected", command=self._on_file_selected,
                        font=font)
        btn.pack(pady=(4, 4))

        self._status_var = tk.StringVar(value="Ready")
        tk.Label(root, textvariable=self._status_var, anchor=tk.W, font=font).pack(
            fill=tk.X, padx=10, pady=(0, 6))

    def _update_listbox_highlight(self, new_idx: int):
        if self._loaded_index is not None:
            self._listbox.itemconfig(self._loaded_index, bg='', fg='')
        self._listbox.itemconfig(new_idx, bg='#1a5276', fg='white')
        self._loaded_index = new_idx

    def _on_file_selected(self):
        sel = self._listbox.curselection()
        if not sel:
            return
        path = str(self.hdf5_files[sel[0]])
        self._load_file(path, sel[0])

    def _load_file(self, path: str, index: Optional[int] = None):
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=2.0)

        self.visualizer.clear_rerun_world()
        if index is not None:
            self._update_listbox_highlight(index)
        self._current_file_var.set(f"Current file: {Path(path).name}")
        self._stop_event = threading.Event()
        self._worker = threading.Thread(
            target=self._worker_fn, args=(path,), daemon=True)
        self._worker.start()

    def _worker_fn(self, path: str):
        self.visualizer.log_all_frames(path, self._stop_event, self._set_status)

    def _set_status(self, msg: str):
        self.root.after(0, self._status_var.set, msg)

    def _on_close(self):
        self._stop_event.set()
        self.root.destroy()
