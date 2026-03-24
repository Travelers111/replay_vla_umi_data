"""Rerun visualization classes for UMI robot trajectory data."""

import argparse
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import tkinter as tk

from utils.utils import UMIDataLoader, URDFRobotLoader
from utils.transform_3d import rotation_6d_to_matrix, matrix_to_quaternion, pose_9d_to_matrix
from tcp_frame0_replay import log_arrows

TCP_OFFSET = np.eye(4)
TCP_OFFSET[:3, 3] = np.array([0, -0.055, 0.0101])
TCP_OFFSET[:3, :3] = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])

CAMERAS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
ARMS = [
    ("left",  [200, 200, 255, 255], [0, 0, 255]),
    ("right", [255, 200, 200, 255], [255, 0, 0]),
]
DEFAULT_URDF_PATH = "/home/jqh/code/rerun_code/umi/URDF_model/gripper_model/urdf/arx_umi.urdf"


def get_hdf5_files(data_dir: str) -> list:
    """Return sorted list of collection_*.hdf5 Paths in data_dir."""
    return sorted(Path(data_dir).glob("collection_*.hdf5"))


class UMITrackerVisualizer:
    """Wraps all frame-logging logic for UMI tracker visualization."""

    def __init__(self, urdf_loader: URDFRobotLoader, args: argparse.Namespace):
        self.urdf_loader = urdf_loader
        self.args = args

    def create_blueprint(self) -> rrb.Blueprint:
        return rrb.Blueprint(
            rrb.Vertical(
                rrb.Spatial3DView(name="Robot Workspace", origin="/world"),
                rrb.Horizontal(*[
                    rrb.Spatial2DView(name=cam, origin=f"/cameras/{cam}") for cam in CAMERAS
                ]),
                row_shares=[3, 2],
            ),
            rrb.TimePanel(state="expanded"),
        )

    def apply_tcp_offset_on_state(self, state: np.ndarray) -> np.ndarray:
        state_se3 = pose_9d_to_matrix(state[:9])
        state_se3_tcp = state_se3 @ TCP_OFFSET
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
        for arm, color_mesh, _ in ARMS:
            self.urdf_loader.log_static_meshes(f"world/{arm}_arm/gripper",
                                               albedo_factor=color_mesh)

    def log_arm(self, arm: str, color_mesh, color_trail,
                state: np.ndarray, trajectory: list):
        pos = state[:3]
        rot_matrix = rotation_6d_to_matrix(state[3:9])
        gripper_angle = state[9] * 0.044 / 82.0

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
            {"arx_umi_left_joint": gripper_angle})

        trajectory.append(pos.copy())
        if len(trajectory) > 1:
            rr.log(f"world/{arm}_arm/trajectory",
                   rr.Points3D(np.array(trajectory), colors=color_trail))

    def log_cameras(self, loader: UMIDataLoader, frame_idx: int):
        for cam in CAMERAS:
            img = loader.get_image(frame_idx, cam)
            if img is not None:
                rr.log(f"cameras/{cam}", rr.Image(img))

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

    def log_all_frames(self, hdf5_path: str, stop_event: threading.Event,
                       status_callback):
        self.clear_rerun_world()
        self.log_static_grippers()
        trajectories = {arm: [] for arm, *_ in ARMS}

        with UMIDataLoader(hdf5_path) as loader:
            num_frames = loader.get_num_frames()
            max_frames = min(self.args.max_frames or num_frames, num_frames)
            status_callback(f"Loading {Path(hdf5_path).name} ({max_frames} frames)…")

            for frame_idx in range(max_frames):
                if stop_event.is_set():
                    return

                rr.set_time("frame", sequence=frame_idx)

                if frame_idx == 0:
                    self.log_world_origin()

                for arm, color_mesh, color_trail in ARMS:
                    state = loader.get_state(frame_idx, arm)
                    log_arrows(arm, state, arrow_name='tracker', arrow_length=0.02)
                    state = self.apply_tcp_offset_on_state(state)
                    log_arrows(arm, state, arrow_name='tcp')
                    self.log_arm(arm, color_mesh, color_trail, state, trajectories[arm])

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
