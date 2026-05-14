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

from utils.utils import (UMIDataLoader, UMIQposDataLoader, FtumiMotorDataLoader,
                         URDFRobotLoader, detect_hdf5_format)
from utils.transform_3d import rotation_6d_to_matrix, matrix_to_quaternion

# --- Format-specific configurations ---
# Each config carries its own `urdf_path` so the gripper mesh matches the data
# format. The DEFAULT_URDF_PATH alias below preserves the historical import.

_UMI_TCP_OFFSET = np.eye(4)
_UMI_TCP_OFFSET[:3, 3] = np.array([0, -0.055, 0.0101])
_UMI_TCP_OFFSET[:3, :3] = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])

_FTUMI_TCP_OFFSET = np.eye(4)
_FTUMI_TCP_OFFSET[:3, 3] = np.array([0, -0.060, 0.0953])
_FTUMI_TCP_OFFSET[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).T

# Low-saturation gunmetal charcoal for gripper meshes — reads as a sophisticated
# dark metallic tint against the light background. Trail/arrow colors below stay
# saturated so left/right differentiation remains visible.
_GRIPPER_MESH_COLOR_LEFT  = [150, 156, 165, 255]  # cool-leaning brushed silver
_GRIPPER_MESH_COLOR_RIGHT = [162, 156, 150, 255]  # warm-leaning brushed silver

UMI_CONFIG = {
    'cameras': ["cam_high", "cam_left_wrist", "cam_right_wrist"],
    'arms': [
        ("left",  _GRIPPER_MESH_COLOR_LEFT,  [0, 0, 255]),
        ("right", _GRIPPER_MESH_COLOR_RIGHT, [255, 0, 0]),
    ],
    'tcp_offset': _UMI_TCP_OFFSET,
    'gripper_scale': 0.044 / 82.0,
    'color_channel': 'rgb',
    'urdf_path': "./URDF_model/urdf/arx_umi.urdf",
}

UMI_QPOS_CONFIG = {
    'cameras': ["cam_high", "cam_left_wrist", "cam_right_wrist"],
    'arms': [
        ("left",  _GRIPPER_MESH_COLOR_LEFT,  [0, 0, 255]),
        ("right", _GRIPPER_MESH_COLOR_RIGHT, [255, 0, 0]),
    ],
    # qpos states are already in the TCP frame, so the tracker→TCP offset
    # collapses to identity.
    'tcp_offset': np.eye(4),
    'gripper_scale': 0.044 / 82.0,
    'color_channel': 'rgb',
    'urdf_path': "./URDF_model/urdf/arx_umi.urdf",
}

FTUMI_CONFIG = {
    'cameras': ["cam_high", "cam_fisheye", "cam_xense_left", "cam_xense_right"],
    'arms': [
        ("right", _GRIPPER_MESH_COLOR_RIGHT, [255, 0, 0]),
    ],
    'tcp_offset': _FTUMI_TCP_OFFSET,
    'gripper_scale': 1.0 / 2000.0,  # cur_width mm -> half-width meters
    'color_channel': 'bgr',
    'urdf_path': "./URDF_model/urdf/ftumi_motor.urdf",
}

# Back-compat alias: defaults to the FTUMI URDF, but callers should prefer
# `config['urdf_path']` so the URDF matches the detected data format.
DEFAULT_URDF_PATH = FTUMI_CONFIG['urdf_path']

# Finger origin offsets in the TCP frame (meters).
_FTUMI_FINGER_OFFSETS = {
    "left":  np.array([0.0,  0.08, 0.13]),
    "right": np.array([0.0, -0.08, 0.13]),
}
# Per-side rotation mapping the Xense sensor frame into the TCP frame
# (left = R_x(+pi/2), right = R_x(-pi/2)) so the gel surfaces face each other.
_FTUMI_FINGER_SENSOR_ROT = {
    "left":  np.array([[1.0, 0.0,  0.0],
                       [0.0, 0.0, -1.0],
                       [0.0, 1.0,  0.0]]),
    "right": np.array([[1.0, 0.0,  0.0],
                       [0.0, 0.0,  1.0],
                       [0.0, -1.0, 0.0]]),
}

FTUMI_CONFIG.update({
    "finger_offsets":    _FTUMI_FINGER_OFFSETS,
    "finger_sensor_rot": _FTUMI_FINGER_SENSOR_ROT,
    "xense_cams":        {"left": "cam_xense_left", "right": "cam_xense_right"},
})


_ARROW_COLORS = [[255, 0, 0], [0, 255, 0], [0, 0, 255]]


def log_arrows(arm: str, state: np.ndarray, arrow_name: str,
               arrow_length: float = 0.05,
               rot_matrix: Optional[np.ndarray] = None):
    """Log RGB coordinate arrows at the given 10D state pose.

    Pass `rot_matrix` to skip recomputing it from `state[3:9]` — the playback
    loop already has the rotation in hand and the conversion is one of the
    hottest per-frame ops.
    """
    pos = state[:3]
    if rot_matrix is None:
        rot_matrix = rotation_6d_to_matrix(state[3:9])
    vectors = rot_matrix.T * arrow_length  # columns are X/Y/Z basis vectors scaled
    rr.log(f"world/{arm}_{arrow_name}/arrows", rr.Arrows3D(
        origins=np.broadcast_to(pos, (3, 3)),
        vectors=vectors,
        colors=_ARROW_COLORS,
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

    # Soft warm-neutral, low-saturation 3D background.
    BACKGROUND_COLOR = [232, 230, 224]

    def create_blueprint(self) -> rrb.Blueprint:
        return rrb.Blueprint(
            rrb.Vertical(
                rrb.Spatial3DView(
                    name="Robot Workspace",
                    origin="/world",
                    background=self.BACKGROUND_COLOR,
                ),
                rrb.Horizontal(*[
                    rrb.Spatial2DView(name=cam, origin=f"/cameras/{cam}")
                    for cam in self.cameras
                ]),
                row_shares=[3, 2],
            ),
            rrb.TimePanel(state="expanded"),
        )

    def apply_tcp_offset_on_state(self, state: np.ndarray,
                                   rot_matrix: Optional[np.ndarray] = None
                                   ) -> tuple:
        """Compose a 10D state with the TCP offset.

        Returns (state_tcp_10d, rot_tcp_3x3). Passing in the precomputed
        `rot_matrix` skips a Gram-Schmidt evaluation per call.
        """
        if rot_matrix is None:
            rot_matrix = rotation_6d_to_matrix(state[3:9])
        # Build SE(3) inline — pose_9d_to_matrix would re-run rotation_6d_to_matrix.
        rot_tcp = rot_matrix @ self.tcp_offset[:3, :3]
        trans_tcp = rot_matrix @ self.tcp_offset[:3, 3] + state[:3]
        result = np.empty(10, dtype=np.float64)
        result[:3] = trans_tcp
        result[3:6] = rot_tcp[0]
        result[6:9] = rot_tcp[1]
        result[9] = state[9]
        return result, rot_tcp

    def log_static_grippers(self):
        """Load URDF meshes once for each arm with distinct colors."""
        for arm, color_mesh, _ in self.arms:
            self.urdf_loader.log_static_meshes(f"world/{arm}_arm/gripper",
                                               albedo_factor=color_mesh)

    # Update the trail entity once every TRAJECTORY_DECIMATE frames instead of
    # every frame. Re-logging the entire growing point cloud each frame is
    # O(N²) work and dominates viewer-side memory for long demos.
    TRAJECTORY_DECIMATE = 10

    def log_arm(self, arm: str, color_mesh, color_trail,
                state: np.ndarray, trajectory: list,
                rot_matrix: Optional[np.ndarray] = None,
                force_trail_log: bool = False):
        pos = state[:3]
        if rot_matrix is None:
            rot_matrix = rotation_6d_to_matrix(state[3:9])
        gripper_angle = state[9] * self.gripper_scale

        base_R = self.urdf_loader.base_transform[:3, :3]
        base_t = self.urdf_loader.base_transform[:3, 3]
        composed_R = rot_matrix @ base_R
        composed_t = rot_matrix @ base_t + pos
        w, x, y, z = matrix_to_quaternion(composed_R)

        rr.log(f"world/{arm}_arm/gripper",
               rr.Transform3D(translation=composed_t,
                              rotation=rr.Quaternion(xyzw=(x, y, z, w))))

        primary_joint = self.urdf_loader.primary_actuated_joint
        if primary_joint is not None:
            self.urdf_loader.log_joint_transforms(
                f"world/{arm}_arm/gripper",
                {primary_joint: gripper_angle})

        trajectory.append(pos.copy())
        n = len(trajectory)
        if n > 1 and (force_trail_log or n % self.TRAJECTORY_DECIMATE == 0):
            rr.log(f"world/{arm}_arm/trajectory",
                   rr.Points3D(np.asarray(trajectory), colors=color_trail))

    def log_cameras(self, loader, frame_idx: int,
                    last_src_idx: Optional[dict] = None):
        """Log cameras, skipping any whose nearest-source index hasn't moved.

        Low-rate cameras (e.g. cam_xense ~10Hz) repeat across cam_high frames
        (~30Hz). Re-logging the same image inflates the viewer recording and
        burns CPU on the viewer's deduplication for no visible benefit.
        """
        nearest = getattr(loader, '_nearest', None)
        for cam in self.cameras:
            if last_src_idx is not None and nearest is not None and cam in nearest:
                src = int(nearest[cam][frame_idx])
                if last_src_idx.get(cam) == src:
                    continue
                last_src_idx[cam] = src
            img = loader.get_image(frame_idx, cam)
            if img is not None:
                if self.color_channel == 'bgr':
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                rr.log(f"cameras/{cam}", rr.Image(img))

    def log_wrench(self, arm: str, state: np.ndarray, wrench: np.ndarray,
                    force_scale: float = 1.0, torque_scale: float = 1.0,
                    rot_matrix: Optional[np.ndarray] = None):
        """Log force and torque as arrows at the tracker pose.

        wrench: [fx, fy, fz, tx, ty, tz] in sensor frame.
        Arrows are transformed to world frame using the tracker rotation.
        """
        pos = state[:3]
        if rot_matrix is None:
            rot_matrix = rotation_6d_to_matrix(state[3:9])

        force_world = rot_matrix @ (wrench[:3] * force_scale)
        torque_world = rot_matrix @ (wrench[3:] * torque_scale)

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

    def _log_per_arm_extras(self, arm: str, state: np.ndarray,
                             state_tcp: np.ndarray, loader, frame_idx: int,
                             rot_tcp: Optional[np.ndarray] = None):
        """Subclass hook: extra per-arm logging after wrench. No-op by default."""
        pass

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
        if fmt == 'umi_qpos':
            return UMIQposDataLoader(hdf5_path)
        return UMIDataLoader(hdf5_path)

    def log_all_frames(self, hdf5_path: str, stop_event: threading.Event,
                       status_callback):
        self.clear_rerun_world()
        self.log_static_grippers()
        trajectories = {arm: [] for arm, *_ in self.arms}
        last_cam_src: dict = {}

        with self._open_loader(hdf5_path) as loader:
            num_frames = loader.get_num_frames()
            max_frames = min(self.args.max_frames or num_frames, num_frames)
            status_callback(f"Loading {Path(hdf5_path).name} ({max_frames} frames)…")
            has_wrench = hasattr(loader, 'get_wrench')

            for frame_idx in range(max_frames):
                if stop_event.is_set():
                    return

                rr.set_time("frame", sequence=frame_idx)

                if frame_idx == 0:
                    self.log_world_origin()

                is_last = (frame_idx == max_frames - 1)

                for arm, color_mesh, color_trail in self.arms:
                    state = loader.get_state(frame_idx, arm)
                    if state is None:
                        self.clear_wrench(arm)
                        continue
                    # Compute rotation matrix once and reuse for arrows / TCP /
                    # gripper transform / wrench frame conversion.
                    rot = rotation_6d_to_matrix(state[3:9])
                    log_arrows(arm, state, arrow_name='tracker',
                               arrow_length=0.02, rot_matrix=rot)
                    state_tcp, rot_tcp = self.apply_tcp_offset_on_state(
                        state, rot_matrix=rot)
                    log_arrows(arm, state_tcp, arrow_name='tcp',
                               rot_matrix=rot_tcp)
                    self.log_arm(arm, color_mesh, color_trail, state_tcp,
                                 trajectories[arm], rot_matrix=rot_tcp,
                                 force_trail_log=is_last)

                    if has_wrench:
                        wrench = loader.get_wrench(frame_idx, sensor_rotation=rot)
                        if wrench is not None:
                            self.log_wrench(arm, state_tcp, wrench,
                                            rot_matrix=rot_tcp)
                        else:
                            self.clear_wrench(arm)

                    self._log_per_arm_extras(arm, state, state_tcp, loader,
                                             frame_idx, rot_tcp=rot_tcp)

                self.log_cameras(loader, frame_idx, last_src_idx=last_cam_src)

                if (frame_idx + 1) % 50 == 0:
                    status_callback(f"{Path(hdf5_path).name}: {frame_idx + 1}/{max_frames}")

        status_callback(f"Done: {Path(hdf5_path).name}")


class TactileFingerVisualizer(UMITrackerVisualizer):
    """UMITrackerVisualizer + per-taxel Xense force arrows on each finger.

    Two finger origins sit at +/-0.08 m along the TCP-Y axis. For each finger
    the gel taxel grid (35x20) is positioned in 3D using the sensor's rest
    mesh, then a per-taxel force arrow is drawn whose vector comes from
    the Xense solver applied to the rectified PNG of that frame.
    """

    def __init__(self, urdf_loader: URDFRobotLoader, args: argparse.Namespace,
                 config: dict, solvers: dict):
        super().__init__(urdf_loader, args, config=config)
        self.solvers           = solvers  # {"left": XenseTactileSolver|None, "right": ...}
        self.finger_offsets    = config["finger_offsets"]
        self.finger_sensor_rot = config["finger_sensor_rot"]
        self.xense_cams        = config["xense_cams"]
        self.force_scale       = getattr(args, "xense_force_scale", 0.05)
        self.taxel_stride      = getattr(args, "xense_taxel_stride", 2)
        self.mesh_scale        = getattr(args, "xense_mesh_scale", 0.01)
        self._mesh_init_scaled: dict = {}
        self._current_markers: dict = {}  # per-side Marker2D cache for current frame

    def _log_finger_triad(self, side: str, origin: np.ndarray, rot: np.ndarray):
        L = 0.01
        rr.log(f"world/right_tcp/finger_{side}/triad", rr.Arrows3D(
            origins=[origin] * 3,
            vectors=[rot @ np.array([L, 0, 0]),
                     rot @ np.array([0, L, 0]),
                     rot @ np.array([0, 0, L])],
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
        ))

    def _log_finger_taxels(self, side: str, origin: np.ndarray, tcp_rot: np.ndarray,
                           force_grid: np.ndarray, mesh_init: np.ndarray):
        """Log a (possibly strided) 35x20 grid of force arrows on the gel surface."""
        s = self.taxel_stride
        scaled = self._mesh_init_scaled.get(side)
        if scaled is None:
            # Center the gel mesh on its centroid before scaling so that, after
            # the +/- pi/2 X-rotation in finger_sensor_rot, the two fingers'
            # taxel grids are symmetric around their finger origins.
            centered = mesh_init - mesh_init.mean(axis=(0, 1), keepdims=True)
            scaled = centered * self.mesh_scale
            self._mesh_init_scaled[side] = scaled
        f = force_grid[::s, ::s].reshape(-1, 3)
        m = scaled[::s, ::s].reshape(-1, 3)
        R = tcp_rot @ self.finger_sensor_rot[side]
        taxel_world = (R @ m.T).T + origin
        force_world = (R @ f.T).T * self.force_scale
        colors = np.broadcast_to(
            np.array([30, 144, 255], dtype=np.uint8), (f.shape[0], 3),
        )
        moved_world = taxel_world + force_world
        rr.log(f"world/right_tcp/finger_{side}/taxel_points_moved", rr.Points3D(
            positions=moved_world, colors=colors, radii=0.003,
        ))
        movement_strips = np.stack([taxel_world, moved_world], axis=1)
        rr.log(f"world/right_tcp/finger_{side}/force_lines", rr.LineStrips3D(
            strips=movement_strips,
            colors=np.array([255, 140, 0], dtype=np.uint8),
            radii=0.0015,
        ))

    def log_tactile_fingers(self, state_tcp: np.ndarray, loader, frame_idx: int,
                            tcp_rot: Optional[np.ndarray] = None):
        self._current_markers = {}
        pos = state_tcp[:3]
        if tcp_rot is None:
            tcp_rot = rotation_6d_to_matrix(state_tcp[3:9])
        for side, offset_local in self.finger_offsets.items():
            origin = pos + tcp_rot @ offset_local
            self._log_finger_triad(side, origin, tcp_rot)

            solver = self.solvers.get(side)
            if solver is None:
                continue
            img = loader.get_image(frame_idx, self.xense_cams[side])
            if img is None:
                continue
            force_grid, markers = solver.solve_force_and_markers(img)
            self._current_markers[side] = markers
            self._log_finger_taxels(side, origin, tcp_rot,
                                    force_grid, solver.mesh_init)

    _XENSE_MARKER_COLOR_RGB = (255, 140, 0)
    _XENSE_MARKER_RADIUS_PX = 4

    def _draw_markers_on_image(self, img_rgb: np.ndarray, markers: np.ndarray) -> None:
        """Paint filled orange dots at each tracked marker position, in place."""
        h, w = img_rgb.shape[:2]
        pts = markers.reshape(-1, 2)
        for x, y in pts:
            xi, yi = int(round(float(x))), int(round(float(y)))
            if 0 <= xi < w and 0 <= yi < h:
                cv2.circle(img_rgb, (xi, yi), self._XENSE_MARKER_RADIUS_PX,
                           self._XENSE_MARKER_COLOR_RGB, thickness=-1)

    def log_cameras(self, loader, frame_idx: int,
                    last_src_idx: Optional[dict] = None):
        side_for_cam = {v: k for k, v in self.xense_cams.items()}
        nearest = getattr(loader, '_nearest', None)
        for cam in self.cameras:
            if last_src_idx is not None and nearest is not None and cam in nearest:
                src = int(nearest[cam][frame_idx])
                if last_src_idx.get(cam) == src:
                    continue
                last_src_idx[cam] = src
            img = loader.get_image(frame_idx, cam)
            if img is None:
                continue
            if self.color_channel == 'bgr':
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            side = side_for_cam.get(cam)
            if side is not None:
                markers = self._current_markers.get(side)
                if markers is not None:
                    self._draw_markers_on_image(img, markers)
            rr.log(f"cameras/{cam}", rr.Image(img))

    def _log_per_arm_extras(self, arm: str, state: np.ndarray,
                             state_tcp: np.ndarray, loader, frame_idx: int,
                             rot_tcp: Optional[np.ndarray] = None):
        if arm == "right":
            self.log_tactile_fingers(state_tcp, loader, frame_idx,
                                     tcp_rot=rot_tcp)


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
        # Signal the previous worker to stop, then wait for it without
        # blocking the tkinter event loop. A synchronous join here would
        # freeze the UI for up to several seconds while the worker finishes
        # the current frame and tears down the HDF5 file.
        self._stop_event.set()
        self._set_status("Stopping previous playback…")
        self._wait_for_worker_then_load(path, index)

    def _wait_for_worker_then_load(self, path: str,
                                   index: Optional[int],
                                   attempts: int = 0):
        if self._worker is not None and self._worker.is_alive():
            if attempts >= 100:  # ~5s budget; force-continue if it hangs
                pass
            else:
                self.root.after(50, self._wait_for_worker_then_load,
                                path, index, attempts + 1)
                return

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
