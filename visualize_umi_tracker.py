#!/usr/bin/env python3
"""Visualize dual-arm UMI robot trajectory data from HDF5 files using Rerun."""

import argparse
import threading
import time
import tkinter as tk
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from typing import Optional

from utils.utils import (
    UMIDataLoader,
    GripperMeshLoader,
    rotation_6d_to_matrix,
    matrix_to_quaternion,
    pose_9d_to_matrix,
)
from tcp_frame0_replay import log_arrows

TCP_OFFSET = np.eye(4)
TCP_OFFSET[:3, 3] = np.array([0, -0.055, 0.0101])  # Example TCP offset (5cm forward)
TCP_OFFSET[:3, :3] = np.array([[0,1,0],[0,0,1],[1,0,0]])  

CAMERAS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
ARMS = [
    ("left",  [200, 200, 255, 255], [0, 0, 255]),
    ("right", [255, 200, 200, 255], [255, 0, 0]),
]
DEFAULT_MESH_DIR = "/home/jqh/code/rerun_code/umi/URDF_model/gripper_model/meshes/arx_umi"


def apply_tcp_offset_on_state(state: np.ndarray) -> np.ndarray:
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

def get_hdf5_files(data_dir: str) -> list:
    """Return sorted list of collection_*.hdf5 Paths in data_dir."""
    return sorted(Path(data_dir).glob("collection_*.hdf5"))


def create_blueprint() -> rrb.Blueprint:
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


def log_arm(arm: str, color_mesh, color_trail, state: np.ndarray,
            mesh_loader: GripperMeshLoader, trajectory: list):

    pos = state[:3]
    rot_matrix = rotation_6d_to_matrix(state[3:9])
    w, x, y, z = matrix_to_quaternion(rot_matrix)
    gripper_angle = state[9] * 0.044 / 82.0

    rr.log(f"world/{arm}_arm/gripper",
           rr.Transform3D(translation=pos, rotation=rr.Quaternion(xyzw=(x, y, z, w))))

    vertices, faces, normals = mesh_loader.get_gripper_mesh(gripper_angle)
    vertex_colors = np.tile(color_mesh, (len(vertices), 1)).astype(np.uint8)
    rr.log(f"world/{arm}_arm/gripper/mesh",
           rr.Mesh3D(vertex_positions=vertices, triangle_indices=faces, vertex_colors=vertex_colors,vertex_normals=normals))

    trajectory.append(pos.copy())
    if len(trajectory) > 1:
        rr.log(f"world/{arm}_arm/trajectory",
               rr.Points3D(np.array(trajectory), colors=color_trail))


def log_cameras(loader: UMIDataLoader, frame_idx: int):
    for cam in CAMERAS:
        img = loader.get_image(frame_idx, cam)
        if img is not None:
            rr.log(f"cameras/{cam}", rr.Image(img))


def log_world_origin():
    rr.log("world/origin", rr.Arrows3D(
        origins=[[0, 0, 0]] * 3,
        vectors=[[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
        colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
    ))


def clear_rerun_world():
    rr.set_time("frame", sequence=0)
    rr.log("world", rr.Clear(recursive=True))
    rr.log("cameras", rr.Clear(recursive=True))


def log_all_frames(hdf5_path: str, args: argparse.Namespace,
                   mesh_loader: GripperMeshLoader,
                   stop_event: threading.Event,
                   status_callback):
    clear_rerun_world()
    trajectories = {arm: [] for arm, *_ in ARMS}

    with UMIDataLoader(hdf5_path) as loader:
        num_frames = loader.get_num_frames()
        max_frames = min(args.max_frames or num_frames, num_frames)
        status_callback(f"Loading {Path(hdf5_path).name} ({max_frames} frames)…")

        for frame_idx in range(max_frames):
            if stop_event.is_set():
                return

            rr.set_time("frame", sequence=frame_idx)

            if frame_idx == 0:
                log_world_origin()

            for arm, color_mesh, color_trail in ARMS:
                state = loader.get_state(frame_idx, arm)
                log_arrows(arm, state ,arrow_name='tracker', arrow_length= 0.02)          ## tacker coordinate arrow 
                state= apply_tcp_offset_on_state(state)  ## tcp pose  
                log_arrows(arm, state ,arrow_name='tcp')    ## tcp pose coordinate arrow  
                log_arm(arm, color_mesh, color_trail, state, mesh_loader, trajectories[arm])

            log_cameras(loader, frame_idx)

            if (frame_idx + 1) % 50 == 0:
                status_callback(f"{Path(hdf5_path).name}: {frame_idx + 1}/{max_frames}")

    status_callback(f"Done: {Path(hdf5_path).name}")


class FileSelectorApp:
    def __init__(self, root: tk.Tk, hdf5_files: list,
                 args: argparse.Namespace, mesh_loader: GripperMeshLoader):
        self.root = root
        self.hdf5_files = hdf5_files
        self.args = args
        self.mesh_loader = mesh_loader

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

        clear_rerun_world()
        if index is not None:
            self._update_listbox_highlight(index)
        self._current_file_var.set(f"Current file: {Path(path).name}")
        self._stop_event = threading.Event()
        self._worker = threading.Thread(
            target=self._worker_fn, args=(path,), daemon=True)
        self._worker.start()

    def _worker_fn(self, path: str):
        log_all_frames(path, self.args, self.mesh_loader,
                       self._stop_event, self._set_status)

    def _set_status(self, msg: str):
        self.root.after(0, self._status_var.set, msg)

    def _on_close(self):
        self._stop_event.set()
        self.root.destroy()


def main():

    # DEFAULT_DATA_DIR = "/home/jqh/data/nas/compressed_data/umi/folding_skirt_sz_20260227_compressed"
    DEFAULT_DATA_DIR = "/home/jqh/data/nas-extend/compressed_data/umi/folding_skirt_sz_20260311_compressed"

    parser = argparse.ArgumentParser(description="Visualize UMI robot trajectory data")
    rr.script_add_args(parser)
    parser.add_argument("--hdf5-file", type=str)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR,
                        help="Directory containing collection_*.hdf5 files")
    parser.add_argument("--file-index", type=int, default=0,
                        help="Index of the HDF5 file in data-dir to load")
    args = parser.parse_args()

    rr.script_setup(args, "umi_trajectory_visualization", default_blueprint=create_blueprint())
    #rr.send_blueprint(create_blueprint(), make_active=True, make_default=True)

    mesh_loader = GripperMeshLoader(DEFAULT_MESH_DIR)

    if args.hdf5_file:  ## single file — no UI needed
        stop_event = threading.Event()
        log_all_frames(args.hdf5_file, args, mesh_loader, stop_event, print)
    else:               ## load folder — show file selector UI
        hdf5_files = get_hdf5_files(args.data_dir)
        if not hdf5_files:
            raise FileNotFoundError(f"No collection_*.hdf5 files in {args.data_dir}")
        root = tk.Tk()
        app = FileSelectorApp(root, hdf5_files, args, mesh_loader)
        app._load_file(str(hdf5_files[args.file_index]), args.file_index)
        root.mainloop()

    rr.script_teardown(args)


if __name__ == "__main__":
    main()
