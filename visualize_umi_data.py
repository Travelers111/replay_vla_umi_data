#!/usr/bin/env python3
"""Visualize dual-arm UMI robot trajectory data from HDF5 files using Rerun."""

import argparse
import time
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
)

CAMERAS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
ARMS = [
    ("left",  [200, 200, 255, 255], [0, 0, 255]),
    ("right", [255, 200, 200, 255], [255, 0, 0]),
]
DEFAULT_MESH_DIR = "/home/jqh/code/rerun_code/umi/URDF_model/gripper_model/meshes/arx_umi"
DEFAULT_DATA_DIR = "/home/jqh/data/nas/compressed_data/umi/folding_skirt_sz_20260212_compressed"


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

    vertices, faces = mesh_loader.get_gripper_mesh(gripper_angle)
    vertex_colors = np.tile(color_mesh, (len(vertices), 1)).astype(np.uint8)
    rr.log(f"world/{arm}_arm/gripper/mesh",
           rr.Mesh3D(vertex_positions=vertices, triangle_indices=faces, vertex_colors=vertex_colors))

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



def main( args: argparse.Namespace, reset_ui:Optional[bool]=True):
    #args = parse_args()
    
    if args.hdf5_file:
        hdf5_path = args.hdf5_file
    else:
        hdf5_files = sorted(Path(DEFAULT_DATA_DIR).glob("collection_*.hdf5"))
        hdf5_path = str(hdf5_files[0])

    rr.script_setup(args, "umi_trajectory_visualization", default_blueprint=create_blueprint())
    if reset_ui :  ## reset the ui to output of create_blueprint()
        rr.send_blueprint(create_blueprint(), make_active=True, make_default=True)

    mesh_loader = GripperMeshLoader(args.mesh_dir)
    trajectories = {arm: [] for arm, *_ in ARMS}

    with UMIDataLoader(hdf5_path) as loader:
        num_frames = loader.get_num_frames()
        max_frames = min(args.max_frames or num_frames, num_frames)
        print(f"Frames: {num_frames}, processing: {max_frames}")

        for frame_idx in range(max_frames):
            rr.set_time("frame", sequence=frame_idx)

            if frame_idx == 0:
                log_world_origin()

            for arm, color_mesh, color_trail in ARMS:
                state = loader.get_state(frame_idx, arm)
                log_arm(arm, color_mesh, color_trail, state, mesh_loader, trajectories[arm])

            log_cameras(loader, frame_idx)

            # time.sleep(0.5)

            if (frame_idx + 1) % 50 == 0:
                print(f"  {frame_idx + 1}/{max_frames}")

    rr.script_teardown(args)


if __name__ == "__main__":
    
    DEFAULT_DATA_DIR = "/home/jqh/data/nas/compressed_data/umi/folding_skirt_sz_20260212_compressed"

    parser = argparse.ArgumentParser(description="Visualize UMI robot trajectory data")
    rr.script_add_args(parser)
    parser.add_argument("--hdf5-file", type=str)
    parser.add_argument("--mesh-dir", type=str, default=DEFAULT_MESH_DIR)
    parser.add_argument("--max-frames", type=int, default=None)

    main(args =parser.parse_args(),reset_ui=False) 
