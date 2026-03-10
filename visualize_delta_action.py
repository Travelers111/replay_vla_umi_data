#!/usr/bin/env python3
"""Visualize UMI delta action trajectory with IK-driven robot arm rendering using Rerun.

Delta actions are integrated as: T_qpos[i+1] = T_qpos[i] @ T_delta_action[i]
state/frame0 is used only to compute gripper_base_new for IK.
"""

import argparse
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from utils.utils import (
    UMIDataLoader_Qpos,
    UMIDataLoader, 
    GripperMeshLoader,
    RobotModel,
    RobotMeshLoader,
    rotation_6d_to_matrix,
    matrix_to_quaternion,
    pose_9d_to_matrix,
    create_new_base_gripper,
    get_two_arm_iks,
)
from tcp_frame0_replay import TCP_OFFSET

CAMERAS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
ARMS = [
    ("left",  [200, 200, 255, 255], [0, 0, 255]),
    ("right", [255, 200, 200, 255], [255, 0, 0]),
]
DEFAULT_DATA_DIR_ORIGIN = "/home/jqh/data/nas/compressed_data/umi/test_relative_delta_se3_delta"
DEFAULT_DATA_DIR = "/home/jqh/data/nas/compressed_data/umi/final/test_relative_delta_se3_delta"
DEFAULT_MESH_DIR = "/home/jqh/code/rerun_code/umi/URDF_model/gripper_model/meshes/arx_umi"
DEFAULT_ROBOT_URDF = "URDF_model/arx_description/urdf/R5a_raw.urdf"


def se3_to_state(se3: np.ndarray, gripper_angle: np.float64) -> np.ndarray:
    result = np.empty(10, dtype=np.float64)
    result[:3] = se3[:3, 3]
    result[3:6] = se3[0, :3]
    result[6:9] = se3[1, :3]
    result[9] = gripper_angle
    return result


def create_blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.TextDocumentView(name="File Info", origin="/file_info"),
            rrb.Spatial3DView(name="Robot Workspace", origin="/world"),
            rrb.Horizontal(*[
                rrb.Spatial2DView(name=cam, origin=f"/cameras/{cam}") for cam in CAMERAS
            ]),
            row_shares=[1, 5, 3],
        ),
        rrb.TimePanel(state="expanded"),
    )


def log_gripper(arm: str, color_mesh, color_trail, state: np.ndarray,
                mesh_loader: GripperMeshLoader, trajectory: list):
    pos = state[:3]
    rot_matrix = rotation_6d_to_matrix(state[3:9])
    w, x, y, z = matrix_to_quaternion(rot_matrix)
    gripper_angle = state[9] / 1000. / 2.

    rr.log(f"world/{arm}_arm/gripper",
           rr.Transform3D(translation=pos, rotation=rr.Quaternion(xyzw=(x, y, z, w))))

    vertices, faces, normals = mesh_loader.get_gripper_mesh(gripper_angle)
    vertex_colors = np.tile(color_mesh, (len(vertices), 1)).astype(np.uint8)
    rr.log(f"world/{arm}_arm/gripper/mesh",
           rr.Mesh3D(vertex_positions=vertices, triangle_indices=faces,
                     vertex_colors=vertex_colors, vertex_normals=normals))

    trajectory.append(pos.copy())
    if len(trajectory) > 1:
        rr.log(f"world/{arm}_arm/trajectory",
               rr.Points3D(np.array(trajectory), colors=color_trail))


def log_robot_mesh(entity_path: str, vertices: np.ndarray, faces: np.ndarray,
                   color_rgb: list, ik_success: bool,
                   normals: np.ndarray = None):
    alpha = 255 if ik_success else 80
    r, g, b = color_rgb
    vertex_colors = np.tile([r, g, b, alpha], (len(vertices), 1)).astype(np.uint8)
    rr.log(entity_path,
           rr.Mesh3D(vertex_positions=vertices, triangle_indices=faces,
                     vertex_colors=vertex_colors, vertex_normals=normals))


def log_cameras(loader: UMIDataLoader_Qpos, frame_idx: int):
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


def main(args: argparse.Namespace, reset_ui: Optional[bool] = True):
    if args.hdf5_file:
        hdf5_path = args.hdf5_file
    else:
        hdf5_files = sorted(Path(DEFAULT_DATA_DIR).glob("collection_*.hdf5"))
        hdf5_path = str(hdf5_files[args.file_index])
        hdf5_files_origin = sorted(Path(DEFAULT_DATA_DIR_ORIGIN).glob("collection_*.hdf5"))
        hdf5_path_origin = str(hdf5_files_origin[args.file_index])

    rr.script_setup(args, "umi_delta_action_visualization", default_blueprint=create_blueprint())
    if reset_ui:
        rr.send_blueprint(create_blueprint(), make_active=True, make_default=True)

    display_name = Path(hdf5_path).stem
    rr.log("file_info", rr.TextDocument(
        f"# {display_name}\n\n`{hdf5_path}`",
        media_type=rr.MediaType.MARKDOWN,
    ), static=True)

    print("Loading gripper meshes...")
    mesh_loader = GripperMeshLoader(DEFAULT_MESH_DIR)

    print("Loading robot URDF and IK model...")
    robot_urdf = DEFAULT_ROBOT_URDF
    robot_ik = RobotModel(robot_urdf, link_id=6, dof=6)
    left_loader = RobotMeshLoader(robot_urdf)
    right_loader = RobotMeshLoader(robot_urdf)

    left_robot_base = np.eye(4)
    left_robot_base[:3, 3] = np.array([0., 0.6, 0.])
    right_robot_base = np.eye(4)

    trajectories = {arm: [] for arm, *_ in ARMS}

    with UMIDataLoader_Qpos(hdf5_path) as loader, UMIDataLoader(hdf5_path_origin) as loader_origin:
        num_frames = loader.get_num_frames()
        max_frames = min(args.max_frames or num_frames, num_frames)
        print(f"Frames: {num_frames}, processing: {max_frames}")

        # Read frame0 origin and all actions
        with h5py.File(hdf5_path, 'r') as f:
            pos_origin = f['state/frame0/pos_origin'][:]
            rot_origin_6d = f['state/frame0/rot_origin_6d'][:]
            all_actions = f['action'][:]  # (N, 20)

        # # Build T_frame0 from state/frame0
        # frame0_state = np.concatenate([pos_origin, rot_origin_6d])  # (9,)
        # T_frame0 = pose_9d_to_matrix(frame0_state)  @ TCP_OFFSET  # (4, 4)

        # # Initial poses in tcp_frame0 coords
        T_left = pose_9d_to_matrix(loader.get_state(0, "left")[:9])
        T_right = pose_9d_to_matrix(loader.get_state(0, "right")[:9])

        # # gripper_base_new from frame0-transformed initial poses (only use of T_frame0)
        # gripper_base_new = create_new_base_gripper(
        #     T_frame0 @ T_left, T_frame0 @ T_right
        # )
        # import pdb 
        # pdb.set_trace()

        left0 = pose_9d_to_matrix(loader_origin.get_state(0, "left")[:9]) @ TCP_OFFSET
        right0 = pose_9d_to_matrix(loader_origin.get_state(0, "right")[:9]) @ TCP_OFFSET

        gripper_base_new = create_new_base_gripper(left0, right0)

        # import pdb 
        # pdb.set_trace()

        robot_match_pose = np.eye(4)
        robot_match_pose[:3, 3] = np.array([0.1, 0.3, 0.2])
        inv_base = np.linalg.inv(gripper_base_new)

        prev_left_joints: Optional[np.ndarray] = None
        prev_right_joints: Optional[np.ndarray] = None

        for frame_idx in range(max_frames):
            rr.set_time("frame", sequence=frame_idx)

            if frame_idx == 0:
                log_world_origin()

            # Integrate delta actions: T[i+1] = T[i] @ T_delta[i]
            if frame_idx > 0:
                T_delta_left = pose_9d_to_matrix(all_actions[frame_idx - 1, :9])
                T_delta_right = pose_9d_to_matrix(all_actions[frame_idx - 1, 10:19])
                T_left = T_left @ T_delta_left
                T_right = T_right @ T_delta_right

            # Gripper values from qpos (absolute scalar)
            left_gripper = loader.get_state(frame_idx, "left")[9]
            right_gripper = loader.get_state(frame_idx, "right")[9]

            # World-frame poses (for IK and gripper_base_new alignment)
            T_left_world = right0 @ T_left  ## T_frame0 @ T_left
            T_right_world = right0 @ T_right ## T_frame0 @ T_right

            # States for IK input
            left_state = se3_to_state(T_left_world, left_gripper)
            right_state = se3_to_state(T_right_world, right_gripper)

            # Gripper display in match_base frame
            left_se3_match = robot_match_pose @ inv_base @ T_left_world
            right_se3_match = robot_match_pose @ inv_base @ T_right_world
            left_state_match = se3_to_state(left_se3_match, left_gripper)
            right_state_match = se3_to_state(right_se3_match, right_gripper)

            for arm, color_mesh, color_trail in ARMS:
                state = left_state_match if arm == "left" else right_state_match
                log_gripper(arm, color_mesh, color_trail, state, mesh_loader,
                            trajectories[arm])

            # Solve IK for both arms
            left_joints, right_joints = get_two_arm_iks(
                robot_ik, gripper_base_new, T_left_world, T_right_world,
                prev_left_joints, prev_right_joints,
            )

            left_ik_ok = left_joints is not None
            right_ik_ok = right_joints is not None

            if not left_ik_ok:
                left_joints = (prev_left_joints if prev_left_joints is not None
                               else np.zeros(robot_ik.dof))
            if not right_ik_ok:
                right_joints = (prev_right_joints if prev_right_joints is not None
                                else np.zeros(robot_ik.dof))

            if left_ik_ok:
                prev_left_joints = left_joints
            if right_ik_ok:
                prev_right_joints = right_joints

            # Build joint dicts: joint1-6 from IK, joint7/8 from gripper
            left_grip_raw = float(left_state[9])
            right_grip_raw = float(right_state[9])
            left_joint_dict = {f"joint{i+1}": float(left_joints[i]) for i in range(6)}
            left_joint_dict["joint7"] = left_grip_raw / 1000. / 2.
            left_joint_dict["joint8"] = left_grip_raw / 1000. / 2.
            right_joint_dict = {f"joint{i+1}": float(right_joints[i]) for i in range(6)}
            right_joint_dict["joint7"] = right_grip_raw / 1000. / 2.
            right_joint_dict["joint8"] = right_grip_raw / 1000. / 2.

            left_verts, left_faces, left_normals = left_loader.get_robot_mesh(
                left_robot_base, left_joint_dict)
            right_verts, right_faces, right_normals = right_loader.get_robot_mesh(
                right_robot_base, right_joint_dict)

            log_robot_mesh("world/left_robot/mesh", left_verts, left_faces,
                           [150, 150, 220], left_ik_ok, left_normals)
            log_robot_mesh("world/right_robot/mesh", right_verts, right_faces,
                           [220, 150, 150], right_ik_ok, right_normals)

            log_cameras(loader, frame_idx)

            if (frame_idx + 1) % 10 == 0:
                print(f"  {frame_idx + 1}/{max_frames} "
                      f"(IK: L={'ok' if left_ik_ok else 'fail'}, "
                      f"R={'ok' if right_ik_ok else 'fail'})")

    rr.script_teardown(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize UMI delta action trajectory with IK-driven arm rendering")
    rr.script_add_args(parser)
    parser.add_argument("--hdf5-file", type=str)
    parser.add_argument("--max-frames", type=int, default=1000)
    parser.add_argument("--file-index", type=int, default=0,
                        help="Index of the HDF5 file in data-dir to load")

    main(args=parser.parse_args(), reset_ui=False)
