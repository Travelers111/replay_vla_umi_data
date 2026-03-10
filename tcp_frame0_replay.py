#!/usr/bin/env python3
"""Visualize UMI robot trajectory with IK-driven robot arm rendering using Rerun."""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from utils.utils import (
    UMIDataLoader,
    UMIDataLoader_Qpos,
    GripperMeshLoader,
    RobotModel,
    RobotMeshLoader,
    rotation_6d_to_matrix,
    matrix_to_quaternion,
    pose_9d_to_matrix,
    create_new_base_gripper,
    get_two_arm_iks,
)

CAMERAS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
ARMS = [
    ("left",  [200, 200, 255, 255], [0, 0, 255]),
    ("right", [255, 200, 200, 255], [255, 0, 0]),
]
DEFAULT_MESH_DIR = "/home/jqh/code/rerun_code/umi/URDF_model/gripper_model/meshes/arx_umi"
DEFAULT_ROBOT_URDF = "URDF_model/arx_description/urdf/R5a_raw.urdf"
TCP_OFFSET = np.eye(4)
TCP_OFFSET[:3, 3] = np.array([0, -0.055, 0.0101])  # Example TCP offset (5cm forward)
TCP_OFFSET[:3, :3] = np.array([[0,1,0],[0,0,1],[1,0,0]])  


def apply_offset_on_state(state: np.ndarray , offset = np.ndarray) -> np.ndarray:
    """ right multiply"""
    state_se3 = pose_9d_to_matrix(state[:9])
    state_se3_applied = state_se3 @ offset 
    rot = state_se3_applied[:3, :3]
    trans = state_se3_applied[:3, 3]
    result = np.empty(10, dtype=np.float64)
    result[:3] = trans
    result[3:6] = rot[0]
    result[6:9] = rot[1]
    result[9] = state[9]
    return result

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


def log_cameras(loader: UMIDataLoader, frame_idx: int):
    for cam in CAMERAS:
        img = loader.get_image(frame_idx, cam)
        if img is not None:
            rr.log(f"cameras/{cam}", rr.Image(img))


def log_arrows(arm: str, state: np.ndarray, arrow_name: str ,arrow_length: float = 0.05):
    pos = state[:3]
    rot_matrix = rotation_6d_to_matrix(state[3:9])

    # robot_match_pose @ np.linalg.inv(gripper_base_new) @ right0 @ tracker_offset 

    x_vec = rot_matrix @ np.array([arrow_length, 0, 0])
    y_vec = rot_matrix @ np.array([0, arrow_length, 0])
    z_vec = rot_matrix @ np.array([0, 0, arrow_length])
    rr.log(f"world/{arm}_{arrow_name}/arrows", rr.Arrows3D(
        origins=[pos, pos, pos],
        vectors=[x_vec, y_vec, z_vec],
        colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
    ))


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
        hdf5_files = sorted(Path(DEFAULT_DATA_DIR_TRACKER).glob("collection_*.hdf5"))
        hdf5_path = str(hdf5_files[args.file_index])
        hdf5_files_tcp_frame0 = sorted(Path(DEFAULT_DATA_DIR_TCP_FRAME0).glob("collection_*.hdf5"))
        hdf5_path_tcp_frame0 = str(hdf5_files_tcp_frame0[args.file_index])
        

    rr.script_setup(args, "umi_ik_visualization", default_blueprint=create_blueprint())
    if reset_ui:
        rr.send_blueprint(create_blueprint(), make_active=True, make_default=True)

    # Log file name prominently in the UI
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

    # Robot base poses (side-by-side for visibility)
    left_robot_base = np.eye(4)
    left_robot_base[:3, 3] = np.array([0., 0.6, 0.])
    right_robot_base = np.eye(4)  # at origin

    trajectories = {arm: [] for arm, *_ in ARMS}

    with UMIDataLoader(hdf5_path) as loader, UMIDataLoader_Qpos(hdf5_path_tcp_frame0) as loader_tcp:
        num_frames = loader_tcp.get_num_frames()
        max_frames = min(args.max_frames or num_frames, num_frames)
        print(f"Frames: {num_frames}, processing: {max_frames}")

        # Compute coordinate frame from frame 0 gripper pair
        left0 = pose_9d_to_matrix(loader.get_state(0, "left")[:9]) @ TCP_OFFSET
        right0 = pose_9d_to_matrix(loader.get_state(0, "right")[:9]) @ TCP_OFFSET

        gripper_base_new = create_new_base_gripper(left0, right0)
        
        import pdb 
        pdb.set_trace()

        has_tracker_coord = (args.tracker_coordinate 
                             and loader_tcp.get_tracker_state(0, "left") is not None)
        if has_tracker_coord:
            print("Tracker coordinate data found — will visualize tracker arrows.")

        prev_left_joints: Optional[np.ndarray] = None
        prev_right_joints: Optional[np.ndarray] = None

        for frame_idx in range(max_frames):
            rr.set_time("frame", sequence=frame_idx)

            if frame_idx == 0:
                log_world_origin()

            # left_state = apply_offset_on_state(loader.get_state(frame_idx, "left"), TCP_OFFSET)  ## offset to tcp coordinate
            # right_state = apply_offset_on_state(loader.get_state(frame_idx, "right"), TCP_OFFSET)

            left_state_tcp0 = pose_9d_to_matrix(loader_tcp.get_state(frame_idx,"left")[:9])  ## se3 pose in tcp frame 0 coordinate
            right_state_tcp0 = pose_9d_to_matrix(loader_tcp.get_state(frame_idx,"right")[:9])  ## se3 pose in tcp frame 0 coordinate
            left_gripper = loader_tcp.get_state(frame_idx,"left")[-1]
            right_gripper = loader_tcp.get_state(frame_idx,"right")[-1]

            left_state = se3_to_state(se3= right0 @ left_state_tcp0, gripper_angle=left_gripper )
            right_state = se3_to_state(se3= right0 @ right_state_tcp0, gripper_angle=right_gripper)

             ## move gripper to same position of arx 
            robot_match_pose = np.eye(4)
            robot_match_pose[:3, 3] = np.array([0.1, 0.3, 0.2])
            left_se3_match_base = robot_match_pose @ np.linalg.inv(gripper_base_new) @ right0 @ left_state_tcp0
            right_se3_match_base = robot_match_pose @ np.linalg.inv(gripper_base_new) @ right0 @ right_state_tcp0
            
            left_state_match_base = se3_to_state(left_se3_match_base, left_gripper) 
            right_state_match_base = se3_to_state(right_se3_match_base, right_gripper)

            ## Log gripper meshes and trajectories
            for arm, color_mesh, color_trail in ARMS:
                state = left_state_match_base if arm == "left" else right_state_match_base
                log_gripper(arm, color_mesh, color_trail, state, mesh_loader,
                        trajectories[arm])

            # Log tracker coordinate arrows (transformed to match base)
            if has_tracker_coord:
                for arm, *_ in ARMS:
                    tracker_state = loader_tcp.get_tracker_state(frame_idx, arm)
                    if tracker_state is not None:
                        tracker_se3 = pose_9d_to_matrix(tracker_state[:9])
                        tracker_transformed = robot_match_pose @ np.linalg.inv(gripper_base_new) @ right0 @ tracker_se3
                        transformed_state = se3_to_state(tracker_transformed, tracker_state[9])
                        log_arrows(arm, transformed_state,arrow_name='tracker')

            # Solve IK for both arms
            left_pose = pose_9d_to_matrix(left_state[:9])   ## se3 
            right_pose = pose_9d_to_matrix(right_state[:9]) 

            left_joints, right_joints = get_two_arm_iks(
                robot_ik, gripper_base_new, left_pose, right_pose,
                prev_left_joints, prev_right_joints,
            )

            left_ik_ok = left_joints is not None
            right_ik_ok = right_joints is not None

            # Fall back to previous joints on failure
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

            # Build joint dicts: joint1-6 from IK, joint7/8 from gripper data
            left_grip_raw = float(left_state[9])
            right_grip_raw = float(right_state[9])
            left_joint_dict = {f"joint{i+1}": float(left_joints[i]) for i in range(6)}
            left_joint_dict["joint7"] = left_grip_raw / 1000. / 2.
            left_joint_dict["joint8"] = left_grip_raw / 1000. / 2.
            right_joint_dict = {f"joint{i+1}": float(right_joints[i]) for i in range(6)}
            right_joint_dict["joint7"] = right_grip_raw / 1000. / 2.
            right_joint_dict["joint8"] = right_grip_raw / 1000. / 2.

            # Get robot meshes and log to Rerun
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

    DEFAULT_DATA_DIR_TRACKER = "/home/jqh/data/nas/compressed_data/umi/folding_skirt_sz_20260228_compressed"
    DEFAULT_DATA_DIR_TCP_FRAME0 = str(Path(DEFAULT_DATA_DIR_TRACKER).parent / "final" / Path(DEFAULT_DATA_DIR_TRACKER).name)

    parser = argparse.ArgumentParser(
        description="Visualize UMI robot trajectory with IK-driven arm rendering")
    rr.script_add_args(parser)
    parser.add_argument("--hdf5-file", type=str)
    parser.add_argument("--max-frames", type=int, default=1000)
    parser.add_argument("--tracker-coordinate",action='store_true', default=True)
    parser.add_argument("--file-index", type=int, default=0,
                        help="Index of the HDF5 file in data-dir to load")


    main(args=parser.parse_args(), reset_ui=False)
