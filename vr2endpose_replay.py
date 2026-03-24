#!/usr/bin/env python3
"""Visualize UMI robot trajectory with IK-driven robot arm rendering using Rerun."""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from typing import Tuple, Optional

from utils.utils import (
    UMIDataLoader,
    UMIDataLoader_Qpos,
    GripperURDFLoader,
    RobotModel,
    RobotMeshLoader)
from utils.transform_3d import (
    rotation_6d_to_matrix,
    matrix_to_quaternion,
    pose_9d_to_matrix,
    create_new_base_gripper,
)

from tcp_frame0_replay import (
    se3_to_state,
    create_blueprint,
    log_cameras,
    log_gripper,
    log_robot_mesh,
    log_world_origin
)

CAMERAS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
ARMS = [
    ("left",  [200, 200, 255, 255], [0, 0, 255]),
    ("right", [255, 200, 200, 255], [255, 0, 0]),
]
DEFAULT_URDF_PATH = "/home/jqh/code/rerun_code/umi/URDF_model/gripper_model/urdf/arx_umi.urdf"
DEFAULT_ROBOT_URDF = "URDF_model/arx_description/urdf/R5a_raw.urdf"
# TCP_OFFSET = np.eye(4)
# TCP_OFFSET[:3, 3] = np.array([0, -0.055, 0.0101])  # Example TCP offset (5cm forward)
# TCP_OFFSET[:3, :3] = np.array([[0,1,0],[0,0,1],[1,0,0]])  

LEFT_BASE = np.array([[1,0,0,0],
                      [0,1,0,-0.60],
                      [0,0,1,0],
                      [0,0,0,1]],dtype=np.float64)

RIGHT_BASE = np.array([[1,0,0,0],
                      [0,1,0,0.0],
                      [0,0,1,0],
                      [0,0,0,1]],dtype=np.float64)

GRIPPER_BASE = np.array([[1,0,0,0.15],
                       [0,1,0,0.0],
                       [0,0,1,0.15],
                       [0,0,0,1]],dtype=np.float64)

# LEFT_BIOS = np.array([[1,0,0,0],
#                       [0,1,0,-0.1],
#                       [0,0,1,0],
#                       [0,0,0,1]],dtype=np.float64)

# RIGHT_BIOS = np.array([[1,0,0,0],
#                       [0,1,0,0.1],
#                       [0,0,1,0],
#                       [0,0,0,1]],dtype=np.float64)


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
    # robot_match_pose = np.eye(4)
    # robot_match_pose[:3, 3] = np.array([0.1, 0.3, 0.2])

    # inv_base = np.linalg.inv(gripper_base_new)
    # new_left = inv_base @ left_pose
    # new_right = inv_base @ right_pose

    # right_target = robot_match_pose @ new_right

    # left_robot_pose = np.eye(4)
    # left_robot_pose[:3, 3] = np.array([0., 0.6, 0.])
    # left_target = np.linalg.inv(left_robot_pose) @ robot_match_pose @ new_left

    right_target= right_pose
    left_target = left_pose

    right_joints, right_success = robot_model.ik(right_target, rest_pose=prev_right)
    left_joints, left_success = robot_model.ik(left_target, rest_pose=prev_left)

    return (left_joints if left_success else None,
            right_joints if right_success else None)

def main(args: argparse.Namespace, reset_ui: Optional[bool] = True):
    if args.hdf5_file:
        hdf5_path = args.hdf5_file
    else:
        hdf5_files = sorted(Path(DEFAULT_DATA_DIR_TRACKER).glob("collection_*.hdf5"))
        hdf5_path = str(hdf5_files[args.file_index])
        # hdf5_files_tcp_frame0 = sorted(Path(DEFAULT_DATA_DIR_TCP_FRAME0).glob("collection_*.hdf5"))
        # hdf5_path_tcp_frame0 = str(hdf5_files_tcp_frame0[args.file_index])
        

    rr.script_setup(args, "umi_ik_visualization", default_blueprint=create_blueprint())
    if reset_ui:
        rr.send_blueprint(create_blueprint(), make_active=True, make_default=True)

    # Log file name prominently in the UI
    display_name = Path(hdf5_path).stem
    rr.log("file_info", rr.TextDocument(
        f"# {display_name}\n\n`{hdf5_path}`",
        media_type=rr.MediaType.MARKDOWN,
    ), static=True)

    print("Loading gripper URDF...")
    urdf_loader = GripperURDFLoader(DEFAULT_URDF_PATH)
    for arm, *_ in ARMS:
        urdf_loader.log_static_meshes(f"world/{arm}_arm/gripper")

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

    with UMIDataLoader_Qpos(hdf5_path) as loader:
        num_frames = loader.get_num_frames()
        max_frames = min(args.max_frames or num_frames, num_frames)
        print(f"Frames: {num_frames}, processing: {max_frames}")

        # # Compute coordinate frame from frame 0 gripper pair
        # left0 = pose_9d_to_matrix(loader.get_state(0, "left")[:9])  #@ TCP_OFFSET
        # right0 = pose_9d_to_matrix(loader.get_state(0, "right")[:9]) # @ TCP_OFFSET

        gripper_base_new = GRIPPER_BASE

        prev_left_joints: Optional[np.ndarray] = None
        prev_right_joints: Optional[np.ndarray] = None

        for frame_idx in range(max_frames):
            rr.set_time("frame", sequence=frame_idx)

            if frame_idx == 0:
                log_world_origin()

            left_state_se3 = pose_9d_to_matrix(loader.get_state(frame_idx,"left")[:9])  ## se3 pose 
            right_state_se3 = pose_9d_to_matrix(loader.get_state(frame_idx,"right")[:9])  ## se3 pose 
            ## 0.8 to 0.6 
            left_state_se3 = left_state_se3
            right_state_se3 = right_state_se3

            left_gripper = loader.get_state(frame_idx,"left")[-1] * 82 /5.
            right_gripper = loader.get_state(frame_idx,"right")[-1] * 82 /5.
            # print(f"left_gripper{left_gripper}; right_gripper{right_gripper}") 


            left_state = se3_to_state(se3= gripper_base_new @ left_state_se3, gripper_angle=left_gripper )
            right_state = se3_to_state(se3= gripper_base_new @ right_state_se3, gripper_angle=right_gripper)

            #  ## move gripper to same position of arx 
            # robot_match_pose = np.eye(4)
            # robot_match_pose[:3, 3] = np.array([0.1, 0.3, 0.2])
            left_se3_match_base = LEFT_BASE @ gripper_base_new @ left_state_se3   ## in left base coordinate
            right_se3_match_base = RIGHT_BASE  @ gripper_base_new @ right_state_se3  ## in right base coordinate 
            
            left_state_match_base = se3_to_state(left_se3_match_base, left_gripper) 
            right_state_match_base = se3_to_state(right_se3_match_base, right_gripper)

            ## Log gripper meshes and trajectories
            for arm, color_mesh, color_trail in ARMS:
                state = left_state if arm == "left" else right_state
                log_gripper(arm, color_mesh, color_trail, state, urdf_loader,
                        trajectories[arm])


            # Solve IK for both arms
            left_pose = pose_9d_to_matrix(left_state_match_base[:9])   ## se3 
            right_pose = pose_9d_to_matrix(right_state_match_base[:9]) 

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

    DEFAULT_DATA_DIR_TRACKER = "/home/jqh/data/vrdata_for_test/ltt/endpose"
    # DEFAULT_DATA_DIR_TCP_FRAME0 = str(Path(DEFAULT_DATA_DIR_TRACKER).parent / "final" / Path(DEFAULT_DATA_DIR_TRACKER).name)

    parser = argparse.ArgumentParser(
        description="Visualize UMI robot trajectory with IK-driven arm rendering")
    rr.script_add_args(parser)
    parser.add_argument("--hdf5-file", type=str)
    parser.add_argument("--max-frames", type=int, default=1000)
    # parser.add_argument("--tracker-coordinate",action='store_true', default=False)
    parser.add_argument("--file-index", type=int, default=0,
                        help="Index of the HDF5 file in data-dir to load")


    main(args=parser.parse_args(), reset_ui=False)
