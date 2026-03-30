#!/usr/bin/env python3
"""Visualize UMI robot trajectory with IK-driven robot arm rendering using Rerun."""

import argparse
import h5py
from pathlib import Path
from typing import Optional

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from utils.utils import (
    UMIDataLoader_Qpos,
    URDFRobotLoader,
    RobotModel,
    get_two_arm_iks,
)
from utils.transform_3d import (
    rotation_6d_to_matrix,
    matrix_to_quaternion,
    pose_9d_to_matrix,
    create_new_base_gripper,
)

CAMERAS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
ARMS = [
    ("left",  [200, 200, 255, 255], [0, 0, 255]),
    ("right", [255, 200, 200, 255], [255, 0, 0]),
]
DEFAULT_URDF_PATH = "/home/jqh/code/rerun_code/umi/URDF_model/gripper_model/urdf/arx_umi.urdf"
DEFAULT_ROBOT_URDF = "URDF_model/arx_description/urdf/R5a_raw.urdf"
DEFAULT_RM65_URDF = "URDF_model/RM65/urdf/RM65-6F/urdf/RM65-6F_raw.urdf"
DEFAULT_RM65_VIS_URDF = "URDF_model/RM65/urdf/RM65-6F/urdf/RM65-6F_with_gripper.urdf"
TCP_OFFSET = np.eye(4)
TCP_OFFSET[:3, 3] = np.array([0, -0.055, 0.0101])  # Example TCP offset (5cm forward)
TCP_OFFSET[:3, :3] = np.array([[0,1,0],[0,0,1],[1,0,0]])

# RM65 arm base poses — define RIGHT, LEFT is mirrored about y = _MIRROR_Y
_MIRROR_Y = 0.3

def _mirror_se3_y(se3: np.ndarray, y_plane: float = _MIRROR_Y) -> np.ndarray:
    """Mirror an SE3 pose about the plane y=y_plane."""
    M = np.diag([1.0, -1.0, 1.0])
    result = se3.copy()
    result[:3, :3] = M @ se3[:3, :3] @ M
    result[1, 3] = 2 * y_plane - se3[1, 3]
    return result

RM65_RIGHT_BASE = np.eye(4)
RM65_RIGHT_BASE[:3, 3] = [0.00, 0.20, -0.08]

RM65_LEFT_BASE = _mirror_se3_y(RM65_RIGHT_BASE)
INV_RM65_RIGHT_BASE = np.linalg.inv(RM65_RIGHT_BASE)
INV_RM65_LEFT_BASE = np.linalg.inv(RM65_LEFT_BASE)

LEFT_BASE = np.array([[1,0,0,0],
                      [0,1,0,-0.60],
                      [0,0,1,0],
                      [0,0,0,1]],dtype=np.float64)

EE_OFFSET = np.array([[0, 0, 1, 0],
                      [0,-1, 0, 0],
                      [1, 0, 0, 0],
                      [0, 0, 0, 1]],dtype=np.float64)

def _se3_to_rr_transform(se3: np.ndarray) -> rr.Transform3D:
    """Convert an SE3 matrix to a Rerun Transform3D."""
    w, x, y, z = matrix_to_quaternion(se3[:3, :3])
    return rr.Transform3D(translation=se3[:3, 3], rotation=rr.Quaternion(xyzw=(x, y, z, w)))  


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
            urdf_loader: URDFRobotLoader, trajectory: list):
    pos = state[:3]
    rot_matrix = rotation_6d_to_matrix(state[3:9])
    w, x, y, z = matrix_to_quaternion(rot_matrix)
    gripper_angle = state[9] / 1000. / 2.

    rr.log(f"world/{arm}_gripper/gripper",
           rr.Transform3D(translation=pos, rotation=rr.Quaternion(xyzw=(x, y, z, w))))

    urdf_loader.log_joint_transforms(f"world/{arm}_gripper/gripper",
                                     {"arx_umi_left_joint": gripper_angle})

    trajectory.append(pos.copy())
    if len(trajectory) > 1:
        rr.log(f"world/{arm}_gripper/trajectory",
               rr.Points3D(np.array(trajectory), colors=color_trail))


def log_cameras(loader: UMIDataLoader_Qpos, frame_idx: int):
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
    global RM65_RIGHT_BASE, INV_RM65_RIGHT_BASE, RM65_LEFT_BASE, INV_RM65_LEFT_BASE
    if args.rm65_base:
        RM65_RIGHT_BASE = np.load(args.rm65_base)
        INV_RM65_RIGHT_BASE = np.linalg.inv(RM65_RIGHT_BASE)
        RM65_LEFT_BASE = _mirror_se3_y(RM65_RIGHT_BASE)
        INV_RM65_LEFT_BASE = np.linalg.inv(RM65_LEFT_BASE)
        print(f"Loaded RM65 right base pose from {args.rm65_base}")
        print(f"\nRM65_RIGHT_BASE:{RM65_RIGHT_BASE}")

    if args.hdf5_file:
        hdf5_path_tcp_frame0 = args.hdf5_file
    else:
        hdf5_files = sorted(Path(DEFAULT_DATA_DIR).glob("collection_*.hdf5"))
        hdf5_path_tcp_frame0 = str(hdf5_files[args.file_index])

    rr.script_setup(args, "umi_ik_visualization", default_blueprint=create_blueprint())
    if reset_ui:
        rr.send_blueprint(create_blueprint(), make_active=True, make_default=True)

    # Log file name prominently in the UI
    display_name = Path(hdf5_path_tcp_frame0).stem
    rr.log("file_info", rr.TextDocument(
        f"# {display_name}\n\n`{hdf5_path_tcp_frame0}`",
        media_type=rr.MediaType.MARKDOWN,
    ), static=True)

    print("Loading gripper URDF...")
    gripper_loader = URDFRobotLoader(DEFAULT_URDF_PATH)
    for arm, color_mesh, *_ in ARMS:
        gripper_loader.log_static_meshes(f"world/{arm}_gripper/gripper", albedo_factor=color_mesh)

    print("Loading robot URDF and IK model...")
    robot_urdf = DEFAULT_ROBOT_URDF
    robot_ik = RobotModel(robot_urdf, link_id=6, dof=6)
    left_robot_loader = URDFRobotLoader(robot_urdf)
    right_robot_loader = URDFRobotLoader(robot_urdf)
    left_robot_loader.log_static_meshes("world/left_robot", albedo_factor=[150, 150, 220, 255])
    right_robot_loader.log_static_meshes("world/right_robot", albedo_factor=[220, 150, 150, 255])
    rr.log("world/left_robot", rr.Transform3D(translation=[0., 0.6, 0.]), static=True)

    print("Loading RM65 URDF and IK model...")
    rm65_ik = RobotModel(DEFAULT_RM65_URDF, link_id=6, dof=6)
    rm65_left_loader = URDFRobotLoader(DEFAULT_RM65_VIS_URDF)
    rm65_right_loader = URDFRobotLoader(DEFAULT_RM65_VIS_URDF)
    rm65_left_loader.log_static_meshes("world/rm65_left_robot", albedo_factor=[150, 220, 150, 255])
    rm65_right_loader.log_static_meshes("world/rm65_right_robot", albedo_factor=[220, 180, 150, 255])
    rr.log("world/rm65_right_robot", _se3_to_rr_transform(RM65_RIGHT_BASE), static=True)
    rr.log("world/rm65_left_robot", _se3_to_rr_transform(RM65_LEFT_BASE), static=True)

    trajectories = {arm: [] for arm, *_ in ARMS}

    with h5py.File(hdf5_path_tcp_frame0, 'r') as f:
        pos_origin = f['state/frame0/pos_origin'][:]
        rot_origin_6d = f['state/frame0/rot_origin_6d'][:]
    frame0_state = np.concatenate([pos_origin, rot_origin_6d])
    T_frame0 = pose_9d_to_matrix(frame0_state) @ TCP_OFFSET  ## frame0 Right tracker pose in world coordinate

    

    with UMIDataLoader_Qpos(hdf5_path_tcp_frame0) as loader_tcp:
        num_frames = loader_tcp.get_num_frames()
        max_frames = min(args.max_frames or num_frames, num_frames)
        print(f"Frames: {num_frames}, processing: {max_frames}")

        ## Compute coordinate frame from frame 0 gripper pair
        left0 = T_frame0 @ pose_9d_to_matrix(loader_tcp.get_state(0, "left")[:9])
        right0 = T_frame0 @ pose_9d_to_matrix(loader_tcp.get_state(0, "right")[:9])  ## world coordinate tcp pose 

        gripper_base_new = create_new_base_gripper(left0, right0)

        has_tracker_coord = (args.tracker_coordinate
                             and loader_tcp.get_tracker_state(0, "left") is not None)
        if has_tracker_coord:
            print("Tracker coordinate data found — will visualize tracker arrows.")

        prev_left_joints: Optional[np.ndarray] = None
        prev_right_joints: Optional[np.ndarray] = None
        prev_rm65_left_joints: Optional[np.ndarray] = None
        prev_rm65_right_joints: Optional[np.ndarray] = None

        # Load optimized q trajectories for IK initial guesses
        opt_left_q: Optional[np.ndarray] = None
        opt_right_q: Optional[np.ndarray] = None
        if args.q_trajectory_dir:
            q_dir = Path(args.q_trajectory_dir)
            opt_left_q = np.load(q_dir / "left_q_trajectory.npy")
            opt_right_q = np.load(q_dir / "right_q_trajectory.npy")
            print(f"Loaded optimized q trajectories: left {opt_left_q.shape}, right {opt_right_q.shape}")

        for frame_idx in range(max_frames):
            rr.set_time("frame", sequence=frame_idx)

            if frame_idx == 0:
                log_world_origin()

            left_state_tcp0 = pose_9d_to_matrix(loader_tcp.get_state(frame_idx,"left")[:9])  ## se3 pose in tcp frame 0 coordinate
            right_state_tcp0 = pose_9d_to_matrix(loader_tcp.get_state(frame_idx,"right")[:9])  ## se3 pose in tcp frame 0 coordinate
            left_gripper = loader_tcp.get_state(frame_idx,"left")[-1]
            right_gripper = loader_tcp.get_state(frame_idx,"right")[-1]
            # if frame_idx <= 20:
            #     print(f"left state in tcp0: {left_state_tcp0}")

            left_state = se3_to_state(se3=right0 @ left_state_tcp0, gripper_angle=left_gripper)
            right_state = se3_to_state(se3=right0 @ right_state_tcp0, gripper_angle=right_gripper)

             ## move gripper to same position of arx
            robot_match_pose = np.eye(4)
            robot_match_pose[:3, 3] = np.array([0.15, 0.3, 0.2])  ## np.array([0.1, 0.3, 0.2]) 
            left_se3_match_base = robot_match_pose @ np.linalg.inv(gripper_base_new) @ right0 @ left_state_tcp0
            right_se3_match_base = robot_match_pose @ np.linalg.inv(gripper_base_new) @ right0 @ right_state_tcp0
            
            left_state_match_base = se3_to_state(left_se3_match_base, left_gripper) 
            right_state_match_base = se3_to_state(right_se3_match_base, right_gripper)

            ## Log gripper meshes and trajectories
            for arm, color_mesh, color_trail in ARMS:
                state = left_state_match_base if arm == "left" else right_state_match_base
                log_gripper(arm, color_mesh, color_trail, state, gripper_loader,
                        trajectories[arm])

            # Log tracker coordinate arrows (transformed to match base)
            if has_tracker_coord:
                for arm, *_ in ARMS:
                    tracker_state = loader_tcp.get_tracker_state(frame_idx, arm)
                    if tracker_state is not None:
                        tracker_se3 = pose_9d_to_matrix(tracker_state[:9])
                        tracker_transformed = robot_match_pose @ np.linalg.inv(gripper_base_new) @ T_frame0 @ tracker_se3
                        transformed_state = se3_to_state(tracker_transformed, tracker_state[9])
                        log_arrows(arm, transformed_state,arrow_name='tracker')

            # Solve IK for both arms
            left_pose = LEFT_BASE @ left_se3_match_base
            right_pose = right_se3_match_base 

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

            # Update robot arm joint transforms
            left_robot_loader.log_joint_transforms("world/left_robot", left_joint_dict)
            right_robot_loader.log_joint_transforms("world/right_robot", right_joint_dict)

            # RM65 IK: transform world-frame targets to RM65 local frames
            rm65_right_target = INV_RM65_RIGHT_BASE @ right_se3_match_base @ EE_OFFSET
            rm65_left_target = INV_RM65_LEFT_BASE @ left_se3_match_base   @ EE_OFFSET

            # Use optimized q trajectory as rest pose if available, else fall back to previous
            rm65_left_rest = (opt_left_q[frame_idx] if opt_left_q is not None and frame_idx < len(opt_left_q)
                              else prev_rm65_left_joints)
            rm65_right_rest = (opt_right_q[frame_idx] if opt_right_q is not None and frame_idx < len(opt_right_q)
                               else prev_rm65_right_joints)

            rm65_left_joints_new, rm65_left_ok = rm65_ik.ik(
                rm65_left_target, rest_pose=rm65_left_rest)
            rm65_right_joints_new, rm65_right_ok = rm65_ik.ik(
                rm65_right_target, rest_pose=rm65_right_rest)

            if not rm65_left_ok:
                rm65_left_joints_new = (prev_rm65_left_joints if prev_rm65_left_joints is not None
                                        else np.zeros(rm65_ik.dof))
            if not rm65_right_ok:
                rm65_right_joints_new = (prev_rm65_right_joints if prev_rm65_right_joints is not None
                                         else np.zeros(rm65_ik.dof))
            if rm65_left_ok:
                prev_rm65_left_joints = rm65_left_joints_new
            if rm65_right_ok:
                prev_rm65_right_joints = rm65_right_joints_new

            rm65_left_jd = {f"joint_{i+1}": float(rm65_left_joints_new[i]) for i in range(6)}
            rm65_right_jd = {f"joint_{i+1}": float(rm65_right_joints_new[i]) for i in range(6)}
            left_grip_angle = left_grip_raw / 1000. / 2.
            right_grip_angle = right_grip_raw / 1000. / 2.
            rm65_left_jd["r5a_umi_left_joint"] = left_grip_angle
            rm65_left_jd["r5a_umi_right_joint"] = left_grip_angle
            rm65_right_jd["r5a_umi_left_joint"] = right_grip_angle
            rm65_right_jd["r5a_umi_right_joint"] = right_grip_angle
            rm65_left_loader.log_joint_transforms("world/rm65_left_robot", rm65_left_jd)
            rm65_right_loader.log_joint_transforms("world/rm65_right_robot", rm65_right_jd)

            log_cameras(loader_tcp, frame_idx)

            if (frame_idx + 1) % 10 == 0:
                print(f"  {frame_idx + 1}/{max_frames} "
                      f"(IK: L={'ok' if left_ik_ok else 'fail'}, "
                      f"R={'ok' if right_ik_ok else 'fail'}, "
                      f"RM65-L={'ok' if rm65_left_ok else 'fail'}, "
                      f"RM65-R={'ok' if rm65_right_ok else 'fail'})")

    rr.script_teardown(args)


if __name__ == "__main__":

    DEFAULT_DATA_DIR = '/home/jqh/data/nas-extend/compressed_data/umi/new_init_pose_debug'\
    # DEFAULT_DATA_DIR = "/home/jqh/data/nas/compressed_data/umi/final/folding_skirt_sz_20260302_compressed"
  
    parser = argparse.ArgumentParser(
        description="Visualize UMI robot trajectory with IK-driven arm rendering")
    rr.script_add_args(parser)
    parser.add_argument("--hdf5-file", type=str)
    parser.add_argument("--max-frames", type=int, default=1000)
    parser.add_argument("--tracker-coordinate",action='store_true', default=True)
    parser.add_argument("--file-index", type=int, default=0,
                        help="Index of the HDF5 file in data-dir to load")
    parser.add_argument("--rm65-base", type=str, default=None,
                        help="Path to optimized SE(3) .npy file for RM65 right arm base pose")
    parser.add_argument("--q-trajectory-dir", type=str, default=None,
                        help="Directory containing left_q_trajectory.npy and right_q_trajectory.npy for IK initial guesses")

    main(args=parser.parse_args(), reset_ui=True)
