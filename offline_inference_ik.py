#!/usr/bin/env python3
"""Visualize UMI robot trajectory: GT vs predicted comparison with IK-driven arm rendering."""

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from utils.utils import (
    UMIDataLoader,
    EvalDataLoader,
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

# GT colors
GT_ARMS = [
    ("left",  [200, 200, 255, 255], [0, 0, 255]),
    ("right", [255, 200, 200, 255], [255, 0, 0]),
]
# Predicted colors
PRED_ARMS = [
    ("left",  [150, 150, 220, 255], [0, 255, 255]),
    ("right", [220, 150, 150, 255], [255, 165, 0]),
]

DEFAULT_MESH_DIR = "/home/jqh/code/rerun_code/umi/URDF_model/gripper_model/meshes/arx_umi"
DEFAULT_ROBOT_URDF = "URDF_model/arx_description/urdf/R5a_raw.urdf"
DEFAULT_EVAL_DIR = "/home/jqh/code/foundation_model/easy-mirro/evaluate/data_trajectory/umi_folding_skirt_umi_6days/collection_1770875373"

TCP_OFFSET = np.eye(4)
TCP_OFFSET[:3, 3] = np.array([0, -0.055, 0.0101])
TCP_OFFSET[:3, :3] = np.array([[0,1,0],[0,0,1],[1,0,0]])


def se3_to_state(se3: np.ndarray, gripper_angle: float) -> np.ndarray:
    result = np.empty(10, dtype=np.float64)
    result[:3] = se3[:3, 3]
    result[3:6] = se3[0, :3]
    result[6:9] = se3[1, :3]
    result[9] = gripper_angle
    return result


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


def log_gripper(prefix: str, arm: str, color_mesh, color_trail, state: np.ndarray,
                mesh_loader: GripperMeshLoader, trajectory: list):
    pos = state[:3]
    rot_matrix = rotation_6d_to_matrix(state[3:9])
    w, x, y, z = matrix_to_quaternion(rot_matrix)
    gripper_angle = state[9] / 1000. / 2.

    rr.log(f"world/{prefix}/{arm}_arm/gripper",
           rr.Transform3D(translation=pos, rotation=rr.Quaternion(xyzw=(x, y, z, w))))

    vertices, faces, normals = mesh_loader.get_gripper_mesh(gripper_angle)
    vertex_colors = np.tile(color_mesh, (len(vertices), 1)).astype(np.uint8)
    rr.log(f"world/{prefix}/{arm}_arm/gripper/mesh",
           rr.Mesh3D(vertex_positions=vertices, triangle_indices=faces,
                     vertex_colors=vertex_colors, vertex_normals=normals))

    trajectory.append(pos.copy())
    if len(trajectory) > 1:
        rr.log(f"world/{prefix}/{arm}_arm/trajectory",
               rr.Points3D(np.array(trajectory), colors=color_trail))


def log_pred_trajectory(arm: str, color_trail, pos: np.ndarray, trajectory: list):
    trajectory.append(pos.copy())
    if len(trajectory) > 1:
        rr.log(f"world/pred/{arm}_arm/trajectory",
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


def log_cameras_eval(eval_loader: EvalDataLoader, frame_idx: int,
                     tracker_loader: Optional[UMIDataLoader] = None):
    for cam in CAMERAS:
        img = eval_loader.get_image(frame_idx, cam)
        if img is None and tracker_loader is not None:
            img = tracker_loader.get_image(frame_idx, cam)
        if img is not None:
            rr.log(f"cameras/{cam}", rr.Image(img))


def log_world_origin():
    rr.log("world/origin", rr.Arrows3D(
        origins=[[0, 0, 0]] * 3,
        vectors=[[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
        colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
    ))


def main(args: argparse.Namespace, reset_ui: Optional[bool] = True):
    hdf5_path = args.hdf5_file
    if not hdf5_path:
        hdf5_files = sorted(Path(DEFAULT_DATA_DIR_TRACKER).glob("collection_*.hdf5"))
        hdf5_path = str(hdf5_files[0])

    eval_dir = args.eval_dir or DEFAULT_EVAL_DIR

    rr.script_setup(args, "umi_ik_visualization", default_blueprint=create_blueprint())
    if reset_ui:
        rr.send_blueprint(create_blueprint(), make_active=True, make_default=True)

    print("Loading eval data...")
    eval_loader = EvalDataLoader(eval_dir)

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
    right_robot_base = np.eye(4)

    with UMIDataLoader(hdf5_path) as tracker_loader:
        # Compute coordinate frame from tracker frame 0
        left0 = pose_9d_to_matrix(tracker_loader.get_state(0, "left")[:9]) @ TCP_OFFSET
        right0 = pose_9d_to_matrix(tracker_loader.get_state(0, "right")[:9]) @ TCP_OFFSET
        gripper_base_new = create_new_base_gripper(left0, right0)

        chunk_size = eval_loader.get_chunk_size()
        num_chunks = eval_loader.get_num_frames()
        max_chunks = min(args.max_chunks or num_chunks, num_chunks)
        print(f"Eval chunks: {num_chunks}, processing: {max_chunks} "
              f"(chunk_size={chunk_size}, total frames={max_chunks * chunk_size})")

        robot_match_pose = np.eye(4)
        robot_match_pose[:3, 3] = np.array([0.1, 0.3, 0.2])
        inv_gripper_base = np.linalg.inv(gripper_base_new)

        seq = 0  # global Rerun timeline counter

        for chunk_idx in range(max_chunks):
            # Reset trajectories and IK state at the start of each chunk
            gt_trajectories = {"left": [], "right": []}
            pred_trajectories = {"left": [], "right": []}
            prev_left_joints: Optional[np.ndarray] = None
            prev_right_joints: Optional[np.ndarray] = None

            for step_idx in range(chunk_size):
                rr.set_time("frame", sequence=seq)
                seq += 1

                if chunk_idx == 0 and step_idx == 0:
                    log_world_origin()

                # --- GT visualization (gripper meshes + trails) ---
                for arm, color_mesh, color_trail in GT_ARMS:
                    gt_state_10d = eval_loader.get_gt_state(chunk_idx, arm, step_idx)
                    gt_se3 = pose_9d_to_matrix(gt_state_10d[:9])
                    gt_gripper = gt_state_10d[9]
                    gt_se3_match = robot_match_pose @ inv_gripper_base @ right0 @ gt_se3
                    gt_state_match = se3_to_state(gt_se3_match, gt_gripper)
                    log_gripper("gt", arm, color_mesh, color_trail, gt_state_match,
                                mesh_loader, gt_trajectories[arm])

                # --- Predicted visualization (IK robot + trails) ---
                pred_states = {}
                for arm, color_mesh, color_trail in PRED_ARMS:
                    pred_state_10d = eval_loader.get_pred_state(chunk_idx, arm, step_idx)
                    pred_se3 = pose_9d_to_matrix(pred_state_10d[:9])
                    pred_gripper = pred_state_10d[9]
                    pred_se3_world = right0 @ pred_se3
                    pred_se3_match = robot_match_pose @ inv_gripper_base @ pred_se3_world
                    pred_state_match = se3_to_state(pred_se3_match, pred_gripper)
                    pred_states[arm] = (pred_state_match, pred_se3_world)
                    log_pred_trajectory(arm, color_trail, pred_state_match[:3],
                                        pred_trajectories[arm])

                # Solve IK for predicted poses (world-frame SE3, before match-base transform)
                left_pred_state = pred_states["left"][0]
                right_pred_state = pred_states["right"][0]
                left_pose = pred_states["left"][1]   # pred_se3_world
                right_pose = pred_states["right"][1]  # pred_se3_world

                left_joints, right_joints = get_two_arm_iks(
                    robot_ik, gripper_base_new, left_pose, right_pose,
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

                # Build joint dicts with predicted gripper angles
                left_grip_raw = float(left_pred_state[9])
                right_grip_raw = float(right_pred_state[9])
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

                log_robot_mesh("world/pred/left_robot/mesh", left_verts, left_faces,
                               [150, 150, 220], left_ik_ok, left_normals)
                log_robot_mesh("world/pred/right_robot/mesh", right_verts, right_faces,
                               [220, 150, 150], right_ik_ok, right_normals)

                # Camera images from eval (one per chunk, log only on first step)
                if step_idx == 0:
                    log_cameras_eval(eval_loader, chunk_idx, tracker_loader)

            print(f"  Chunk {chunk_idx + 1}/{max_chunks} done")

    rr.script_teardown(args)


if __name__ == "__main__":

    DEFAULT_DATA_DIR_TRACKER = "/home/jqh/data/nas/compressed_data/umi/folding_skirt_sz_20260212_compressed"

    parser = argparse.ArgumentParser(
        description="Visualize UMI eval: GT vs predicted with IK-driven arm rendering")
    rr.script_add_args(parser)
    parser.add_argument("--hdf5-file", type=str, help="Tracker HDF5 for frame 0 reference")
    parser.add_argument("--eval-dir", type=str, help="Path to eval episode directory with pkl files")
    parser.add_argument("--max-chunks", type=int, default=1000)

    main(args=parser.parse_args(), reset_ui=True)
