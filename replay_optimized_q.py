#!/usr/bin/env python3
"""Replay optimized q_trajectory on RM65 arm using Rerun.

Usage:
    python replay_optimized_q.py \
        --base-se3 ../PoseOptimization/results/optimized_base_se3.npy \
        --q-trajectory ../PoseOptimization/results/q_trajectory.npy
"""

import argparse
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from utils.utils import URDFRobotLoader
from utils.transform_3d import matrix_to_quaternion

DEFAULT_RM65_VIS_URDF = "URDF_model/RM65/urdf/RM65-6F/urdf/RM65-6F_with_gripper.urdf"


def _se3_to_rr_transform(se3: np.ndarray) -> rr.Transform3D:
    w, x, y, z = matrix_to_quaternion(se3[:3, :3])
    return rr.Transform3D(translation=se3[:3, 3], rotation=rr.Quaternion(xyzw=(x, y, z, w)))


def create_blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Spatial3DView(name="Robot Workspace", origin="/world"),
        rrb.TimePanel(state="expanded"),
    )


def main():
    parser = argparse.ArgumentParser(description="Replay optimized q_trajectory on RM65 arm")
    rr.script_add_args(parser)
    parser.add_argument("--base-se3", type=str, default= '/home/jqh/code/rerun_code/PoseOptimization/results/20260326_212048/best/optimized_base_se3.npy',
                        help="Path to optimized_base_se3.npy (4x4 SE3 matrix)")
    parser.add_argument("--q-trajectory", type=str, default='/home/jqh/code/rerun_code/PoseOptimization/results/20260326_212048/best/right_q_trajectory.npy' ,
                        help="Path to q_trajectory.npy (N x 6 joint angles)")
    args = parser.parse_args()

    # Load data
    base_se3 = np.load(args.base_se3)
    q_traj = np.load(args.q_trajectory)
    num_frames, n_dofs = q_traj.shape
    print(f"Loaded base SE3 and q_trajectory ({num_frames} frames, {n_dofs} DOFs)")

    # Init Rerun
    rr.script_setup(args, "replay_optimized_q", default_blueprint=create_blueprint())
    rr.send_blueprint(create_blueprint(), make_active=True, make_default=True)

    # Log world origin axes
    rr.log("world/origin", rr.Arrows3D(
        origins=[[0, 0, 0]] * 3,
        vectors=[[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]],
        colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
    ), static=True)

    # Load RM65 URDF
    robot_loader = URDFRobotLoader(DEFAULT_RM65_VIS_URDF)
    robot_loader.log_static_meshes("world/robot", albedo_factor=[220, 180, 150, 255])

    # Set base transform
    rr.log("world/robot", _se3_to_rr_transform(base_se3), static=True)

    # Replay trajectory
    ee_trail = []
    for frame_idx in range(num_frames):
        rr.set_time("frame", sequence=frame_idx)

        # Apply joint angles directly
        joint_dict = {f"joint_{i+1}": float(q_traj[frame_idx, i]) for i in range(n_dofs)}
        robot_loader.log_joint_transforms("world/robot", joint_dict)

        if (frame_idx + 1) % 10 == 0:
            print(f"  {frame_idx + 1}/{num_frames}")

    rr.script_teardown(args)
    print("Done.")


if __name__ == "__main__":
    main()
