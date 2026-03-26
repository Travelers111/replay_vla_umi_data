#!/usr/bin/env python3
"""Convert HDF5 from tcp_frame0 coordinate to robot match-base coordinate."""

import sys
import h5py
import numpy as np
from pathlib import Path

from utils.transform_3d import (
    rotation_6d_to_matrix,
    pose_9d_to_matrix,
    create_new_base_gripper,
)

TCP_OFFSET = np.eye(4)
TCP_OFFSET[:3, 3] = np.array([0, -0.055, 0.0101])
TCP_OFFSET[:3, :3] = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])

# Gripper-to-EE frame rotation (matches rm_arm_replay.py EE_OFFSET)
EE_OFFSET = np.array([[0, 0, 1, 0],
                      [0,-1, 0, 0],
                      [1, 0, 0, 0],
                      [0, 0, 0, 1]], dtype=np.float64)

LEFT_BASE = np.array([[1, 0, 0, 0],
                       [0, 1, 0, -0.60],
                       [0, 0, 1, 0],
                       [0, 0, 0, 1]], dtype=np.float64)


def se3_to_state(se3: np.ndarray, gripper_angle: np.float64) -> np.ndarray:
    result = np.empty(10, dtype=np.float64)
    result[:3] = se3[:3, 3]
    result[3:6] = se3[0, :3]
    result[6:9] = se3[1, :3]
    result[9] = gripper_angle
    return result


def convert(input_path: str, output_path: str):
    with h5py.File(input_path, 'r') as f_in:
        # Read frame0 origin
        pos_origin = f_in['state/frame0/pos_origin'][:]
        rot_origin_6d = f_in['state/frame0/rot_origin_6d'][:]
        frame0_state = np.concatenate([pos_origin, rot_origin_6d])
        T_frame0 = pose_9d_to_matrix(frame0_state) @ TCP_OFFSET

        qpos_all = f_in['observations/qpos'][:]  # (N, 20)
        num_frames = qpos_all.shape[0]

        # Frame 0 world-coordinate TCP poses
        left0 = T_frame0 @ pose_9d_to_matrix(qpos_all[0, :9])
        right0 = T_frame0 @ pose_9d_to_matrix(qpos_all[0, 10:19])
        gripper_base_new = create_new_base_gripper(left0, right0)

        robot_match_pose = np.eye(4)
        robot_match_pose[:3, 3] = np.array([0.15, 0.3, 0.2])
        inv_base = np.linalg.inv(gripper_base_new)

        # Transform all frames
        new_qpos = np.zeros_like(qpos_all)
        for i in range(num_frames):
            left_tcp0 = pose_9d_to_matrix(qpos_all[i, :9])
            right_tcp0 = pose_9d_to_matrix(qpos_all[i, 10:19])
            left_gripper = qpos_all[i, 9]
            right_gripper = qpos_all[i, 19]

            left_se3 = robot_match_pose @ inv_base @ right0 @ left_tcp0 @ EE_OFFSET
            right_se3 = robot_match_pose @ inv_base @ right0 @ right_tcp0 @ EE_OFFSET

            new_qpos[i, :10] = se3_to_state(left_se3, left_gripper)
            new_qpos[i, 10:20] = se3_to_state(right_se3, right_gripper)

        # Also transform action if present
        has_action = 'action' in f_in
        if has_action:
            action_all = f_in['action'][:]
            new_action = np.zeros_like(action_all)
            for i in range(action_all.shape[0]):
                left_tcp0 = pose_9d_to_matrix(action_all[i, :9])
                right_tcp0 = pose_9d_to_matrix(action_all[i, 10:19])
                left_gripper = action_all[i, 9]
                right_gripper = action_all[i, 19]

                left_se3 = robot_match_pose @ inv_base @ right0 @ left_tcp0 @ EE_OFFSET
                right_se3 = robot_match_pose @ inv_base @ right0 @ right_tcp0 @ EE_OFFSET

                new_action[i, :10] = se3_to_state(left_se3, left_gripper)
                new_action[i, 10:20] = se3_to_state(right_se3, right_gripper)

        # Transform tracker_coordinate if present
        has_tracker = 'tracker_coordinate/observations/qpos' in f_in
        if has_tracker:
            tracker_qpos = f_in['tracker_coordinate/observations/qpos'][:]
            new_tracker_qpos = np.zeros_like(tracker_qpos)
            for i in range(tracker_qpos.shape[0]):
                for arm_slice in [(slice(0, 9), 9, slice(0, 10)),
                                  (slice(10, 19), 19, slice(10, 20))]:
                    pose_sl, grip_idx, out_sl = arm_slice
                    tracker_se3 = pose_9d_to_matrix(tracker_qpos[i, pose_sl])
                    transformed = robot_match_pose @ inv_base @ T_frame0 @ tracker_se3 @ EE_OFFSET
                    new_tracker_qpos[i, out_sl] = se3_to_state(
                        transformed, tracker_qpos[i, grip_idx])

        has_tracker_action = 'tracker_coordinate/action' in f_in
        if has_tracker_action:
            tracker_action = f_in['tracker_coordinate/action'][:]
            new_tracker_action = np.zeros_like(tracker_action)
            for i in range(tracker_action.shape[0]):
                for arm_slice in [(slice(0, 9), 9, slice(0, 10)),
                                  (slice(10, 19), 19, slice(10, 20))]:
                    pose_sl, grip_idx, out_sl = arm_slice
                    tracker_se3 = pose_9d_to_matrix(tracker_action[i, pose_sl])
                    transformed = robot_match_pose @ inv_base @ T_frame0 @ tracker_se3 @ EE_OFFSET
                    new_tracker_action[i, out_sl] = se3_to_state(
                        transformed, tracker_action[i, grip_idx])

        # Write output: copy everything, replace transformed datasets
        with h5py.File(output_path, 'w') as f_out:
            def copy_except(src, dst, skip_keys):
                for key in src:
                    if key in skip_keys:
                        continue
                    if isinstance(src[key], h5py.Dataset):
                        dst.create_dataset(key, data=src[key][:],
                                           dtype=src[key].dtype)
                    else:
                        grp = dst.create_group(key)
                        copy_except(src[key], grp, skip_keys={})

            # Top-level copy, skipping datasets we'll replace
            top_skip = {'action', 'tracker_coordinate'}
            copy_except(f_in, f_out, skip_keys=top_skip)

            # Write transformed observations/qpos (already copied above in recursive copy)
            # Actually we need to overwrite it
            del f_out['observations/qpos']
            f_out.create_dataset('observations/qpos', data=new_qpos)

            if has_action:
                f_out.create_dataset('action', data=new_action)

            if has_tracker or has_tracker_action:
                grp = f_out.create_group('tracker_coordinate')
                if has_tracker:
                    obs_grp = grp.create_group('observations')
                    obs_grp.create_dataset('qpos', data=new_tracker_qpos)
                if has_tracker_action:
                    grp.create_dataset('action', data=new_tracker_action)

            # Store transform metadata
            meta = f_out.create_group('coordinate_transform')
            meta.create_dataset('T_frame0', data=T_frame0)
            meta.create_dataset('right0', data=right0)
            meta.create_dataset('gripper_base_new', data=gripper_base_new)
            meta.create_dataset('robot_match_pose', data=robot_match_pose)
            meta.attrs['source_coordinate'] = 'tcp_frame0'
            meta.attrs['target_coordinate'] = 'robot_match_base'

    print(f"Converted {num_frames} frames: {input_path} -> {output_path}")


if __name__ == '__main__':
    input_file = sys.argv[1] if len(sys.argv) > 1 else 'collection_1773121732.hdf5'
    stem = Path(input_file).stem
    output_file = f'{stem}_converted.hdf5'
    convert(input_file, output_file)
