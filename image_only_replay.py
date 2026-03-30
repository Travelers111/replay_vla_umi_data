#!/usr/bin/env python3
"""Visualize only camera images from UMI HDF5 data using Rerun."""

import argparse
import hashlib
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb

from utils.utils import ImageOnlyDataLoader

CAMERAS = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
DEFAULT_DATA_DIR = '/home/jqh/data/nas/compressed_data/umi/folding_skirt_sz_20260228_compressed' #"/home/jqh/data/vrdata_for_test/ltt/joint_angles"


def create_blueprint():
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial2DView(name="cam_high", origin="cameras/cam_high"),
            rrb.Spatial2DView(name="cam_left_wrist", origin="cameras/cam_left_wrist"),
            rrb.Spatial2DView(name="cam_right_wrist", origin="cameras/cam_right_wrist"),
        )
    )


def main(args: argparse.Namespace):
    if args.hdf5_file:
        hdf5_path = args.hdf5_file
    else:
        hdf5_files = sorted(Path(DEFAULT_DATA_DIR).glob("collection_*.hdf5"))
        hdf5_path = str(hdf5_files[args.file_index])

    rr.script_setup(args, "image_only_replay", default_blueprint=create_blueprint())

    with ImageOnlyDataLoader(hdf5_path) as loader:
        num_frames = loader.get_num_frames()
        max_frames = min(args.max_frames or num_frames, num_frames)
        print(f"File: {hdf5_path}")
        print(f"Frames: {num_frames}, processing: {max_frames}")

        prev_hash = {cam: None for cam in CAMERAS}
        repeated = {cam: 0 for cam in CAMERAS}
        total = {cam: 0 for cam in CAMERAS}

        for frame_idx in range(max_frames):
            rr.set_time("frame", sequence=frame_idx)

            for cam in CAMERAS:
                img = loader.get_image(frame_idx, cam)
                if img is not None:
                    total[cam] += 1
                    h = hashlib.md5(img.tobytes()).hexdigest()
                    if h == prev_hash[cam]:
                        repeated[cam] += 1
                    prev_hash[cam] = h
                    rr.log(f"cameras/{cam}", rr.Image(img))

            if (frame_idx + 1) % 50 == 0:
                print(f"  {frame_idx + 1}/{max_frames}")

    print("\n=== Same Image Detection ===")
    print(f"{'Camera':<16}| {'Total':>5} | {'Repeated':>8} | {'Unique':>6}")
    for cam in CAMERAS:
        unique = total[cam] - repeated[cam]
        print(f"{cam:<16}| {total[cam]:>5} | {repeated[cam]:>8} | {unique:>6}")

    rr.script_teardown(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay camera images from UMI HDF5 data")
    rr.script_add_args(parser)
    parser.add_argument("--hdf5-file", type=str)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--file-index", type=int, default=0)

    main(parser.parse_args())
