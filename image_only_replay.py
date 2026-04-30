#!/usr/bin/env python3
"""Visualize only camera images from UMI HDF5 data using Rerun."""

import argparse
import hashlib
from pathlib import Path

import cv2
import rerun as rr
import rerun.blueprint as rrb

from utils.utils import ImageOnlyDataLoader, FtumiMotorDataLoader, detect_hdf5_format
from utils.vis_rerun import UMI_CONFIG, FTUMI_CONFIG

DEFAULT_DATA_DIR = '/home/jqh/code/rerun_code/ftumi/demo12'


def create_blueprint(cameras):
    return rrb.Blueprint(
        rrb.Horizontal(*[
            rrb.Spatial2DView(name=cam, origin=f"cameras/{cam}") for cam in cameras
        ])
    )


def main(args: argparse.Namespace):
    if args.hdf5_file:
        hdf5_path = args.hdf5_file
    else:
        hdf5_files = sorted(Path(DEFAULT_DATA_DIR).glob("collection_*.hdf5"))
        hdf5_path = str(hdf5_files[args.file_index])

    fmt = detect_hdf5_format(hdf5_path)
    is_ftumi = (fmt == 'ftumi_motor')
    config = FTUMI_CONFIG if is_ftumi else UMI_CONFIG
    cameras = config['cameras']
    color_channel = config.get('color_channel', 'rgb')

    bp = create_blueprint(cameras)
    rr.script_setup(args, "image_only_replay", default_blueprint=bp)
    rr.send_blueprint(bp)

    # Use FtumiMotorDataLoader for timestamp-based interpolation, otherwise ImageOnlyDataLoader
    loader_ctx = FtumiMotorDataLoader(hdf5_path) if is_ftumi else ImageOnlyDataLoader(hdf5_path)

    with loader_ctx as loader:
        num_frames = loader.get_num_frames()
        max_frames = min(args.max_frames or num_frames, num_frames)
        print(f"File: {hdf5_path}")
        print(f"Format: {fmt}")
        print(f"Color channel: {color_channel}")
        print(f"Frames: {num_frames}, processing: {max_frames}")

        prev_hash = {cam: None for cam in cameras}
        repeated = {cam: 0 for cam in cameras}
        total = {cam: 0 for cam in cameras}

        for frame_idx in range(max_frames):
            rr.set_time("frame", sequence=frame_idx)

            for cam in cameras:
                img = loader.get_image(frame_idx, cam)
                if img is None:
                    continue
                total[cam] += 1
                h = hashlib.md5(img.tobytes()).hexdigest()
                is_repeat = (h == prev_hash[cam])
                prev_hash[cam] = h
                if is_repeat:
                    # Avoid pushing identical bytes into the rerun recording —
                    # the viewer keeps every logged image in memory.
                    repeated[cam] += 1
                    continue
                if color_channel == 'bgr':
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                rr.log(f"cameras/{cam}", rr.Image(img))

            if (frame_idx + 1) % 50 == 0:
                print(f"  {frame_idx + 1}/{max_frames}")

    print("\n=== Same Image Detection ===")
    print(f"{'Camera':<20}| {'Total':>5} | {'Repeated':>8} | {'Unique':>6}")
    for cam in cameras:
        unique = total[cam] - repeated[cam]
        print(f"{cam:<20}| {total[cam]:>5} | {repeated[cam]:>8} | {unique:>6}")

    rr.script_teardown(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay camera images from UMI HDF5 data")
    rr.script_add_args(parser)
    parser.add_argument("--hdf5-file", type=str)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--file-index", type=int, default=0)

    main(parser.parse_args())
