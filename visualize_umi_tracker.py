#!/usr/bin/env python3
"""Visualize dual-arm UMI robot trajectory data from HDF5 files using Rerun."""

import argparse
import threading
import tkinter as tk

import rerun as rr

from utils.utils import URDFRobotLoader, detect_hdf5_format
from utils.vis_rerun import (
    DEFAULT_URDF_PATH, UMITrackerVisualizer, FileSelectorApp,
    get_hdf5_files, UMI_CONFIG, FTUMI_CONFIG,
)


def _config_for_path(hdf5_path: str) -> dict:
    fmt = detect_hdf5_format(hdf5_path)
    if fmt == 'ftumi_motor':
        return FTUMI_CONFIG
    return UMI_CONFIG


def main():
    DEFAULT_DATA_DIR = "/home/jqh/code/rerun_code/ftumi/demo12"

    parser = argparse.ArgumentParser(description="Visualize UMI robot trajectory data")
    rr.script_add_args(parser)
    parser.add_argument("--hdf5-file", type=str)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR,
                        help="Directory containing collection_*.hdf5 files")
    parser.add_argument("--file-index", type=int, default=0,
                        help="Index of the HDF5 file in data-dir to load")
    args = parser.parse_args()

    # Detect format from the first file to configure the visualizer
    if args.hdf5_file:
        config = _config_for_path(args.hdf5_file)
    else:
        hdf5_files = get_hdf5_files(args.data_dir)
        if not hdf5_files:
            raise FileNotFoundError(f"No collection_*.hdf5 files in {args.data_dir}")
        config = _config_for_path(str(hdf5_files[args.file_index]))

    urdf_loader = URDFRobotLoader(DEFAULT_URDF_PATH)
    visualizer = UMITrackerVisualizer(urdf_loader, args, config=config)

    rr.script_setup(args, "umi_trajectory_visualization",
                    default_blueprint=visualizer.create_blueprint())
    rr.send_blueprint(visualizer.create_blueprint())

    if args.hdf5_file:
        stop_event = threading.Event()
        visualizer.log_all_frames(args.hdf5_file, stop_event, print)
    else:
        hdf5_files = get_hdf5_files(args.data_dir)
        root = tk.Tk()
        app = FileSelectorApp(root, hdf5_files, visualizer)
        app._load_file(str(hdf5_files[args.file_index]), args.file_index)
        root.mainloop()

    rr.script_teardown(args)


if __name__ == "__main__":
    main()
