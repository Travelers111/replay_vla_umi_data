#!/usr/bin/env python3
"""Visualize UMI tracker data with 3D Xense tactile arrows on each finger.

Same as visualize_umi_tracker.py, but additionally instantiates two
XenseTactileSolver instances and renders a per-taxel force grid at finger
positions offset +/-0.05 m along the TCP-frame Y axis.
"""

import argparse
import threading
import tkinter as tk

import rerun as rr

from utils.utils import URDFRobotLoader, detect_hdf5_format
from utils.vis_rerun import (
    DEFAULT_URDF_PATH, TactileFingerVisualizer, FileSelectorApp,
    get_hdf5_files, FTUMI_CONFIG, UMI_CONFIG,
)
from utils.xense_solver import XenseTactileSolver, DEFAULT_RUNTIME_CONFIG

DEFAULT_DATA_DIR = "/media/jqh/eai-16/ftumi_data/wiping_tape_0430_a/demo0"


def _config_for_path(hdf5_path: str) -> dict:
    fmt = detect_hdf5_format(hdf5_path)
    if fmt == 'ftumi_motor':
        return FTUMI_CONFIG
    return UMI_CONFIG


def main():
    parser = argparse.ArgumentParser(
        description="Visualize robot trajectory + Xense tactile force arrows")
    rr.script_add_args(parser)
    parser.add_argument("--hdf5-file", type=str)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR,
                        help="Directory containing collection_*.hdf5 files")
    parser.add_argument("--file-index", type=int, default=0)
    parser.add_argument("--wrench-type", type=str, default="calib",
                        choices=["raw", "calib"])
    parser.add_argument("--xense-runtime-left", type=str,
                        default=str(DEFAULT_RUNTIME_CONFIG),
                        help="Runtime config for the LEFT Xense sensor.")
    parser.add_argument("--xense-runtime-right", type=str,
                        default=str(DEFAULT_RUNTIME_CONFIG),
                        help="Runtime config for the RIGHT Xense sensor.")
    parser.add_argument("--xense-force-scale", type=float, default=0.7,
                        help="Multiplier on per-taxel force vectors for display "
                             "(default 0.05; was 0.005).")
    parser.add_argument("--xense-mesh-scale", type=float, default=0.008,
                        help="Multiplier on Xense mesh_init taxel positions. "
                             "Default 0.001 assumes the SDK returns mm; use 1.0 "
                             "if positions are already in meters.")
    parser.add_argument("--xense-taxel-stride", type=int, default=3,
                        help="Subsample stride on the 35x20 taxel grid "
                             "(1 = full, 2 = every other taxel).")
    args = parser.parse_args()

    if args.hdf5_file:
        config = _config_for_path(args.hdf5_file)
        hdf5_files = None
    else:
        hdf5_files = get_hdf5_files(args.data_dir)
        if not hdf5_files:
            raise FileNotFoundError(f"No collection_*.hdf5 files in {args.data_dir}")
        config = _config_for_path(str(hdf5_files[args.file_index]))

    def _try_make_solver(side: str, path: str):
        try:
            return XenseTactileSolver(path)
        except Exception as e:
            print(f"[WARN] Failed to load Xense solver for {side} side: {e}\n"
                  f"       Continuing without per-taxel force arrows on {side}; "
                  f"finger triad will still be drawn.")
            return None

    solvers = {
        "left":  _try_make_solver("left",  args.xense_runtime_left),
        "right": _try_make_solver("right", args.xense_runtime_right),
    }
    try:
        urdf_loader = URDFRobotLoader(DEFAULT_URDF_PATH)
        visualizer = TactileFingerVisualizer(urdf_loader, args, config, solvers)

        bp = visualizer.create_blueprint()
        rr.script_setup(args, "umi_tactile_visualization", default_blueprint=bp)
        rr.send_blueprint(bp)

        if args.hdf5_file:
            stop_event = threading.Event()
            visualizer.log_all_frames(args.hdf5_file, stop_event, print)
        else:
            root = tk.Tk()
            app = FileSelectorApp(root, hdf5_files, visualizer)
            app._load_file(str(hdf5_files[args.file_index]), args.file_index)
            root.mainloop()

        rr.script_teardown(args)
    finally:
        for s in solvers.values():
            if s is not None:
                s.release()


if __name__ == "__main__":
    main()
