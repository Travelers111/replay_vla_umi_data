# Repository Guidelines

## Project Structure & Module Organization
Top-level scripts are the main entry points: `visualize_umi_tracker.py` for full Rerun playback, `raw_tracker.py` for raw tracker-rate playback, `image_only_replay.py` for camera-only replay, and `process_data.py` for batch HDF5 normalization. Shared logic lives in `utils/`, especially `utils/vis_rerun.py`, `utils/utils.py`, and `utils/transform_3d.py`. Data-format notes and setup docs are in `Docs/`. Robot assets and URDF files are stored under `URDF_model/`.

## Build, Test, and Development Commands
conda environment:

```bash
conda activate rerun_env
```

Common workflows:

```bash
python visualize_umi_tracker.py --hdf5-file /path/to/collection_123.hdf5
python raw_tracker.py --data-dir ./data/wiping_tape --file-index 0
python image_only_replay.py --hdf5-file /path/to/collection_123.hdf5
python process_data.py
```

Use `python -m py_compile *.py utils/*.py` as a lightweight syntax check before opening a PR. `process_data.py` contains hard-coded source and destination roots; update them locally before running.

## Coding Style & Naming Conventions
Follow existing Python style: 4-space indentation, `snake_case` for functions and variables, `UPPER_CASE` for module constants, and concise docstrings on public helpers. Keep scripts thin and move reusable HDF5, transform, and visualization logic into `utils/`. Preserve the current pattern of explicit imports and NumPy-based array handling.

## Testing Guidelines
There is no committed automated test suite yet. For changes, add focused validation where practical and run a smoke test against a representative `collection_*.hdf5` file. At minimum, verify the affected script starts, loads data, and logs expected Rerun entities without tracebacks.

## Commit & Pull Request Guidelines
Recent history uses short, descriptive commit messages such as `optimize gitignore` and `raw tracker trajectory`. Keep commits small and scoped to one change. PRs should state which script or utility module changed, summarize the dataset or playback path used for verification, and include screenshots when a visualization output changes.

## Configuration Notes
Several scripts ship with repository-local or absolute default data paths. Prefer command-line flags like `--hdf5-file` or `--data-dir` over editing defaults, and avoid committing machine-specific paths unless they are intentional project defaults.
