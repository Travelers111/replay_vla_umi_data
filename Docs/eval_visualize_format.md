# eval_offline.py — Output Data Format

Each evaluated episode is saved to `<output_dir>/<episode_name>/` with three files:

## example data path 
'/home/jqh/code/foundation_model/easy-mirro/evaluate/data_trajectory/umi_folding_skirt_umi_6days'

## `trajectory_pairs.pkl`
```python
{
    'pairs': [                        # List, one entry per timestep t
        {
            'timestep':           int,                        # t
            'ground_truth_chunk': np.ndarray,  # (chunk_size, action_dim) float32
            'predicted_chunk':    np.ndarray,  # (chunk_size, action_dim) float32
            'valid_length':       int,         # actual valid steps (< chunk_size near episode end)
        },
        ...
    ],
    'chunk_size':       int,           # model.config.n_action_steps
    'action_dim':       int,           # actual action dimension (e.g. 20)
    'episode_len':      int,
    'source_hdf5_path': str,
}
```

**Action vector layout** (20-dim, dual-arm):

| Indices | Content |
|---------|---------|
| 0–2     | Left arm XYZ position |
| 3–8     | Left arm 6D rotation |
| 9       | Left arm gripper angle |
| 10–12   | Right arm XYZ position |
| 13–18   | Right arm 6D rotation |
| 19      | Right arm gripper angle |

Near episode end, `valid_length < chunk_size`; the remaining rows are padded with the last valid action.

## `images.pkl`
```python
{
    'cam_high':        np.ndarray,  # (N, H, W, 3) uint8
    'cam_left_wrist':  np.ndarray,
    'cam_right_wrist': np.ndarray,
}
```

## `metadata.pkl`
```python
{
    'episode_name': str,
    'episode_len':  int,
    'task':         str,
    'cameras':      list[str],
    'chunk_size':   int,
    'metrics': {
        'mse':           float,
        'mae':           float,
        'per_joint_mse': list[float],   # per action-dim
        'max_error':     float,
        'smoothness':    float,
    }
}
```

## `summary.txt`
A human-readable text file with aggregate metrics across all evaluated episodes.

---

# visualize_episode.py — Visualization Logic

## Layout

A single `matplotlib` figure (`18x10`) with:
- **Left panel** (2/3 width): 3D trajectory plot spanning all rows
- **Right panel** (1/3 width): 3 stacked image axes (one per camera)
- **Bottom**: a `Slider` widget for scrubbing timesteps

## What is plotted per timestep

For the current pair at index `t`, the 3D axes show **XYZ positions** (indices `[0:3]` for left, `[10:13]` for right) from a `chunk_size`-step window:

| Series | Color | Style |
|--------|-------|-------|
| GT Left arm | Blue | Solid line + dots |
| Pred Left arm | Red | Solid line + dots |
| GT Right arm | Green | Dashed line + dots |
| Pred Right arm | Orange | Dashed line + dots |

Start point marked `^`, end point marked `s`. A fixed origin coordinate frame (XYZ arrows) is drawn at `(0, 0, 0)`.

Axis limits are fixed to `[-0.5, 0.5]` on all axes (hardcoded, with 0.1 padding).

The right panel shows the **decoded BGR->RGB images** for the three cameras at the current `timestep`.

