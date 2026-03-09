### Qpos format 

```
collection_*.hdf5
├── compress_len          (3, N-1) float32
├── observations/
│   ├── images/
│   │   ├── cam_high            (N-1, max_len) uint8
│   │   ├── cam_left_wrist      (N-1, max_len) uint8
│   │   └── cam_right_wrist     (N-1, max_len) uint8
│   ├── timestamps/
│   │   └── [7 keys]            (N-1,) float64
│   └── qpos                    (N-1, 20) float64
├── action                      (N-1, 20) float64
└── subtask                     (N-1, 1) int32
```

#### Frame Alignment (N original → N-1 converted)

| Field | Derivation |
|-------|------------|
| `qpos[i]` | `concat(left[i], right[i])` — current state |
| `action[i]` | `concat(left[i+1], right[i+1])` — next-frame state |
| Images / timestamps / subtask | First N-1 frames (last frame dropped) |

#### Qpos / Action Vector (20-dim)

| Indices | Content |
|---------|---------|
| 0–9 | Left arm (position, 6D rotation, gripper) |
| 10–19 | Right arm (position, 6D rotation, gripper) |

> **Notes:**
>
> - The `state/` group is **not** included; `qpos` and `action` carry all state information.
> - Images are temporally aligned with `qpos` (current observation).
