
## SE3 Delta Action Format


**Reconstruction**: `T_qpos[i] @ delta_action[i] = T_action[i]`, i.e. the delta is expressed in the **current body frame**.

### Delta Action Vector (20-dim, per arm 10-dim)

| Indices | Content | Space |
|---------|---------|-------|
| 0–2 | Translation delta | Body frame of current pose |
| 3–8 | Rotation delta (6D: first two rows of delta R) | Body frame of current pose |
| 9 | Gripper angle | **Absolute** (not a delta) |

Left arm: indices 0–9, Right arm: indices 10–19.

### Usage
Load 20-dim data and convert them into se(3)

Read  first frame state. Then following state should be computed Sequentially by state[i] and delta_action[i] 

Convert to reasonable format to visualization. 