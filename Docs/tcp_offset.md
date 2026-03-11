# TCP Coordinate Transform

Converts recorded origin pose `(R_origin, pos_origin)` to TCP pose `(R_tcp, pos_tcp)`.

Constants (fixed, defined in origin local frame):

```
R_TCP     = [[0,1,0],[0,0,1],[1,0,0]]   # fixed rotation from origin axes to TCP axes
TRANS_TCP = [0, -0.055, 0.0101]          # fixed offset from origin to TCP (meters)
```

## Formulas

```python
pos_tcp = TRANS_TCP @ R_origin.T + pos_origin
R_tcp   = R_origin @ R_TCP
```

## Explanation

| | Formula | Meaning |
|---|---|---|
| Position | `pos_origin + TRANS_TCP @ R_origin.T` | Shift origin position by the TCP offset, expressed in origin local frame and projected out |
| Rotation | `R_origin @ R_TCP` | Compose origin orientation with fixed axis permutation to get TCP orientation |
