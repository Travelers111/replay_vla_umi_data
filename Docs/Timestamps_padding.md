# Timestamp Padding

Trajectory timestamps sometimes have gaps where the interval exceeds the nominal period.

Detect those gaps and fill them by interpolating poses: `lerp` for translation, `slerp` for rotation.
