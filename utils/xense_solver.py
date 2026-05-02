"""Offline Xense tactile solver: convert rectified PNGs into per-taxel force.

Wraps `xensesdk.Sensor.createSolver()` so the rest of the code never imports
`xensesdk` directly. The SDK import is lazy inside `XenseTactileSolver.__init__`
so modules that import this file (or `utils/vis_rerun.py`) keep working in
environments without `xensesdk` installed — only instantiating a solver will
trigger the import.
"""

from pathlib import Path
from typing import Union

import numpy as np

DEFAULT_RUNTIME_CONFIG = (
    Path(__file__).resolve().parent.parent
    / "Docs" / "xense_configure" / "xense" / "runtime_OG000231"
)


class XenseTactileSolver:
    """Offline image -> tactile-data converter for one Xense sensor."""

    def __init__(self, runtime_config_path: Union[str, Path]):
        from xensesdk import Sensor  # lazy import
        self._Sensor = Sensor
        solver = Sensor.createSolver(str(runtime_config_path))
        # createSolver prints an error and returns `False` (not an exception)
        # when the runtime config can't be parsed -- e.g. version mismatch
        # between the installed xensesdk and the file. Detect that here so
        # callers don't get a downstream `'bool' has no attribute ...`.
        if not solver or isinstance(solver, bool):
            raise RuntimeError(
                f"xensesdk failed to load runtime config: {runtime_config_path}\n"
                "Likely an xensesdk version / runtime-config mismatch "
                "(e.g. 'N is not a valid SensorType' printed above)."
            )
        self._solver = solver
        self._mesh_init: np.ndarray | None = None

    @property
    def mesh_init(self) -> np.ndarray:
        """Rest-state taxel positions in sensor frame, shape (35, 20, 3)."""
        if self._mesh_init is None:
            dummy = np.zeros((700, 400, 3), dtype=np.uint8)
            self._mesh_init = np.asarray(self._solver.selectSensorInfo(
                self._Sensor.OutputType.Mesh3DInit, rectify_image=dummy
            ))
        return self._mesh_init

    def solve_force(self, rectify_image: np.ndarray) -> np.ndarray:
        """Compute per-taxel 3D force, shape (35, 20, 3) float64."""
        return np.asarray(self._solver.selectSensorInfo(
            self._Sensor.OutputType.Force, rectify_image=rectify_image
        ))

    def solve_force_and_markers(self, rectify_image: np.ndarray):
        """Compute per-taxel 3D force and 2D marker positions in one pass.

        Returns
        -------
        force   : (35, 20, 3) float64
        markers : (26, 14, 2) float32 — pixel coords in the 700x400 rectified image
        """
        force, markers = self._solver.selectSensorInfo(
            self._Sensor.OutputType.Force,
            self._Sensor.OutputType.Marker2D,
            rectify_image=rectify_image,
        )
        return np.asarray(force), np.asarray(markers)

    def release(self):
        self._solver.release()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.release()
