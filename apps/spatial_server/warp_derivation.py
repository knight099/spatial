"""Deriving the projector warp from the active planar calibration.

Stage 0 delivered the warp correctly and fed it a development constant: the only writer
of the warp was `dev_scene`, so every desk was aligned by a matrix chosen to look
plausible. This module is what makes it a measurement.

It is *derived*, never assigned. Six code paths set `latest_planar_calibration` —
calibration create, load and clear, activation by id, the startup restore, and a camera
change — and pushing a warp install into each is six chances to forget one. A forgotten
one is a desk that is silently askew, which is exactly the failure class this closes.

Nothing here raises. `ServerContext.warp_matrix` is read once per frame per connected
client, so a raise would take the desk down for every client rather than cost one frame's
warp. A calibration that cannot produce a matrix yields `None` and is counted, the same
containment `SurfaceHub._wire_warp` uses at the fan-out.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from apps.spatial_server import LOGGER_NAME
from core.calibration.models import PlanarCalibration
from core.surface import matrix3d_from_desk_metre_homography

logger = logging.getLogger(LOGGER_NAME)


@dataclass
class CalibrationWarp:
    """The composed warp for whatever calibration is active, with its failure count."""

    # Calibrations that validated but could not produce a CSS matrix. Zero on a healthy
    # desk, and a test asserts a non-zero value: a warp that silently fails to derive
    # renders a desk that is silently askew.
    failures: int = 0
    # Keyed on the calibration id, so the fan-out does not recompose per client per
    # frame. The limit, stated because it is not obvious: a calibration mutated in place
    # under an unchanged id would serve a stale warp. Nothing in the tree does that —
    # `PlanarCalibration` is replaced, not edited.
    cache: tuple[str, tuple[float, ...] | None] | None = field(default=None, compare=False)

    def matrix(
        self,
        calibration: PlanarCalibration | None,
        fallback: tuple[float, ...] | None,
    ) -> tuple[float, ...] | None:
        """The warp for `calibration`, or `fallback` when no calibration is active.

        A real calibration always wins over the development fallback.
        """
        if calibration is None:
            return fallback
        cached = self.cache
        if cached is not None and cached[0] == calibration.id:
            return cached[1]
        matrix = self._derive(calibration)
        self.cache = (calibration.id, matrix)
        return matrix

    def _derive(self, calibration: PlanarCalibration) -> tuple[float, ...] | None:
        try:
            return matrix3d_from_desk_metre_homography(
                np.asarray(calibration.desk_to_projector_matrix, dtype=np.float64)
            )
        except ValueError as error:
            self.failures += 1
            logger.error(
                "Planar calibration %s cannot produce a projector warp: %s",
                calibration.id,
                error,
            )
            return None
