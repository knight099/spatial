"""Desk Sense inside the server: construction, loop work, and panel placement.

Kept out of `context.py` and `perception.py` for the same reason `devices_runtime`
is: the composition root should read as a list of what exists, and the perception
cycle as a list of what happens per frame. The decisions are here.

Two seams are deliberately explicit rather than implied:

- `desk_capture` — the flash-and-observe probe. It projects a frame and returns what
  the camera saw, which needs a projector *and* a camera in the same process. When it
  is `None` the calibrate route answers 503 rather than pretending.
- `desk_projector_image` — the raster the projector is currently painting.
  Normalization (spec §4.4) cannot run without it. It is now derived server-side from
  the scene and the calibration (`raster_runtime.py`), and is `None` only when there is
  nothing to derive it from: no calibration, or no surface client painting the scene.
  Skipped observations are counted on the context so the absence is visible instead of
  reading as a healthy loop that simply found nothing.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from apps.spatial_server import LOGGER_NAME
from apps.spatial_server.context import ServerContext
from core.config import settings
from core.desk_sense.models import BoundsM
from core.desk_sense.placement import PlacementRequest
from core.desk_sense.service import DeskSenseNotCalibrated
from core.interaction.models import HandState

logger = logging.getLogger(LOGGER_NAME)


def observe_desk(
    context: ServerContext,
    rgb: NDArray[np.uint8] | None,
    hands: Sequence[HandState],
    t_s: float,
) -> bool:
    """One Desk Sense observation. Returns whether it ran.

    Cheap by construction: one warp plus grid-resolution statistics. The perception
    loop is already the slow loop, and Stage 1's carry-forward asks it not to grow.
    The frame is passed in rather than fetched: the loop already has this iteration's
    observation, and a second `get_observation` would both cost a grab and describe a
    slightly different moment than the hands it is masked against.
    """
    projector_image = context.desk_projector_image
    if projector_image is None or rgb is None:
        context.desk_observation_skips += 1
        return False
    try:
        context.desk_sense.observe(grayscale(rgb), projector_image(), hands, t_s)
    except DeskSenseNotCalibrated:
        context.desk_observation_skips += 1
        return False
    return True


def maybe_check_drift(context: ServerContext, hands: Sequence[HandState], t_s: float) -> bool:
    """Probe for drift at most every `desk_drift_check_interval_s`, and never over a hand.

    A hand across the desk hides blobs, and an unconfident probe that arrives as
    `needs_recalibration` would interrupt someone mid-task.
    """
    if context.desk_capture is None or hands:
        return False
    if t_s - context.desk_last_drift_check_s < settings.desk_drift_check_interval_s:
        return False
    context.desk_last_drift_check_s = t_s
    try:
        context.desk_sense.check_drift(context.desk_capture)
    except DeskSenseNotCalibrated:
        return False
    return True


def placed_bounds(context: ServerContext, panel_id: str, preferred: BoundsM) -> BoundsM:
    """Where a panel should actually go, given what is on the desk.

    Falls back to the preference when Desk Sense has no opinion yet — an uncalibrated
    desk must still project, and a layout that vanishes is worse than one that ignores
    a coffee cup. The reason string is logged rather than dropped, because "the panel
    moved and nobody said why" is the complaint this whole path exists to answer.
    """
    decision = context.desk_sense.place_panel(
        PlacementRequest(
            panel_id=panel_id,
            size_m=(preferred[2], preferred[3]),
            preferred_origin_m=(preferred[0], preferred[1]),
            min_legibility=settings.desk_min_legibility,
        )
    )
    if decision.bounds_m is None:
        return preferred
    if not decision.honoured_preference:
        logger.info("panel %s placed away from its usual spot: %s", panel_id, decision.reason)
    return decision.bounds_m


def grayscale(rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """One luminance channel, which is what normalization and occupancy read.

    Colour would need a per-channel projector response; the desk's own light is white
    and the question is how much of it comes back, so luminance is the whole signal.
    """
    if rgb.ndim == 2:
        return rgb
    return np.asarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
