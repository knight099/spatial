"""Desk Sense: the desk's knowledge of its own surface.

Calibrates itself from projected patterns, learns metric scale from one spoken
number, and keeps a three-state picture of which parts of the surface are free,
legible and still calibrated. Nothing here calls a language model.
"""

from core.desk_sense.autocal import AutoCalibrator, CalibrationFailed, CaptureFn
from core.desk_sense.models import (
    ACCURACY_SAFETY_FACTOR,
    BoundsM,
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.desk_sense.placement import PlacementDecision, PlacementRequest, place
from core.desk_sense.service import DeskSenseNotCalibrated, DeskSenseService

__all__ = [
    "ACCURACY_SAFETY_FACTOR",
    "AutoCalibrator",
    "BoundsM",
    "CalibrationAccuracy",
    "CalibrationFailed",
    "CaptureFn",
    "DeskSenseNotCalibrated",
    "DeskSenseService",
    "DeskSenseState",
    "Occupancy",
    "PlacementDecision",
    "PlacementRequest",
    "ScaleSource",
    "SurfaceRegion",
    "place",
]
