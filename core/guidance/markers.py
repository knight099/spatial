"""Where a marked part actually is, in desk millimetres.

A fiducial is the only thing on this desk that can say *which* part it is looking at.
Recognising an unmarked part from its appearance needs either a per-customer trained
detector or a guess, and spec §6 names that as an honest limit rather than a gap: so this
module reads ArUco markers and nothing else. Nothing here imports a model, and
`tests/test_stage5_markers.py` asserts that by reading the source.

Absence is the normal answer. Most parts carry no marker, a marker can be under a hand, and
two markers with the same id mean the desk is telling us something contradictory. Every one
of those cases leaves the part out of `Localisation.positions_mm` and puts it in
`Localisation.unlocalised` with a reason — a `(0.0, 0.0)` default would quietly draw the
guidance at the desk origin, which looks exactly like a correct answer for a part that
happens to sit in the corner.

Detection runs on `NormalizedFrame.albedo` (spec §4.4), not on a raw camera frame. That is
what lets a marker be found while the projector is painting a white instruction panel over
it: albedo is a property of the paper, not of what we are shining at it.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

import cv2
import numpy as np

from core.calibration.models import PlanarCalibration
from core.desk_sense.normalize import NormalizedFrame, reliable_coverage
from core.guidance.catalogue import PartCatalogue
from core.guidance.models import PartId, Point
from core.surface.units import point_m_to_mm

logger = logging.getLogger("spatial.guidance")

DEFAULT_DICTIONARY = "DICT_4X4_50"

# Below this, a detection is reported but not believed. A clean marker on a flat desk
# scores close to 1.0 on both factors of `confidence`, so this is not a tight threshold —
# it is the line between "seen" and "half seen".
DEFAULT_MIN_CONFIDENCE = 0.6

MARKER_CORNERS = 4


class UnknownMarkerDictionary(ValueError):
    """A dictionary name `cv2.aruco` does not define.

    Raised rather than defaulted, on purpose: a detector reading the wrong dictionary finds
    nothing at all, which looks precisely like an empty desk.
    """


class UnlocalisedReason(StrEnum):
    """Why a part is not in the result. Every one of these means *unknown*, not *absent*."""

    no_marker = "no_marker"
    not_detected = "not_detected"
    ambiguous = "ambiguous"
    low_confidence = "low_confidence"


@dataclass(frozen=True)
class UnlocalisedPart:
    part_id: PartId
    reason: UnlocalisedReason


@dataclass(frozen=True)
class MarkerDetection:
    """One marker, in desk millimetres.

    `confidence` is the product of two things we can actually measure, and neither is a
    guess about identity: how square the marker's quad is once mapped onto the desk plane
    (a marker lying flat maps to a square, so a lopsided quad means the calibration or the
    detection is wrong), and how much of it fell on pixels normalization called reliable.
    """

    marker_id: int
    centre_mm: Point
    corners_mm: tuple[Point, ...]
    confidence: float


@dataclass(frozen=True)
class Localisation:
    """Where the marked parts are, and which ones we could not place, with the reason."""

    positions_mm: Mapping[PartId, Point]
    unlocalised: tuple[UnlocalisedPart, ...]

    def position(self, part_id: PartId) -> Point | None:
        return self.positions_mm.get(part_id)

    def reason_for(self, part_id: PartId) -> UnlocalisedReason | None:
        for item in self.unlocalised:
            if item.part_id == part_id:
                return item.reason
        return None


def _resolve_dictionary(name: str) -> int:
    """A dictionary *name* becomes an int here, inside a call, never at import time."""
    if not name.startswith("DICT_"):
        raise UnknownMarkerDictionary(f"{name!r} is not an ArUco dictionary name")
    value = getattr(cv2.aruco, name, None)
    if not isinstance(value, int):
        raise UnknownMarkerDictionary(f"cv2.aruco defines no dictionary {name!r}")
    return value


def _side_lengths(corners: Sequence[Point]) -> list[float]:
    count = len(corners)
    return [
        float(
            np.hypot(
                corners[(index + 1) % count][0] - corners[index][0],
                corners[(index + 1) % count][1] - corners[index][1],
            )
        )
        for index in range(count)
    ]


def _regularity(corners: Sequence[Point]) -> float:
    sides = _side_lengths(corners)
    longest = max(sides)
    if longest <= 0.0:
        return 0.0
    return min(sides) / longest


class MarkerDetector:
    """Finds ArUco markers in normalized imagery and reports them in desk millimetres."""

    def __init__(
        self,
        calibration: PlanarCalibration,
        *,
        dictionary: str = DEFAULT_DICTIONARY,
    ) -> None:
        self.dictionary_name = dictionary
        self._camera_to_desk = calibration.camera_to_desk()
        self._detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(_resolve_dictionary(dictionary)),
            cv2.aruco.DetectorParameters(),
        )

    def detect(self, frame: NormalizedFrame) -> tuple[MarkerDetection, ...]:
        gray = np.clip(frame.albedo * 255.0, 0.0, 255.0).astype(np.uint8)
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None:
            return ()
        detections: list[MarkerDetection] = []
        for quad, marker_id in zip(corners, ids.flatten().tolist(), strict=True):
            camera_corners = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
            if len(camera_corners) != MARKER_CORNERS:
                continue
            desk_corners = tuple(
                point_m_to_mm(self._camera_to_desk.apply((float(x), float(y))))
                for x, y in camera_corners
            )
            centre = (
                sum(x for x, _ in desk_corners) / MARKER_CORNERS,
                sum(y for _, y in desk_corners) / MARKER_CORNERS,
            )
            confidence = _regularity(desk_corners) * reliable_coverage(frame, camera_corners)
            detections.append(
                MarkerDetection(
                    marker_id=int(marker_id),
                    centre_mm=centre,
                    corners_mm=desk_corners,
                    confidence=confidence,
                )
            )
        return tuple(sorted(detections, key=lambda item: item.marker_id))


def localise_parts(
    detections: Sequence[MarkerDetection],
    catalogue: PartCatalogue,
    *,
    part_ids: Sequence[PartId] | None = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> Localisation:
    """Marker detections become part positions, or stated absences.

    `part_ids` narrows the report to the parts a step actually names; by default every part
    in the catalogue is accounted for, so nothing is silently omitted from both halves.
    """
    wanted = tuple(catalogue.ids()) if part_ids is None else tuple(part_ids)
    seen: dict[int, list[MarkerDetection]] = {}
    for detection in detections:
        seen.setdefault(detection.marker_id, []).append(detection)

    positions: dict[PartId, Point] = {}
    reasons: dict[PartId, UnlocalisedReason] = {}
    for part_id in wanted:
        part = catalogue.get(part_id)
        if part.marker_id is None:
            reasons[part_id] = UnlocalisedReason.no_marker
            continue
        found = seen.get(part.marker_id, [])
        if not found:
            reasons[part_id] = UnlocalisedReason.not_detected
            continue
        if len(found) > 1:
            # Two tags claiming to be the same part is a contradiction, and picking the
            # more confident one would project guidance onto whichever the detector
            # happened to like. The desk says nothing instead.
            logger.warning(
                "marker %d was detected %d times; part %s is left unlocalised",
                part.marker_id,
                len(found),
                part_id,
            )
            reasons[part_id] = UnlocalisedReason.ambiguous
            continue
        detection = found[0]
        if detection.confidence < min_confidence:
            logger.info(
                "marker %d for part %s scored %.2f, below %.2f",
                part.marker_id,
                part_id,
                detection.confidence,
                min_confidence,
            )
            reasons[part_id] = UnlocalisedReason.low_confidence
            continue
        positions[part_id] = detection.centre_mm

    for marker_id, found in seen.items():
        if catalogue.by_marker(marker_id) is None:
            # Another system's tag on the same bench. Not an error, and not a part.
            logger.debug("marker %d belongs to no catalogued part; ignored", marker_id)

    return Localisation(
        positions_mm=MappingProxyType(positions),
        unlocalised=tuple(
            UnlocalisedPart(part_id=part_id, reason=reasons[part_id]) for part_id in sorted(reasons)
        ),
    )
