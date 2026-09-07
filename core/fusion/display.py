"""Where a screen is, in desk millimetres — and how much of that is a measurement.

This module settles spec §21 item 3, which asked how the desk learns where the monitor is.
The answer is a **port with two adapters**, and the difference between them is the whole
point of the module:

**A configured pose** is an operator with a tape measure at commissioning. It is available on
every station, it costs nothing, and it carries `accuracy_mm is None` — not zero. A station
that stated the monitor's rectangle by hand has not measured anything, and a `0.0` in a field
named like an error would be read by every consumer as a perfect calibration.

**A measured pose** is a fiducial shown *on the screen* and seen by the desk camera — the same
coded-blob trick `core.desk_sense.autocal` already plays on the desk surface, run one surface
further out. It carries a residual in millimetres, because the fit produced one. This is the
good adapter and it is the one that needs hardware: no display pose on this machine has ever
been measured, and `test_the_measured_adapter_is_exercised_in_simulation` says in its own
docstring that a simulator agreeing with itself is not an accuracy measurement.

Both adapters end in the same place: four screen-pixel corners against four desk-millimetre
corners, fitted by `core.geometry.homography.PlanarHomography` and nothing else. There is no
scale factor, no pixels-per-millimetre constant and no second solver anywhere in this
package — a monitor standing at an angle on a desk is a projective relationship, and the one
solver in this repository already knows that. `test_no_second_homography_solver` reads the
source to keep it true.

**A pose is not a link.** Geometry earns a `spatial_proximity` link the right to exist; it
never makes one certain. A display with no pose therefore produces `UnlinkedReason
.no_display_pose` and **zero** links, rather than a low-confidence guess — a link whose
geometry came from nowhere is the "plausible wrong answer" this repository is written
against.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.do.untrusted import UntrustedText
from core.fusion.models import (
    BASIS_CEILING,
    Link,
    LinkBasis,
    LinkResult,
    UnlinkedReason,
    link_description,
)
from core.geometry.frames import CoordinateFrame
from core.geometry.homography import PlanarHomography, Point2D
from core.surface.scene import RectMM

#: A display rectangle has four corners, in this order: top-left, top-right, bottom-right,
#: bottom-left of the screen's *active area*, as seen looking down at the desk.
DISPLAY_CORNERS = 4

#: The fewest sightings a measured pose may be fitted from. Four is what a homography needs;
#: this asks for five, so the residual is a residual and not an algebraic identity. A fit
#: through exactly four points passes through all four by construction and reports 0.0 mm.
MIN_MEASURED_SIGHTINGS = 5

#: No measured pose claims to be better than this. A synthetic fit can produce a residual of
#: exactly zero, and a station that believed it would treat a screen edge as exact to the
#: micron. Half a millimetre is below anything this platform acts on and above nothing.
MIN_CREDIBLE_ACCURACY_MM = 0.5

#: Beyond this, a desk object and a screen element are not near each other in any sense worth
#: reporting. Compared against a *distance*, never against a confidence.
MAX_PROXIMITY_MM = 250.0


class MalformedDisplayPose(ValueError):
    """A pose that could not be built from what a caller supplied.

    Raised rather than returning `None`: a display absent from the configuration is a fact
    about a station (`UnlinkedReason.no_display_pose`), but a configuration that names a
    display and then gives it three corners is a mistake somebody should hear about at
    startup rather than discover as silently missing geometry mid-shift.
    """


class PoseBasis(StrEnum):
    """How this pose came to be known. Two values, and neither is a default."""

    #: An operator stated it. No accuracy, because nobody measured one.
    configured = "configured"
    #: Fitted from fiducials shown on the screen and seen by the camera. Carries a residual.
    measured = "measured"


class DisplayPose(BaseModel):
    """A screen's active area, placed on the desk plane, with the basis for believing it.

    `corners_mm` rather than a `RectMM`: a monitor sitting on a desk is rotated, and often
    tilted, so its outline in the desk frame is a quadrilateral. `rect_mm` is derived from it
    for the callers that only need somewhere to look. A full `Transform` is what a
    genuinely non-coplanar display would want, and is deliberately not here yet — nothing in
    this stage consumes a third dimension, and an unconstructed field is how a guess gets a
    home.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    display_id: str = Field(min_length=1)
    #: The screen's own resolution. Screen pixels are the source frame of the homography, so
    #: without this there is nothing to fit from.
    size_px: tuple[int, int]
    corners_mm: tuple[Point2D, ...]
    #: Which frame `corners_mm` is expressed in. Stated rather than assumed, and checked: a
    #: rectangle in camera pixels reaching a field called `corners_mm` is exactly the
    #: mixed-units defect `docs/hands.md` exists to prevent.
    frame: CoordinateFrame = CoordinateFrame.desk
    basis: PoseBasis
    #: The fit's own residual, in millimetres. `None` means *unmeasured* and never zero.
    accuracy_mm: float | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _a_pose_is_well_formed_and_honest(self) -> DisplayPose:
        width_px, height_px = self.size_px
        if width_px <= 0 or height_px <= 0:
            raise ValueError(f"a display's resolution must be positive, not {self.size_px}")
        if len(self.corners_mm) != DISPLAY_CORNERS:
            raise ValueError(
                f"a display pose needs {DISPLAY_CORNERS} corners, not {len(self.corners_mm)}"
            )
        if self.frame is not CoordinateFrame.desk:
            raise ValueError(f"corners_mm is desk millimetres, so frame cannot be {self.frame}")
        measured = self.basis is PoseBasis.measured
        stated = self.accuracy_mm is not None
        if measured and not stated:
            raise ValueError("a measured pose reports the residual it was measured to")
        if stated and not measured:
            raise ValueError(
                f"basis={self.basis} nobody measured, so it cannot carry accuracy_mm="
                f"{self.accuracy_mm}"
            )
        return self

    @property
    def rect_mm(self) -> RectMM:
        """The axis-aligned desk rectangle this display's corners fall inside.

        A convenience for callers that need somewhere on the desk to look, and *not* the
        pose: a monitor turned 30° covers rather less desk than its bounds. Nothing here
        maps a point through this.
        """
        xs = [x for x, _ in self.corners_mm]
        ys = [y for _, y in self.corners_mm]
        return RectMM(
            x_mm=min(xs),
            y_mm=min(ys),
            w_mm=max(max(xs) - min(xs), 1e-6),
            h_mm=max(max(ys) - min(ys), 1e-6),
        )

    def screen_to_desk(self) -> PlanarHomography:
        """Screen pixels → desk millimetres, through the one solver.

        Built from the display's four corners each time rather than cached on the model:
        this is four points through a 3x3 solve, the pose is frozen so it cannot go stale,
        and a mutable cache on a frozen model is how one of these ends up disagreeing with
        itself.
        """
        width_px, height_px = self.size_px
        screen_corners: list[Point2D] = [
            (0.0, 0.0),
            (float(width_px), 0.0),
            (float(width_px), float(height_px)),
            (0.0, float(height_px)),
        ]
        return PlanarHomography.from_correspondences(
            screen_corners,
            list(self.corners_mm),
            f"SCREEN_PIXEL:{self.display_id}",
            "DESK_MM",
        )


class ScreenElementView(BaseModel):
    """One thing on a screen, as this package needs it: a handle, a word and a place.

    `handle` is a Stage 10 per-session element handle, never a title or a selector — a page
    composes its own title, and `core.computer.models.TabInfo.title` being `UntrustedText`
    was that bug. `label` is untrusted for the same reason.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    handle: str = Field(min_length=1)
    display_id: str = Field(min_length=1)
    centre_px: Point2D
    label: UntrustedText
    #: When this element last changed, if anybody noticed. `None` means *not observed changing*
    #: rather than *unchanged*: `core.fusion.correlate.by_coincidence` will not correlate
    #: against an element whose history nobody watched, because every element on a screen is
    #: unchanged for as long as nobody is looking at it.
    changed_at_s: float | None = Field(default=None, ge=0.0)


class DisplayGeometry(Protocol):
    """Where a display is, if this station knows. The port both adapters satisfy."""

    def pose_for(self, display_id: str) -> DisplayPose | None:
        """The pose, or `None` when this station has none for that display."""


class ConfiguredDisplays:
    """The tape-measure adapter: poses an operator stated at commissioning."""

    def __init__(self, poses: Mapping[str, DisplayPose]) -> None:
        self._poses = dict(poses)

    def pose_for(self, display_id: str) -> DisplayPose | None:
        return self._poses.get(display_id)


def configured_displays(
    *,
    sizes_px: Mapping[str, Sequence[int]],
    corners_mm: Mapping[str, Sequence[float]],
) -> ConfiguredDisplays:
    """Build the configured adapter from the two settings that hold it as plain numbers.

    `core/config.py` cannot name a type from this package — `core.fusion` is absent from the
    industrial artefact and settings ship in every edition — so the configuration arrives as
    a resolution and eight flat millimetre values per display, and is turned into poses
    here. A display named in one mapping and not the other raises: half a pose is a mistake,
    not a station without a monitor.
    """
    named = set(sizes_px) | set(corners_mm)
    poses: dict[str, DisplayPose] = {}
    for display_id in sorted(named):
        size = sizes_px.get(display_id)
        flat = corners_mm.get(display_id)
        if size is None or flat is None:
            raise MalformedDisplayPose(
                f"display {display_id!r} needs both a resolution and its desk corners"
            )
        if len(size) != 2:
            raise MalformedDisplayPose(f"display {display_id!r} needs a width and a height")
        if len(flat) != DISPLAY_CORNERS * 2:
            raise MalformedDisplayPose(
                f"display {display_id!r} needs {DISPLAY_CORNERS * 2} corner values, "
                f"not {len(flat)}"
            )
        poses[display_id] = DisplayPose(
            display_id=display_id,
            size_px=(int(size[0]), int(size[1])),
            corners_mm=tuple(
                (float(flat[index]), float(flat[index + 1]))
                for index in range(0, DISPLAY_CORNERS * 2, 2)
            ),
            basis=PoseBasis.configured,
        )
    return ConfiguredDisplays(poses)


def measured_pose(
    *,
    display_id: str,
    size_px: tuple[int, int],
    sightings: Sequence[tuple[Point2D, Point2D]],
) -> DisplayPose:
    """Fit a pose from fiducials the camera actually saw on the screen.

    Each sighting is a fiducial's centre in screen pixels — which this desk knows, because it
    asked for the fiducial to be drawn there — against where the camera saw it in desk
    millimetres. Five at least, so the reported residual is a residual: a fit through four
    points passes through all four and would report 0.0 mm of error about a camera that has
    a millimetre of noise per pixel.
    """
    if len(sightings) < MIN_MEASURED_SIGHTINGS:
        raise MalformedDisplayPose(
            f"a measured pose needs at least {MIN_MEASURED_SIGHTINGS} sightings, "
            f"not {len(sightings)}"
        )
    screen_points = [point_px for point_px, _ in sightings]
    desk_points = [point_mm for _, point_mm in sightings]
    fitted = PlanarHomography.from_correspondences(
        screen_points,
        desk_points,
        f"SCREEN_PIXEL:{display_id}",
        "DESK_MM",
    )
    residual = fitted.reprojection_error(screen_points, desk_points)
    width_px, height_px = size_px
    corners = fitted.apply_many(
        np.asarray(
            [
                (0.0, 0.0),
                (float(width_px), 0.0),
                (float(width_px), float(height_px)),
                (0.0, float(height_px)),
            ],
            dtype=np.float64,
        )
    )
    return DisplayPose(
        display_id=display_id,
        size_px=size_px,
        corners_mm=tuple((float(x), float(y)) for x, y in corners),
        basis=PoseBasis.measured,
        accuracy_mm=max(residual, MIN_CREDIBLE_ACCURACY_MM),
    )


def screen_px_to_desk_mm(point_px: Point2D, pose: DisplayPose) -> Point2D:
    """A point on the screen, in desk millimetres. The only conversion in this direction."""
    return pose.screen_to_desk().apply(point_px)


def desk_mm_to_screen_px(point_mm: Point2D, pose: DisplayPose) -> Point2D:
    """A point on the desk, in that screen's pixels. The inverse of the same homography."""
    return pose.screen_to_desk().inverse().apply(point_mm)


def proximity_link(
    *,
    link_id: str,
    desk_object_id: str,
    desk_centre_mm: Point2D,
    desk_label: UntrustedText,
    element: ScreenElementView,
    geometry: DisplayGeometry,
    now_s: float,
) -> LinkResult:
    """One `spatial_proximity` hypothesis, or the reason there is none.

    The geometry is the whole basis, so an absent pose is a refusal rather than a weaker
    link: with no pose the element's pixels are a position in a frame this desk cannot
    place, and comparing them with desk millimetres would attribute whichever object
    happened to be nearest in the wrong units.
    """
    pose = geometry.pose_for(element.display_id)
    if pose is None:
        return LinkResult(reason=UnlinkedReason.no_display_pose)
    element_mm = screen_px_to_desk_mm(element.centre_px, pose)
    separation_mm = float(
        ((element_mm[0] - desk_centre_mm[0]) ** 2 + (element_mm[1] - desk_centre_mm[1]) ** 2)
        ** 0.5
    )
    if separation_mm > MAX_PROXIMITY_MM:
        return LinkResult(reason=UnlinkedReason.no_candidate)
    return LinkResult(
        links=(
            Link(
                id=link_id,
                desk_object_id=desk_object_id,
                screen_element=element.handle,
                basis=LinkBasis.spatial_proximity,
                confidence=proximity_confidence(separation_mm),
                observed_at_s=now_s,
                description=link_description(desk_label, element.label),
            ),
        )
    )


def proximity_confidence(separation_mm: float) -> float:
    """How much a separation is worth, inside the `spatial_proximity` band.

    Linear in the distance, clamped at both ends rather than at one — a negative distance is
    impossible, so a formula that could only be wrong upwards would go unnoticed — and then
    scaled by `BASIS_CEILING`, so no separation however small lets geometry outrank a serial
    somebody actually read. Reported, never thresholded here.
    """
    if separation_mm < 0.0:
        raise ValueError(f"a separation cannot be negative: {separation_mm}")
    within_band = max(0.0, min(1.0, 1.0 - separation_mm / MAX_PROXIMITY_MM))
    return within_band * BASIS_CEILING[LinkBasis.spatial_proximity]


__all__ = [
    "DISPLAY_CORNERS",
    "MAX_PROXIMITY_MM",
    "MIN_CREDIBLE_ACCURACY_MM",
    "MIN_MEASURED_SIGHTINGS",
    "ConfiguredDisplays",
    "DisplayGeometry",
    "DisplayPose",
    "MalformedDisplayPose",
    "PoseBasis",
    "ScreenElementView",
    "configured_displays",
    "desk_mm_to_screen_px",
    "measured_pose",
    "proximity_confidence",
    "proximity_link",
    "screen_px_to_desk_mm",
]
