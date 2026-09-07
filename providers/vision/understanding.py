"""The scene-understanding port, and the one place a model's pixels become millimetres.

This stands **beside** `providers/vision/base.py` rather than extending it. `VisionProvider.analyze`
returns `object`, which is why "any vision model is pluggable" has been true only on paper: no
caller can act on a result whose shape it has to guess, so every existing consumer is coupled to
one adapter's private return type anyway. Extending that Protocol would inherit the `object` and
force `Any` at the boundary; replacing it would break `hands.py`, which the fast loop depends on.
So: a second, narrower port, and the four existing adapters keep working untouched.

`things_from_pixel_boxes` is the whole geometric contract. A model reports pixels — it has no idea
where the desk is — and `core/` must never receive one, so the conversion happens here, once, for
every adapter, through the calibration the desk already holds. Two consequences worth stating:

- **No calibration means a refusal, not pixels.** A detection with nowhere to be is not a
  detection, and passing it on as camera coordinates would put a second coordinate system into
  the world model.
- **Reliability is measured, never assumed.** The detection's own pixel box is the polygon handed
  to `reliable_coverage`, so a thing "seen" where our own projected light saturates the sensor
  reports a low fraction. A hard-coded `1.0` would be the initialiser that reads like coverage.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from core.calibration.models import PlanarCalibration
from core.desk_sense.normalize import NormalizedFrame, reliable_coverage
from core.do.untrusted import UntrustedSource, UntrustedText
from core.surface.scene import RectMM
from core.surface.units import MM_PER_M
from core.world.understanding import PerceivedThing, SceneUnderstanding

#: How far off the stated desk a detection's bounds may reach before it is dropped. A part
#: really can overhang an edge, so this is not zero; a model that reports the operator's chair
#: as being on the desk is what it is for.
OFF_DESK_TOLERANCE_MM = 20.0
#: What a single response may contain. An endpoint is a thing on a network, and a reply claiming
#: a hundred thousand detections is a memory attack rather than a busy desk.
MAX_THINGS = 64


class PixelDetection(BaseModel):
    """One box a model drew on the camera frame, before anything is known about the desk."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The model's own string. Still a plain `str` here: it becomes `UntrustedText` at the same
    #: moment its pixels become millimetres, so there is one boundary rather than two.
    label: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    #: Camera pixels, `x0 < x1` and `y0 < y1`.
    x0_px: float
    y0_px: float
    x1_px: float
    y1_px: float

    @property
    def corners_px(self) -> NDArray[np.float64]:
        return np.asarray(
            [
                (self.x0_px, self.y0_px),
                (self.x1_px, self.y0_px),
                (self.x1_px, self.y1_px),
                (self.x0_px, self.y1_px),
            ],
            dtype=np.float64,
        )


class Conversion(BaseModel):
    """What survived the conversion, and what did not.

    A bare tuple has nowhere to record a drop, and a detection that silently disappeared is
    indistinguishable from one the model never made.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    things: tuple[PerceivedThing, ...] = ()
    #: Boxes whose millimetre bounds fell off the desk, so they are not reported at its edge.
    dropped_off_desk: int = Field(default=0, ge=0)
    #: Boxes past `MAX_THINGS`, or with no area, or that mapped to infinity.
    dropped_unusable: int = Field(default=0, ge=0)


def albedo_png(frame: NormalizedFrame) -> bytes:
    """The frame a model is shown: normalized albedo, 8-bit, PNG.

    Albedo and not the raw camera frame — the raw frame has our own projected UI on it, and a
    model asked to say what is on the desk would dutifully report the panel we drew.
    """
    scaled = np.clip(frame.albedo * 255.0, 0.0, 255.0).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", scaled)
    if not ok:
        raise ValueError("Unable to encode the normalized frame for a vision provider")
    return bytes(encoded.tobytes())


@runtime_checkable
class SceneUnderstandingProvider(Protocol):
    """Any vision model, behind one method that answers about one frame."""

    name: str

    async def understand(
        self, frame: NormalizedFrame, calibration: PlanarCalibration
    ) -> SceneUnderstanding: ...


def things_from_pixel_boxes(
    detections: tuple[PixelDetection, ...],
    calibration: PlanarCalibration,
    *,
    provider: str,
    now_s: float,
    frame: NormalizedFrame,
    desk_size_mm: tuple[float, float],
) -> Conversion:
    """A model's pixel boxes as things on the desk. The only px→mm path in this package."""
    camera_to_desk = calibration.camera_to_desk()
    things: list[PerceivedThing] = []
    off_desk = 0
    unusable = 0
    for detection in detections[:MAX_THINGS]:
        try:
            desk_m = camera_to_desk.apply_many(detection.corners_px)
        except ValueError:
            # A box on the horizon of the homography. Nowhere on the desk, so not a detection.
            unusable += 1
            continue
        desk_mm = desk_m * MM_PER_M
        low = desk_mm.min(axis=0)
        high = desk_mm.max(axis=0)
        width_mm = float(high[0] - low[0])
        height_mm = float(high[1] - low[1])
        if width_mm <= 0.0 or height_mm <= 0.0:
            unusable += 1
            continue
        if _off_desk(low, high, desk_size_mm):
            off_desk += 1
            continue
        things.append(
            PerceivedThing(
                label=UntrustedText(value=detection.label, source=UntrustedSource.vision_model),
                bounds_mm=RectMM(
                    x_mm=float(low[0]), y_mm=float(low[1]), w_mm=width_mm, h_mm=height_mm
                ),
                confidence=detection.confidence,
                provider=provider,
                observed_at_s=now_s,
                reliable_fraction=reliable_coverage(frame, detection.corners_px),
            )
        )
    return Conversion(
        things=tuple(things),
        dropped_off_desk=off_desk,
        dropped_unusable=unusable + max(0, len(detections) - MAX_THINGS),
    )


def _off_desk(
    low: NDArray[np.float64], high: NDArray[np.float64], desk_size_mm: tuple[float, float]
) -> bool:
    width_mm, height_mm = desk_size_mm
    return bool(
        low[0] < -OFF_DESK_TOLERANCE_MM
        or low[1] < -OFF_DESK_TOLERANCE_MM
        or high[0] > width_mm + OFF_DESK_TOLERANCE_MM
        or high[1] > height_mm + OFF_DESK_TOLERANCE_MM
    )


def refusal(
    provider: str, reason: str, *, now_s: float, latency_ms: float = 0.0
) -> SceneUnderstanding:
    """What every adapter returns when it could not ask, or could not read the answer."""
    return SceneUnderstanding(
        provider=provider, observed_at_s=now_s, latency_ms=latency_ms, refusal=reason
    )
