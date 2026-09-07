"""Any vision model, over HTTP, behind the same port.

This is the answer to "the vision provider is pluggable": PNG bytes out, a documented JSON shape
back, and the same millimetre conversion every other adapter uses. The wire shape is the only place
in this stage where `Any` would be tempting — a vendor's response is arbitrary JSON — and it is not
needed: `RemoteResponse` is `extra="forbid"`, so an endpoint that answers with something else gets a
refusal rather than a guess. Guessing at a reply is how a model's chatter becomes a detection.

Three things this module treats the endpoint as hostile about, because it is a thing on a network
and nothing here authenticated it:

- **A reply is bounded.** `MAX_THINGS` in `understanding.py` caps what a response can contain.
- **A slow reply is a refusal, and is counted.** The advisor runs on the slow loop; it still does
  not get to hold it open. A timeout increments `failures` and says so in the refusal text.
- **A label is untrusted.** Same as every other adapter — the conversion sees to it.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.calibration.models import PlanarCalibration
from core.desk_sense.normalize import NormalizedFrame
from core.world.understanding import SceneUnderstanding
from providers.vision.understanding import (
    Conversion,
    PixelDetection,
    albedo_png,
    refusal,
    things_from_pixel_boxes,
)

#: A URL and PNG bytes in, the response body as text out. Injected, so the suite needs no socket
#: and no HTTP client is imported here.
Post = Callable[[str, bytes], Awaitable[str]]


class RemoteBox(BaseModel):
    """One box in a response. `extra="forbid"`: an unexpected field is a shape we do not know."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    x0_px: float
    y0_px: float
    x1_px: float
    y1_px: float


class RemoteResponse(BaseModel):
    """The documented reply: a list of boxes in the pixels of the image that was sent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    detections: tuple[RemoteBox, ...] = ()


class RemoteDetector:
    """A model somewhere else, reporting things on this desk in millimetres."""

    name = "remote"

    def __init__(
        self,
        post: Post,
        *,
        endpoint: str,
        desk_size_mm: tuple[float, float],
        timeout_s: float = 2.0,
        min_confidence: float = 0.25,
        now_s: Callable[[], float] = time.monotonic,
    ) -> None:
        self._post = post
        self._endpoint = endpoint
        self._desk_size_mm = desk_size_mm
        self._timeout_s = timeout_s
        self._min_confidence = min_confidence
        self._now_s = now_s
        self.failures = 0
        self.dropped_off_desk = 0
        self.dropped_unusable = 0

    async def understand(
        self, frame: NormalizedFrame, calibration: PlanarCalibration
    ) -> SceneUnderstanding:
        started = self._now_s()
        try:
            body = await asyncio.wait_for(
                self._post(self._endpoint, albedo_png(frame)), timeout=self._timeout_s
            )
        except TimeoutError:
            self.failures += 1
            return self._refuse(f"timed out after {self._timeout_s:g}s", started)
        except (RuntimeError, ValueError, OSError) as error:
            self.failures += 1
            return self._refuse(f"request failed: {type(error).__name__}", started)
        try:
            parsed = RemoteResponse.model_validate_json(body)
        except ValidationError as error:
            self.failures += 1
            return self._refuse(
                f"unreadable response: {len(error.errors())} field(s) did not match", started
            )
        conversion = self._convert(parsed, frame, calibration, started)
        return SceneUnderstanding(
            things=conversion.things,
            provider=self.name,
            observed_at_s=started,
            latency_ms=self._elapsed_ms(started),
        )

    def _convert(
        self,
        parsed: RemoteResponse,
        frame: NormalizedFrame,
        calibration: PlanarCalibration,
        started: float,
    ) -> Conversion:
        boxes = tuple(
            PixelDetection(
                label=box.label,
                confidence=box.confidence,
                x0_px=box.x0_px,
                y0_px=box.y0_px,
                x1_px=box.x1_px,
                y1_px=box.y1_px,
            )
            for box in parsed.detections
            if box.confidence >= self._min_confidence
        )
        conversion = things_from_pixel_boxes(
            boxes,
            calibration,
            provider=self.name,
            now_s=started,
            frame=frame,
            desk_size_mm=self._desk_size_mm,
        )
        self.dropped_off_desk += conversion.dropped_off_desk
        self.dropped_unusable += conversion.dropped_unusable
        return conversion

    def _refuse(self, reason: str, started: float) -> SceneUnderstanding:
        return refusal(self.name, reason, now_s=started, latency_ms=self._elapsed_ms(started))

    def _elapsed_ms(self, started: float) -> float:
        return max(0.0, (self._now_s() - started) * 1000.0)
