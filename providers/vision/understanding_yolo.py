"""The local detector behind the scene-understanding port.

The weights are not in this repository and never will be (`*.pt` is unstageable by policy), so the
inference call is a seam: `LocalDetector` takes an async callable from an 8-bit albedo image to
pixel boxes. `detections_from_yolo` is the adapter from the existing `YOLOObjectDetector`, which
reports *normalized* boxes — that conversion is the one thing here worth a test, and it is why the
seam is a callable rather than a subclass.

Nothing is constructed at import. `YOLOObjectDetector._load` downloads a model on first use, and
Stage 4 learned what a model download at import time does to the suite.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from core.calibration.models import PlanarCalibration
from core.desk_sense.normalize import NormalizedFrame
from core.perception.rgb import Detection2D
from core.world.understanding import SceneUnderstanding
from providers.vision.understanding import (
    PixelDetection,
    refusal,
    things_from_pixel_boxes,
)

#: An 8-bit albedo image in, pixel boxes out. Async because inference belongs on a thread.
Inference = Callable[[NDArray[np.uint8]], Awaitable[Sequence[PixelDetection]]]


class LocalDetector:
    """A detector running on this machine, reporting things in desk millimetres."""

    name = "local"

    def __init__(
        self,
        inference: Inference,
        *,
        desk_size_mm: tuple[float, float],
        min_confidence: float = 0.25,
        now_s: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inference = inference
        self._desk_size_mm = desk_size_mm
        self._min_confidence = min_confidence
        self._now_s = now_s
        #: Calls that raised. Published rather than retried: a detector that fails every frame
        #: must be visible as a broken advisor, not as a clear desk.
        self.failures = 0
        self.dropped_off_desk = 0

    async def understand(
        self, frame: NormalizedFrame, calibration: PlanarCalibration
    ) -> SceneUnderstanding:
        started = self._now_s()
        image = np.clip(frame.albedo * 255.0, 0.0, 255.0).astype(np.uint8)
        try:
            detected = await self._inference(image)
        # Narrow deliberately: a missing model file, a bad tensor shape and an unreadable image
        # are the failures an advisor absorbs. A `KeyboardInterrupt` or a programming error is
        # not, and an advisor that swallowed one would hide a broken desk behind a refusal.
        except (RuntimeError, ValueError, OSError, ImportError) as error:
            self.failures += 1
            return refusal(
                self.name,
                f"inference failed: {type(error).__name__}",
                now_s=started,
                latency_ms=(self._now_s() - started) * 1000.0,
            )
        kept = tuple(d for d in detected if d.confidence >= self._min_confidence)
        conversion = things_from_pixel_boxes(
            kept,
            calibration,
            provider=self.name,
            now_s=started,
            frame=frame,
            desk_size_mm=self._desk_size_mm,
        )
        self.dropped_off_desk += conversion.dropped_off_desk
        return SceneUnderstanding(
            things=conversion.things,
            provider=self.name,
            observed_at_s=started,
            latency_ms=(self._now_s() - started) * 1000.0,
        )


def detections_from_yolo(
    detect: Callable[[NDArray[np.uint8]], Awaitable[Sequence[Detection2D]]],
) -> Inference:
    """`YOLOObjectDetector`'s normalized boxes as pixel boxes on the frame it was given.

    `Detection2D.bounds` is `(x, y, w, h)` in the 0–1 range, so the frame's own shape is the only
    thing needed to undo that — and getting it from the array rather than from a setting means a
    resolution change cannot silently rescale every detection.
    """

    async def inference(image: NDArray[np.uint8]) -> Sequence[PixelDetection]:
        height, width = image.shape[:2]
        boxes: list[PixelDetection] = []
        for detection in await detect(image):
            x, y, w, h = detection.bounds
            boxes.append(
                PixelDetection(
                    label=detection.label,
                    confidence=min(max(detection.confidence, 0.0), 1.0),
                    x0_px=x * width,
                    y0_px=y * height,
                    x1_px=(x + w) * width,
                    y1_px=(y + h) * height,
                )
            )
        return boxes

    return inference
