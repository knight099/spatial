"""The picture a verdict rests on, addressed by what it contains.

A `PASS` nobody can look at is not defensible, and an `UNCERTAIN` nobody can look at cannot be
resolved by the person it is being handed to. So `Verifier.verify` records evidence *before* it
decides, through the `EvidenceRecorder` Protocol in `base.py`, and this module is the
implementation of that Protocol that keeps the bytes.

Four decisions, each of which is a test in `tests/test_stage5_5_evidence.py`:

- **Content-addressed, and nothing can remove it.** The key is the SHA-256 of the encoded PNG,
  so two identical observations are one blob and a stored hash always names the bytes it was
  computed from. There is no `delete`, no `prune`, no `clear` and no overwrite path. Retention
  is an operations decision, made outside this class deliberately: a method here that discards
  evidence would eventually run behind a passing test.
- **The crop is normalized albedo, never the raw camera frame.** A raw crop shows whatever the
  projector was painting over the part at that instant, which is our own UI mistaken for
  evidence (spec §4.4). Albedo has the illumination divided out.
- **The crop shows what was expected as well as what was seen.** The region's border and the
  part's outline are drawn on it, so an auditor sees the comparison rather than a picture of a
  desk. The outline is drawn centred on the region because that is where it was expected: the
  region is either authored around the part or derived from the part's own bounds.
- **The bytes go over `ContentBackend`, not a `Path`.** `core/` does no I/O and nothing writes
  to the host except through `DoGateway` (CLAUDE.md); Stage 5 already answered this shape with
  a port plus an in-memory implementation, and this reuses that port rather than declaring a
  second one. It does *not* go through `ContentStore`, whose job is validating an image a
  customer authored — it enforces authoring limits and re-decodes as colour, and evidence is a
  single-channel array this process just produced.

A rectified crop is deliberately not a second warp of the desk: the corners come from
`core.verify.imaging.region_corners_px`, so the region an evidence image shows is the same
rectangle the verdict was computed over.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from core.calibration.models import PlanarCalibration
from core.desk_sense.normalize import NormalizedFrame
from core.geometry.homography import PlanarHomography
from core.guidance.content import ContentBackend, InMemoryContent
from core.guidance.models import ExpectedObservation, Point
from core.surface.scene import RectMM
from core.verify.base import VerificationContext, Verifier
from core.verify.imaging import region_corners_px
from core.verify.registry import verifier_for
from core.world.timeline import TimelineEvent

EvidenceKind = Literal[
    "observation_crop", "expected_overlay", "full_frame", "timeline_window"
]
"""Three pictures and one sequence. A `timeline_window` is canonical JSON rather than an
image, because the verdict it belongs to (`core.verify.temporal`) is a statement about an
order of events, and no single frame can evidence one."""

# How finely a crop is rendered. Four pixels per millimetre resolves a printed label and keeps
# a 300 mm region inside `MAX_CROP_PX`; more would be storing camera noise at higher fidelity.
CROP_PX_PER_MM = 4.0
MAX_CROP_PX = 1024

# What the expected geometry is drawn in. The extreme of the range, so it cannot be confused
# with an albedo value: a desk this bright would be a mirror.
OUTLINE_VALUE = 255


@dataclass(frozen=True)
class EvidenceRef:
    """A stored image, named by its content.

    `bytes_len` and the dimensions are carried so a record can be read, summarised and audited
    without fetching the blob — and so a ref that no longer resolves is still describable.
    """

    hash: str
    kind: EvidenceKind
    #: `None` for evidence that is not an image — a `timeline_window` has no pixels, and a
    #: `0 x 0` picture would read as a stored image nobody can display.
    width: int | None
    height: int | None
    bytes_len: int
    captured_at_s: float
    #: How many transitions a `timeline_window` held. `None` for an image, and `0` is a real
    #: answer: a step in which nothing happened is evidence of exactly that.
    event_count: int | None = None


def albedo_8bit(frame: NormalizedFrame) -> NDArray[np.uint8]:
    """The normalized albedo as an image a person can look at."""
    return np.asarray(np.clip(frame.albedo * 255.0, 0.0, 255.0).astype(np.uint8), dtype=np.uint8)


def _crop_size(region_mm: RectMM) -> tuple[int, int]:
    scale = min(
        CROP_PX_PER_MM,
        MAX_CROP_PX / max(region_mm.w_mm, region_mm.h_mm, 1e-6),
    )
    return (
        max(2, round(region_mm.w_mm * scale)),
        max(2, round(region_mm.h_mm * scale)),
    )


def observation_crop(
    frame: NormalizedFrame,
    calibration: PlanarCalibration,
    region_mm: RectMM | None,
    outline_mm: tuple[Point, ...] = (),
) -> NDArray[np.uint8]:
    """The rectified albedo of one region of desk, with the expected outline drawn on it.

    `region_mm is None` — an `operator_confirm`, which is about no patch of desk — gives the
    whole normalized frame instead. A person resolving it still needs to see the bench.
    """
    image = albedo_8bit(frame)
    if region_mm is None:
        return image

    width, height = _crop_size(region_mm)
    corners_px = region_corners_px(calibration, region_mm)
    rectify = PlanarHomography.from_correspondences(
        [(float(x), float(y)) for x, y in corners_px],
        [
            (0.0, 0.0),
            (float(width - 1), 0.0),
            (float(width - 1), float(height - 1)),
            (0.0, float(height - 1)),
        ],
        "CAMERA_PIXEL",
        "EVIDENCE_PIXEL",
    )
    crop = np.asarray(
        cv2.warpPerspective(
            image,
            np.asarray(rectify.as_list(), dtype=np.float64),
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderValue=0,
        ),
        dtype=np.uint8,
    )
    return _draw_expected(crop, region_mm, outline_mm)


def _draw_expected(
    crop: NDArray[np.uint8], region_mm: RectMM, outline_mm: tuple[Point, ...]
) -> NDArray[np.uint8]:
    """The region's border, and the part's outline where it was expected to be."""
    height, width = crop.shape[:2]
    cv2.rectangle(crop, (0, 0), (width - 1, height - 1), OUTLINE_VALUE, 1)
    if len(outline_mm) < 3:
        return crop
    scale_x = width / region_mm.w_mm
    scale_y = height / region_mm.h_mm
    # An outline's own coordinates may start anywhere — `PartCatalogue` stores them as
    # authored, and a corner-origined outline is the common case — so it is the outline's
    # bounds that are centred on the region, not its first vertex.
    xs = [point[0] for point in outline_mm]
    ys = [point[1] for point in outline_mm]
    centre_mm = ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)
    points = np.asarray(
        [
            (
                width / 2.0 + (point[0] - centre_mm[0]) * scale_x,
                height / 2.0 + (point[1] - centre_mm[1]) * scale_y,
            )
            for point in outline_mm
        ],
        dtype=np.float64,
    )
    cv2.polylines(crop, [points.round().astype(np.int32)], True, OUTLINE_VALUE, 1)
    return crop


def canonical_window_bytes(events: tuple[TimelineEvent, ...]) -> bytes:
    """One transition per entry, in order, with the keys sorted and no whitespace.

    Order is content: *absent then present* and *present then absent* are the same set of
    events and opposite verdicts, so the sequence is serialised as a list and never as a
    mapping. `detail` stays a list of `[name, number]` pairs — `TimelineEvent.detail` is
    numbers only by construction (spec §7.2), and nothing here can widen that.
    """
    return json.dumps(
        [
            {
                "kind": event.kind.value,
                "at_s": event.at_s,
                "object_id": event.object_id,
                "region_id": event.region_id,
                "step_id": event.step_id,
                "detail": [[name, value] for name, value in event.detail],
            }
            for event in events
        ],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


class EvidenceStore:
    """Immutable, content-addressed evidence. Implements `base.EvidenceRecorder`."""

    def __init__(self, backend: ContentBackend | None = None) -> None:
        self._backend: ContentBackend = InMemoryContent() if backend is None else backend

    def store(
        self, image: NDArray[np.uint8], kind: EvidenceKind, captured_at_s: float
    ) -> EvidenceRef:
        """PNG-encode, hash the encoded bytes, and keep them under that hash."""
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ValueError(f"a {image.shape} evidence image could not be encoded as PNG")
        payload = bytes(encoded.tobytes())
        content_hash = hashlib.sha256(payload).hexdigest()
        # Identical bytes are already the same evidence, so a second store writes nothing.
        if not self._backend.has(content_hash):
            self._backend.write(content_hash, payload)
        height, width = image.shape[:2]
        return EvidenceRef(
            hash=content_hash,
            kind=kind,
            width=int(width),
            height=int(height),
            bytes_len=len(payload),
            captured_at_s=captured_at_s,
        )

    def store_window(
        self, events: tuple[TimelineEvent, ...], captured_at_s: float
    ) -> EvidenceRef:
        """Keep the transitions a temporal verdict rested on, under the hash of their bytes.

        The same content-addressing as an image, over `canonical_window_bytes`: two verdicts
        over the same sequence are one blob, and a stored hash always names the events it was
        computed from — so a window that was edited afterwards no longer resolves.
        """
        payload = canonical_window_bytes(events)
        content_hash = hashlib.sha256(payload).hexdigest()
        if not self._backend.has(content_hash):
            self._backend.write(content_hash, payload)
        return EvidenceRef(
            hash=content_hash,
            kind="timeline_window",
            width=None,
            height=None,
            bytes_len=len(payload),
            captured_at_s=captured_at_s,
            event_count=len(events),
        )

    def record_timeline_window(self, events: tuple[TimelineEvent, ...], at_s: float) -> str:
        """The `EvidenceRecorder` call `core.verify.temporal` makes before it decides."""
        return self.store_window(events, at_s).hash

    def load(self, ref: EvidenceRef | str) -> bytes:
        content_hash = ref if isinstance(ref, str) else ref.hash
        payload = self._backend.read(content_hash)
        if payload is None:
            raise KeyError(f"no evidence stored for {content_hash!r}")
        return payload

    def exists(self, content_hash: str) -> bool:
        return self._backend.has(content_hash)

    def observe(
        self,
        frame: NormalizedFrame,
        calibration: PlanarCalibration,
        region_mm: RectMM | None,
        outline_mm: tuple[Point, ...] = (),
        at_s: float = 0.0,
    ) -> EvidenceRef:
        """Render and store one observation, and say what kind of picture it is.

        `record_observation` is the Protocol's narrower form and returns only the hash, so the
        kind would otherwise be unobservable — and an `operator_confirm`'s whole-bench frame
        recorded as an `observation_crop` misdescribes the evidence an auditor is handed.
        """
        crop = observation_crop(frame, calibration, region_mm, outline_mm)
        kind: EvidenceKind = "full_frame" if region_mm is None else "observation_crop"
        return self.store(crop, kind, at_s)

    def record_frame(
        self, frame: NormalizedFrame, calibration: PlanarCalibration, at_s: float
    ) -> EvidenceRef:
        """The whole bench, stored as a `full_frame`. Implements `identity.FrameEvidence`.

        A serial is not about a patch of desk, so there is no region to crop to: what an
        auditor needs is the frame the symbol was decoded from, which is also the frame that
        shows which unit was actually sitting there.
        """
        return self.observe(frame, calibration, None, (), at_s)

    def record_observation(
        self,
        frame: NormalizedFrame,
        calibration: PlanarCalibration,
        region_mm: RectMM | None,
        outline_mm: tuple[Point, ...],
        at_s: float,
    ) -> str:
        """The `EvidenceRecorder` call `Verifier.verify` makes before it decides."""
        return self.observe(frame, calibration, region_mm, outline_mm, at_s).hash


def crop_for(expected: ExpectedObservation, context: VerificationContext) -> NDArray[np.uint8]:
    """The crop a verifier's evidence would show for this expectation.

    For a caller that wants the image without a verdict — a route rendering what the desk is
    about to judge. The region and the outline come from `Verifier.evidence_target`, which is
    what `verify` itself uses, so this cannot drift into showing a different rectangle.
    """
    verifier: Verifier = verifier_for(expected.kind)
    region, outline = verifier.evidence_target(expected, context)
    return observation_crop(context.frame, context.calibration, region, outline)


__all__ = [
    "CROP_PX_PER_MM",
    "MAX_CROP_PX",
    "OUTLINE_VALUE",
    "EvidenceKind",
    "EvidenceRef",
    "EvidenceStore",
    "albedo_8bit",
    "canonical_window_bytes",
    "crop_for",
    "observation_crop",
]
