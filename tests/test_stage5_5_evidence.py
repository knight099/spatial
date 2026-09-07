"""Stage 5.5 Task 5: the picture a verdict rests on, and what may never happen to it.

Frames come from `VirtualDesk` through `ProjectorNormalizer`, as everywhere else in this stage,
so the crops under test are of real pixels through a real trapezoid. Four claims carry the file:

- **Evidence is addressed by its content and cannot be removed.** The same observation stored
  twice is one blob, the hash recomputes from the stored bytes, and the store has no method
  whose name suggests discarding anything.
- **A crop is normalized albedo, not the raw camera frame.** The test paints a bright rectangle
  with the projector over the region: the raw camera pixels vary wildly across it, the albedo
  does not. A crop that showed our own UI over the part would be misleading evidence.
- **A crop shows what was expected too**, so an auditor sees a comparison rather than a photo.
- **An `UNCERTAIN` verdict is evidenced like any other** — it is the one a person has to
  resolve, so it is the worst one to leave without a picture.
"""

from __future__ import annotations

import hashlib
import re

import numpy as np
import pytest
from numpy.typing import NDArray

from core.calibration.models import PlanarCalibration
from core.desk_sense.normalize import ProjectorNormalizer
from core.guidance.catalogue import PartCatalogue
from core.guidance.content import InMemoryContent
from core.guidance.models import ExpectedObservation
from core.simulation.desk import VirtualDesk
from core.surface.scene import RectMM
from core.verify.evidence import (
    CROP_PX_PER_MM,
    OUTLINE_VALUE,
    EvidenceStore,
    albedo_8bit,
    crop_for,
    observation_crop,
)
from core.verify.imaging import region_mask
from core.verify.models import Outcome, UncertainReason
from core.verify.presence import PresenceVerifier
from tests.test_stage5_5_presence import (
    NOW_S,
    P95_MM,
    STEM_REGION,
    context,
    expect_present,
    rect_to_bounds,
    render,
)
from tests.test_stage5_markers import (
    CAMERA,
    DESK,
    MARKER_PART,
    PLAIN_PART,
    PROJECTOR,
    calibration_for,
    white,
)

HEX_SHA256 = re.compile(r"^[0-9a-f]{64}$")

# A region deliberately larger than the 40 x 25 mm stem, centred on it. The outline is then
# drawn *inside* the crop rather than along its border, which is what makes "the expected
# geometry is on the picture" a claim a test can separate from "the crop has an edge".
STEM_EVIDENCE_REGION = RectMM(x_mm=280.0, y_mm=235.0, w_mm=80.0, h_mm=55.0)
STEM_CROP_PX = (
    round(STEM_EVIDENCE_REGION.w_mm * CROP_PX_PER_MM),
    round(STEM_EVIDENCE_REGION.h_mm * CROP_PX_PER_MM),
)


class CountingContent(InMemoryContent):
    """An `InMemoryContent` that remembers how often it was written to.

    Content addressing is only worth anything if a second identical store writes nothing, and
    a `dict` cannot tell you it was overwritten with the same value.
    """

    def __init__(self) -> None:
        super().__init__()
        self.writes: list[str] = []

    def write(self, content_hash: str, data: bytes) -> None:
        self.writes.append(content_hash)
        super().write(content_hash, data)


@pytest.fixture
def virtual() -> VirtualDesk:
    return VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)


@pytest.fixture
def calibration(virtual: VirtualDesk) -> PlanarCalibration:
    return calibration_for(virtual, calibration_id="cal-verify")


@pytest.fixture
def catalogue() -> PartCatalogue:
    return PartCatalogue({MARKER_PART.id: MARKER_PART, PLAIN_PART.id: PLAIN_PART})


def stem_crop(
    virtual: VirtualDesk, calibration: PlanarCalibration, *, outline: bool
) -> NDArray[np.uint8]:
    frame = render(virtual, calibration, objects=[rect_to_bounds(STEM_REGION)])
    return observation_crop(
        frame,
        calibration,
        STEM_EVIDENCE_REGION,
        MARKER_PART.outline_mm if outline else (),
    )


def test_identical_images_store_once(virtual, calibration) -> None:
    backend = CountingContent()
    store = EvidenceStore(backend)
    crop = stem_crop(virtual, calibration, outline=True)

    first = store.store(crop, "observation_crop", NOW_S)
    second = store.store(crop, "observation_crop", NOW_S + 10.0)

    assert first.hash == second.hash
    assert backend.writes == [first.hash]  # exactly one write, and it is this hash
    assert store.load(second) == store.load(first)
    # The timestamp is the ref's, not the blob's: identical pixels seen twice are one picture.
    assert second.captured_at_s == NOW_S + 10.0
    assert first.captured_at_s == NOW_S


def test_hash_matches_the_stored_bytes(virtual, calibration) -> None:
    """Recomputed from what came back out, so a ref cannot name bytes it was not made from."""
    store = EvidenceStore()
    ref = store.store(stem_crop(virtual, calibration, outline=True), "observation_crop", NOW_S)

    payload = store.load(ref)
    assert hashlib.sha256(payload).hexdigest() == ref.hash
    assert ref.bytes_len == len(payload)
    assert payload[:8] == b"\x89PNG\r\n\x1a\n"  # a PNG, not a raw array
    assert ref.width == STEM_CROP_PX[0]
    assert ref.height == STEM_CROP_PX[1]
    assert store.exists(ref.hash)
    assert not store.exists("0" * 64)


def test_hash_is_hex_sha256(virtual, calibration) -> None:
    store = EvidenceStore()
    ref = store.store(stem_crop(virtual, calibration, outline=False), "observation_crop", NOW_S)
    assert HEX_SHA256.match(ref.hash)


def test_store_exposes_no_deletion_method() -> None:
    """Retention is an operations decision, made outside this class deliberately."""
    forbidden = ("delete", "remove", "prune", "clear", "truncate", "purge", "evict")
    names = [name for name in dir(EvidenceStore) if not name.startswith("__")]
    for name in names:
        assert not any(word in name.lower() for word in forbidden), name
    # The positive half, so this cannot pass over an empty or renamed surface.
    assert {"store", "load", "exists", "observe", "record_observation"} <= set(names)


def test_stored_evidence_is_readable_after_a_restart(virtual, calibration) -> None:
    """A record read next week names a hash; the process that stored it is long gone."""
    backend = CountingContent()
    ref = EvidenceStore(backend).store(
        stem_crop(virtual, calibration, outline=True), "observation_crop", NOW_S
    )

    revived = EvidenceStore(backend)
    assert revived.exists(ref.hash)
    assert hashlib.sha256(revived.load(ref.hash)).hexdigest() == ref.hash
    with pytest.raises(KeyError):
        EvidenceStore(CountingContent()).load(ref.hash)


def test_crop_includes_the_expected_outline(virtual, calibration) -> None:
    """What was expected, drawn on what was seen — otherwise it is a photo of a desk."""
    plain = stem_crop(virtual, calibration, outline=False)
    drawn = stem_crop(virtual, calibration, outline=True)

    assert plain.shape == drawn.shape == (STEM_CROP_PX[1], STEM_CROP_PX[0])
    border = int((plain == OUTLINE_VALUE).sum())
    both = int((drawn == OUTLINE_VALUE).sum())
    # The region border alone: a rectangle around a 320 x 220 crop, so about 1080 pixels —
    # bounded above so a crop drawn entirely in `OUTLINE_VALUE` cannot pass either test.
    assert 900 < border < 1200
    # And the 40 x 25 mm outline adds a perimeter of about 520 pixels inside that border.
    assert both > border + 400
    assert both < plain.size / 2
    # The outline is inside the crop, not clipped to its edge: the interior differs.
    interior = (slice(4, -4), slice(4, -4))
    assert int((drawn[interior] == OUTLINE_VALUE).sum()) > 300
    assert int((plain[interior] == OUTLINE_VALUE).sum()) == 0


def test_the_crop_shows_the_region_it_was_asked_for(virtual, calibration) -> None:
    """A crop of the wrong rectangle is worse than no crop: it looks like evidence.

    The stem sits in the middle of `STEM_EVIDENCE_REGION`, so whatever the crop of that region
    differs from a crop of the same empty region by has to be in the middle of the picture.
    Comparing the two crops of the *same* rectangle is what pins the rectangle down — a
    self-consistent comparison of two crops of a shifted rectangle would agree with itself.
    """
    empty = observation_crop(
        render(virtual, calibration), calibration, STEM_EVIDENCE_REGION
    ).astype(np.float64)
    occupied = stem_crop(virtual, calibration, outline=False).astype(np.float64)

    deviating = np.abs(occupied - empty) > 12.0
    count = int(deviating.sum())
    # The stem is 40 x 25 mm inside an 80 x 55 mm region: about a quarter of the pixels, so
    # bounded on both sides — a crop that differed everywhere would be measuring the warp.
    assert 0.1 < count / deviating.size < 0.45
    ys, xs = np.nonzero(deviating)
    height, width = occupied.shape
    # And that difference is centred, because the part is centred in the region.
    assert abs(float(xs.mean()) / width - 0.5) < 0.08
    assert abs(float(ys.mean()) / height - 0.5) < 0.08


def test_crop_comes_from_normalized_albedo_not_the_raw_frame(virtual, calibration) -> None:
    """Evidence that shows our own projected UI over the part is misleading evidence.

    The same desk, the same part, twice: once under an evenly lit projector and once under
    half-brightness bands crossing the region. A crop taken from the raw camera frame would
    differ enormously between the two. A crop taken from the albedo barely differs at all,
    because normalization has divided the illumination out (spec §4.4).
    """
    uniform: NDArray[np.uint8] = white(PROJECTOR)
    banded: NDArray[np.uint8] = white(PROJECTOR)
    for start in range(0, PROJECTOR[1], 40):
        banded[start : start + 20, :] = 120

    objects = [rect_to_bounds(STEM_REGION)]
    normalizer = ProjectorNormalizer(calibration, CAMERA)
    crops = []
    raws = []
    for projected in (uniform, banded):
        camera_frame = virtual.render_camera(projected, objects=objects)
        frame = normalizer.normalize(camera_frame, projected)
        crops.append(
            observation_crop(frame, calibration, STEM_EVIDENCE_REGION).astype(np.float64)
        )
        mask = region_mask(camera_frame.shape, calibration, STEM_EVIDENCE_REGION)
        raws.append(camera_frame[mask].astype(np.float64))

    # The bands really are there, and really are large, in the raw frames.
    raw_shift = float(abs(raws[0].mean() - raws[1].mean()))
    assert raw_shift > 20.0
    # And the crops are the same picture of the same desk regardless.
    crop_shift = float(np.abs(crops[0] - crops[1]).mean())
    assert 0.0 < crop_shift < raw_shift / 5.0
    # A positive control: the part is visible in both crops, so this is not two blank images.
    for crop in crops:
        interior = crop[4:-4, 4:-4]
        assert interior.max() - interior.min() > 40.0


def test_evidence_for_an_uncertain_verdict_is_still_stored(
    virtual, calibration, catalogue
) -> None:
    """The `UNCERTAIN` cases are precisely the ones a person will have to look at."""
    store = EvidenceStore()
    verdict = PresenceVerifier().verify(
        expect_present("stem", STEM_REGION),
        context(
            virtual,
            calibration,
            catalogue,
            objects=[rect_to_bounds(STEM_REGION)],
            with_reference=False,
            evidence=store,
        ),
    )

    assert verdict.outcome is Outcome.UNCERTAIN
    assert verdict.reason is UncertainReason.sensor_unavailable
    assert verdict.evidence_hash is not None
    assert store.exists(verdict.evidence_hash)
    payload = store.load(verdict.evidence_hash)
    assert hashlib.sha256(payload).hexdigest() == verdict.evidence_hash
    assert len(payload) > 100  # a picture, not an empty file

    # And the refusal path too, which never reaches `_observe`: a tolerance this desk cannot
    # resolve is refused before anything is measured, and that is still evidenced.
    refused = PresenceVerifier().verify(
        ExpectedObservation(
            kind="part_present",
            part_id="stem",
            region_mm=STEM_REGION,
            tolerance_mm=P95_MM,
        ),
        context(
            virtual,
            calibration,
            catalogue,
            objects=[rect_to_bounds(STEM_REGION)],
            evidence=store,
        ),
    )
    assert refused.outcome is Outcome.UNCERTAIN
    assert refused.reason is UncertainReason.insufficient_calibration_accuracy
    assert refused.evidence_hash is not None
    assert store.exists(refused.evidence_hash)


def test_an_observation_with_no_region_stores_the_whole_frame(
    virtual, calibration, catalogue
) -> None:
    """An `operator_confirm` is about no patch of desk, and a person still needs the bench."""
    store = EvidenceStore()
    frame = render(virtual, calibration)
    content_hash = store.record_observation(frame, calibration, None, (), NOW_S)
    whole = store.store(albedo_8bit(frame), "full_frame", NOW_S)

    assert content_hash == whole.hash
    assert (whole.width, whole.height) == CAMERA
    # And the kind says which picture it is, so a whole bench is not filed as a crop.
    assert store.observe(frame, calibration, None, (), NOW_S).kind == "full_frame"
    # And a region-bounded crop of the same frame is a different, smaller picture.
    cropped = store.observe(frame, calibration, STEM_EVIDENCE_REGION, (), NOW_S)
    assert cropped.kind == "observation_crop"
    assert cropped.hash != whole.hash
    # Dimensions are nullable because Task 10's `timeline_window` has none; every picture kind
    # still carries them, and a crop of a frame is smaller than the frame.
    assert cropped.width is not None
    assert whole.width is not None
    assert cropped.width < whole.width
    assert cropped.event_count is None


def test_crop_for_shows_the_region_the_verdict_would_use(
    virtual, calibration, catalogue
) -> None:
    """`crop_for` resolves the region through `Verifier`, so the two cannot drift apart."""
    ctx = context(virtual, calibration, catalogue, objects=[rect_to_bounds(STEM_REGION)])
    # The larger region deliberately: with the region equal to the part footprint the outline
    # would coincide with the crop's own border, and dropping it would change no pixel.
    expected = expect_present("stem", STEM_EVIDENCE_REGION)

    shown = crop_for(expected, ctx)
    region, outline = PresenceVerifier().evidence_target(expected, ctx)

    assert region == STEM_EVIDENCE_REGION
    assert len(outline) == 4
    assert np.array_equal(
        shown, observation_crop(ctx.frame, calibration, region, outline)
    )
    # And the outline really is drawn, so resolving the region a second way — which would
    # lose it — cannot produce the same picture.
    assert not np.array_equal(shown, observation_crop(ctx.frame, calibration, region, ()))
    assert shown.shape == (STEM_CROP_PX[1], STEM_CROP_PX[0])
    # An `operator_confirm` resolves to no region, so its crop is the whole frame instead.
    whole = crop_for(ExpectedObservation(kind="operator_confirm"), ctx)
    assert whole.shape == (CAMERA[1], CAMERA[0])
