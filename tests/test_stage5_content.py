"""Stage 5 Task 7: the photograph from the paper SOP, and the customer's colours.

Two failure modes are under test here, and both are quiet ones. A procedure that carries image
bytes stops being reviewable, and a brand palette that fails contrast produces a station nobody
mentions is unreadable — they just work slower and misread things.
"""

from __future__ import annotations

import base64
import dataclasses
import json
from collections.abc import Collection, Mapping
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from core.desk_sense.models import (
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.guidance.catalogue import PartCatalogue
from core.guidance.content import (
    CONTENT_URL_PREFIX,
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PX,
    ContentStore,
    ImageTooLarge,
    NotAnImage,
    ReferenceImage,
    content_url,
    fitted_size_mm,
)
from core.guidance.loader import ProcedureInvalid, load_procedure
from core.guidance.models import PartState, Procedure
from core.guidance.render import GuidanceView, render_guidance
from core.guidance.theme import (
    DEFAULT_THEME,
    MIN_CONTRAST_RATIO,
    WARNING_BACKGROUND_RGB,
    Theme,
    ThemeUnreadable,
    contrast_ratio,
    validate_theme,
)
from core.surface import UpdateOp, diff_scenes

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "procedures" / "valve-assembly.json"

# The one step in the reference procedure that names a photograph.
IMAGE_STEP = 6
IMAGE_ID = "bonnet-orientation"
CAPTION = "Bonnet orientation, figure 4 of the paper SOP"

CELL = 0.2
COLS = 10
ROWS = 8

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def grid_state(
    legibility: float = 0.9,
    occupied: Collection[tuple[int, int]] = (),
) -> DeskSenseState:
    regions = [
        SurfaceRegion(
            id=f"cell-{col}-{row}",
            bounds_m=(col * CELL, row * CELL, CELL, CELL),
            occupancy=Occupancy.occupied if (col, row) in occupied else Occupancy.free,
            legibility=legibility,
        )
        for row in range(ROWS)
        for col in range(COLS)
    ]
    return DeskSenseState(
        desk_id="desk-1",
        calibration_id="cal-1",
        accuracy=CalibrationAccuracy(rms_mm=1.0, p95_mm=2.0, inlier_count=30, sample_count=35),
        scale_source=ScaleSource.spoken_measurement,
        regions=tuple(regions),
    )


def raw_document() -> dict[str, object]:
    parsed = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
    return parsed


def procedure() -> Procedure:
    return load_procedure(raw_document())


def photo(width: int = 640, height: int = 480, encoding: str = ".jpg") -> bytes:
    """A gradient, so a re-encode is lossless-detectable and the bytes are not uniform."""
    columns = np.linspace(0, 255, width, dtype=np.uint8)
    plane = np.tile(columns, (height, 1))
    image = np.dstack([plane, np.flip(plane, axis=1), np.full_like(plane, 90)])
    ok, encoded = cv2.imencode(encoding, image)
    assert ok
    return bytes(encoded.tobytes())


def stored(store: ContentStore, width: int = 640, height: int = 480) -> ReferenceImage:
    return store.reference(IMAGE_ID, photo(width=width, height=height), CAPTION)


def view(
    images: Mapping[str, ReferenceImage],
    *,
    ordinal: int = IMAGE_STEP,
    desk_state: DeskSenseState | None = None,
    theme: Theme = DEFAULT_THEME,
    available_hashes: frozenset[str] | None = None,
    doc: Procedure | None = None,
) -> GuidanceView:
    document = doc if doc is not None else procedure()
    return render_guidance(
        document,
        ordinal,
        grid_state() if desk_state is None else desk_state,
        {},
        catalogue=PartCatalogue.from_procedure(document),
        theme=theme,
        images=images,
        available_hashes=available_hashes,
    )


def image_elements(result: GuidanceView) -> list[str]:
    return sorted(item.id for item in result.scene.elements if item.kind == "image")


def test_procedure_json_cannot_inline_image_bytes() -> None:
    """A blob in a step is refused by name, and the refusal says where bytes belong."""
    document = raw_document()
    steps = document["steps"]
    assert isinstance(steps, list)
    blob = base64.b64encode(photo(width=320, height=320)).decode("ascii")
    assert len(blob) > 2048

    inline = json.loads(json.dumps(document))
    inline["steps"][0]["instruction"] = f"data:image/png;base64,{blob}"
    with pytest.raises(ProcedureInvalid, match="ContentStore.put"):
        load_procedure(inline)

    # And a blob with the data-URI header stripped off, which is the way it would actually
    # arrive: the length bound catches it even though nothing marks it as an image.
    smuggled = json.loads(json.dumps(document))
    smuggled["steps"][0]["callouts"][0]["text"] = blob
    with pytest.raises(ProcedureInvalid, match="over the 2048-character limit"):
        load_procedure(smuggled)

    # The positive control: the document these were derived from loads, so the bound is not
    # simply refusing everything.
    assert load_procedure(document).total_steps == 9


def test_images_are_referenced_by_hash_not_path() -> None:
    fields = {field.name for field in dataclasses.fields(ReferenceImage)}
    assert fields == {"id", "content_hash", "size_px", "caption"}
    assert not any("path" in name or "root" in name for name in fields)

    store = ContentStore()
    image = stored(store)
    result = view({IMAGE_ID: image})
    element = result.scene.by_id[f"guidance-image-{IMAGE_ID}"]
    assert element.style["content-hash"] == image.content_hash
    assert element.style["background-image"] == f"url({CONTENT_URL_PREFIX}{image.content_hash})"
    # Nothing on the wire is a filesystem path or a payload.
    wire = json.dumps(result.scene.model_dump(mode="json"))
    assert "/Users" not in wire and "tests/fixtures" not in wire
    assert base64.b64encode(photo()[:32]).decode("ascii") not in wire
    assert len(wire) < 8000


def test_an_undecodable_file_is_rejected_as_not_an_image() -> None:
    store = ContentStore()
    with pytest.raises(NotAnImage, match="cannot decode"):
        store.put(b"ordinal,title\n1,Stage the valve body\n" * 8)
    with pytest.raises(NotAnImage, match="empty"):
        store.put(b"")
    # The positive control: a real image of the same size range is accepted.
    assert len(store.put(photo(width=64, height=64))) == 64


def test_an_oversized_image_is_rejected_with_its_dimensions_named() -> None:
    store = ContentStore()
    too_wide = MAX_IMAGE_PX[0] + 8
    with pytest.raises(ImageTooLarge, match=f"{too_wide}x64 px"):
        store.put(photo(width=too_wide, height=64, encoding=".png"))
    # Exactly at the limit is allowed: the bound is inclusive, and a test that only proved
    # "large is refused" would pass with the comparison off by one in either direction.
    at_limit = store.put(photo(width=MAX_IMAGE_PX[0], height=8, encoding=".png"))
    assert store.size_px(at_limit) == (MAX_IMAGE_PX[0], 8)
    assert len(store.get(at_limit)) < MAX_IMAGE_BYTES


def test_images_are_re_encoded_on_put() -> None:
    store = ContentStore()
    source = photo(encoding=".jpg")
    assert not source.startswith(PNG_MAGIC)
    content_hash = store.put(source)
    payload = store.get(content_hash)
    assert payload.startswith(PNG_MAGIC)
    # The hash is of what is stored, not of what arrived — otherwise a caller could not
    # verify the bytes it was handed.
    import hashlib

    assert content_hash == hashlib.sha256(payload).hexdigest()
    assert content_hash != hashlib.sha256(source).hexdigest()
    # And the same picture arriving as PNG lands on the same hash as the JPEG's re-encode
    # only if the pixels match; a JPEG is lossy, so these differ. What must hold is that
    # re-putting the *stored* bytes is idempotent.
    assert store.put(payload) == content_hash


def test_a_low_contrast_theme_is_refused() -> None:
    grey = Theme(
        logo_hash=None,
        primary_rgb=(120, 120, 120),
        accent_rgb=(60, 200, 60),
        text_rgb=(140, 140, 140),
        background_rgb=(120, 120, 120),
    )
    ratio = contrast_ratio(grey.text_rgb, grey.background_rgb)
    assert 1.0 <= ratio < MIN_CONTRAST_RATIO
    with pytest.raises(ThemeUnreadable) as refusal:
        validate_theme(grey)
    message = str(refusal.value)
    assert f"{ratio:.2f}:1" in message
    assert f"{MIN_CONTRAST_RATIO}:1" in message
    # The default palette is not merely different — it clears the bar with room to spare.
    assert contrast_ratio(DEFAULT_THEME.text_rgb, DEFAULT_THEME.background_rgb) > 15.0
    validate_theme(DEFAULT_THEME)


def test_warning_styling_is_not_themeable() -> None:
    """Every public route by which a brand colour could reach a warning, tried."""
    fields = {field.name for field in dataclasses.fields(Theme)}
    assert "warning_rgb" not in fields
    hostile = Theme(
        logo_hash=None,
        primary_rgb=WARNING_BACKGROUND_RGB,
        accent_rgb=(10, 10, 10),
        text_rgb=(255, 255, 255),
        background_rgb=(20, 20, 20),
    )
    plain = view({}, ordinal=7)
    themed = view({}, ordinal=7, theme=hostile)
    warnings = [
        item
        for item in plain.scene.elements
        if item.style.get("callout") == "warning"
    ]
    assert len(warnings) == 1
    for warning in warnings:
        after = themed.scene.by_id[warning.id]
        assert after.style == warning.style
        assert after.style["background"] == "rgb(255, 210, 74)"
    # The positive control: the same theme *does* move the panel's colours, so the warning's
    # immunity is not the theme failing to reach the renderer at all.
    assert themed.scene.by_id["guidance-step-panel"].style != (
        plain.scene.by_id["guidance-step-panel"].style
    )


def test_state_distinction_survives_a_monochrome_theme() -> None:
    monochrome = Theme(
        logo_hash=None,
        primary_rgb=(90, 90, 90),
        accent_rgb=(90, 90, 90),
        text_rgb=(255, 255, 255),
        background_rgb=(12, 12, 12),
    )
    # Refused at the boundary — and the renderer must survive it anyway, because a station
    # already running when a theme is edited must not lose its part states.
    with pytest.raises(ThemeUnreadable, match="indistinguishable from primary"):
        validate_theme(monochrome)

    document = procedure()
    parts = PartCatalogue.from_procedure(document)
    drawn: dict[PartState, dict[str, object]] = {}
    for state in (PartState.staged, PartState.installed):
        result = render_guidance(
            document,
            IMAGE_STEP,
            grid_state(),
            {"bonnet": state, "gasket": state},
            catalogue=parts,
            theme=monochrome,
        )
        element = result.scene.by_id["guidance-part-bonnet"]
        assert element.style["state"] == state.value
        drawn[state] = dict(element.style)
    staged, installed = drawn[PartState.staged], drawn[PartState.installed]
    assert staged["stroke"] != installed["stroke"]
    assert staged["stroke-dasharray"] != installed["stroke-dasharray"]
    assert staged["stroke-width"] != installed["stroke-width"]
    # None of those three came from the theme, which is why they still differ.
    assert "90, 90, 90" not in json.dumps(staged)


def test_an_image_is_omitted_where_no_region_is_legible_enough() -> None:
    store = ContentStore()
    image = stored(store)
    legible = view({IMAGE_ID: image})
    assert image_elements(legible) == [f"guidance-image-{IMAGE_ID}"]
    assert legible.message is None

    # Text still reads at 0.52 (`PlacementRequest.min_legibility` defaults to 0.5); a
    # photograph needs 0.55 and does not. The panel is therefore still drawn.
    dim = view({IMAGE_ID: image}, desk_state=grid_state(legibility=0.52))
    assert image_elements(dim) == []
    assert dim.message is not None
    assert CAPTION in dim.message
    assert "easy to read" in dim.message
    assert "guidance-step-panel" in dim.scene.by_id


def test_a_missing_image_hash_degrades_to_a_caption() -> None:
    store = ContentStore()
    image = stored(store)
    absent = view({IMAGE_ID: image}, available_hashes=frozenset())
    assert image_elements(absent) == []
    caption = absent.scene.by_id[f"guidance-image-caption-{IMAGE_ID}"]
    assert caption.kind == "text"
    assert caption.content == CAPTION
    assert caption.style["caption-for"] == image.content_hash
    assert absent.message is not None and "content store" in absent.message

    # Present in the store: the picture, and no note.
    present = view({IMAGE_ID: image}, available_hashes=frozenset({image.content_hash}))
    assert image_elements(present) == [f"guidance-image-{IMAGE_ID}"]
    assert present.message is None

    # An id the caller could not resolve at all has no caption to fall back to, so it is a
    # note and nothing else — inventing a caption would put words on the desk nobody wrote.
    unresolved = view({})
    assert unresolved.message is not None and IMAGE_ID in unresolved.message
    assert not [item for item in unresolved.scene.elements if item.id.startswith("guidance-image")]


def test_render_stays_pure_with_images_and_a_theme(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden() -> float:
        raise AssertionError("render_guidance must not read a clock")

    monkeypatch.setattr("time.monotonic", forbidden)
    store = ContentStore()
    images = {IMAGE_ID: stored(store)}
    first = view(images, theme=DEFAULT_THEME)
    for _ in range(50):
        assert view(images, theme=DEFAULT_THEME) == first
    assert image_elements(first) == [f"guidance-image-{IMAGE_ID}"]


def test_element_ids_are_stable_across_a_theme_change() -> None:
    store = ContentStore()
    images = {IMAGE_ID: stored(store)}
    before = view(images)
    warm = Theme(
        logo_hash=None,
        primary_rgb=(255, 140, 40),
        accent_rgb=(10, 40, 120),
        text_rgb=(250, 250, 240),
        background_rgb=(24, 16, 8),
    )
    validate_theme(warm)
    after = view(images, theme=warm)
    assert before.scene.element_ids() == after.scene.element_ids()
    ops = diff_scenes(before.scene, after.scene)
    assert ops
    assert all(isinstance(op, UpdateOp) for op in ops)
    # And the update really carries the new colour, so this is not a diff of two identical
    # scenes passing by having nothing to say.
    changed = {op.element.id: op.element.style for op in ops if isinstance(op, UpdateOp)}
    assert "rgba(24, 16, 8, 0.86)" == changed["guidance-step-panel"]["background"]


def test_a_photograph_keeps_its_aspect_ratio_and_stays_inside_its_box() -> None:
    """A stretched photograph of a part is a photograph of a different part."""
    store = ContentStore()
    wide = store.reference(IMAGE_ID, photo(width=800, height=200), CAPTION)
    result = view({IMAGE_ID: wide})
    bounds = result.scene.by_id[f"guidance-image-{IMAGE_ID}"].bounds
    assert 3.9 < bounds.w_mm / bounds.h_mm < 4.1
    assert 0.0 < bounds.w_mm <= 120.0
    assert 0.0 < bounds.h_mm <= 90.0
    # `fitted_size_mm` is what decided that, and it fills one axis exactly.
    assert fitted_size_mm((800, 200), (120.0, 90.0)) == (120.0, 30.0)
    assert fitted_size_mm((200, 800), (120.0, 90.0)) == (22.5, 90.0)


def test_a_photograph_never_lands_on_the_panel_or_the_parts() -> None:
    store = ContentStore()
    image = stored(store)
    result = view({IMAGE_ID: image})
    picture = result.scene.by_id[f"guidance-image-{IMAGE_ID}"].bounds
    panel = result.scene.by_id["guidance-step-panel"].bounds
    for other in (panel,):
        assert not (
            picture.x_mm < other.x_mm + other.w_mm
            and other.x_mm < picture.x_mm + picture.w_mm
            and picture.y_mm < other.y_mm + other.h_mm
            and other.y_mm < picture.y_mm + picture.h_mm
        ), (picture, other)
    outlines = [item for item in result.scene.elements if item.kind == "outline"]
    assert outlines
    for outline in outlines:
        assert not (
            picture.x_mm < outline.bounds.x_mm + outline.bounds.w_mm
            and outline.bounds.x_mm < picture.x_mm + picture.w_mm
            and picture.y_mm < outline.bounds.y_mm + outline.bounds.h_mm
            and outline.bounds.y_mm < picture.y_mm + picture.h_mm
        ), (picture, outline.id)


def test_the_content_url_is_a_hash_and_nothing_else() -> None:
    """Nothing a customer authored ever becomes part of a URL."""
    store = ContentStore()
    image = store.reference("../../etc/passwd", photo(width=32, height=32), CAPTION)
    url = content_url(image.content_hash)
    assert url == f"{CONTENT_URL_PREFIX}{image.content_hash}"
    assert ".." not in url and "/etc/" not in url
    assert len(image.content_hash) == 64
    assert set(image.content_hash) <= set("0123456789abcdef")


def test_an_image_the_store_never_saw_is_not_servable() -> None:
    store = ContentStore()
    image = stored(store)
    assert store.has(image.content_hash)
    assert not store.has("0" * 64)
    with pytest.raises(KeyError, match="no content stored"):
        store.get("0" * 64)


def test_stored_bytes_round_trip_to_the_same_pixels() -> None:
    """Re-encoding must normalise the container, not repaint the picture."""
    store = ContentStore()
    source = photo(width=128, height=96, encoding=".png")
    payload = store.get(store.put(source))
    original: NDArray[np.uint8] = np.asarray(
        cv2.imdecode(np.frombuffer(source, dtype=np.uint8), cv2.IMREAD_COLOR), dtype=np.uint8
    )
    restored: NDArray[np.uint8] = np.asarray(
        cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR), dtype=np.uint8
    )
    assert restored.shape == original.shape
    assert int(np.abs(restored.astype(int) - original.astype(int)).max()) == 0
