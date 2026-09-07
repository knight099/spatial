"""A step's photographs on the desk, or the words that stand in for one.

The photo from the paper SOP is often the only thing that disambiguates an orientation, so a
step may name reference images. What travels is a content hash and a URL built from it in a
`background-image`: no bytes on the wire, no new `ElementKind`, and no browser change.

Three refusals, and each one says something in `message` rather than leaving a blank:

- **Nothing legible enough.** A photograph has to survive being looked at from arm's length
  on a lit bench, so it asks more of the surface than text does (`IMAGE_MIN_LEGIBILITY`
  against the panel's 0.5). Where no region clears that bar, the step keeps its panel and
  the note names the caption.
- **Bytes the caller cannot serve.** The caption is drawn instead. A missing photo must not
  stop a running unit, and "check the paper copy, figure 4" is a usable instruction where an
  empty rectangle is not.
- **An id nothing resolved.** There is no caption to fall back on — we do not even know what
  the picture was of — so the only honest output is the note. Inventing a caption would put
  words on the desk nobody wrote.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from core.desk_sense.models import BoundsM, DeskSenseState
from core.desk_sense.placement import PlacementRequest, place
from core.guidance.content import REFERENCE_IMAGE_MM, ReferenceImage, content_url, fitted_size_mm
from core.guidance.fit import polygon_restricted
from core.guidance.models import Point
from core.guidance.theme import Theme, panel_background, panel_text
from core.surface.scene import RectMM, SceneElement
from core.surface.units import bounds_m_from_rect, point_mm_to_m, rect_from_bounds_m

# Task 8's `guidance_min_legibility` setting is this number; a region below it gets a caption
# instead of a picture.
IMAGE_MIN_LEGIBILITY = 0.55

# Above the parts and the panel: a photograph is a reference, and something has to win.
IMAGE_Z = 25


def image_element(image: ReferenceImage, rect: RectMM, theme: Theme) -> SceneElement:
    """The picture itself. The wire carries a hash and a URL built from it — never bytes.

    `background-image` rather than a new element kind: the browser already applies whatever
    CSS the server sends, so a photograph needs no browser change and no `ElementKind` the
    renderer would have to special-case. `content-hash` is on the style so a caller (and the
    suite) can see what was addressed without parsing the URL.
    """
    return SceneElement(
        id=f"guidance-image-{image.id}",
        kind="image",
        bounds=rect,
        z=IMAGE_Z,
        style={
            "content-hash": image.content_hash,
            "background-image": f"url({content_url(image.content_hash)})",
            "background-size": "contain",
            "background-repeat": "no-repeat",
            "background-position": "center",
            "background-color": panel_background(theme),
        },
    )


def caption_element(image: ReferenceImage, rect: RectMM, theme: Theme, reason: str) -> SceneElement:
    """What a step shows when the photograph cannot be shown. Never nothing."""
    return SceneElement(
        id=f"guidance-image-caption-{image.id}",
        kind="text",
        bounds=rect,
        z=IMAGE_Z,
        content=image.caption,
        style={
            "caption-for": image.content_hash,
            "degraded": reason,
            "color": panel_text(theme),
            "background": panel_background(theme),
            "font-size": "7px",
        },
    )


def render_images(
    image_ids: Sequence[str],
    images: Mapping[str, ReferenceImage],
    desk_state: DeskSenseState | None,
    theme: Theme,
    occupied: Sequence[BoundsM],
    available_hashes: frozenset[str] | None,
    *,
    fallback_origin_mm: Point,
    min_legibility: float = IMAGE_MIN_LEGIBILITY,
) -> tuple[tuple[SceneElement, ...], tuple[str, ...]]:
    """Place each of a step's photographs, or say in words why it is not there."""
    elements: list[SceneElement] = []
    notes: list[str] = []
    taken = list(occupied)
    for image_id in image_ids:
        image = images.get(image_id)
        if image is None:
            notes.append(f"Reference image {image_id!r} is not available, so it is not shown.")
            continue
        size_mm = fitted_size_mm(image.size_px, REFERENCE_IMAGE_MM)
        rect, reason = _place_image(
            image, size_mm, desk_state, taken, fallback_origin_mm, min_legibility
        )
        if rect is None:
            notes.append(f"The photograph for {image.caption!r} could not be shown: {reason}")
            continue
        taken.append(bounds_m_from_rect(rect))
        if available_hashes is not None and image.content_hash not in available_hashes:
            elements.append(caption_element(image, rect, theme, "bytes not in the content store"))
            notes.append(
                f"The image for {image.caption!r} is missing from the content store, "
                f"so its caption is shown instead."
            )
            continue
        elements.append(image_element(image, rect, theme))
    return tuple(elements), tuple(notes)


def _place_image(
    image: ReferenceImage,
    size_mm: Point,
    desk_state: DeskSenseState | None,
    occupied: Sequence[BoundsM],
    fallback_origin_mm: Point,
    min_legibility: float,
) -> tuple[RectMM | None, str]:
    if desk_state is None:
        rect = RectMM(
            x_mm=fallback_origin_mm[0],
            y_mm=fallback_origin_mm[1],
            w_mm=size_mm[0],
            h_mm=size_mm[1],
        )
        return rect, "the desk has not been surveyed yet"
    decision = place(
        PlacementRequest(
            f"guidance-image-{image.id}",
            point_mm_to_m(size_mm),
            None,
            min_legibility=min_legibility,
        ),
        polygon_restricted(desk_state),
        occupied_by_others=occupied,
    )
    if decision.bounds_m is None:
        # `place` searched every region, so no single region is the culprit — naming one
        # would be a guess. What it can say is that nothing on this desk is legible enough.
        return None, decision.reason
    return rect_from_bounds_m(decision.bounds_m), decision.reason
