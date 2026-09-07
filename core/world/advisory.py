"""Drawing what a model believes, so that it cannot be read as what the desk measured.

Three channels carry the difference, because hue alone is not a channel on a lit bench
(the same reason `core.guidance.render` uses a stroke *and* a dash): the outline is
dashed, the style states the source, and nothing here is interactive — a guess is not
something to press.

A thing the camera could not really see is dropped rather than drawn faintly.
`reliable_fraction` is a measurement (`core.desk_sense.normalize.reliable_coverage`), so
it is the one number here that can justify a refusal. `confidence` is the model's own and
only orders what is worth drawing; nothing in this module lets it reach a tolerance.

It lives in `core/world/` rather than `core/surface/` because of the direction of the
arrow, not the subject: `core.world.understanding` already imports `core.surface.scene`,
so surface sits below world, and a module in `core/surface/` that reads a
`SceneUnderstanding` is a genuine import cycle rather than a stylistic one. It is exactly
the position `core.guidance.render` is in — a reader of domain state that emits scene
elements — and it sits with the state it reads for the same reason.
"""

from __future__ import annotations

from core.surface.scene import RectMM, SceneElement
from core.world.understanding import SceneUnderstanding

ADVISORY_ID_PREFIX = "advisory-"
_DASH = "8 6"
_LABEL_HEIGHT_MM = 12.0


def advisory_elements(
    understanding: SceneUnderstanding,
    *,
    min_reliable_fraction: float,
    max_things: int,
) -> tuple[SceneElement, ...]:
    """One outline and one label per thing worth drawing, in a stable id order."""
    if understanding.refusal is not None or max_things <= 0:
        return ()
    visible = [
        thing
        for thing in understanding.things
        if thing.reliable_fraction >= min_reliable_fraction
    ]
    # Most confident first for the cap, then positional order for stable ids: a desk that
    # has not changed must not renumber its labels and redraw the whole namespace.
    visible.sort(key=lambda thing: thing.confidence, reverse=True)
    kept = visible[:max_things]
    kept.sort(key=lambda thing: (thing.bounds_mm.x_mm, thing.bounds_mm.y_mm))
    elements: list[SceneElement] = []
    for index, thing in enumerate(kept):
        style: dict[str, str | float | int | bool] = {
            "source": thing.label.source.value,
            "provider": thing.provider,
            "confidence": thing.confidence,
            "stroke-dasharray": _DASH,
        }
        elements.append(
            SceneElement(
                id=f"{ADVISORY_ID_PREFIX}{index}-outline",
                kind="outline",
                bounds=thing.bounds_mm,
                style=style,
            )
        )
        elements.append(
            SceneElement(
                id=f"{ADVISORY_ID_PREFIX}{index}-label",
                kind="text",
                bounds=RectMM(
                    x_mm=thing.bounds_mm.x_mm,
                    y_mm=thing.bounds_mm.y_mm - _LABEL_HEIGHT_MM,
                    w_mm=thing.bounds_mm.w_mm,
                    h_mm=_LABEL_HEIGHT_MM,
                ),
                # `as_display_text` is the documented way out of `UntrustedText`: the desk
                # renders it, and nothing here or downstream acts on it.
                content=thing.label.as_display_text(),
                style=style,
            )
        )
    return tuple(elements)


__all__ = ["ADVISORY_ID_PREFIX", "advisory_elements"]
