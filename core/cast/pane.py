"""A host window's rectangle on the desk, and the one place the two coordinate systems meet.

A pane is two things at once: a picture on the desk in millimetres, and a window on the host in
pixels. Every touch has to cross between them, so the mapping lives here, in one object, both
directions, and nowhere else. A second place that scaled a point would eventually disagree with
this one, and the symptom of that is a click landing somewhere the operator did not point — on a
host, where a click has consequences.

Four decisions:

**A point outside the pane raises.** `desk_to_source` on a millimetre a finger reached past the
pane's edge has no honest answer, and the two dishonest ones are both bad: clamping puts the click
on the window's border with full confidence, and returning `(0, 0)` puts it on whatever is in the
top-left corner. So it is `PointOutsidePane`, and the caller decides.

**The round trip is exact.** `desk_to_source(source_to_desk(p)) == p` for every pixel in the
window, because `source_to_desk` returns the *centre* of a pixel rather than its corner. Off-centre
and the round trip loses a pixel at every boundary, which is the kind of error that shows up as
"clicks are one pixel high" on a 4K window and as nothing at all in a test on a 4-pixel one.

**`scale` is stated, not measured.** It is desk millimetres per source pixel, computed from the
pane's own bounds, and it is what `core.cast.store` sizes a frame down to. How many *projector*
pixels a millimetre of desk is worth is a property of a calibrated projector and no desk in this
repository has measured one, so `PROJECTED_PX_PER_MM` is a stated budget with the reason written
next to it rather than a number pretending to come from hardware.

**A title is the host's words, so it is `UntrustedText` and it is unwrapped once.** `label` is the
one place a pane's title becomes a plain string, and it falls back to the source id — the desk's own
name for the thing — rather than to `""`. Every f-string, notice and scene element goes through it,
which is what makes "a window called `{}` closed" impossible to write by accident: `str()` on an
`UntrustedText` raises. See `core.cast.source` for why the type changed.

**The wire carries a hash.** A pane is an `image` element whose style holds `content-hash` and a
URL built from it — the mechanism `core.guidance.imagery` already uses for a photograph, for the
same reason: no bytes in a scene diff, no new `ElementKind`, and no browser change.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.do.untrusted import UntrustedText
from core.surface.scene import RectMM, SceneElement

#: Every element a pane emits starts with this, which is what makes "replace only my own
#: elements" a prefix rather than a second list to keep in step. Same rule as `guidance-`.
CAST_ID_PREFIX = "cast-"

#: The route `apps/spatial_server/routes/cast.py` serves. A hash is the whole path segment:
#: nothing a host window is called ever becomes part of a URL.
CAST_URL_PREFIX = "/api/cast/image/"

#: How many projector pixels one millimetre of desk is worth, for sizing a frame down to what the
#: desk can actually show. A **budget, not a measurement**: a 1280-pixel projector across a 400 mm
#: working area is 3.2, and no station in this repository has a measured figure to replace it with.
#: Sizing above it wastes bytes on detail the surface cannot resolve; below it, text in a cast
#: window stops being readable, which is the whole point of casting one.
PROJECTED_PX_PER_MM = 3.0

#: How many panes a desk may hold. Four is the plan's number and it is a legibility limit rather
#: than a performance one: a fifth window on a 600 mm desk is smaller than its own scrollbars.
MAX_PANES = 4

CAST_Z = 15


class PointOutsidePane(ValueError):
    """A desk point that is not inside this pane, so it names no source pixel."""


class TooManyPanes(RuntimeError):
    """More panes than `MAX_PANES`, raised with the limit named.

    Here rather than in `controller` or `store` even though both raise it: two classes of the same
    name in one package is a trap for an `except`, and both are refusing on the same limit, which
    is declared in this module.
    """


class CastPane(BaseModel):
    """One host window on the desk. Frozen: a move is a new pane, so nothing mutates a transform."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    #: What the application called its window, when one did. `None` for a source that names a
    #: display: nothing on the host said anything, and a title the desk wrote itself must not
    #: arrive marked as the host's.
    title: UntrustedText | None = None
    bounds_mm: RectMM
    source_size_px: tuple[int, int]
    #: The platform's own id for the window these pixels come from, when the pane is backed by one
    #: — `WindowInfo.handle`, which is what `WindowHost.focus` and `close` take. Empty for a
    #: display-backed pane. It is deliberately *not* a broker handle and is never published: a
    #: `computer.*` skill takes a per-session handle minted by `AppBroker`, and this is how the
    #: server can tell which window a pane is showing without inventing a second identity for it.
    window_handle: str = ""
    content_hash: str | None = None

    @model_validator(mode="after")
    def _source_has_pixels(self) -> CastPane:
        width, height = self.source_size_px
        if width <= 0 or height <= 0:
            raise ValueError(f"a source window cannot be {width}x{height} px")
        return self

    @property
    def label(self) -> str:
        """What to call this pane out loud: the host's title, else the desk's own name for it.

        The one place a pane's title is unwrapped. Safe for the reason `as_display_text` is safe
        anywhere — a projector is not an interpreter — and the fallback is the source id rather
        than `""` so that a notice never says "` ` has closed".
        """
        return self.source_id if self.title is None else self.title.as_display_text()

    @property
    def scale(self) -> float:
        """Desk millimetres per source pixel, along the width.

        One number rather than two: a pane keeps the window's aspect ratio, so a second factor
        would be a place for the two axes to drift apart.
        """
        return self.bounds_mm.w_mm / float(self.source_size_px[0])

    @property
    def projected_size_px(self) -> tuple[int, int]:
        """What the projector can actually show of this pane, in pixels. The size to store at."""
        return (
            max(1, round(self.bounds_mm.w_mm * PROJECTED_PX_PER_MM)),
            max(1, round(self.bounds_mm.h_mm * PROJECTED_PX_PER_MM)),
        )

    def contains(self, point_mm: tuple[float, float]) -> bool:
        x_mm, y_mm = point_mm
        return (
            self.bounds_mm.x_mm <= x_mm <= self.bounds_mm.x_mm + self.bounds_mm.w_mm
            and self.bounds_mm.y_mm <= y_mm <= self.bounds_mm.y_mm + self.bounds_mm.h_mm
        )

    def desk_to_source(self, point_mm: tuple[float, float]) -> tuple[int, int]:
        """Which source pixel a desk point is over. Raises rather than guessing off the edge."""
        if not self.contains(point_mm):
            raise PointOutsidePane(
                f"{point_mm} is not inside pane {self.id!r} at {self.bounds_mm}, "
                f"so it is over no pixel of {self.label!r}"
            )
        width_px, height_px = self.source_size_px
        across = (point_mm[0] - self.bounds_mm.x_mm) / self.bounds_mm.w_mm
        down = (point_mm[1] - self.bounds_mm.y_mm) / self.bounds_mm.h_mm
        # Clamped to the last pixel, not to one past it: the far edge of the pane is inside the
        # window, and `int(1.0 * width)` would name a column the window does not have.
        return (
            min(width_px - 1, max(0, int(across * width_px))),
            min(height_px - 1, max(0, int(down * height_px))),
        )

    def source_to_desk(self, point_px: tuple[int, int]) -> tuple[float, float]:
        """Where a source pixel's *centre* lands on the desk. The exact inverse of the above."""
        width_px, height_px = self.source_size_px
        across = (point_px[0] + 0.5) / width_px
        down = (point_px[1] + 0.5) / height_px
        return (
            self.bounds_mm.x_mm + across * self.bounds_mm.w_mm,
            self.bounds_mm.y_mm + down * self.bounds_mm.h_mm,
        )

    def placed(self, bounds_mm: RectMM) -> CastPane:
        """The same pane, moved or resized. The transform comes with it, so it cannot go stale."""
        return self.model_copy(update={"bounds_mm": bounds_mm})

    def showing(self, content_hash: str | None) -> CastPane:
        return self.model_copy(update={"content_hash": content_hash})


def cast_image_url(content_hash: str) -> str:
    return f"{CAST_URL_PREFIX}{content_hash}"


def pane_element(pane: CastPane) -> SceneElement:
    """The pane as one scene element. A hash and a URL built from it — never bytes.

    `content` carries the window's title so an operator can tell two panes apart, and it is the
    *host's* text: unwrapped once through `CastPane.label`, it reaches the browser as an element's
    content, which the renderer draws as text, and never as a style declaration.
    """
    style = {
        "background-color": "rgb(16, 16, 16)",
        "background-size": "contain",
        "background-repeat": "no-repeat",
        "background-position": "center",
    }
    if pane.content_hash is not None:
        style["content-hash"] = pane.content_hash
        style["background-image"] = f"url({cast_image_url(pane.content_hash)})"
    return SceneElement(
        id=f"{CAST_ID_PREFIX}{pane.id}",
        kind="image",
        bounds=pane.bounds_mm,
        z=CAST_Z,
        # The host's title, or nothing at all. Deliberately not `label`: a caption reading
        # "display-1" is the desk labelling its own picture with an id, and an operator who can see
        # the pane already knows which display it is.
        content=None if pane.title is None else pane.label,
        style=style,
    )


__all__ = [
    "CAST_ID_PREFIX",
    "CAST_URL_PREFIX",
    "CAST_Z",
    "MAX_PANES",
    "PROJECTED_PX_PER_MM",
    "CastPane",
    "PointOutsidePane",
    "TooManyPanes",
    "cast_image_url",
    "pane_element",
]
