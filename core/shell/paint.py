"""What light each part of a panel is drawn with.

Every other module in this package decides *where* something goes; this one decides what it
looks like when it gets there, and it is the only module in the shell that names a colour.

Three decisions worth stating:

**The keys are CSS property names, because the wire speaks CSS.** `Renderer.tsx` hands a
`SceneElement`'s style straight to `node.style.setProperty`, so a key that is not a CSS property
is silently dropped by the browser and the element is drawn with no paint at all — an invisible
panel that every server-side test agrees is there. The role travels as `--shell-role`, a custom
property, which is valid CSS and therefore survives into the DOM where a Playwright assertion
can read it back.

**Nothing here may change an element's box.** The renderer sets `width` and `height` from the
element's millimetres and the surface stylesheet does not set `box-sizing`, so anything outside
the content box grows it: a 1 px border makes a 160 mm panel land 162 mm wide, and `padding-left`
made a note line render 163 px wide inside a 160 mm panel — a real failure of
`apps/spatial-web/tests/shell.spec.ts`, which measures `offsetWidth` for exactly this. So an
outline is an inset `box-shadow`, an indent is `text-indent`, and neither `border` nor `padding`
appears in this file.

**The palette is stated here rather than imported from `core.guidance.theme`.** The shell must
not import guidance — `tests/test_stage6b_architecture.py` asserts it — and a customer's theme is
deliberately not applied to the chrome: `Theme` has no field for a close target's colour for the
same reason it has none for a part-state stroke. The two palettes agree in value, and
`tests/test_stage6b_paint.py` checks this one's text against its background with guidance's own
WCAG helper, so a change that costs legibility fails there rather than on a bench.
"""

from __future__ import annotations

from collections.abc import Mapping

#: The custom property every shell element carries, so the browser and a test can both say which
#: part of a panel a div is without parsing its id.
ROLE_PROPERTY = "--shell-role"

#: Panel body, the same near-black at the same alpha guidance draws its panels with: a projector
#: adds light, so the "background" is what the desk shows through, and a fully opaque fill would
#: hide the part underneath it.
BODY_FILL = "rgba(12, 12, 12, 0.82)"
CHROME_FILL = "rgba(28, 28, 28, 0.92)"
TEXT_COLOUR = "rgb(255, 255, 255)"
DIM_TEXT_COLOUR = "rgb(200, 200, 200)"

#: The focused panel is outlined in the accent; every other panel in a grey that reads as an
#: outline and not as a highlight. Focus is a *second* channel on top of it — see `FOCUS_WIDTH`.
FOCUS_COLOUR = "rgb(127, 224, 127)"
EDGE_COLOUR = "rgb(120, 120, 120)"
CLOSE_FILL = "rgba(170, 52, 52, 0.92)"
RESIZE_FILL = "rgba(120, 120, 120, 0.92)"
PINNED_COLOUR = "rgb(74, 163, 255)"

#: Focus is a colour *and* a width, for the reason a part's state is a stroke and a dash: on a lit
#: bench a hue alone is not a channel.
FOCUS_WIDTH_MM = 2
EDGE_WIDTH_MM = 1

TITLE_FONT_SIZE = "9px"
BODY_FONT_SIZE = "7px"


def _inset(colour: str, width_mm: int) -> str:
    return f"inset 0 0 0 {width_mm}px {colour}"


def body_style(*, focused: bool, pinned: bool) -> dict[str, str]:
    """The panel body: a fill, an outline that says whether it has focus, and a pin marker.

    A pinned panel is marked on its *outer* edge and keeps whatever the focus outline says, so
    "pinned" and "focused" are two facts an operator can read at once rather than one that hides
    the other.
    """
    edge = (
        _inset(FOCUS_COLOUR, FOCUS_WIDTH_MM) if focused else _inset(EDGE_COLOUR, EDGE_WIDTH_MM)
    )
    shadows = [edge]
    if pinned:
        shadows.append(f"0 0 0 {EDGE_WIDTH_MM}px {PINNED_COLOUR}")
    return {
        ROLE_PROPERTY: "shell-body",
        "--shell-focused": "1" if focused else "0",
        "--shell-pinned": "1" if pinned else "0",
        "background": BODY_FILL,
        "border-radius": "3px",
        "box-shadow": ", ".join(shadows),
    }


def chrome_style(*, focused: bool) -> dict[str, str]:
    return {
        ROLE_PROPERTY: "shell-chrome",
        "--shell-focused": "1" if focused else "0",
        "background": CHROME_FILL,
        "border-radius": "3px 3px 0 0",
    }


def title_style() -> dict[str, str]:
    return {
        ROLE_PROPERTY: "shell-title",
        "color": TEXT_COLOUR,
        "font-size": TITLE_FONT_SIZE,
        "font-weight": "600",
        "text-indent": "3px",
        "overflow": "hidden",
        "white-space": "nowrap",
    }


def close_style() -> dict[str, str]:
    return {
        ROLE_PROPERTY: "shell-close",
        "background": CLOSE_FILL,
        "border-radius": "0 3px 0 0",
        "color": TEXT_COLOUR,
        "font-size": TITLE_FONT_SIZE,
        "text-align": "center",
    }


def resize_style() -> dict[str, str]:
    return {
        ROLE_PROPERTY: "shell-resize",
        "background": RESIZE_FILL,
        "border-radius": "0 0 3px 0",
    }


def text_style(role: str) -> dict[str, str]:
    """A provider's line of text. `role` names the panel kind, so a test can tell them apart."""
    return {
        ROLE_PROPERTY: role,
        "color": TEXT_COLOUR,
        "font-size": BODY_FONT_SIZE,
        "text-indent": "3px",
        "overflow": "hidden",
        "white-space": "nowrap",
    }


def image_style(role: str) -> dict[str, str]:
    """A panel whose content is a picture the desk cannot yet serve bytes for.

    There is no route that serves shell content — guidance has `GET /api/guidance/content/{hash}`
    and the shell has nothing equivalent — so this paints the frame and lets the element's own
    content (a caption or the source) read as text. An empty box would say the picture is there.
    """
    return {
        ROLE_PROPERTY: role,
        "color": DIM_TEXT_COLOUR,
        "font-size": BODY_FONT_SIZE,
        "box-shadow": _inset(EDGE_COLOUR, EDGE_WIDTH_MM),
        "overflow": "hidden",
    }


def status_style() -> dict[str, str]:
    """The refusal line. Warning colouring, fixed the way guidance's is and for the same reason."""
    return {
        ROLE_PROPERTY: "shell-status",
        "background": "rgb(255, 210, 74)",
        "color": "rgb(16, 16, 16)",
        "font-size": BODY_FONT_SIZE,
        "font-weight": "700",
        "text-indent": "3px",
    }


#: Every role the shell may draw, so a test can walk them without guessing the names.
ROLES: Mapping[str, str] = {
    "body": "shell-body",
    "chrome": "shell-chrome",
    "title": "shell-title",
    "close": "shell-close",
    "resize": "shell-resize",
    "status": "shell-status",
}


__all__ = [
    "BODY_FILL",
    "CHROME_FILL",
    "CLOSE_FILL",
    "EDGE_COLOUR",
    "EDGE_WIDTH_MM",
    "FOCUS_COLOUR",
    "FOCUS_WIDTH_MM",
    "PINNED_COLOUR",
    "ROLES",
    "ROLE_PROPERTY",
    "TEXT_COLOUR",
    "body_style",
    "chrome_style",
    "close_style",
    "image_style",
    "resize_style",
    "status_style",
    "text_style",
    "title_style",
]
