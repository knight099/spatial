"""Stage 6B Task 7: that what the shell draws is something a browser will actually paint.

This file exists because of a defect it now prevents. Every style the shell emitted was
`{"role": "shell-body"}` — a key that is not a CSS property. `Renderer.tsx` hands an element's
style to `node.style.setProperty`, and the CSSOM drops an unknown property in silence, so all
eighty-odd server-side assertions about the shell passed while the desk would have drawn six
transparent divs. The lesson is the repository's own: *the value you would see if nothing were
measured lay inside the passing range.*

So each assertion here is about a property a browser honours, and the two that matter most are
checked against something outside this package: legibility against guidance's WCAG helper, and
geometry against the renderer's own rule that a style may never move an element.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from core.guidance.theme import MIN_CONTRAST_RATIO, contrast_ratio
from core.shell.layout import SHELL_ID_PREFIX, layout, resolve_layout
from core.shell.models import PanelKind, Workspace
from core.shell.paint import (
    BODY_FILL,
    EDGE_COLOUR,
    EDGE_WIDTH_MM,
    FOCUS_COLOUR,
    FOCUS_WIDTH_MM,
    ROLE_PROPERTY,
    TEXT_COLOUR,
    body_style,
    text_style,
    title_style,
)
from core.shell.providers import default_providers, translate_content
from core.shell.workspace import WorkspaceManager
from core.surface.scene import Scene, SceneElement
from tests.test_stage6b_controller import NOW, desk

REPO = Path(__file__).resolve().parent.parent

#: The scene `apps/spatial-web/tests/shell.spec.ts` renders. Committed rather than generated at
#: test time because Playwright cannot run Python — and asserted below, so it cannot drift.
FIXTURE = REPO / "apps" / "spatial-web" / "tests" / "data" / "shell-scene.json"

#: The properties `Renderer.tsx` refuses to take from a server style, because the server already
#: expressed them as millimetres and a style that could restate them could move an element.
GEOMETRY_PROPERTIES = ("position", "left", "top", "width", "height")

#: The properties that would *grow* an element instead of moving it. The surface stylesheet sets
#: no `box-sizing`, so a border or a padding is added outside the millimetres the placement
#: agreed to — `padding-left: 3px` really did render a note line 163 px wide inside a 160 mm
#: panel, and `apps/spatial-web/tests/shell.spec.ts` caught it by measuring `offsetWidth`.
BOX_GROWING_PREFIXES = ("border-width", "border-style", "border-color", "padding", "margin")

#: A CSS declaration name: a custom property, or a plain identifier. `size_bytes` and `role` are
#: neither, which is exactly what this pattern is here to reject.
CSS_PROPERTY = re.compile(r"^(--[a-z][a-z0-9-]*|[a-z][a-z0-9-]*)$")


def drawn() -> tuple[SceneElement, ...]:
    """One focused note panel, laid out on a desk, as the projector would receive it."""
    panels = WorkspaceManager(Workspace(id="desk", name="Desk"))
    panels.open(PanelKind.note, "Torque spec", preferred_origin_mm=(200.0, 150.0))
    scene, _ = layout(panels.workspace, desk())
    return scene.elements


def shell_scene_with_content() -> Scene:
    """The same panel with its note rendered into it, laid out where the placement put it."""
    panels = WorkspaceManager(Workspace(id="desk", name="Desk"))
    _, panel_id = panels.open(
        PanelKind.note,
        "Torque spec",
        preferred_origin_mm=(200.0, 150.0),
        config={"text": "38 Nm\nthen 42 Nm"},
    )
    state = desk()
    placements = {
        placement.panel_id: placement for placement in resolve_layout(panels.workspace, state)
    }
    bounds = placements[panel_id].bounds_mm
    assert bounds is not None
    piece = default_providers().render(panels.workspace.panels[0], NOW)
    scene, _ = layout(
        panels.workspace, state, content={panel_id: translate_content(piece, bounds)}
    )
    return scene


def test_every_style_key_the_shell_emits_is_a_property_a_browser_honours() -> None:
    """The defect this file was written for: a style with no CSS in it draws nothing."""
    elements = drawn()
    assert len(elements) == 5, [element.id for element in elements]

    for element in elements:
        assert element.style, element.id
        for key in element.style:
            assert CSS_PROPERTY.match(key) is not None, f"{element.id}: {key}"
            assert key not in GEOMETRY_PROPERTIES, f"{element.id}: {key}"
        # And each one carries at least one property that puts light on the desk, not only the
        # `--shell-role` marker: a role alone is the invisible panel all over again.
        painting = set(element.style) - {ROLE_PROPERTY, "--shell-focused", "--shell-pinned"}
        assert painting & {"background", "color", "box-shadow"}, f"{element.id}: {element.style}"


def test_every_part_of_a_panel_says_which_part_it_is() -> None:
    roles = {
        element.id.removeprefix(SHELL_ID_PREFIX).split("-")[0]: element.style[ROLE_PROPERTY]
        for element in drawn()
    }
    assert roles == {
        "panel": "shell-body",
        "chrome": "shell-chrome",
        "title": "shell-title",
        "close": "shell-close",
        "resize": "shell-resize",
    }


def test_focus_is_two_channels_and_not_a_hue_alone() -> None:
    """A lit bench washes colour out, so focus is a colour *and* a width — as a part state is."""
    focused = body_style(focused=True, pinned=False)
    unfocused = body_style(focused=False, pinned=False)

    assert focused["box-shadow"] != unfocused["box-shadow"]
    assert FOCUS_COLOUR in focused["box-shadow"]
    assert EDGE_COLOUR in unfocused["box-shadow"]
    assert f"{FOCUS_WIDTH_MM}px" in focused["box-shadow"]
    assert f"{EDGE_WIDTH_MM}px" in unfocused["box-shadow"]
    assert FOCUS_WIDTH_MM > EDGE_WIDTH_MM
    assert focused["--shell-focused"] == "1"
    assert unfocused["--shell-focused"] == "0"


def test_a_pinned_panel_is_marked_without_hiding_whether_it_has_focus() -> None:
    pinned = body_style(focused=True, pinned=True)

    assert pinned["--shell-pinned"] == "1"
    # The focus outline survives: two facts, two shadows, read at once.
    assert FOCUS_COLOUR in pinned["box-shadow"]
    # Counted by shadow, not by comma: every `rgb(...)` value contains commas of its own.
    assert pinned["box-shadow"].count("0 0 0") == 2
    assert body_style(focused=True, pinned=False)["box-shadow"].count("0 0 0") == 1


def test_no_style_the_shell_emits_can_change_an_elements_size() -> None:
    """A border or a padding is added outside the millimetres the server placed; an inset is not.

    Asserted against the surface stylesheet rather than assumed: the day `surface.html` sets
    `box-sizing: border-box` this becomes a free choice, and until then it is not one.
    """
    for style in (body_style(focused=True, pinned=True), body_style(focused=False, pinned=False)):
        assert style["box-shadow"].startswith("inset ")
    for element in drawn():
        for key in element.style:
            assert not key.startswith(BOX_GROWING_PREFIXES), f"{element.id}: {key}"
            # `border-radius` rounds a corner and grows nothing; a bare `border` sets a width.
            assert key != "border", element.id
    # And the indent that replaced the padding is still there, so the title is not flush.
    assert title_style()["text-indent"] == "3px"
    surface = (REPO / "apps" / "spatial-web" / "surface.html").read_text(encoding="utf-8")
    assert "box-sizing" not in surface


def test_the_shells_own_text_clears_the_contrast_a_projected_station_needs() -> None:
    """Checked with guidance's WCAG helper, from a test — the package itself imports no guidance."""
    text = (255, 255, 255)
    background = (12, 12, 12)
    assert TEXT_COLOUR == f"rgb({text[0]}, {text[1]}, {text[2]})"
    assert BODY_FILL.startswith(f"rgba({background[0]}, {background[1]}, {background[2]}, ")

    ratio = contrast_ratio(text, background)
    assert ratio >= MIN_CONTRAST_RATIO
    assert 19.0 < ratio < 20.0, ratio


def test_the_browsers_fixture_is_the_scene_this_server_would_send() -> None:
    """The Playwright spec renders a committed snapshot; this is what keeps it honest.

    `apps/spatial-web/tests/data/shell-scene.json` is a real `layout` result, so a browser test
    that asserts a panel's geometry in pixels is asserting *this* server's millimetres. Without
    this the fixture would drift into a scene nothing produces, and `shell.spec.ts` would go on
    passing about a desk that no longer exists. Regenerate with `WRITE=1`:

        WRITE=1 python3 -m pytest -q tests/test_stage6b_paint.py -k fixture
    """
    scene = shell_scene_with_content()
    expected = json.dumps(json.loads(scene.model_dump_json()), indent=2, sort_keys=True) + "\n"
    if os.environ.get("WRITE") == "1":  # pragma: no cover - the regeneration path
        FIXTURE.write_text(expected, encoding="utf-8")
    assert FIXTURE.read_text(encoding="utf-8") == expected
    # And the fixture is worth rendering: the panel, its four chrome parts, and two lines of note.
    assert len(scene.elements) == 7
    assert [element.kind for element in scene.elements].count("text") == 3


def test_a_line_of_provider_text_is_readable_and_does_not_wrap_out_of_its_panel() -> None:
    style = text_style("shell-note")

    assert style[ROLE_PROPERTY] == "shell-note"
    assert style["color"] == TEXT_COLOUR
    assert style["font-size"].endswith("px")
    assert 5.0 <= float(style["font-size"].removesuffix("px")) <= 10.0
    # A wrapped line would grow past the height `layout` gave it and overlap the next one.
    assert style["white-space"] == "nowrap"
    assert style["overflow"] == "hidden"
