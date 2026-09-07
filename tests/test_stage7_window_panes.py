"""Plan 07: one host *window* on the desk, not one whole display.

Ten things must be true, and each is bounded from both sides so that a build with the join deleted
fails rather than reads as coverage:

1. A window with no origin is refused, and the refusal is named.
2. Two displays refuse every window, and one display refuses none of them.
3. A window hanging off its display is refused, not clipped.
4. Every drop is counted, and the counts and the targets come from one look at the host.
5. A window source's title is the application's words; a display source has none.
6. A pane over a window carries the window's own handle; a pane over a display carries no handle.
7. A window that moved keeps its pane, and its pixels follow it.
8. A window that was resized loses its pane, and the desk says which window it was.
9. A window that closed loses its pane.
10. `window_targets` is pure: no host adapter, no `mss`, no permission.

`core.cast.window` is excluded from the industrial artefact along with the rest of `core.cast`, so
this file is in `tests/test_stage6a_import_graph.py::PRUNED`.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from core.cast.controller import CastController
from core.cast.pane import CastPane
from core.cast.source import CAST_EXTRA, CaptureSource, CaptureUnavailable, FakeCaptureSource
from core.cast.store import PaneImageStore
from core.cast.window import (
    WINDOW_SOURCE_PREFIX,
    HostLocator,
    UncastableReason,
    WindowBackedSource,
    WindowTarget,
    window_targets,
)
from core.computer.apps import FakeWindows, WindowHost
from core.computer.models import WindowInfo, screen_text
from core.do.untrusted import UntrustedSource, UntrustedText
from core.editions.manifest import INDUSTRIAL
from core.surface.scene import RectMM
from core.surface.store import SceneStore

REPO = Path(__file__).resolve().parents[1]

#: One 1920x1080 display at the origin, which is the only shape that lets a window be cast.
ONE_DISPLAY = ((0, 0, 1920, 1080),)


def window(
    handle: str,
    *,
    title: str = "Editor",
    origin: tuple[int, int] | None = (100, 80),
    size: tuple[int, int] = (800, 600),
) -> WindowInfo:
    return WindowInfo(
        handle=handle,
        title=screen_text(title),
        width_px=size[0],
        height_px=size[1],
        origin_px=origin,
    )


class NoGeometry:
    """A `WindowGeometry` that will not say. The state of every station in this repository."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def window_origin_px(self, window_id: str) -> tuple[int, int] | None:
        self.asked.append(window_id)
        return None


class Geometry:
    """A `WindowGeometry` that answers, so the `no_origin` refusal is not the only path tested."""

    def __init__(self, origins: dict[str, tuple[int, int]]) -> None:
        self._origins = origins

    def window_origin_px(self, window_id: str) -> tuple[int, int] | None:
        return self._origins.get(window_id)


class MovingHost:
    """A `WindowHost` whose one window can be moved, resized or closed by the test."""

    def __init__(self, initial: WindowInfo) -> None:
        self._window: WindowInfo | None = initial
        self.reads = 0

    def move_to(self, origin: tuple[int, int]) -> None:
        assert self._window is not None
        self._window = self._window.model_copy(update={"origin_px": origin})

    def resize(self, size: tuple[int, int]) -> None:
        assert self._window is not None
        self._window = self._window.model_copy(
            update={"width_px": size[0], "height_px": size[1]}
        )

    def vanish(self) -> None:
        self._window = None

    def windows(self) -> tuple[WindowInfo, ...]:
        self.reads += 1
        return () if self._window is None else (self._window,)

    def focus(self, window_id: str) -> bool:
        return False

    def close(self, window_id: str) -> bool:
        return False


class RegionRecorder:
    """A `CaptureSource` + `WindowBackedSource` over a locator, with no `mss` behind it.

    Stands in for `providers.capture.window.WindowRegionSource`, whose only extra behaviour is the
    `mss` call: the two share the vanish rules, and those are what this file is about. The frame it
    returns encodes the region it was asked for, so "the pixels followed the window" is a
    measurement rather than an assumption.
    """

    def __init__(self, target: WindowTarget, locator: HostLocator) -> None:
        self._id = target.source_id
        self._handle = target.window_handle
        self._title = target.title
        self._size_px = target.size_px
        self._locator = locator
        self.regions: list[tuple[int, int, int, int]] = []
        self.vanished = 0

    @property
    def id(self) -> str:
        return self._id

    @property
    def window_handle(self) -> str:
        return self._handle

    @property
    def title(self) -> UntrustedText | None:
        return self._title

    @property
    def size_px(self) -> tuple[int, int]:
        return self._size_px

    def grab(self) -> NDArray[np.uint8] | None:
        located = self._locator.locate(self._handle)
        if located is None or located.size_px != self._size_px:
            self.vanished += 1
            return None
        self.regions.append(located.region_px)
        width, height = self._size_px
        # The left edge in the pixels, so a moved window's frame differs from an unmoved one's.
        return np.full((height, width, 3), located.region_px[0] % 251, dtype=np.uint8)


def bounds() -> RectMM:
    return RectMM(x_mm=100.0, y_mm=50.0, w_mm=200.0, h_mm=150.0)


def build(
    sources: list[CaptureSource],
) -> tuple[CastController, PaneImageStore, SceneStore]:
    store = PaneImageStore(max_panes=4)
    scene = SceneStore()
    return CastController(sources, store, scene, None), store, scene


# --- 1. No origin is a named refusal -------------------------------------------------------


def test_a_window_with_no_origin_cannot_be_cast_and_the_geometry_is_asked() -> None:
    """`(0, 0)` is the answer this refuses to invent, and the tree is consulted before refusing."""
    geometry = NoGeometry()
    targets, dropped = window_targets(
        (window("w1", origin=None), window("w2", origin=None)),
        geometry,
        displays=ONE_DISPLAY,
    )
    assert targets == ()
    assert dropped == {UncastableReason.no_origin: 2}
    # The tree really was asked, by handle, so the refusal is "nobody would say" rather than
    # "nobody was asked".
    assert geometry.asked == ["w1", "w2"]

    # Paired positive over the same call: a geometry that answers produces a target, so the
    # refusal above is about a missing origin and not about a walk that reads nothing.
    placed, none_dropped = window_targets(
        (window("w1", origin=None),), Geometry({"w1": (40, 30)}), displays=ONE_DISPLAY
    )
    assert none_dropped == {}
    assert len(placed) == 1
    assert placed[0].region_px == (40, 30, 800, 600)


def test_no_geometry_at_all_is_the_same_refusal_and_not_a_crash() -> None:
    targets, dropped = window_targets((window("w1", origin=None),), None, displays=ONE_DISPLAY)
    assert targets == ()
    assert dropped == {UncastableReason.no_origin: 1}


# --- 2. Two displays refuse every window ---------------------------------------------------


def test_two_displays_refuse_every_window_and_one_display_refuses_none() -> None:
    """`origin_px` is its display's own pixels and does not say which display."""
    windows = (window("w1"), window("w2"), window("w3"))
    targets, dropped = window_targets(
        windows, None, displays=((0, 0, 1920, 1080), (1920, 0, 1920, 1080))
    )
    assert targets == ()
    assert dropped == {UncastableReason.ambiguous_display: 3}

    # One display: the same three windows, none dropped. Bounded both sides, so the refusal above
    # is about the display count and not about these windows.
    ok, nothing = window_targets(windows, None, displays=ONE_DISPLAY)
    assert len(ok) == 3
    assert nothing == {}

    # And no display at all is a third, different reason.
    none_at_all, no_display = window_targets(windows, None, displays=())
    assert none_at_all == ()
    assert no_display == {UncastableReason.no_display: 3}
    assert len(set(UncastableReason)) == 4


def test_a_display_that_is_not_at_the_origin_offsets_the_window() -> None:
    """A single display whose corner is not `(0, 0)`: the offset is added, not assumed away."""
    targets, dropped = window_targets(
        (window("w1", origin=(10, 20)),), None, displays=((1920, 100, 1920, 1080),)
    )
    assert dropped == {}
    assert targets[0].region_px == (1930, 120, 800, 600)
    assert targets[0].display == 1


# --- 3. A window hanging off its display is refused, not clipped ---------------------------


def test_a_window_partly_off_its_display_is_refused_rather_than_clipped() -> None:
    """Half a window is not the window: the pane's scale would be the whole window's."""
    targets, dropped = window_targets(
        (
            window("right", origin=(1600, 100)),  # 1600 + 800 > 1920
            window("bottom", origin=(100, 900)),  # 900 + 600 > 1080
            window("fits", origin=(100, 100)),
        ),
        None,
        displays=ONE_DISPLAY,
    )
    assert dropped == {UncastableReason.offscreen: 2}
    # Exactly the one that fits, and it was not clipped to make it fit.
    assert [target.window_handle for target in targets] == ["fits"]
    assert targets[0].region_px == (100, 100, 800, 600)


def test_a_window_flush_against_the_far_edge_still_fits() -> None:
    """The boundary is inclusive: 1120 + 800 == 1920 is inside, so the check is not off by one."""
    targets, dropped = window_targets(
        (window("flush", origin=(1120, 480)),), None, displays=ONE_DISPLAY
    )
    assert dropped == {}
    assert targets[0].region_px == (1120, 480, 800, 600)


# --- 4. One look at the host, and the counts are part of the answer ------------------------


def test_a_locator_reads_the_host_once_per_resolve_and_reports_both_halves() -> None:
    """Two lists of a machine somebody is using can disagree, so `resolve` takes one."""
    host = FakeWindows(window("good"), window("bad", origin=None))
    locator = HostLocator(host, None, displays=ONE_DISPLAY)
    targets, dropped = locator.resolve()
    assert [target.window_handle for target in targets] == ["good"]
    assert dropped == {UncastableReason.no_origin: 1}

    # A miss is counted, and a hit is not: the counter measures refusals rather than calls.
    assert locator.misses == 0
    assert locator.locate("good") is not None
    assert locator.misses == 0
    assert locator.locate("bad") is None
    assert locator.locate("never-existed") is None
    assert locator.misses == 2


def test_a_locator_is_not_cached_so_a_moved_window_is_seen() -> None:
    host = MovingHost(window("w1", origin=(100, 80)))
    locator = HostLocator(host, None, displays=ONE_DISPLAY)
    first = locator.locate("w1")
    host.move_to((300, 200))
    second = locator.locate("w1")
    assert first is not None and second is not None
    assert first.region_px == (100, 80, 800, 600)
    assert second.region_px == (300, 200, 800, 600)
    # More than one read, which is what "nothing is cached" means, and bounded above so a locator
    # asking the host in a loop would fail too.
    assert 2 <= host.reads <= 4


# --- 5. Titles: the application's words, or none -------------------------------------------


def test_a_window_source_carries_the_applications_words_and_a_display_source_carries_none() -> None:
    """`f"Display 1"` is the desk's own words, so a display source has no title at all."""
    targets, _dropped = window_targets((window("w1", title="Orders — Safari"),), None, displays=ONE_DISPLAY)
    title = targets[0].title
    assert title is not None
    assert title.source is UntrustedSource.host_screen
    assert title.as_display_text() == "Orders — Safari"
    # A title is never interpolated: `str()` on an `UntrustedText` raises, which is the guard.
    with pytest.raises(TypeError):
        str(title)  # type: ignore[call-overload]  # asserting the runtime guard

    display_source = FakeCaptureSource([np.zeros((4, 4, 3), dtype=np.uint8)], source_id="display-1")
    assert display_source.title is None
    assert targets[0].source_id == f"{WINDOW_SOURCE_PREFIX}w1"
    assert not display_source.id.startswith(WINDOW_SOURCE_PREFIX)


# --- 6. A pane over a window names the window ----------------------------------------------


async def test_a_pane_over_a_window_carries_its_handle_and_one_over_a_display_does_not() -> None:
    host = FakeWindows(window("w1", title="Notes"))
    locator = HostLocator(host, None, displays=ONE_DISPLAY)
    source = RegionRecorder(locator.targets()[0], locator)
    display = FakeCaptureSource([np.zeros((600, 800, 3), dtype=np.uint8)], source_id="display-1")

    controller, _store, _scene = build([source, display])
    over_window = await controller.open(source.id, bounds())
    over_display = await controller.open(display.id, bounds())

    assert isinstance(source, WindowBackedSource)
    assert not isinstance(display, WindowBackedSource)
    assert over_window.window_handle == "w1"
    assert over_window.label == "Notes"
    # The display pane names no window, and its label falls back to the source id rather than to
    # an empty caption.
    assert over_display.window_handle == ""
    assert over_display.label == "display-1"

    # The handle is never published: the scene element carries no window id anywhere in it.
    element = next(e for e in _scene.scene.elements if e.id.endswith(over_window.id))
    assert "w1" not in repr(element.style)
    assert element.content == "Notes"


def test_the_handle_never_reaches_a_scene_element_by_default() -> None:
    """A `CastPane` with no window behind it holds an empty handle, not a placeholder."""
    pane = CastPane(
        id="p1", source_id="display-1", bounds_mm=bounds(), source_size_px=(800, 600)
    )
    assert pane.window_handle == ""
    assert pane.label == "display-1"


# --- 7, 8, 9. Moved keeps the pane; resized and closed lose it -----------------------------


async def test_a_moved_window_keeps_its_pane_and_its_pixels_follow() -> None:
    host = MovingHost(window("w1", origin=(100, 80)))
    locator = HostLocator(host, None, displays=ONE_DISPLAY)
    source = RegionRecorder(locator.targets()[0], locator)
    controller, _store, _scene = build([source])
    pane = await controller.open(source.id, bounds())
    assert source.regions == [(100, 80, 800, 600)]

    host.move_to((500, 300))
    await controller.refresh(1.0)
    assert source.regions[-1] == (500, 300, 800, 600)
    # The pane is still there, still the same pane, and nothing was said about a window closing.
    assert [open_pane.id for open_pane in controller.panes] == [pane.id]
    assert controller.notices == ()
    assert source.vanished == 0


async def test_a_resized_window_loses_its_pane_and_the_desk_names_it() -> None:
    """`CastPane.source_size_px` is frozen, so a resized window's pane maps every touch wrong."""
    host = MovingHost(window("w1", title="Notes", origin=(100, 80)))
    locator = HostLocator(host, None, displays=ONE_DISPLAY)
    source = RegionRecorder(locator.targets()[0], locator)
    controller, store, scene = build([source])
    pane = await controller.open(source.id, bounds())
    assert pane.content_hash is not None

    host.resize((640, 480))
    await controller.refresh(1.0)
    assert controller.panes == ()
    assert source.vanished == 1
    assert len(controller.notices) == 1
    assert "Notes" in controller.notices[0]
    # The bytes went with it, and so did the element: a still picture of a window at the wrong
    # scale is the outcome this exists to prevent.
    with pytest.raises(KeyError):
        store.get(pane.content_hash)
    assert scene.scene.elements == ()


async def test_a_closed_window_loses_its_pane() -> None:
    host = MovingHost(window("w1", title="Terminal", origin=(100, 80)))
    locator = HostLocator(host, None, displays=ONE_DISPLAY)
    source = RegionRecorder(locator.targets()[0], locator)
    controller, _store, _scene = build([source])
    await controller.open(source.id, bounds())
    assert len(controller.panes) == 1

    host.vanish()
    await controller.refresh(1.0)
    assert controller.panes == ()
    assert "Terminal" in controller.notices[0]
    assert locator.misses == 1


def test_the_real_window_source_says_gone_before_it_ever_touches_the_backend() -> None:
    """The two refusals in `WindowRegionSource.grab`, reached before `_grab_region`.

    This machine has no `mss`, so a grab that got as far as the backend would raise
    `CaptureUnavailable` — which is what makes these assertions about the vanish rules rather than
    about a mocked capture. `RegionRecorder` above stands in for this class where a real frame is
    needed; here the class itself is the thing under test.
    """
    from providers.capture.window import WindowRegionSource, capture_backend_available

    assert capture_backend_available() is False

    host = MovingHost(window("w1", origin=(100, 80)))
    locator = HostLocator(host, None, displays=ONE_DISPLAY)
    source = WindowRegionSource(locator.targets()[0], locator)
    assert source.window_handle == "w1"
    assert isinstance(source, WindowBackedSource)
    assert source.size_px == (800, 600)

    host.resize((640, 480))
    assert source.grab() is None
    host.vanish()
    assert source.grab() is None
    assert source.vanished == 2
    assert source.grabs == 0

    # Paired positive: a window that is still there and still that size gets as far as the
    # backend, which on this machine refuses by name — so the two `None`s above are the vanish
    # rules and not a source that can never grab anything.
    alive = MovingHost(window("w2", origin=(0, 0)))
    alive_locator = HostLocator(alive, None, displays=ONE_DISPLAY)
    reaching = WindowRegionSource(alive_locator.targets()[0], alive_locator)
    with pytest.raises(CaptureUnavailable) as refusal:
        reaching.grab()
    assert CAST_EXTRA in str(refusal.value)
    assert reaching.vanished == 0


def test_a_display_source_reports_no_title_and_refuses_an_impossible_region() -> None:
    """A display's name is the desk's own, and mss's display 0 is not a display."""
    from providers.capture.window import WindowCaptureSource

    display = WindowCaptureSource(source_id="display-1", region=(0, 0, 1920, 1080), display=1)
    assert display.title is None
    assert display.size_px == (1920, 1080)
    assert not isinstance(display, WindowBackedSource)
    assert display.grabs == 0 and display.failures == 0

    with pytest.raises(ValueError, match="0x0"):
        WindowCaptureSource(source_id="display-1", region=(0, 0, 0, 0), display=1)
    with pytest.raises(ValueError, match="union"):
        WindowCaptureSource(source_id="display-0", region=(0, 0, 800, 600), display=0)


# --- 10. Purity, and the edition boundary --------------------------------------------------


def test_core_cast_window_reaches_no_platform_and_no_provider() -> None:
    """Read with `ast`: the whole decision is testable with no permission and no display."""
    source_text = (REPO / "core" / "cast" / "window.py").read_text(encoding="utf-8")
    tree = ast.parse(source_text)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    for name in imported:
        assert name.split(".")[0] not in {"ai", "apps", "devices", "mss", "providers", "transport"}
    # Paired positive over the same walk: it really does read `core.computer`, which is the join
    # this module exists to be — so the assertion above is a boundary and not an empty parse.
    assert "core.computer.apps" in imported
    assert "core.computer.models" in imported
    # And no I/O of its own: no `open`, no `time`, no clock.
    calls = {
        node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "open" not in calls


def test_the_industrial_artefact_contains_neither_half_of_the_join() -> None:
    """The boundary is the file's absence, and both files are excluded already."""
    assert INDUSTRIAL.excludes("core.cast.window")
    assert INDUSTRIAL.excludes("core.computer.apps")
    assert INDUSTRIAL.excludes("providers.capture.window")
    # Paired positive: something this artefact *does* ship, so `excludes` is not answering true
    # to everything.
    assert not INDUSTRIAL.excludes("core.verify.service")


def test_the_window_host_protocol_is_satisfied_by_the_fake_the_suite_uses() -> None:
    """A runtime check, so `HostLocator`'s parameter type is not merely an annotation."""
    host: WindowHost = FakeWindows(window("w1"))
    assert len(host.windows()) == 1
