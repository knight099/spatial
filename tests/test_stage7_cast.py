"""Stage 7 Task 5: a host window on the desk, and the ten things that must be true of it.

Every assertion here is bounded from both sides, and the initial value of every counter is
impossible. The three that would silently pass if nothing were measured are called out where they
are: the grab counter (0 is what an unwired throttle reports), the payload size (0 bytes is what a
scene with no cast element in it reports) and the round-trip pixel error (0 is what comparing a
value with itself reports, so the pixel is fetched back from a *different* object).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from numpy.typing import NDArray

from core.cast.controller import MAX_FPS, CastController, UnknownSource, pane_at
from core.cast.pane import (
    CAST_ID_PREFIX,
    CAST_URL_PREFIX,
    MAX_PANES,
    CastPane,
    PointOutsidePane,
    TooManyPanes,
    cast_image_url,
)
from core.cast.source import CAST_EXTRA, CaptureUnavailable, FakeCaptureSource
from core.cast.store import MAX_FRAME_BYTES, RETAINED_PER_PANE, PaneImageStore, downscale, encode
from core.do.untrusted import UntrustedSource, UntrustedText
from core.editions.manifest import INDUSTRIAL, WORKSHOP
from core.surface.scene import RectMM
from core.surface.store import SceneStore


def frame(width: int, height: int, value: int) -> NDArray[np.uint8]:
    """A solid frame. Solid so two frames differ only when `value` does."""
    return np.full((height, width, 3), value, dtype=np.uint8)


def noisy(width: int, height: int, seed: int) -> NDArray[np.uint8]:
    """A frame that does not compress away, so a byte budget is a real budget."""
    generator = np.random.default_rng(seed)
    return generator.integers(0, 256, size=(height, width, 3), dtype=np.uint8)


def bounds(x: float = 100.0, y: float = 50.0, w: float = 200.0, h: float = 120.0) -> RectMM:
    return RectMM(x_mm=x, y_mm=y, w_mm=w, h_mm=h)


def build(
    sources: list[FakeCaptureSource], *, max_fps: float = MAX_FPS, max_panes: int = MAX_PANES
) -> tuple[CastController, PaneImageStore, SceneStore]:
    store = PaneImageStore(max_panes=max_panes)
    scene = SceneStore()
    controller = CastController(
        sources, store, scene, None, max_fps=max_fps, max_panes=max_panes
    )
    return controller, store, scene


# --- 1. No frame bytes over the WebSocket, and no payload over 4 KB ------------------------


async def test_a_pane_puts_a_hash_on_the_wire_and_never_a_frame() -> None:
    """The scene carries a URL built from a hash. The bytes stay behind the image route."""
    source = FakeCaptureSource([noisy(640, 480, seed=1)], title="Mail")
    controller, store, scene = build([source])
    pane = await controller.open(source.id, bounds())

    payload = json.dumps(scene.scene.model_dump(mode="json"))
    assert len(payload) > 200, "an empty scene would pass a size ceiling by holding nothing"
    assert len(payload) < 4096
    # The frame really is big, so the ceiling above is about the wire and not about the frame.
    assert pane.content_hash is not None
    assert len(store.get(pane.content_hash)) > 20_000

    element = scene.scene.elements[0]
    assert element.id == f"{CAST_ID_PREFIX}{pane.id}"
    assert element.kind == "image"
    assert element.style["content-hash"] == pane.content_hash
    assert element.style["background-image"] == f"url({cast_image_url(pane.content_hash)})"
    # Nothing that looks like encoded bytes reached the payload. PNGs start `\x89PNG`, and any
    # base64 of one starts `iVBOR`; both are checked because either encoding would be a leak.
    assert "iVBOR" not in payload
    assert "data:image" not in payload
    assert "PNG" not in payload


# --- 2. An identical frame produces no scene update ---------------------------------------


async def test_a_static_window_costs_one_scene_version_and_no_more() -> None:
    """A window nobody is typing in re-hashes to what the element already says."""
    source = FakeCaptureSource([frame(320, 240, 70)], title="Notes")
    controller, _store, scene = build([source])
    await controller.open(source.id, bounds())
    after_open = scene.version
    assert after_open == 1

    for tick in range(1, 11):
        await controller.refresh(tick * 1.0)
    assert scene.version == after_open, "a static pane must not version the scene per grab"
    # Paired positive over the same path: a window whose pixels changed *does* version it.
    changing = FakeCaptureSource([frame(320, 240, 70), frame(320, 240, 200)], title="Editor")
    controller2, _s2, scene2 = build([changing])
    await controller2.open(changing.id, bounds())
    assert scene2.version == 1
    await controller2.refresh(1.0)
    assert scene2.version == 2


# --- 3. No more than ten grabs a simulated second -----------------------------------------


async def test_a_pane_is_grabbed_no_more_than_ten_times_a_simulated_second() -> None:
    """Thirty `refresh` calls across one second, at a camera's rate, cost ten captures."""
    source = FakeCaptureSource([frame(320, 240, 40)], title="Terminal")
    controller, _store, _scene = build([source], max_fps=10.0)
    await controller.open(source.id, bounds())
    opening_grabs = source.grabs
    assert opening_grabs == 1, "a pane must not be blank between opening and its first refresh"

    for step in range(1, 31):
        await controller.refresh(step / 30.0)
    within_the_second = source.grabs - opening_grabs
    # Bounded both sides: an unwired throttle grabs 30, and a broken one that never fires grabs
    # 0. Ten intervals of 0.1 s fall between the camera's 1/30 s ticks, so the tenth may land
    # just past the second — hence 8..10 rather than exactly 10, and never anywhere near 30.
    assert 8 <= within_the_second <= 10
    assert MAX_FPS == 10.0


async def test_a_generous_fps_grabs_every_time_it_is_asked() -> None:
    """The paired positive: the cap is a cap, not a fixed schedule.

    A cap far above the call rate, so no grab can be lost to the boundary: 31 calls, 31 grabs.
    """
    source = FakeCaptureSource([frame(320, 240, 40)])
    controller, _store, _scene = build([source], max_fps=1000.0)
    await controller.open(source.id, bounds())
    for step in range(1, 31):
        await controller.refresh(step / 30.0)
    assert source.grabs == 31


# --- 4. A fifth pane is refused -----------------------------------------------------------


async def test_a_fifth_pane_is_refused_and_the_first_four_stay() -> None:
    sources = [FakeCaptureSource([frame(160, 120, index)], source_id=f"w{index}") for index in range(5)]
    controller, _store, scene = build(sources)
    for index in range(4):
        await controller.open(f"w{index}", bounds(x=10.0 + index * 5.0))
    assert len(controller.panes) == 4
    with pytest.raises(TooManyPanes) as refusal:
        await controller.open("w4", bounds(x=400.0))
    assert "4" in str(refusal.value)
    assert len(controller.panes) == 4, "a refusal must not close somebody's pane to make room"
    assert len([e for e in scene.scene.elements if e.id.startswith(CAST_ID_PREFIX)]) == 4
    assert MAX_PANES == 4


async def test_an_unregistered_source_is_a_named_refusal() -> None:
    controller, _store, _scene = build([FakeCaptureSource([frame(160, 120, 1)])])
    with pytest.raises(UnknownSource) as refusal:
        await controller.open("no-such-window", bounds())
    assert "no-such-window" in str(refusal.value)
    assert controller.panes == ()


# --- 5. A touch maps back within 2 px, and the round trip is exact -------------------------


def test_a_touch_maps_to_a_source_pixel_within_two_pixels() -> None:
    """A 1920x1080 window in a 300 mm pane: the centre of the desk rect is the centre pixel."""
    pane = CastPane(
        id="p1",
        source_id="w1",
        title=UntrustedText(value="Editor", source=UntrustedSource.host_screen),
        bounds_mm=RectMM(x_mm=100.0, y_mm=50.0, w_mm=300.0, h_mm=168.75),
        source_size_px=(1920, 1080),
    )
    centre_mm = (100.0 + 150.0, 50.0 + 168.75 / 2.0)
    x_px, y_px = pane.desk_to_source(centre_mm)
    assert abs(x_px - 960) <= 2
    assert abs(y_px - 540) <= 2
    # Bounded the other way too: the mapping is not a constant. A point a quarter across the
    # pane is a quarter across the window, which is nowhere near the centre.
    quarter = pane.desk_to_source((100.0 + 75.0, 50.0 + 168.75 / 4.0))
    assert abs(quarter[0] - 480) <= 2
    assert quarter[0] < x_px - 400


def test_the_pixel_round_trip_is_exact_at_every_boundary() -> None:
    """`desk_to_source(source_to_desk(p)) == p`, which is why `source_to_desk` returns a centre."""
    pane = CastPane(
        id="p1", source_id="w1", bounds_mm=bounds(w=200.0, h=112.5), source_size_px=(1920, 1080)
    )
    checked = 0
    for x_px in (0, 1, 479, 480, 959, 960, 1918, 1919):
        for y_px in (0, 1, 539, 540, 1078, 1079):
            # Fetched back through the *other* method, so this compares two computations rather
            # than a value with itself.
            round_tripped = pane.desk_to_source(pane.source_to_desk((x_px, y_px)))
            assert round_tripped == (x_px, y_px)
            checked += 1
    assert checked == 48


def test_a_point_past_the_edge_raises_rather_than_clamping() -> None:
    pane = CastPane(id="p1", source_id="w1", bounds_mm=bounds(), source_size_px=(800, 600))
    assert pane.contains((100.0, 50.0)) is True
    assert pane.contains((300.0, 170.0)) is True
    assert pane.contains((99.9, 50.0)) is False
    with pytest.raises(PointOutsidePane):
        pane.desk_to_source((99.9, 50.0))
    with pytest.raises(PointOutsidePane):
        pane.desk_to_source((300.1, 170.1))
    # The far corner is inside the window, and names the last pixel rather than one past it.
    assert pane.desk_to_source((300.0, 170.0)) == (799, 599)


def test_pane_at_prefers_the_most_recently_opened_of_two_overlapping_panes() -> None:
    first = CastPane(id="a", source_id="w1", bounds_mm=bounds(), source_size_px=(800, 600))
    second = CastPane(id="b", source_id="w2", bounds_mm=bounds(), source_size_px=(800, 600))
    assert pane_at((first, second), (150.0, 80.0)) is second
    assert pane_at((second, first), (150.0, 80.0)) is first
    assert pane_at((first, second), (10.0, 10.0)) is None


# --- 6. The mapping survives a move and a resize -------------------------------------------


async def test_moving_and_resizing_a_pane_moves_the_mapping_with_it() -> None:
    source = FakeCaptureSource([frame(800, 600, 90)], title="Editor")
    controller, _store, scene = build([source])
    pane = await controller.open(source.id, bounds(x=100.0, y=50.0, w=200.0, h=150.0))
    before = pane.desk_to_source((200.0, 125.0))
    assert before == (400, 300)

    moved = await controller.move(pane.id, RectMM(x_mm=300.0, y_mm=200.0, w_mm=400.0, h_mm=300.0))
    assert moved is not None
    # The same source pixel is now under a different desk point, and the old point is outside.
    assert moved.desk_to_source((500.0, 350.0)) == (400, 300)
    with pytest.raises(PointOutsidePane):
        moved.desk_to_source((200.0, 125.0))
    # The scale changed with the resize, and the round trip still holds at the new size.
    assert moved.scale == pytest.approx(0.5)
    assert pane.scale == pytest.approx(0.25)
    assert moved.desk_to_source(moved.source_to_desk((799, 599))) == (799, 599)
    element = next(e for e in scene.scene.elements if e.id.endswith(pane.id))
    assert element.bounds.x_mm == pytest.approx(300.0)
    assert element.bounds.w_mm == pytest.approx(400.0)


# --- 7. A vanished window closes its pane and says which one ------------------------------


async def test_a_closed_window_closes_its_pane_and_names_it() -> None:
    source = FakeCaptureSource([frame(320, 240, 60)], title="Spreadsheet")
    controller, store, scene = build([source])
    pane = await controller.open(source.id, bounds())
    assert pane.content_hash is not None
    assert store.has(pane.content_hash) is True
    assert len(scene.scene.elements) == 1

    source.vanish()
    await controller.refresh(1.0)
    assert controller.panes == ()
    assert [e for e in scene.scene.elements if e.id.startswith(CAST_ID_PREFIX)] == []
    assert store.has(pane.content_hash) is False, "a closed pane's screenshot must not linger"
    assert len(controller.notices) == 1
    assert "Spreadsheet" in controller.notices[0]
    assert "closed" in controller.notices[0]


# --- 8. A frame is downscaled to within 20 % of the projected pixel budget -----------------


def test_a_frame_is_stored_at_the_projected_size_and_never_enlarged() -> None:
    pane = CastPane(
        id="p1", source_id="w1", bounds_mm=bounds(w=300.0, h=168.75), source_size_px=(3840, 2160)
    )
    target = pane.projected_size_px
    assert target == (900, 506)
    stored = downscale(frame(3840, 2160, 120), target)
    height, width = stored.shape[:2]
    # Within 20 % of the budget along the width, and bounded below so a resize that returned the
    # original 3840 or a 1-pixel thumbnail both fail.
    assert 0.8 * target[0] <= width <= target[0]
    assert 0.8 * target[1] <= height <= target[1] + 1
    # A window smaller than the budget is not blown up.
    small = downscale(frame(200, 150, 30), target)
    assert small.shape[:2] == (150, 200)


def test_an_oversized_encode_is_refused_rather_than_put_on_the_wire() -> None:
    with pytest.raises(Exception) as refusal:
        encode(noisy(4000, 3000, seed=7))
    assert "byte" in str(refusal.value)
    assert MAX_FRAME_BYTES == 512 * 1024
    # Paired positive: a frame within the limit encodes and its hash addresses those bytes.
    content_hash, payload = encode(frame(320, 240, 55))
    assert len(payload) < MAX_FRAME_BYTES
    assert len(content_hash) == 64


def test_the_store_forgets_and_keeps_what_every_pane_is_showing() -> None:
    """Bounded, unlike `core.guidance.ContentStore`. The reason is in the module docstring."""
    store = PaneImageStore(max_panes=2, retained=RETAINED_PER_PANE)
    hashes = [store.put("p1", frame(64, 48, value), (64, 48)) for value in range(6)]
    assert len(set(hashes)) == 6, "six different frames must have six different addresses"
    assert store.has(hashes[-1]) is True
    assert store.has(hashes[0]) is False, "an old screenshot must not survive forever"
    assert store.hash_for("p1") == hashes[-1]
    # Every pane's *current* frame survives the bound, even at the cap.
    second = store.put("p2", frame(64, 48, 200), (64, 48))
    assert store.has(second) is True
    assert store.has(store.hash_for("p1") or "") is True
    with pytest.raises(TooManyPanes):
        store.put("p3", frame(64, 48, 9), (64, 48))


# --- 9. The image route needs a session ---------------------------------------------------


def test_the_image_route_requires_a_session_and_the_path_matches_the_url() -> None:
    """A pane frame is a photograph of somebody's screen; `routes/cast.py` says why it is gated."""
    from fastapi import FastAPI

    from apps.spatial_server.routes import cast as cast_route

    assert cast_route.IMAGE_ROUTE == f"{CAST_URL_PREFIX}{{content_hash}}"
    assert cast_image_url("abc").startswith(CAST_URL_PREFIX)
    assert cast_route.IMAGE_CACHE_CONTROL == "no-store", "a screenshot must not be cached for a year"

    app = FastAPI()
    app.include_router(cast_route.router)
    paths = {route.path for route in app.routes if hasattr(route, "path")}
    assert cast_route.IMAGE_ROUTE in paths
    assert "/api/cast/state" in paths
    # The three verbs that would act on the host are absent, as with guidance, shell and verify.
    methods = {
        (route.path, method)
        for route in app.routes
        if hasattr(route, "methods") and hasattr(route, "path")
        for method in route.methods
    }
    for verb in ("POST", "PATCH", "DELETE"):
        assert not [pair for pair in methods if pair[1] == verb], f"{verb} would act on the host"

    from apps.spatial_server.auth import require_session

    image = next(
        route for route in app.routes if getattr(route, "path", None) == cast_route.IMAGE_ROUTE
    )
    dependants = [
        dependency.call for dependency in image.dependant.dependencies  # type: ignore[attr-defined]
    ]
    # ^ `.dependant` is FastAPI's own attribute on an APIRoute; the ignore asserts it exists.
    assert require_session in dependants, "the image route must be signed-in only"


def test_the_state_route_reports_no_panes_on_a_desk_that_casts_nothing() -> None:
    from fastapi.testclient import TestClient

    from apps.spatial_server.main import create_app

    with TestClient(create_app()) as client:
        response = client.get("/api/cast/state")
        assert response.status_code == 200
        body = response.json()
        assert body["enabled"] is False
        assert body["panes"] == []
        assert body["notices"] == []
        assert isinstance(body["reason"], str)
        assert "cast_enabled" in body["reason"]
        # And the gated route refuses without a session rather than serving bytes.
        assert client.get("/api/cast/image/" + "0" * 64).status_code in (401, 503)


# --- 10. A missing capture extra is a named error, not a black frame ----------------------


def test_a_machine_with_no_capture_backend_says_which_extra_is_missing() -> None:
    from providers.capture.window import available_windows, capture_backend_available

    if capture_backend_available():
        pytest.fail(
            "mss is installed on this machine, so this assertion cannot exercise the refusal; "
            "the suite is meant to run without the cast extra"
        )
    with pytest.raises(CaptureUnavailable) as refusal:
        available_windows()
    assert CAST_EXTRA in str(refusal.value)
    assert "install" in str(refusal.value)


def test_the_runtime_records_the_reason_rather_than_raising_into_the_loop() -> None:
    from apps.spatial_server.cast_runtime import CastRuntime, refresh_cast
    from apps.spatial_server.main import create_app

    app = create_app()
    context = app.state.context
    assert isinstance(context.cast, CastRuntime)
    assert context.cast.ensure(context) is None
    assert context.cast.store is None
    assert context.cast.unavailable is not None
    assert "cast_enabled" in context.cast.unavailable

    import asyncio

    assert asyncio.get_event_loop_policy() is not None
    assert asyncio.run(refresh_cast(context)) is False


# --- The edition boundary ------------------------------------------------------------------


def test_core_cast_is_absent_from_the_industrial_edition_and_present_in_the_others() -> None:
    assert INDUSTRIAL.excludes("core.cast")
    assert INDUSTRIAL.excludes("core.cast.controller")
    assert not WORKSHOP.excludes("core.cast")
    assert not WORKSHOP.excludes("core.cast.pane")


def test_nothing_in_core_cast_imports_ai_providers_or_apps() -> None:
    """Read with `ast` rather than grepped: a docstring naming a module is not an import."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "core" / "cast"
    modules = sorted(path.name for path in root.glob("*.py"))
    assert modules == [
        "__init__.py",
        "controller.py",
        "pane.py",
        "skills.py",
        "source.py",
        "store.py",
        "window.py",
    ]
    forbidden = ("ai", "providers", "apps", "devices", "transport")
    seen = 0
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                names = [node.module]
            for name in names:
                seen += 1
                assert name.split(".")[0] not in forbidden, f"{path.name} imports {name}"
    # Paired positive over the same walk: it really did read imports.
    assert seen > 15
