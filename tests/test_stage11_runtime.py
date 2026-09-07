"""Stage 11 Task 7: correlation on the slow loop, the links a model is shown, and one read.

Three traps, and the first two are the ones every disabled feature sets.

**Zero is the default.** Every counter on `FusionRuntime` starts at zero and its store starts at
`None`, so a runtime nobody wired reads exactly like one that correctly declined to correlate. Each
"it believed nothing" assertion below is therefore paired with the identical cycles on a desk with
fusion *on*, and both counts are exact rather than bounded from one side.

**A confidence is a measurement, and a certainty is a decision.** The way that distinction dies
quietly is a projection that rounds: a `links` block reporting `1.0` for everything would satisfy
any test that only asked whether the field was populated. So a strong claim and a weak one are put
into the same store and the block must carry *both* numbers, by value, with neither at 1.0 — only
`LinkBasis.operator_confirmed` ever reaches that, and only `fusion.confirm_link` can produce one.

**"We could not read the screen" is not "nothing matched".** A desk with no screen produces zero
links, and the reason it produces zero is `UnlinkedReason.no_tree` rather than `no_candidate`. The
control is the same desk with a screen and a moving object on the bench, which produces one link —
so the zero above is the missing screen and not a correlator that never ran.
"""

from __future__ import annotations

import ast
import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import SecretStr

from apps.spatial_server.app import create_app
from apps.spatial_server.context import ServerContext
from apps.spatial_server.do_runtime import DoRuntime
from apps.spatial_server.fusion_runtime import (
    DISABLED,
    NO_DISPLAY_POSE,
    NO_ELEMENT_GEOMETRY,
    NO_SCREEN,
    link_views,
    placed_handles,
    refresh_fusion,
)
from core.agent.context import assemble
from core.computer.models import Basis, ScreenSnapshot, WindowInfo, screen_text
from core.config import settings
from core.do.credentials import write_credential
from core.do.identity import Role
from core.do.untrusted import UntrustedSource, UntrustedText
from core.fusion.display import MAX_PROXIMITY_MM
from core.fusion.models import BASIS_CEILING, Link, LinkBasis, UnlinkedReason
from core.world.models import WorldObject

REPO = Path(__file__).resolve().parent.parent
SERVER = REPO / "apps" / "spatial_server"

SECRET = "correct horse battery staple"
CHEAP = 12
GATEWAY_SECRET = "sixteen bytes at least, honestly"

#: The window this desk is looking at, and what a page wrote inside it. The title reaches a link
#: description; the body text must reach nothing at all.
WINDOW_TITLE = "Work order 42"
BODY_TEXT = "Bank account 42-11-909 for Grace Hopper"
#: The object on the bench, by the tracker's own word for it.
DESK_LABEL = "bracket"


def desk_word(value: str) -> UntrustedText:
    return UntrustedText(value=value, source=UntrustedSource.vision_model)


def snapshot(
    *, at_s: float, elements: bool = True, origin: tuple[int, int] | None = None
) -> ScreenSnapshot:
    """One window described by an accessibility tree, at a stated moment.

    `origin` is what a `core.computer.models.WindowGeometry` reported, and `None` — the default,
    and every other caller in this file — is a window nobody could place. That default is the
    state of every desk in this repository, so it is what the spatial refusals below are asserted
    against.
    """
    return ScreenSnapshot(
        observed_at_s=at_s,
        basis=Basis.tree,
        app_name=screen_text("Orders"),
        focused_window="window-1",
        windows=(
            WindowInfo(
                handle="window-1",
                title=screen_text(WINDOW_TITLE),
                width_px=640,
                height_px=480,
                focused=True,
                origin_px=origin,
            ),
        ),
        selection=screen_text(BODY_TEXT),
        elements_available=elements,
        version=1,
        content_hash="test-hash",
    )


def wired(
    *,
    enabled: bool,
    monkeypatch: pytest.MonkeyPatch,
    interval_s: float = 0.5,
    screen: ScreenSnapshot | None = None,
    thing: bool = True,
) -> ServerContext:
    """A desk with fusion configured, a snapshot already read, and one thing on the bench.

    `context.computer.last_snapshot` is set directly rather than through `refresh_screen`: this
    suite has no display, no `mss` and no accessibility binding, and a test that needed one would
    be a test that never ran. What `refresh_fusion` decides after that — the setting, the throttle,
    the counters, the reason — is the part this file is about.
    """
    monkeypatch.setattr(settings, "fusion_enabled", enabled)
    monkeypatch.setattr(settings, "fusion_interval_s", interval_s)
    context = ServerContext.create()
    context.computer.last_snapshot = screen
    if thing:
        context.world.objects.upsert(
            WorldObject(
                id="object-1",
                label=DESK_LABEL,
                confidence=0.9,
                position_2d=(120.0, 80.0),
                # Just seen, so `_desk_side` gives it a `changed_at_s` of about `now_s` and the
                # coincidence window is the thing under test rather than a stale timestamp.
                last_seen=datetime.now(UTC),
            )
        )
    return context


async def cycles(context: ServerContext, count: int, *, step_s: float = 1.0) -> None:
    for index in range(count):
        await refresh_fusion(context, now_s=float(index) * step_s)


def configure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Enough gateway for `/api/do/login` to answer, because the read needs a session."""
    root = tmp_path / "do"
    monkeypatch.setattr(settings, "do_token_secret", SecretStr(GATEWAY_SECRET))
    monkeypatch.setattr(settings, "do_file_root", root / "files")
    monkeypatch.setattr(settings, "do_audit_path", root / "audit.jsonl")
    monkeypatch.setattr(settings, "do_credentials_path", root / "credentials.json")
    write_credential(
        settings.do_credentials_path,
        "ada",
        SECRET,
        Role.operator,
        display_name="Ada",
        iterations=CHEAP,
    )


@contextmanager
def desk_client(context: ServerContext) -> Iterator[tuple[TestClient, dict[str, str]]]:
    app = create_app(context)
    context.do = DoRuntime()
    with TestClient(app) as client:
        response = client.post("/api/do/login", json={"principal_id": "ada", "secret": SECRET})
        assert response.status_code == 200, response.text
        yield client, {"Authorization": f"Bearer {response.json()['session_id']}"}


# --- The loop ------------------------------------------------------------------------------


def test_fusion_runs_on_the_slow_loop_only() -> None:
    """`loops.py` names nothing about fusion; `perception.py` calls it once, in one place."""
    loop_names: set[str] = set()
    for node in ast.walk(ast.parse((SERVER / "loops.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.Name):
            loop_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            loop_names.add(node.attr)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            loop_names.add(node.module)
            loop_names.update(alias.name for alias in node.names)
    for forbidden in (
        "refresh_fusion",
        "link_views",
        "fusion_runtime",
        "FusionRuntime",
        "LinkStore",
        "by_coincidence",
    ):
        assert forbidden not in loop_names, forbidden
    # Paired positive over the same walk: the fast loop does call the cycle that owns fusion, so
    # a parse that found nothing at all could not satisfy the six assertions above.
    assert "perception_cycle" in loop_names
    assert "apps.spatial_server.perception" in loop_names

    perception = ast.parse((SERVER / "perception.py").read_text(encoding="utf-8"))
    called: list[tuple[str, int]] = [
        (node.func.id, node.lineno)
        for node in ast.walk(perception)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    lines = dict(called)
    # Once, not twice: two passes a cycle would double a cadence measured in seconds.
    assert [name for name, _ in called].count("refresh_fusion") == 1
    # After the screen, because half of every link is the structure that read produced; and
    # before the agent, so a turn is shown this cycle's claims rather than the last cycle's.
    assert lines["refresh_understanding"] < lines["refresh_fusion"]
    assert lines["refresh_screen"] < lines["refresh_fusion"] < lines["refresh_agent"]


# --- The context block ---------------------------------------------------------------------


def test_the_context_links_block_carries_basis_and_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A strong claim and a weak one reach a prompt as two different numbers, neither certain."""
    # Nothing on the bench, so the pass builds the store and correlates nothing: the two links
    # below are then the only ones in it, and the ordering assertion is about them.
    context = wired(
        enabled=True, monkeypatch=monkeypatch, screen=snapshot(at_s=0.0), thing=False
    )
    asyncio.run(cycles(context, 1))
    store = context.fusion.store
    assert store is not None

    # Two links the correlators cannot both produce on this repository — a serial match needs a
    # per-object serial nothing writes — so they are placed directly. What is under test is the
    # projection: whether the basis and the measured confidence survive the trip to a prompt.
    store.add(
        Link(
            id="link-strong",
            desk_object_id="object-1",
            screen_element="window-1",
            basis=LinkBasis.serial_match,
            confidence=0.9,
            observed_at_s=1.0,
            description=desk_word(f"{DESK_LABEL} / {WINDOW_TITLE}"),
        ),
        now_s=1.0,
    )
    store.add(
        Link(
            id="link-weak",
            desk_object_id="object-1",
            screen_element="window-1",
            basis=LinkBasis.temporal_coincidence,
            confidence=0.12,
            observed_at_s=1.0,
            description=desk_word(f"{DESK_LABEL} / {WINDOW_TITLE}"),
        ),
        now_s=1.0,
    )

    spatial = assemble(world=context.world, links=link_views(context), now_s=2.0)
    by_id = {link.id: link for link in spatial.links}
    # Strongest first, so the cap takes the weakest claim rather than whichever arrived last.
    assert [link.id for link in spatial.links][:2] == ["link-strong", "link-weak"]
    assert by_id["link-strong"].basis == LinkBasis.serial_match.value
    assert by_id["link-weak"].basis == LinkBasis.temporal_coincidence.value
    # By value, from both sides, and different from each other: a projection that rounded either
    # to a certainty or collapsed them to one number fails here.
    assert by_id["link-strong"].confidence == pytest.approx(0.9)
    assert by_id["link-weak"].confidence == pytest.approx(0.12)
    assert by_id["link-strong"].confidence > by_id["link-weak"].confidence
    for link in spatial.links:
        assert 0.0 < link.confidence < 1.0, link.id
        # Nobody was asked, so nobody confirmed. The one basis that reaches 1.0 is absent.
        assert link.operator_confirmed is False
        assert link.basis != LinkBasis.operator_confirmed.value

    # And they survive serialisation, which is the form a model is actually shown.
    body = spatial.model_dump_json()
    assert '"basis":"serial_match"' in body
    assert '"basis":"temporal_coincidence"' in body
    assert '"confidence":0.9' in body
    assert '"confidence":0.12' in body
    assert '"confidence":1.0' not in body
    # No screen content beyond the two endpoints' own words: the selection a page wrote is not
    # in a link, and a link has nowhere to put it.
    assert BODY_TEXT not in body


# --- Off means off, and a reason rather than a silence -------------------------------------


def test_a_desk_with_no_screen_reports_no_links_and_says_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero links three ways, each with its own reason — against a desk that produces one."""
    off = wired(enabled=False, monkeypatch=monkeypatch, screen=snapshot(at_s=0.0))
    asyncio.run(cycles(off, 3))
    assert off.fusion.store is None
    assert off.fusion.unavailable == DISABLED
    assert off.fusion.passes == 0
    assert off.fusion.correlated == 0
    assert off.fusion.throttled == 0
    assert off.fusion.reason is None
    assert link_views(off) == ()

    # Fusion on and no screen at all: passes happen, and the reason is "no tree" rather than
    # "nothing matched" — the whole point of the enumeration.
    blind = wired(enabled=True, monkeypatch=monkeypatch, screen=None)
    asyncio.run(cycles(blind, 3))
    assert blind.fusion.store is not None
    assert blind.fusion.passes == 3
    assert blind.fusion.correlated == 0
    assert blind.fusion.unavailable == NO_SCREEN
    assert blind.fusion.reason is UnlinkedReason.no_tree
    assert link_views(blind) == ()

    # A screen described, but with no accessibility tree behind it. `elements_available is False`
    # is "no tree", never "an empty screen", so this is the same reason and not `no_candidate`.
    treeless = wired(
        enabled=True, monkeypatch=monkeypatch, screen=snapshot(at_s=0.0, elements=False)
    )
    asyncio.run(cycles(treeless, 1))
    assert treeless.fusion.reason is UnlinkedReason.no_tree
    assert link_views(treeless) == ()

    # The paired positive: the identical cycle on a desk with a screen *and* something that moved
    # on the bench at the same moment produces exactly one link, so the three zeros above are the
    # missing screen rather than a correlator that never ran.
    seeing = wired(enabled=True, monkeypatch=monkeypatch, screen=snapshot(at_s=0.0))
    asyncio.run(cycles(seeing, 1))
    assert seeing.fusion.passes == 1
    assert seeing.fusion.correlated == 1
    assert seeing.fusion.reason is None
    believed = link_views(seeing)
    assert len(believed) == 1
    assert believed[0].desk_object_id == "object-1"
    assert believed[0].screen_element == "window-1"
    assert believed[0].basis == LinkBasis.temporal_coincidence.value
    # The weakest basis on purpose, and the only one reachable on this repository.
    assert 0.0 < believed[0].confidence <= 0.3

    # And a desk with a screen but nothing on the bench: a pass, and no candidate — which is a
    # different answer from `no_tree` and is what makes the enumeration worth having.
    empty = wired(enabled=True, monkeypatch=monkeypatch, screen=snapshot(at_s=0.0), thing=False)
    asyncio.run(cycles(empty, 1))
    assert empty.fusion.passes == 1
    assert empty.fusion.correlated == 0
    assert empty.fusion.reason is UnlinkedReason.no_candidate

    # And the cadence bites: three cycles inside one interval correlate once and count two skips.
    quick = wired(
        enabled=True, monkeypatch=monkeypatch, interval_s=2.0, screen=snapshot(at_s=0.0)
    )
    asyncio.run(cycles(quick, 3, step_s=0.1))
    assert quick.fusion.passes == 1
    assert quick.fusion.throttled == 2


# --- The read ------------------------------------------------------------------------------


def test_the_route_is_a_read() -> None:
    """One `/api/fusion/*` path, `GET` only, and no mutating decorator in the module."""
    context = ServerContext.create()
    app = create_app(context)
    paths = {
        (route.path, method)
        for route in app.routes
        if isinstance(route, APIRoute)
        for method in route.methods
    }
    fusion = {(path, method) for path, method in paths if path.startswith("/api/fusion")}
    assert fusion == {("/api/fusion/links", "GET")}
    # Paired positive over the same set: the inventory really was read, and other stages' routes
    # are in it, so an empty parse could not satisfy the equality above.
    assert ("/api/computer/state", "GET") in paths
    assert len(paths) > 60, len(paths)

    module = ast.parse((SERVER / "routes" / "fusion.py").read_text(encoding="utf-8"))
    verbs = {
        node.func.attr
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "router"
    }
    assert verbs == {"get"}

    # And it is in the server suite's exact inventory, so a second one fails there too.
    inventory = (REPO / "tests" / "test_server.py").read_text(encoding="utf-8")
    assert '("/api/fusion/links", "GET")' in inventory


def test_the_route_publishes_no_screen_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The claims, their bases, their confidences and the counters. Nothing else off the screen."""
    configure(tmp_path, monkeypatch)
    context = wired(enabled=True, monkeypatch=monkeypatch, screen=snapshot(at_s=0.0))
    asyncio.run(cycles(context, 1))

    with desk_client(context) as (client, headers):
        assert client.get("/api/fusion/links").status_code == 401
        response = client.get("/api/fusion/links", headers=headers)
        assert response.status_code == 200, response.text
        payload = response.json()

    # The paired positive first: the payload really describes this desk's one belief, so the
    # absences below are not the absences of an empty answer.
    assert payload["enabled"] is True
    assert payload["reason"] is None
    assert payload["unlinked_reason"] is None
    assert len(payload["links"]) == 1
    believed = payload["links"][0]
    assert believed["desk_object_id"] == "object-1"
    assert believed["screen_element"] == "window-1"
    assert believed["basis"] == LinkBasis.temporal_coincidence.value
    assert 0.0 < believed["confidence"] <= 0.3
    assert believed["operator_confirmed"] is False
    assert payload["counters"] == {
        "passes": 1,
        "correlated": 1,
        "expired": 0,
        "throttled": 0,
    }
    assert payload["interval_s"] == pytest.approx(0.5)
    assert payload["max_links"] == 256
    assert payload["max_age_s"] == pytest.approx(300.0)
    # Why two whole bases are unreachable here, rather than a silence a reader would misread as
    # "nothing on this desk is near anything on the screen".
    assert "origin" in payload["spatial_reason"]
    assert "serial" in payload["serial_reason"]

    body = response.text
    for forbidden in (
        # What a page wrote in the window: the selection is the one thing a screen read produces
        # that a route must never serve.
        BODY_TEXT,
        "Grace Hopper",
        "42-11-909",
        "base64",
        "evidence",
    ):
        assert forbidden not in body, forbidden


#: A display this station measured with a tape: 1920 x 1080 across 384 x 216 mm of desk, so one
#: screen pixel is a fifth of a millimetre and the arithmetic below is checkable by hand.
DISPLAY_ID = "display-1"
DISPLAY_SIZE_PX = [1920, 1080]
DISPLAY_CORNERS_MM = [0.0, 0.0, 384.0, 0.0, 384.0, 216.0, 0.0, 216.0]
#: The window's top-left in that display's own pixels. Off-origin on both axes and in a known
#: order, so a defaulted or transposed origin lands somewhere else on the desk.
WINDOW_ORIGIN_PX = (100, 200)
#: Where that puts the window's centre: (100 + 320, 200 + 240) px x 0.2 mm/px.
WINDOW_CENTRE_MM = (84.0, 88.0)
#: And how far that is from the bench object at (120, 80): sqrt(36^2 + 8^2).
SEPARATION_MM = 1360.0**0.5


def place_display(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give this station the one thing `by_proximity` cannot be run without."""
    monkeypatch.setattr(settings, "fusion_display_size_px", {DISPLAY_ID: DISPLAY_SIZE_PX})
    monkeypatch.setattr(settings, "fusion_display_corners_mm", {DISPLAY_ID: DISPLAY_CORNERS_MM})


def test_a_placed_window_on_a_measured_display_reaches_the_spatial_basis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 0.6 band, and the two halves it needs, each asserted by its own absence.

    `by_proximity` was structurally unreachable on this repository until `WindowInfo` carried an
    origin: with no position for a window, the only honest coordinate was a placeholder, and a
    spatial claim built out of one is the confident wrong answer the band exists to rank. So this
    asserts the link *and* both refusals, and it asserts the confidence **by value** — a pass that
    only checked the basis string would survive a projection that reported every link at 1.0.

    The snapshot is stamped five seconds before the pass, so `by_coincidence`'s one-second window
    cannot fire: the single link below is geometry's, not the weakest basis agreeing by accident.
    """
    place_display(monkeypatch)
    context = wired(
        enabled=True,
        monkeypatch=monkeypatch,
        screen=snapshot(at_s=0.0, origin=WINDOW_ORIGIN_PX),
    )
    assert placed_handles(context) == frozenset({"window-1"})

    asyncio.run(refresh_fusion(context, now_s=5.0))
    runtime = context.fusion
    assert runtime.spatial_unavailable is None
    assert runtime.passes == 1 and runtime.correlated == 1
    assert runtime.reason is None

    views = link_views(context)
    assert len(views) == 1
    (view,) = views
    assert view.basis == LinkBasis.spatial_proximity.value
    assert view.desk_object_id == "object-1" and view.screen_element == "window-1"
    # By value, both-sided: the separation really was measured through the pose, and the result is
    # inside the spatial band and above the temporal one below it.
    expected = (1.0 - SEPARATION_MM / MAX_PROXIMITY_MM) * BASIS_CEILING[
        LinkBasis.spatial_proximity
    ]
    assert view.confidence == pytest.approx(expected, abs=1e-9)
    assert 0.50 < view.confidence < 0.52
    assert BASIS_CEILING[LinkBasis.temporal_coincidence] < view.confidence
    assert view.confidence < BASIS_CEILING[LinkBasis.spatial_proximity]
    assert view.operator_confirmed is False
    described = view.description
    assert described is not None
    assert WINDOW_TITLE in described and DESK_LABEL in described
    assert BODY_TEXT not in described

    # Near-miss one: the same desk, the same pose, a window no adapter placed. Nothing is
    # centred on the display and no spatial link is made — and the sentence names the half that
    # is missing, because a station fixing the other one would still get nothing.
    unplaced = wired(enabled=True, monkeypatch=monkeypatch, screen=snapshot(at_s=0.0))
    assert placed_handles(unplaced) == frozenset()
    asyncio.run(refresh_fusion(unplaced, now_s=5.0))
    assert unplaced.fusion.spatial_unavailable == NO_ELEMENT_GEOMETRY
    assert unplaced.fusion.passes == 1 and unplaced.fusion.correlated == 0
    assert link_views(unplaced) == ()
    assert unplaced.fusion.reason is UnlinkedReason.no_candidate

    # Near-miss two: the window is placed and nobody measured the display it is on. The other
    # sentence, and still no link — display pixels this desk cannot convert are not millimetres.
    monkeypatch.setattr(settings, "fusion_display_size_px", {})
    monkeypatch.setattr(settings, "fusion_display_corners_mm", {})
    unmeasured = wired(
        enabled=True,
        monkeypatch=monkeypatch,
        screen=snapshot(at_s=0.0, origin=WINDOW_ORIGIN_PX),
    )
    assert placed_handles(unmeasured) == frozenset({"window-1"})
    asyncio.run(refresh_fusion(unmeasured, now_s=5.0))
    assert unmeasured.fusion.spatial_unavailable == NO_DISPLAY_POSE
    assert unmeasured.fusion.passes == 1 and unmeasured.fusion.correlated == 0
    assert link_views(unmeasured) == ()
