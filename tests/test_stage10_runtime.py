"""Stage 10 Task 7: the screen model on the slow loop, one read over it, and no route that acts.

Two traps, and both are the ones a disabled feature always sets.

The first: every counter on `ComputerRuntime` starts at zero, so a runtime that was never wired
reads exactly like one that correctly declined to look. Every "it read nothing" assertion below is
therefore paired with the same three cycles on a desk with computer use *on*, and both counts are
exact rather than bounded from one side.

The second is the basis. `Basis` exists so that "an application told us what its own controls are"
and "we inferred something from some colours" cannot be confused, and the way that guarantee dies
quietly is a default: a block that said `pixels` whatever happened would satisfy any test that only
asked whether the field was populated. So the tree-derived and the pixel-derived block are compared
field by field and must differ in **exactly** that one, and a desk that read nothing publishes no
block at all rather than an empty screen.
"""

from __future__ import annotations

import ast
import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from numpy.typing import NDArray
from pydantic import SecretStr

from apps.spatial_server.app import create_app
from apps.spatial_server.computer_runtime import (
    DISABLED,
    MAX_SCREEN_SUMMARY_CHARS,
    NO_CAPTURE,
    refresh_screen,
    screen_view,
)
from apps.spatial_server.context import ServerContext
from apps.spatial_server.do_runtime import DoRuntime
from core.agent.context import ScreenView, assemble
from core.cast.source import FakeCaptureSource
from core.computer.models import Basis, ScreenUnknown, screen_text
from core.computer.outcome import Postcondition, observe_version_moved
from core.computer.screen import ScreenModel
from core.computer.tree import ElementNode, FakeAccessibilityTree
from core.config import settings
from core.do.credentials import write_credential
from core.do.identity import Role
from core.world.world import SpatialWorld

REPO = Path(__file__).resolve().parent.parent
SERVER = REPO / "apps" / "spatial_server"

SECRET = "correct horse battery staple"
CHEAP = 12
GATEWAY_SECRET = "sixteen bytes at least, honestly"

#: The window this desk is looking at. The title is a fact about somebody's afternoon, which is
#: why the route needs a session — and the body text below is one the route must never publish.
WINDOW_TITLE = "Payroll — Q3"
#: What the accessibility tree says is written in that window. Nothing in a payload may hold it.
BODY_TEXT = "Bank account 42-11-909 for Grace Hopper"

TREE = ElementNode(
    handle="window-1",
    role="window",
    label=screen_text(WINDOW_TITLE),
    bounds_px=(0, 0, 640, 480),
    children=(
        ElementNode(
            handle="field-1",
            role="text",
            label=screen_text(BODY_TEXT),
            bounds_px=(10, 40, 400, 20),
        ),
    ),
)


def frame() -> NDArray[np.uint8]:
    """One small grey frame. Nothing reads its contents — the model describes, it does not OCR."""
    return np.full((48, 64, 3), 120, dtype=np.uint8)


def source() -> FakeCaptureSource:
    return FakeCaptureSource([frame()], source_id="window-1", title=WINDOW_TITLE)


def wired(
    *,
    enabled: bool,
    tree: FakeAccessibilityTree | None,
    monkeypatch: pytest.MonkeyPatch,
    interval_s: float = 0.5,
    capture: FakeCaptureSource | None = None,
) -> tuple[ServerContext, FakeCaptureSource]:
    """A desk whose screen model is already built, so `ensure` never opens a real capture path.

    `built = True` is the point: this suite has no `mss`, no accessibility binding and no display,
    and a test that needed one would be a test that never ran. Everything `refresh_screen` decides
    after that — the setting, the throttle, the counters — is the part this file is about.
    """
    context = ServerContext.create()
    monkeypatch.setattr(settings, "computer_use_enabled", enabled)
    monkeypatch.setattr(settings, "computer_screen_interval_s", interval_s)
    grabber = capture if capture is not None else source()
    context.computer.model = ScreenModel(source=grabber, tree=tree)
    context.computer.tree = tree
    context.computer.built = True
    return context, grabber


async def cycles(context: ServerContext, count: int, *, step_s: float = 1.0) -> None:
    """`count` perception cycles' worth of `refresh_screen`, one second apart by default."""
    for index in range(count):
        await refresh_screen(context, now_s=float(index) * step_s)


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
    """A client and the headers of an open session over this exact context."""
    app = create_app(context)
    context.do = DoRuntime()
    with TestClient(app) as client:
        response = client.post("/api/do/login", json={"principal_id": "ada", "secret": SECRET})
        assert response.status_code == 200, response.text
        session_id = response.json()["session_id"]
        yield client, {"Authorization": f"Bearer {session_id}"}


# --- The loop ------------------------------------------------------------------------------


def test_the_screen_is_never_read_in_the_fast_loop() -> None:
    """`loops.py` names nothing about a screen; `perception.py` calls it once, before the agent."""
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
        "refresh_screen",
        "screen_view",
        "computer",
        "computer_runtime",
        "ComputerRuntime",
        "ScreenModel",
    ):
        assert forbidden not in loop_names, forbidden
    # Paired positive over the same walk: the fast loop does call the cycle that owns the screen,
    # so a parse that found nothing at all could not satisfy the six assertions above.
    assert "perception_cycle" in loop_names
    assert "apps.spatial_server.perception" in loop_names

    perception = ast.parse((SERVER / "perception.py").read_text(encoding="utf-8"))
    calls = {
        node.func.id: node.lineno
        for node in ast.walk(perception)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "refresh_screen" in calls
    # Once, not twice: two reads a cycle would double a cadence measured in seconds.
    assert (
        len(
            [
                node
                for node in ast.walk(perception)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "refresh_screen"
            ]
        )
        == 1
    )
    # And before the agent, so a turn is shown this cycle's screen rather than the last one's.
    assert calls["refresh_screen"] < calls["refresh_agent"]


# --- The context block ---------------------------------------------------------------------


def test_the_context_screen_block_states_its_basis(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tree-derived block and a pixel-derived one differ in exactly one field: the basis."""
    with_tree, _ = wired(enabled=True, tree=FakeAccessibilityTree(TREE), monkeypatch=monkeypatch)
    asyncio.run(cycles(with_tree, 1))
    from_tree = screen_view(with_tree)
    assert from_tree is not None
    assert from_tree.basis == Basis.tree.value
    assert from_tree.summary is not None
    assert BODY_TEXT in from_tree.summary
    assert with_tree.computer.tree_reads == 1

    # The same desk with no accessibility adapter. The window is still described — a station
    # without the API can see that a window is there — and the claim says it is an inference.
    without, _ = wired(enabled=True, tree=None, monkeypatch=monkeypatch)
    asyncio.run(cycles(without, 1))
    from_pixels = screen_view(without)
    assert from_pixels is not None
    assert from_pixels.basis == Basis.pixels.value
    assert without.computer.tree_reads == 0

    # Exactly one field apart. A `basis` that defaulted, or one copied from the snapshot in both
    # branches, would make these two dumps identical and this assertion would say so.
    tree_dump = from_tree.model_dump()
    pixel_dump = from_pixels.model_dump()
    differing = {key for key in tree_dump if tree_dump[key] != pixel_dump[key]}
    assert differing == {"basis", "summary"}, differing
    assert pixel_dump["summary"] is None
    assert tree_dump["window_title"] == WINDOW_TITLE
    assert tree_dump["app_name"] == WINDOW_TITLE

    # A tree that is there and refuses — the macOS permission case — is pixels, never OCR.
    refusing = FakeAccessibilityTree(TREE)
    refused_desk, _ = wired(enabled=True, tree=refusing, monkeypatch=monkeypatch)
    asyncio.run(cycles(refused_desk, 1))
    from core.computer.tree import TreeUnknown

    refusing.refuse(TreeUnknown.permission_not_granted)
    refused = screen_view(refused_desk)
    assert refused is not None
    assert refused.basis == Basis.pixels.value
    assert refused.summary is None

    # And with nothing read at all the block is `None` — not a screen with nothing on it.
    unread, _ = wired(enabled=True, tree=FakeAccessibilityTree(TREE), monkeypatch=monkeypatch)
    assert screen_view(unread) is None
    unread.computer.last_snapshot = None
    assert screen_view(unread) is None
    assert unread.computer.tree_reads == 0

    # A window that vanished is `ScreenUnknown`, which is also no block: "we could not look" and
    # "there was nothing to see" stay different answers all the way into the prompt.
    gone_source = source()
    gone, _ = wired(
        enabled=True,
        tree=FakeAccessibilityTree(TREE),
        monkeypatch=monkeypatch,
        capture=gone_source,
    )
    gone_source.vanish()
    asyncio.run(cycles(gone, 1))
    assert gone.computer.unknowns == 1
    assert gone.computer.unavailable == str(ScreenUnknown.window_gone)
    assert screen_view(gone) is None

    # The block really reaches Stage 9's context, and the basis survives the assembly.
    context = assemble(world=SpatialWorld(), screen=from_tree, now_s=1.0)
    assert context.screen is not None
    assert context.screen.basis == Basis.tree.value
    # And a context assembled with no screen holds `None`, so the field is discriminating.
    assert assemble(world=SpatialWorld(), now_s=1.0).screen is None

    # The summary is bounded: a window holding a novel cannot push the desk out of the context.
    long_tree = FakeAccessibilityTree(
        ElementNode(
            handle="window-1",
            role="window",
            label=screen_text("x" * (MAX_SCREEN_SUMMARY_CHARS * 3)),
            bounds_px=(0, 0, 640, 480),
        )
    )
    wordy, _ = wired(enabled=True, tree=long_tree, monkeypatch=monkeypatch)
    asyncio.run(cycles(wordy, 1))
    verbose = screen_view(wordy)
    assert verbose is not None
    assert verbose.summary is not None
    assert len(verbose.summary) == MAX_SCREEN_SUMMARY_CHARS


# --- Off means off -------------------------------------------------------------------------


def test_a_desk_with_computer_use_off_reads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Three cycles, zero grabs, zero tree calls — against three cycles that grab three times."""
    tree = FakeAccessibilityTree(TREE)
    off, grabber = wired(enabled=False, tree=tree, monkeypatch=monkeypatch)
    asyncio.run(cycles(off, 3))
    assert grabber.grabs == 0
    assert tree.snapshots == 0
    assert off.computer.observations == 0
    assert off.computer.tree_reads == 0
    assert off.computer.last_snapshot is None
    assert off.computer.unavailable == DISABLED
    assert screen_view(off) is None

    # The paired positive: the identical three cycles on a desk with it on, so the three zeros
    # above are the setting and not a fake that never grabbed.
    on_tree = FakeAccessibilityTree(TREE)
    on, on_grabber = wired(enabled=True, tree=on_tree, monkeypatch=monkeypatch)
    asyncio.run(cycles(on, 3))
    assert on_grabber.grabs == 3
    assert on.computer.observations == 3
    assert on.computer.unknowns == 0
    assert on.computer.throttled == 0
    assert screen_view(on) is not None
    assert on_tree.snapshots == 1
    assert on.computer.tree_reads == 1

    # And the cadence bites: three cycles inside one interval read once and count two skips.
    quick_tree = FakeAccessibilityTree(TREE)
    quick, quick_grabber = wired(
        enabled=True, tree=quick_tree, monkeypatch=monkeypatch, interval_s=2.0
    )
    asyncio.run(cycles(quick, 3, step_s=0.1))
    assert quick_grabber.grabs == 1
    assert quick.computer.observations == 1
    assert quick.computer.throttled == 2

    # A desk with computer use on and no capture source at all: a reason, and still no counters.
    monkeypatch.setattr(settings, "computer_use_enabled", True)
    monkeypatch.setattr(settings, "cast_enabled", False)
    bare = ServerContext.create()
    asyncio.run(cycles(bare, 3))
    assert bare.computer.model is None
    assert bare.computer.unavailable == NO_CAPTURE
    assert bare.computer.observations == 0
    assert bare.computer.throttled == 0


# --- The read ------------------------------------------------------------------------------


def test_the_route_is_a_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """One `/api/computer/*` path, `GET` only, and no mutating decorator in the module."""
    context = ServerContext.create()
    app = create_app(context)
    paths = {
        (route.path, method)
        for route in app.routes
        if isinstance(route, APIRoute)
        for method in route.methods
    }
    computer = {(path, method) for path, method in paths if path.startswith("/api/computer")}
    assert computer == {("/api/computer/state", "GET")}
    # The paired positive over the same set: the inventory really was read, and other stages'
    # routes are in it, so an empty parse could not satisfy the equality above.
    assert ("/api/cast/state", "GET") in paths
    assert len(paths) > 60, len(paths)

    module = ast.parse((SERVER / "routes" / "computer.py").read_text(encoding="utf-8"))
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
    assert '("/api/computer/state", "GET")' in inventory


def test_the_state_route_publishes_no_screen_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The application's name, a window title and the counters. Nothing else off the screen."""
    configure(tmp_path, monkeypatch)
    tree = FakeAccessibilityTree(TREE)
    context, grabber = wired(enabled=True, tree=tree, monkeypatch=monkeypatch)
    asyncio.run(cycles(context, 2))
    assert grabber.grabs == 2

    with desk_client(context) as (client, headers):
        assert client.get("/api/computer/state").status_code == 401
        response = client.get("/api/computer/state", headers=headers)
        assert response.status_code == 200, response.text
        payload = response.json()

    # The paired positive first: the payload really describes this screen, so the absences below
    # are not the absences of an empty answer.
    assert payload["enabled"] is True
    assert payload["app_name"] == WINDOW_TITLE
    assert payload["window_title"] == WINDOW_TITLE
    assert payload["basis"] == Basis.tree.value
    assert payload["tree_available"] is True
    assert payload["counters"] == {
        "observations": 2,
        "unknowns": 0,
        "throttled": 0,
        # One per `screen_view`, and the route called it once.
        "tree_reads": 1,
        # No actions have been taken yet
        "actions_worked": 0,
        "actions_failed": 0,
        "actions_unobserved": 0,
    }
    assert payload["observed_at_s"] == pytest.approx(1.0)
    assert payload["interval_s"] == pytest.approx(0.5)

    body = response.text
    for forbidden in (
        # What the tree said is written in the window. The one thing a screen read produces that
        # a route must never serve.
        BODY_TEXT,
        "Grace Hopper",
        "42-11-909",
        "base64",
        "data:image",
        "secret",
        "token",
        "password",
        str(REPO),
    ):
        assert forbidden.lower() not in body.lower(), forbidden
    # No summary field at all, rather than an empty one somebody could later fill.
    assert "summary" not in payload
    assert set(ScreenView.model_fields) - set(payload) == {"summary", "source_name"}


def test_the_state_route_publishes_three_action_counters_that_moved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage 13 Task 8: the three outcomes, read back through the route.

    The test above asserts all three at zero, which is what a route that published
    three constants would also show. So this one records one action of each kind
    first — through `observe_version_moved`, the same reader `GatedPointer` calls, so
    no outcome here is composed by hand — and asserts the payload reports them apart.
    Merging `unobserved` into `actions_failed` would show `(0, 2, 0)` and fail here.
    """
    configure(tmp_path, monkeypatch)
    context, _ = wired(enabled=True, tree=FakeAccessibilityTree(TREE), monkeypatch=monkeypatch)
    asyncio.run(cycles(context, 1))

    moved = Postcondition.screen_version_moved
    context.computer.record_action(observe_version_moved(1, 2, moved, injected=True))
    context.computer.record_action(observe_version_moved(2, 2, moved, injected=False))
    context.computer.record_action(observe_version_moved(2, 2, moved, injected=True))

    with desk_client(context) as (client, headers):
        response = client.get("/api/computer/state", headers=headers)
        assert response.status_code == 200, response.text
        counters = response.json()["counters"]

    assert counters["actions_worked"] == 1
    assert counters["actions_failed"] == 1
    assert counters["actions_unobserved"] == 1
    # The paired positive that the read is of this desk and not of a fresh runtime:
    # the cycle above really observed once.
    assert counters["observations"] == 1
