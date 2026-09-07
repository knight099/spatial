"""Stage 7 Task 5, the gateway half: a pane is opened the only way anything reaches the host.

`apps/spatial_server/routes/cast.py` states that there is no `POST /api/cast/panes` *because*
each mutation is a `cast.*` skill. This file is what makes that claim true rather than a comment:
every assertion here goes through the real gateway, because the claims worth testing are gateway
claims — that opening a pane needs a confirmation and moving one does not, that a refusal comes
back from the call rather than as a pane that never appeared, and that the capability cannot be
granted at all on an edition whose artefact does not contain `core.cast`.

The queue is the other half. A handler is synchronous and `CastController.open` grabs a frame and
awaits a broadcast, so a skill enqueues and the perception loop acts. Both ends are asserted: that
a skill really queued, and that draining really opened a pane — a queue nothing drains is exactly
the shape of test that passes by nothing happening.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from core.cast.controller import CastController
from core.cast.pane import MAX_PANES
from core.cast.skills import (
    CLOSE_SKILL,
    LIST_SKILL,
    MAX_PENDING,
    MOVE_SKILL,
    OPEN_SKILL,
    QUEUE_FULL,
    CastBroker,
    PaneCommand,
    register,
)
from core.cast.source import FakeCaptureSource
from core.cast.store import PaneImageStore
from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.gateway import DoGateway
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry, SkillRequest, SkillResult
from core.do.risk import RiskTier
from core.do.session import SessionStore
from core.do.tokens import EVERY_CAPABILITY, ROLE_GRANTS, Capability, TokenMinter
from core.do.undo import UndoJournal
from core.editions.licence import CAPABILITY_MODULES, Licence, effective_capabilities
from core.editions.manifest import INDUSTRIAL, WORKSHOP, Edition
from core.surface.store import SceneStore

SECRET = "correct horse battery staple"
CHEAP = 12
TOKEN_SECRET = b"sixteen bytes at least, honestly"

Argument = str | bool | int | float

CAST_SKILLS = (OPEN_SKILL, CLOSE_SKILL, MOVE_SKILL, LIST_SKILL)


def frame(value: int) -> NDArray[np.uint8]:
    return np.full((240, 320, 3), value, dtype=np.uint8)


def credentials() -> HashedCredentialStore:
    salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
    return HashedCredentialStore(
        {
            "who": CredentialRecord(
                salt_hex=salt_hex,
                hash_hex=hash_hex,
                role=Role.operator,
                display_name="Who",
                iterations=CHEAP,
            )
        }
    )


class Desk:
    """A gateway holding a cast broker and nothing else that could move a pane."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        sources: int = 2,
        licensed: frozenset[Capability] = EVERY_CAPABILITY,
    ) -> None:
        self.sources = [
            FakeCaptureSource([frame(index * 20)], source_id=f"display-{index}", title=f"D{index}")
            for index in range(1, sources + 1)
        ]
        self.store = PaneImageStore()
        self.scene = SceneStore()
        self.controller = CastController(self.sources, self.store, self.scene, None)
        self.broker = CastBroker(self.controller)
        self.registry = SkillRegistry()
        register(self.registry)
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        brokers: dict[str, ResourceBroker] = {"cast": self.broker}
        self.gateway = DoGateway(
            SessionStore(credentials()),
            TokenMinter(TOKEN_SECRET),
            self.registry,
            PolicyEngine(self.registry, licensed=licensed),
            brokers,
            self.audit,
            UndoJournal(),
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)

    def run(
        self,
        skill: str,
        at_s: float = 1.0,
        *,
        confirmation_id: str | None = None,
        **arguments: Argument,
    ) -> SkillResult:
        request = SkillRequest(skill=skill, arguments=arguments, confirmation_id=confirmation_id)
        return self.gateway.execute(self.wire, request, at_s)

    def run_mapped(self, skill: str, at_s: float, arguments: dict[str, Argument]) -> SkillResult:
        """The same call with the arguments as a mapping, for a test that builds them by name."""
        return self.gateway.execute(
            self.wire, SkillRequest(skill=skill, arguments=arguments), at_s
        )

    def confirmed(self, skill: str, at_s: float = 1.0, **arguments: Argument) -> SkillResult:
        confirmation = self.gateway.request_confirmation(
            self.session.id, SkillRequest(skill=skill, arguments=arguments), at_s
        )
        return self.run(skill, at_s, confirmation_id=confirmation, **arguments)

    async def apply(self) -> None:
        """What `refresh_cast` does with the queue, and the only thing that opens a pane."""
        for command in self.broker.drain():
            if command.action == "open" and command.bounds_mm is not None:
                await self.controller.open(command.source_id, command.bounds_mm)
            elif command.action == "move" and command.bounds_mm is not None:
                await self.controller.move(command.pane_id, command.bounds_mm)
            elif command.action == "close":
                await self.controller.close(command.pane_id)

    async def open_pane(self, source_id: str = "display-1", at_s: float = 1.0) -> str:
        result = self.confirmed(
            OPEN_SKILL, at_s, source_id=source_id, x_mm=100.0, y_mm=50.0, w_mm=200.0, h_mm=150.0
        )
        assert result.ok is True, result.summary
        await self.apply()
        assert self.controller.panes, "the queue was drained and no pane appeared"
        return self.controller.panes[-1].id


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


# --- Tiers, end to end through the gateway ------------------------------------------


async def test_opening_a_pane_needs_a_confirmation_and_closing_one_does_not(desk: Desk) -> None:
    """Opening starts photographing a screen. Closing it is a nudge."""
    assert desk.registry.get(OPEN_SKILL).tier is RiskTier.consequential
    assert desk.registry.get(CLOSE_SKILL).tier is RiskTier.reversible
    assert desk.registry.get(MOVE_SKILL).tier is RiskTier.reversible
    assert desk.registry.get(LIST_SKILL).tier is RiskTier.info

    unconfirmed = desk.run(
        OPEN_SKILL, 1.0, source_id="display-1", x_mm=10.0, y_mm=10.0, w_mm=200.0, h_mm=150.0
    )
    assert unconfirmed.ok is False
    assert desk.broker.pending == 0, "a refused open must not queue a grab"
    assert desk.sources[0].grabs == 0

    pane_id = await desk.open_pane()
    assert desk.sources[0].grabs == 1
    closed = desk.run(CLOSE_SKILL, 2.0, pane_id=pane_id)
    assert closed.ok is True
    await desk.apply()
    assert desk.controller.panes == ()


async def test_open_has_no_reverser_and_close_reopens_where_it_was(desk: Desk) -> None:
    """Undo cannot un-see a frame, so only the two nudges are journalled."""
    assert desk.registry.get(OPEN_SKILL).reverser is None
    assert desk.registry.get(CLOSE_SKILL).reverser is not None
    assert desk.registry.get(MOVE_SKILL).reverser is not None

    pane_id = await desk.open_pane()
    before = desk.controller.panes[0].bounds_mm
    assert desk.run(CLOSE_SKILL, 2.0, pane_id=pane_id).ok is True
    await desk.apply()
    assert desk.controller.panes == ()

    # The reversal goes back through `execute`, and `cast.open_pane` is `consequential` — so the
    # undo of a close is authorised again as an open, which is exactly the point of re-execution.
    undone = desk.gateway.undo(desk.wire, 3.0)
    assert undone.ok is False
    assert "confirm" in undone.summary.lower()
    # Confirmed, the same rectangle comes back: the reverser carried four scalars and no state.
    restored = desk.confirmed(
        OPEN_SKILL,
        4.0,
        source_id="display-1",
        x_mm=before.x_mm,
        y_mm=before.y_mm,
        w_mm=before.w_mm,
        h_mm=before.h_mm,
    )
    assert restored.ok is True
    await desk.apply()
    reopened = desk.controller.panes
    assert len(reopened) == 1
    assert reopened[0].bounds_mm == before


async def test_moving_a_pane_is_undone_to_the_rectangle_it_left(desk: Desk) -> None:
    pane_id = await desk.open_pane()
    moved = desk.run(MOVE_SKILL, 2.0, pane_id=pane_id, x_mm=400.0, y_mm=300.0, w_mm=300.0, h_mm=225.0)
    assert moved.ok is True
    await desk.apply()
    assert desk.controller.panes[0].bounds_mm.x_mm == pytest.approx(400.0)

    assert desk.gateway.undo(desk.wire, 3.0).ok is True
    await desk.apply()
    # Back to the opening rectangle, and bounded the other way: it did not stay at 400.
    assert desk.controller.panes[0].bounds_mm.x_mm == pytest.approx(100.0)
    assert desk.controller.panes[0].bounds_mm.w_mm == pytest.approx(200.0)


# --- Refusals a caller gets back, rather than a pane that never appears --------------


async def test_an_unknown_source_and_an_unknown_pane_are_named_refusals(desk: Desk) -> None:
    missing = desk.confirmed(
        OPEN_SKILL, 1.0, source_id="display-9", x_mm=10.0, y_mm=10.0, w_mm=200.0, h_mm=150.0
    )
    assert missing.ok is False
    assert "display-9" in missing.summary
    # The available ones are named, so an operator can act on the refusal.
    assert "display-1" in missing.summary
    assert desk.broker.pending == 0

    for skill in (CLOSE_SKILL, MOVE_SKILL):
        arguments: dict[str, Argument] = {"pane_id": "pane-9-nothing"}
        if skill == MOVE_SKILL:
            arguments |= {"x_mm": 0.0, "y_mm": 0.0, "w_mm": 100.0, "h_mm": 100.0}
        refusal = desk.run_mapped(skill, 2.0, arguments)
        assert refusal.ok is False, skill
        assert "pane-9-nothing" in refusal.summary
    assert desk.broker.pending == 0
    assert desk.controller.panes == ()


async def test_a_fifth_pane_is_refused_before_anything_is_queued(tmp_path: Path) -> None:
    desk = Desk(tmp_path, sources=5)
    for index in range(1, MAX_PANES + 1):
        await desk.open_pane(f"display-{index}", at_s=float(index))
    assert len(desk.controller.panes) == MAX_PANES
    grabs_before = sum(source.grabs for source in desk.sources)

    refusal = desk.confirmed(
        OPEN_SKILL, 9.0, source_id="display-5", x_mm=600.0, y_mm=10.0, w_mm=200.0, h_mm=150.0
    )
    assert refusal.ok is False
    assert str(MAX_PANES) in refusal.summary
    assert desk.broker.pending == 0
    assert len(desk.controller.panes) == MAX_PANES, "a refusal must not close somebody's pane"
    # Nothing was captured for the refused pane: the handler said no before the loop ran.
    assert sum(source.grabs for source in desk.sources) == grabs_before
    assert desk.sources[4].grabs == 0


async def test_a_desk_that_never_catches_up_refuses_rather_than_dropping_a_request(
    desk: Desk,
) -> None:
    """A bounded queue that silently forgot would leave an operator's pane simply missing."""
    pane_id = await desk.open_pane()
    # A backlog of requests for panes that are not there: the queue fills without the desk
    # changing, which is what a loop that has stopped draining looks like.
    for index in range(MAX_PENDING):
        assert desk.broker.enqueue(PaneCommand(action="close", pane_id=f"p{index}")) is True
    assert desk.broker.pending == MAX_PENDING
    assert desk.broker.enqueue(PaneCommand(action="close", pane_id="one-too-many")) is False

    full = desk.run(CLOSE_SKILL, 5.0, pane_id=pane_id)
    assert full.ok is False
    assert full.summary == QUEUE_FULL
    # Bounded the other way: draining makes room, and the same call then succeeds.
    await desk.apply()
    assert desk.broker.pending == 0
    assert desk.run(CLOSE_SKILL, 6.0, pane_id=pane_id).ok is True


# --- What a read may say ------------------------------------------------------------


async def test_listing_panes_names_rectangles_and_no_frame_bytes(desk: Desk) -> None:
    listed = desk.run(LIST_SKILL, 1.0)
    assert listed.ok is True
    assert listed.data["panes"] == []
    assert "display-1" in listed.summary or "display-1" in str(listed.data["sources"])

    pane_id = await desk.open_pane()
    after = desk.run(LIST_SKILL, 2.0)
    panes = after.data["panes"]
    assert isinstance(panes, list)  # A runtime type guard over `data`'s `object` values.
    assert len(panes) == 1
    entry = panes[0]
    assert isinstance(entry, dict)  # The same guard, one level down.
    assert entry["pane_id"] == pane_id
    assert entry["w_mm"] == pytest.approx(200.0)
    # A read reports where a pane is, never what is in it: no hash, no URL, no bytes.
    payload = str(after.data)
    assert "content" not in payload
    assert "url(" not in payload
    assert "iVBOR" not in payload


# --- The edition boundary -----------------------------------------------------------


def test_no_licence_and_no_role_can_grant_casting_on_an_industrial_build() -> None:
    """The capability is mapped to a module the factory artefact does not contain."""
    assert CAPABILITY_MODULES[Capability.cast_panes] == "core.cast.skills"
    assert INDUSTRIAL.excludes("core.cast.skills")
    assert not WORKSHOP.excludes("core.cast.skills")

    licence = Licence(
        id="l1",
        customer="Someone",
        station_ids=frozenset({"bench-1"}),
        edition=Edition.industrial,
        capabilities=frozenset({Capability.cast_panes, Capability.surface_read}),
        issued_at_s=0.0,
        expires_at_s=1.0e12,
    )
    granted = effective_capabilities(licence, Edition.industrial, Role.admin)
    assert Capability.cast_panes not in granted
    assert Capability.surface_read in granted, "the intersection must not refuse everything"
    # And on a workshop bench the same licence does grant it, so the assertion above is about
    # the edition rather than about the licence being empty.
    assert Capability.cast_panes in effective_capabilities(
        licence.model_copy(update={"edition": Edition.workshop}), Edition.workshop, Role.admin
    )


def test_every_cast_skill_needs_the_one_cast_capability(desk: Desk) -> None:
    for name in CAST_SKILLS:
        spec = desk.registry.get(name)
        assert spec.capabilities == frozenset({Capability.cast_panes}), name
    assert Capability.cast_panes in ROLE_GRANTS[Role.operator]
    # A service acts with nobody watching, so it may not start capturing a screen.
    assert Capability.cast_panes not in ROLE_GRANTS[Role.service]


def test_a_desk_whose_licence_omits_casting_refuses_every_cast_skill(tmp_path: Path) -> None:
    narrowed = Desk(tmp_path, licensed=EVERY_CAPABILITY - {Capability.cast_panes})
    refusal = narrowed.confirmed(
        OPEN_SKILL, 1.0, source_id="display-1", x_mm=10.0, y_mm=10.0, w_mm=200.0, h_mm=150.0
    )
    assert refusal.ok is False
    assert narrowed.broker.pending == 0
    assert narrowed.run(LIST_SKILL, 2.0).ok is False
    # Bounded the other way: an unnarrowed desk on the same code path answers the read.
    assert Desk(tmp_path).run(LIST_SKILL, 2.0).ok is True


def test_the_broker_mints_no_handle_and_forgets_nothing(desk: Desk) -> None:
    """A pane id is a rectangle the operator can point at, not a per-session capability."""
    assert desk.broker.name == "cast"
    assert desk.broker.required_capabilities == frozenset({Capability.cast_panes})
    assert isinstance(desk.broker, ResourceBroker)
    desk.broker.forget(desk.session.id)
    assert desk.broker.pending == 0


# --- The runtime seam ---------------------------------------------------------------


async def test_the_perception_loop_is_what_drains_the_queue(tmp_path: Path) -> None:
    """`refresh_cast` acts on what a skill queued, and a desk with no cast drains nothing."""
    from apps.spatial_server.cast_runtime import CastRuntime, CastSkills, refresh_cast
    from apps.spatial_server.main import create_app

    desk = Desk(tmp_path)
    context = create_app().state.context
    runtime = CastRuntime(
        controller=desk.controller,
        store=desk.store,
        group=CastSkills(desk.broker),
        built=True,
    )
    context.cast = runtime

    result = desk.confirmed(
        OPEN_SKILL, 1.0, source_id="display-1", x_mm=100.0, y_mm=50.0, w_mm=200.0, h_mm=150.0
    )
    assert result.ok is True
    assert desk.broker.pending == 1
    assert desk.controller.panes == (), "a skill must not draw; the loop does"

    assert await refresh_cast(context) is True
    assert desk.broker.pending == 0
    assert len(desk.controller.panes) == 1
    assert desk.sources[0].grabs >= 1

    # And a runtime with nothing built drains nothing rather than raising into the cycle.
    context.cast = CastRuntime(built=True, unavailable="casting is off on this desk (cast_enabled)")
    assert await refresh_cast(context) is False
