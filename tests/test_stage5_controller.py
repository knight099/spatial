"""Stage 5 Task 8: who holds the procedure, and when the desk is redrawn.

The controller is the only caller of `render_guidance` and holds none of the step index —
that belongs to the `ProcedureHost` port Stage 3 shipped. These tests pin both halves: that
nothing here moves a step on its own, and that a refusal leaves the desk showing the step
the operator was reading.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.do.brokers.procedure import ProcedureView
from core.do.identity import Principal
from core.do.session import Session
from core.do.tokens import Role
from core.guidance.controller import (
    GUIDANCE_ID_PREFIX,
    NEEDS_APPROVER,
    NO_PROCEDURE,
    GuidanceController,
)
from core.guidance.loader import load_procedure, procedure_digest
from core.guidance.models import PartState, Procedure
from core.surface.scene import RectMM, SceneElement
from core.surface.store import SceneStore

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "procedures" / "valve-assembly.json"
APPROVER_STEP = 8
LAST_STEP = 9


def procedure() -> Procedure:
    return load_procedure(json.loads(FIXTURE.read_text(encoding="utf-8")))


class FakeHost:
    """A `ProcedureHost` that counts every call. The only thing that may move the step."""

    def __init__(self, step_count: int, *, index: int = 0) -> None:
        self.index = index
        self.step_count = step_count
        self.advances = 0
        self.go_backs = 0

    def view(self) -> ProcedureView | None:
        return ProcedureView(
            stage="active",
            title="Valve assembly",
            step_index=self.index,
            step_count=self.step_count,
            instruction="whatever the runner says",
        )

    def advance(self) -> bool:
        self.advances += 1
        if self.index + 1 >= self.step_count:
            return False
        self.index += 1
        return True

    def go_back(self) -> bool:
        self.go_backs += 1
        if self.index == 0:
            return False
        self.index -= 1
        return True

    def pause(self) -> bool:
        return True

    def resume(self) -> bool:
        return True


class CountingHub:
    """A `SceneBroadcaster` that only counts. Nothing here opens a socket."""

    def __init__(self) -> None:
        self.broadcasts = 0

    async def broadcast(self) -> None:
        self.broadcasts += 1


def session(role: Role = Role.operator) -> Session:
    return Session(
        id="session-1",
        principal=Principal(id="ada", display_name="Ada", role=role),
        created_at_s=0.0,
        expires_at_s=3600.0,
        last_seen_at_s=0.0,
    )


def controller(
    *, index: int = 0, store: SceneStore | None = None, hub: CountingHub | None = None
) -> tuple[GuidanceController, FakeHost, CountingHub, SceneStore]:
    host = FakeHost(LAST_STEP, index=index)
    scene_store = SceneStore() if store is None else store
    broadcaster = CountingHub() if hub is None else hub
    return (
        GuidanceController(host, None, scene_store, broadcaster),
        host,
        broadcaster,
        scene_store,
    )


def guidance_ids(store: SceneStore) -> set[str]:
    return {element.id for element in store.scene.elements if element.id.startswith(GUIDANCE_ID_PREFIX)}


@pytest.mark.asyncio
async def test_advance_goes_through_the_procedure_host_not_around_it() -> None:
    """One `advance` on the host per `advance` here, and the ordinal follows the host.

    The interesting case is the second half: the host's index is moved *behind* the
    controller's back, and the controller reports the new step without being told. A
    controller keeping its own index would still be showing step 1.
    """
    guidance, host, _, _ = controller()
    await guidance.load(procedure())
    assert guidance.current_step is not None
    assert guidance.current_step.ordinal == 1

    await guidance.advance(session())
    assert host.advances == 1
    assert host.index == 1
    assert guidance.current_step is not None
    assert guidance.current_step.ordinal == 2

    host.index = 5
    await guidance.refresh(None)
    assert host.advances == 1
    assert guidance.current_step is not None
    assert guidance.current_step.ordinal == 6


@pytest.mark.asyncio
async def test_advance_is_refused_when_the_step_requires_an_approver_and_the_session_is_an_operator() -> None:
    """Step 8 of the fixture needs an approver. An operator does not move onto it.

    Both halves matter: the refusal, and the approver going through. A check that refused
    everyone would pass the first assertion alone.
    """
    guidance, host, _, _ = controller(index=APPROVER_STEP - 2)
    await guidance.load(procedure())
    assert guidance.current_step is not None
    assert guidance.current_step.ordinal == APPROVER_STEP - 1

    refused = await guidance.advance(session(Role.operator))
    assert refused is not None
    assert refused.message is not None
    assert NEEDS_APPROVER in refused.message
    assert host.advances == 0
    assert host.index == APPROVER_STEP - 2
    assert guidance.current_step.ordinal == APPROVER_STEP - 1

    allowed = await guidance.advance(session(Role.approver))
    assert allowed is not None
    assert host.advances == 1
    assert guidance.current_step is not None
    assert guidance.current_step.ordinal == APPROVER_STEP


@pytest.mark.asyncio
async def test_advancing_past_the_last_step_is_refused_with_a_reason_and_leaves_the_step_showing() -> None:
    """Stage 4's host refuses on the last step, so the desk keeps drawing step 9."""
    guidance, host, _, store = controller(index=LAST_STEP - 1)
    await guidance.load(procedure())
    drawn = guidance_ids(store)
    assert len(drawn) > 3

    refused = await guidance.advance(session())
    assert refused is not None
    assert refused.message is not None
    assert f"no step after step {LAST_STEP}" in refused.message
    assert host.advances == 1
    assert host.index == LAST_STEP - 1
    assert guidance.current_step is not None
    assert guidance.current_step.ordinal == LAST_STEP
    assert guidance_ids(store) == drawn


@pytest.mark.asyncio
async def test_refresh_only_broadcasts_when_the_scene_changed() -> None:
    """Twenty identical refreshes send nothing. This is what keeps guidance off the budget."""
    guidance, _, hub, _ = controller()
    await guidance.load(procedure())
    assert hub.broadcasts == 1

    for _ in range(20):
        await guidance.refresh(None)
    assert hub.broadcasts == 1

    # A part state is a stroke *and* a dash, so this is a real element change.
    guidance.set_part_state("body", PartState.installed)
    await guidance.refresh(None)
    assert hub.broadcasts == 2


@pytest.mark.asyncio
async def test_procedure_digest_is_exposed_for_the_production_record() -> None:
    """The digest is the loader's, not a second hash, and a changed instruction changes it."""
    guidance, _, _, _ = controller()
    assert guidance.procedure_digest is None

    document = procedure()
    await guidance.load(document)
    assert guidance.procedure_digest == procedure_digest(document)
    assert len(guidance.procedure_digest or "") == 64

    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    raw["steps"][0]["instruction"] += " Then wipe the seat."
    await guidance.load(load_procedure(raw))
    assert guidance.procedure_digest != procedure_digest(document)


@pytest.mark.asyncio
async def test_load_replaces_the_previous_procedure_and_resets_part_states() -> None:
    """A state recorded against one procedure is not a claim about the next unit."""
    guidance, _, _, store = controller()
    await guidance.load(procedure())
    guidance.set_part_state("body", PartState.installed)
    assert guidance.part_states["body"] is PartState.installed

    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    raw["id"] = "valve-assembly-mk2"
    raw["steps"] = [raw["steps"][0]]
    raw["steps"][0]["ordinal"] = 1
    replacement = load_procedure(raw)

    await guidance.load(replacement)
    assert guidance.procedure is not None
    assert guidance.procedure.id == "valve-assembly-mk2"
    assert guidance.part_states == {}
    assert guidance.view is not None
    # The scene now describes the replacement: one step, one part named by it.
    assert "guidance-part-body" in guidance_ids(store)
    assert "guidance-part-handwheel" not in guidance_ids(store)


@pytest.mark.asyncio
async def test_a_denied_skill_leaves_the_projected_step_unchanged() -> None:
    """A refusal must not blank the desk, and must not touch the scene version."""
    guidance, _, hub, store = controller(index=APPROVER_STEP - 2)
    await guidance.load(procedure())
    version = store.version
    scene = store.scene
    broadcasts = hub.broadcasts

    refused = await guidance.advance(session(Role.operator))
    assert refused is not None
    assert store.version == version
    assert store.scene == scene
    assert hub.broadcasts == broadcasts
    assert len(guidance_ids(store)) > 3


@pytest.mark.asyncio
async def test_guidance_writes_only_its_own_elements() -> None:
    """The scene is shared: the fast loop writes `pointer` into it thirty times a second.

    A controller that called `set_scene` would drop the pointer on every redraw, and no
    test that only looked at guidance's own elements would notice.
    """
    store = SceneStore()
    store.set_scene(
        store.scene.with_element(
            SceneElement(
                id="pointer",
                kind="ring",
                bounds=RectMM(x_mm=10.0, y_mm=10.0, w_mm=8.0, h_mm=8.0),
                z=100,
            )
        )
    )
    guidance, _, _, _ = controller(store=store)
    await guidance.load(procedure())
    ids = {element.id for element in store.scene.elements}
    assert "pointer" in ids
    assert len(ids - {"pointer"}) > 3
    assert all(
        element_id.startswith(GUIDANCE_ID_PREFIX) for element_id in ids - {"pointer"}
    )

    await guidance.advance(session())
    assert "pointer" in {element.id for element in store.scene.elements}


@pytest.mark.asyncio
async def test_nothing_is_drawn_and_nothing_moves_before_a_procedure_is_loaded() -> None:
    """An empty desk is not an error, and `advance` on one does not reach the host."""
    guidance, host, hub, store = controller()
    assert await guidance.refresh(None) is None
    assert await guidance.advance(session()) is None
    assert await guidance.back(session()) is None
    assert host.advances == 0
    assert host.go_backs == 0
    assert hub.broadcasts == 0
    assert store.version == 0
    assert guidance.view is None
    assert store.scene.elements == ()
    assert NO_PROCEDURE == "No procedure is loaded on this desk."
