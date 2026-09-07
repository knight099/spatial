"""Who holds the procedure, and when the desk is redrawn.

`render_guidance` is a pure function of four arguments; something has to hold those four
arguments between calls, and this is it. The controller owns the loaded `Procedure`, its
digest, and what state each part is in. It owns nothing about *where in the procedure we
are*: that is the `ProcedureHost` port from Stage 3, and this asks it.

Six decisions worth stating:

**The host is the only thing that moves the step.** `advance` and `back` call
`ProcedureHost.advance` / `go_back` and re-render whatever the host then reports. There is
no local step index to drift out of agreement with the one the SOP controller keeps, and a
refusal from the host is a refusal here — Stage 4 decided that the last step of a procedure
is a place to be, not an error.

**A refusal never blanks the desk.** Every refusal returns the view that is already showing
with its `message` replaced, so the operator keeps the step they were reading and gains a
sentence saying what did not happen.

**Guidance replaces its own elements and nothing else.** The scene is shared: the fast loop
writes `pointer` into it 30 times a second. So this diffs the `guidance-` namespace against
the store and mutates, rather than calling `set_scene` and dropping everyone else's work.

**Nothing is broadcast unless something changed.** `SceneStore.mutate` returns no ops when
the candidate equals what is already there, and the broadcast is skipped on that. This is
what keeps a 30 Hz refresh off the projector's budget: an idle desk sends nothing.

**Something else may hold the procedure where it is.** An optional `AdvanceGate` is asked
whether the step being *left* may be left, and its refusal comes back through `_refused` like
any other. That is one Protocol pointing outward rather than an import of `core/verify/`: a
procedure is a document, and a document does not depend on what is done with it.

**An approver step is refused by the shipped grant, not by a second rule.**
`requires_approver` is checked against `core.do.tokens.capabilities_for`, so who may approve
is decided in exactly one place for skills, routes and guidance alike.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Protocol

from core.desk_sense.models import DeskSenseState
from core.do.brokers.procedure import ProcedureHost
from core.do.session import Session
from core.do.tokens import EVERY_CAPABILITY, Capability, capabilities_for
from core.guidance.catalogue import PartCatalogue
from core.guidance.content import EMPTY_IMAGES, ReferenceImage
from core.guidance.imagery import IMAGE_MIN_LEGIBILITY
from core.guidance.loader import procedure_digest
from core.guidance.markers import Localisation, MarkerDetection, localise_parts
from core.guidance.models import PartId, PartState, Procedure, ProcedureStep
from core.guidance.render import GuidanceView, render_guidance
from core.guidance.theme import DEFAULT_THEME, Theme
from core.surface.diff import AddOp, RemoveOp, SceneOp, UpdateOp
from core.surface.scene import Scene
from core.surface.store import SceneStore

logger = logging.getLogger(__name__)

# Every id `render_guidance` emits starts with this, which is what makes "replace only my
# own elements" expressible as a prefix rather than as a second list to keep in step.
GUIDANCE_ID_PREFIX = "guidance-"

NO_PROCEDURE = "No procedure is loaded on this desk."
NEEDS_APPROVER = (
    "The next step needs an approver, and this session is not one, so the step has not moved."
)


class SceneBroadcaster(Protocol):
    """What the controller needs from the surface hub: push what the store now holds.

    A Protocol rather than `SurfaceHub` itself because `SurfaceHub` lives in
    `apps/spatial_server/` and `core/` never imports from `apps/`.
    """

    async def broadcast(self) -> None: ...


class DeskStateSource(Protocol):
    """Whatever knows what the desk currently looks like — `DeskSenseService` on a desk."""

    @property
    def state(self) -> DeskSenseState | None: ...


class ContentAvailability(Protocol):
    """Whether bytes for a hash can actually be served. `ContentStore` satisfies this."""

    def has(self, content_hash: str) -> bool: ...


class AdvanceGate(Protocol):
    """Whoever may hold the procedure where it is. `VerificationService` satisfies this.

    One method, returning a *reason* rather than a boolean, for two reasons. A refusal has to
    be readable — the operator gets the sentence, not a silent step that did not move — and a
    `bool` here would be a third state collapsed to two, which is the failure the package on
    the other side of this Protocol exists to prevent.

    A Protocol, and pointing this way, because `core/guidance/` must not import
    `core/verify/`: a procedure is a document, and it does not depend on what is done with it.
    """

    def may_advance(self, step: ProcedureStep) -> str | None: ...


class GuidanceController:
    """The one holder of the loaded procedure, and the one caller of `render_guidance`."""

    def __init__(
        self,
        host: ProcedureHost,
        desk: DeskStateSource | None,
        store: SceneStore,
        hub: SceneBroadcaster | None,
        *,
        content: ContentAvailability | None = None,
        gate: AdvanceGate | None = None,
        theme: Theme = DEFAULT_THEME,
        image_min_legibility: float = IMAGE_MIN_LEGIBILITY,
    ) -> None:
        self._host = host
        self._desk = desk
        self._store = store
        self._hub = hub
        self._content = content
        self._gate = gate
        self._theme = theme
        self._image_min_legibility = image_min_legibility
        self._procedure: Procedure | None = None
        self._catalogue: PartCatalogue | None = None
        self._digest: str | None = None
        self._images: Mapping[str, ReferenceImage] = EMPTY_IMAGES
        self._part_states: dict[PartId, PartState] = {}
        self._view: GuidanceView | None = None
        self._desk_state: DeskSenseState | None = None
        self._localisation: Localisation | None = None
        self.broadcasts = 0

    @property
    def procedure(self) -> Procedure | None:
        return self._procedure

    @property
    def procedure_digest(self) -> str | None:
        """What a production record names. `None` until something is loaded."""
        return self._digest

    @property
    def current_step(self) -> ProcedureStep | None:
        ordinal = self._ordinal()
        if self._procedure is None or ordinal is None:
            return None
        try:
            return self._procedure.step(ordinal)
        except KeyError:
            # The host is showing a step this procedure does not have, which happens for
            # exactly one cycle if a procedure is replaced while the host is mid-way.
            return None

    @property
    def catalogue(self) -> PartCatalogue | None:
        """The outlines of the loaded procedure's parts, derived when it was loaded.

        Exposed because verification needs the same outlines to resolve a step's region, and
        building a second catalogue from the same procedure would be a second answer to what
        shape a part is — the two could disagree after a simplification tolerance changed.
        """
        return self._catalogue

    @property
    def desk_state(self) -> DeskSenseState | None:
        """The freshest state the controller has been told about, for a caller that has
        nothing newer to hand it."""
        return self._current_state()

    @property
    def view(self) -> GuidanceView | None:
        """The last thing drawn, so a route can answer without re-rendering."""
        return self._view

    @property
    def localisation(self) -> Localisation | None:
        """Where the last marker pass put this step's parts, and why it could not place the
        rest. `None` until a pass has run, which is not the same answer as "no part was
        found": a desk with no projector raster never detects anything, and a caller that
        could not tell those apart would report every part missing on a desk nobody looked at.
        """
        return self._localisation

    @property
    def part_states(self) -> Mapping[PartId, PartState]:
        return dict(self._part_states)

    def set_part_state(self, part_id: PartId, state: PartState) -> None:
        self._part_states[part_id] = state

    async def load(
        self,
        procedure: Procedure,
        *,
        images: Mapping[str, ReferenceImage] = EMPTY_IMAGES,
    ) -> GuidanceView | None:
        """Replace whatever was loaded, forget every part state, and draw step one.

        Part states are reset rather than carried across: a state saying "installed" that
        was recorded against another procedure's part of the same id would be a claim
        nobody made about this unit.
        """
        self._procedure = procedure
        # Derived, never injected: a catalogue handed in beside a procedure is a second
        # source of part geometry, and the two can disagree about an outline.
        self._catalogue = PartCatalogue.from_procedure(procedure)
        self._digest = procedure_digest(procedure)
        self._images = images
        self._part_states = {}
        # Forgotten with the part states, and for the same reason: a sighting recorded against
        # another procedure's part of the same id is a claim nobody made about this unit.
        self._localisation = None
        return await self._draw()

    async def advance(self, session: Session) -> GuidanceView | None:
        if self._procedure is None:
            return self._refused(NO_PROCEDURE)
        leaving = self.current_step
        if leaving is not None and self._gate is not None:
            # The step being *left* is the one that had to be verified. Asked before the
            # approver rule below because "this step failed" is a better sentence for the
            # operator than "the next step needs an approver".
            held = self._gate.may_advance(leaving)
            if held is not None:
                return self._refused(held)
        following = self._following_step()
        if following is not None and following.requires_approver and not self._may_approve(session):
            return self._refused(NEEDS_APPROVER)
        if not self._host.advance():
            step = self.current_step
            where = "the procedure" if step is None else f"step {step.ordinal}"
            return self._refused(f"There is no step after {where}, so nothing moved.")
        return await self._draw()

    async def back(self, session: Session) -> GuidanceView | None:
        if self._procedure is None:
            return self._refused(NO_PROCEDURE)
        if not self._host.go_back():
            return self._refused("This is the first step, so nothing moved.")
        return await self._draw()

    async def refresh(
        self,
        desk_state: DeskSenseState | None,
        detections: Sequence[MarkerDetection] = (),
    ) -> GuidanceView | None:
        """Redraw against what the desk looks like now. Silent when nothing changed.

        Called from the perception loop, so it must cost nothing on an idle desk: with no
        procedure loaded it returns before rendering, and with an unchanged scene it
        returns before broadcasting.
        """
        self._desk_state = desk_state
        if self._procedure is None:
            return None
        if detections and self._catalogue is not None:
            step = self.current_step
            part_ids = None if step is None else step.parts
            localisation = localise_parts(detections, self._catalogue, part_ids=part_ids)
            # Kept, so a caller that needs to know where a part is does not run a second
            # detection pass over the same frame and get a second answer. Not cleared on a
            # cycle that carried no detections: `_current_state` follows the same rule, and
            # "nobody looked this cycle" is not "the part is no longer there".
            self._localisation = localisation
            for part_id in localisation.positions_mm:
                # Seen on the desk with its marker readable is "staged" and nothing more:
                # whether it is installed is a Stage 5.5 verification, not a sighting.
                self._part_states.setdefault(part_id, PartState.staged)
        return await self._draw()

    def _current_state(self) -> DeskSenseState | None:
        """The freshest state we have. What `refresh` was handed wins over what the
        service holds, because the loop passes the state it just computed this frame."""
        if self._desk_state is not None:
            return self._desk_state
        return None if self._desk is None else self._desk.state

    def _ordinal(self) -> int | None:
        view = self._host.view()
        return None if view is None else view.step_index + 1

    def _following_step(self) -> ProcedureStep | None:
        """The step `advance` would move on to, or `None` if there is not one."""
        ordinal = self._ordinal()
        if self._procedure is None or ordinal is None:
            return None
        try:
            return self._procedure.step(ordinal + 1)
        except KeyError:
            return None

    def _may_approve(self, session: Session) -> bool:
        granted = capabilities_for(session.principal.role, EVERY_CAPABILITY)
        return Capability.sop_approve in granted

    def _refused(self, reason: str) -> GuidanceView | None:
        """The view that is already showing, plus a sentence. Nothing is redrawn."""
        if self._view is None:
            return None
        message = reason if self._view.message is None else f"{self._view.message} {reason}"
        self._view = replace(self._view, message=message)
        return self._view

    def _available_hashes(self) -> frozenset[str] | None:
        if self._content is None:
            return None
        return frozenset(
            image.content_hash
            for image in self._images.values()
            if self._content.has(image.content_hash)
        )

    async def _draw(self) -> GuidanceView | None:
        procedure = self._procedure
        catalogue = self._catalogue
        ordinal = self._ordinal()
        if procedure is None or catalogue is None or ordinal is None:
            return None
        try:
            view = render_guidance(
                procedure,
                ordinal,
                self._current_state(),
                self._part_states,
                catalogue=catalogue,
                theme=self._theme,
                images=self._images,
                available_hashes=self._available_hashes(),
                image_min_legibility=self._image_min_legibility,
            )
        except KeyError:
            logger.warning(
                "the procedure host is on step %d, which %s does not have", ordinal, procedure.id
            )
            return self._view
        self._view = view
        if self._commit(view.scene) and self._hub is not None:
            self.broadcasts += 1
            await self._hub.broadcast()
        return view

    def _commit(self, scene: Scene) -> bool:
        """Write only the `guidance-` namespace. Returns whether anything changed."""
        showing = {
            element.id: element
            for element in self._store.scene.elements
            if element.id.startswith(GUIDANCE_ID_PREFIX)
        }
        wanted = {element.id: element for element in scene.elements}
        ops: list[SceneOp] = [
            RemoveOp(id=element_id) for element_id in showing if element_id not in wanted
        ]
        for element_id, element in wanted.items():
            previous = showing.get(element_id)
            if previous is None:
                ops.append(AddOp(element=element))
            elif previous != element:
                ops.append(UpdateOp(element=element))
        return bool(self._store.mutate(*ops).ops)


__all__ = [
    "GUIDANCE_ID_PREFIX",
    "NEEDS_APPROVER",
    "NO_PROCEDURE",
    "AdvanceGate",
    "ContentAvailability",
    "DeskStateSource",
    "GuidanceController",
    "SceneBroadcaster",
]
