"""The Spatial Context: what a model is actually shown about this desk.

A model does not get a frame. It gets this — a frozen, versioned, capped description
assembled by deterministic code out of the state the desk already owns: the world model, Desk
Sense, the loaded procedure, what verification has recorded, whatever a screen reader could
see, and what the desk remembers. Four properties are the whole argument, and each one is a
test in `tests/test_stage9_context.py`:

**Every field traces to an owner.** There is no field here that this module computed an
opinion about. If a value cannot be traced back to an argument of `assemble`, it does not
belong in the type. The context holds no state of its own beyond `context_version`.

**A field says where it came from.** `ThingView.label_source` distinguishes a tracked object
from a vision model's guess, `reliable_fraction` says how much of a thing the camera could
actually see, and `WorkspaceView.calibration_measured` is `False` while the desk's accuracy is
assumed rather than measured. A context that cannot tell a model which of its own fields are
trustworthy teaches it to trust them all alike.

**`unknown` survives.** `unknown_regions` is never folded into `clear_regions`, at any cap,
under any truncation — and when the cap bites, `unknown` is the list that survives, because
"we cannot see there" is the one fact whose loss is dangerous.

**It is pure.** No clock, no socket, no file, no `await`. `now_s` and `version` are
parameters. `ContextVersioner` is the only stateful thing in the module and the only state it
holds is a counter and the fingerprint it compares against.

On the imports: guidance, verification, the world and the screen arrive through the narrow
structural Protocols declared below rather than through their own types. That is not
indirection for its own sake — `VerificationService.latest_verdict` returns a `Verdict`, which
carries an `Outcome`, and this package may not name one. So a step's verdict arrives as a
`str | None` that the service itself produced, and the adapter that flattens a `Verdict` into
it lives at the edge in `apps/spatial_server/agent_runtime.py`. `core.desk_sense.models` is
imported outright because it is dependency-free and `Occupancy` is compared by identity here.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from hashlib import sha256
from typing import Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from core.desk_sense.models import DeskSenseState, Occupancy, ScaleSource

#: How many things may reach a prompt. A desk with three hundred detections is a desk whose
#: model spends its whole budget reading a list, and the tail of that list is noise.
MAX_THINGS_IN_CONTEXT = 24

#: How many remembered records may reach a prompt.
MAX_MEMORIES_IN_CONTEXT = 8

#: How many believed desk↔screen links may reach a prompt. A handful: a station holding dozens
#: of them is holding a correlator's search space rather than what it believes, and the tail of
#: that list is the weakest basis at the lowest confidence.
MAX_LINKS_IN_CONTEXT = 8

#: A hard ceiling on the serialised context. Enforced by dropping — memories first, then
#: things — and every drop is counted in `DropReport`.
MAX_SERIALISED_BYTES = 16_384

#: A label or a remembered line is truncated rather than allowed to grow the context without
#: bound. Both are untrusted text; a hundred-kilobyte "label" is an attack, not a name.
MAX_LABEL_CHARS = 160
MAX_MEMORY_CHARS = 400


class LabelSource(StrEnum):
    """Where a thing's label came from, so a guess and a measurement do not look alike."""

    #: The world model's own tracked object: a detection the desk associated over time.
    object_tracker = "object_tracker"
    #: A vision model's opinion about one frame. Never more than an opinion.
    vision_model = "vision_model"


@runtime_checkable
class PromptText(Protocol):
    """Anything untrusted that knows how to fence itself for a prompt.

    Satisfied by `core.do.untrusted.UntrustedText`. Declared structurally so that this module
    holds the one way text reaches a model — `for_prompt()` — and no other.
    """

    def for_prompt(self) -> str: ...


class BoundsLike(Protocol):
    """Axis-aligned desk millimetres. Satisfied by `core.surface.scene.RectMM`."""

    @property
    def x_mm(self) -> float: ...
    @property
    def y_mm(self) -> float: ...
    @property
    def w_mm(self) -> float: ...
    @property
    def h_mm(self) -> float: ...


class ObjectLike(Protocol):
    """Satisfied by `core.world.models.WorldObject`."""

    @property
    def id(self) -> str: ...
    @property
    def label(self) -> str: ...
    @property
    def confidence(self) -> float: ...
    @property
    def position_2d(self) -> tuple[float, float] | None: ...
    @property
    def dimensions_2d(self) -> tuple[float, float] | None: ...
    @property
    def visibility(self) -> str: ...


class ObjectCollection(Protocol):
    """Satisfied by `core.world.world.ObjectRegistry`."""

    def all(self) -> Iterable[ObjectLike]: ...


class PerceivedLike(Protocol):
    """Satisfied by `core.world.understanding.PerceivedThing`."""

    @property
    def label(self) -> PromptText: ...
    @property
    def bounds_mm(self) -> BoundsLike: ...
    @property
    def confidence(self) -> float: ...
    @property
    def provider(self) -> str: ...
    @property
    def observed_at_s(self) -> float: ...
    @property
    def reliable_fraction(self) -> float: ...


class UnderstandingLike(Protocol):
    """Satisfied by `core.world.understanding.SceneUnderstanding`."""

    @property
    def things(self) -> tuple[PerceivedLike, ...]: ...
    @property
    def provider(self) -> str: ...
    @property
    def refusal(self) -> str | None: ...


class HandLike(Protocol):
    """Satisfied by `core.interaction.models.HandState`."""

    @property
    def id(self) -> str: ...
    @property
    def has_3d(self) -> bool: ...


class BodyLike(Protocol):
    """Satisfied by `core.world.bodies.BodyState`."""

    @property
    def id(self) -> str: ...
    @property
    def has_3d(self) -> bool: ...
    @property
    def hand_ids(self) -> tuple[str, ...]: ...
    @property
    def confidence(self) -> float: ...


class BodySource(Protocol):
    """Satisfied by `core.world.bodies.BodyRegistry`."""

    def get(self) -> BodyLike | None: ...


class WorldSource(Protocol):
    """Satisfied by `core.world.world.SpatialWorld`."""

    @property
    def objects(self) -> ObjectCollection: ...
    @property
    def understanding(self) -> UnderstandingLike | None: ...
    @property
    def hands(self) -> Mapping[str, HandLike]: ...
    @property
    def bodies(self) -> BodySource: ...


class DeskSource(Protocol):
    """Satisfied by `core.desk_sense.service.DeskSenseService`."""

    @property
    def state(self) -> DeskSenseState | None: ...


class StepLike(Protocol):
    """Satisfied by `core.guidance.models.ProcedureStep`."""

    @property
    def id(self) -> str: ...
    @property
    def ordinal(self) -> int: ...
    @property
    def title(self) -> str: ...
    @property
    def instruction(self) -> str: ...


class GuidanceSource(Protocol):
    """Satisfied by `core.guidance.controller.GuidanceController`."""

    @property
    def procedure_digest(self) -> str | None: ...
    @property
    def current_step(self) -> StepLike | None: ...


class VerdictSource(Protocol):
    """What verification has recorded, already flattened to strings by its owner.

    Deliberately *not* `VerificationService`: that returns a `Verdict`, and this package may
    not name an `Outcome`. The adapter lives at the edge, and what arrives here is whatever
    the service said, which is why nothing downstream may treat these strings as authority.
    """

    def step_verdicts(self) -> tuple[tuple[str, str], ...]: ...


class MemoryLike(Protocol):
    """Satisfied by `core.agent.memory.MemoryRecord`."""

    @property
    def id(self) -> str: ...
    @property
    def text(self) -> str: ...
    @property
    def written_at_s(self) -> float: ...
    @property
    def authored_by(self) -> str: ...


class OperatorView(BaseModel):
    """Who is at the desk, as far as the desk can tell — and never who they are."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: `False` means nobody has been seen, never "nobody is there": a desk with holistic off
    #: never sees a body, and the model is told that through `pose_available`.
    present: bool = False
    #: Whether a body pose reached the world model at all. Distinguishes "off" from "empty".
    pose_available: bool = False
    #: World-frame pose, the meaning `BodyState.has_3d` carries.
    pose_has_world_frame: bool = False
    hand_count: int = Field(default=0, ge=0)
    #: How many of those hands earned a world frame. A hand without one cannot be pointed
    #: at anything on the desk, and a model told only `hand_count` would assume it could.
    hands_with_world_frame: int = Field(default=0, ge=0)
    attributed_hand_count: int = Field(default=0, ge=0)


class WorkspaceView(BaseModel):
    """The desk itself: is it calibrated, and which of it can be seen."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: `None` when Desk Sense has never observed. Not a default desk id — a desk nobody has
    #: looked at and a desk called "desk" are different facts.
    desk_id: str | None = None
    calibration_id: str | None = None
    #: `True` only when the scale came from a real measurement (`spoken_measurement` or
    #: `charuco`). `ScaleSource.assumed` is a guess, and this is the field that says so.
    calibration_measured: bool = False
    accuracy_p95_mm: float | None = Field(default=None, ge=0.0)
    clear_regions: tuple[str, ...] = ()
    occupied_regions: tuple[str, ...] = ()
    #: Never merged into `clear_regions`, at any cap. See the module docstring.
    unknown_regions: tuple[str, ...] = ()
    needs_recalibration: bool = False
    drift_score: float = Field(default=0.0, ge=0.0)


class ThingView(BaseModel):
    """One thing on the desk, and how well the desk could have known it was there."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    #: Already fenced for a prompt when it came from a model, plain when the desk tracked it.
    label: str
    label_source: LabelSource
    confidence: float = Field(ge=0.0, le=1.0)
    position_mm: tuple[float, float] | None = None
    size_mm: tuple[float, float] | None = None
    #: How much of this thing's region fell on pixels normalization trusts. `None` for a
    #: tracked object, which is not measured this way — never `1.0`, which would claim it was.
    reliable_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    #: `None` for a tracked object: `WorldObject` carries a `datetime`, and a float seconds
    #: field here would either read a clock or invent a conversion.
    observed_at_s: float | None = None
    #: Which provider said so, for a model's benefit and an operator's disbelief.
    source_name: str = Field(min_length=1)
    #: `visible`, `occluded`, `lost` — the world model's own word. `None` for a model's
    #: opinion, which has no notion of having seen something before.
    visibility: str | None = None


class ScreenView(BaseModel):
    """What a screen reader could see, and how it came to see it. Stage 10 fills this."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    app_name: str | None = None
    window_title: str | None = None
    #: Fenced text, because everything on a screen is something somebody else wrote.
    summary: str | None = None
    #: How this was read. `tree` is an application saying what its own controls are; `pixels` is
    #: an inference about some colours; `operator` is a person having said so. A `Literal` rather
    #: than `core.computer.models.Basis`, because `core/agent/` ships in the industrial artefact
    #: and `core/computer/` is not in it — the vocabulary is shared, the import is not.
    basis: Literal["tree", "pixels", "operator"] = "pixels"
    observed_at_s: float = Field(ge=0.0)
    source_name: str = Field(min_length=1)


class LinkView(BaseModel):
    """One believed correspondence between something on the desk and something on a screen.

    A *claim*, and the two fields that say how good a claim it is travel with it: `basis` is why
    anybody believes it and `confidence` is how strongly. Neither is ever folded away — a model
    shown a link with the reasoning stripped off has been shown a fact.

    `basis` is a `Literal` rather than `core.fusion.models.LinkBasis` for exactly the reason
    `ScreenView.basis` is one: `core/agent/` ships in the industrial artefact and `core/fusion/`
    is not in it, so the vocabulary is shared and the import is not.

    There is deliberately no field here for an outcome, a verdict or an instruction. A link is a
    hypothesis about two things being the same thing, and Stage 11's gate is that no
    screen-derived value reaches a `Verdict`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    desk_object_id: str = Field(min_length=1)
    #: A per-session element **handle**, never a title, a selector or a path.
    screen_element: str = Field(min_length=1)
    basis: Literal[
        "serial_match",
        "spatial_proximity",
        "temporal_coincidence",
        "operator_confirmed",
        "model_suggested",
    ]
    #: Bounded 0–1 and carried as measured. Only a person's confirmation ever reaches 1.0.
    confidence: float = Field(ge=0.0, le=1.0)
    observed_at_s: float = Field(ge=0.0)
    #: Whether a person said so. A separate field from `basis` carrying the same news, because
    #: this is the one thing about a link a model must not be able to overlook.
    operator_confirmed: bool = False
    #: The two endpoints' own words, already fenced. Display text, never something to act on.
    description: str | None = None


class ProcedureView(BaseModel):
    """The work instruction on the desk, and what verification has said about it.

    `verdicts` is a tuple of pairs rather than a mapping so that it cannot be written to, and
    its values are whatever `VerificationService` returned. There is no field here an
    `Outcome` could be constructed into.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    digest: str | None = None
    step_id: str | None = None
    step_ordinal: int | None = Field(default=None, ge=1)
    step_title: str | None = None
    step_instruction: str | None = None
    verdicts: tuple[tuple[str, str], ...] = ()

    def verdict_for(self, step_id: str) -> str | None:
        """Whatever the service said about `step_id`, or `None` if it said nothing."""
        return next((text for name, text in self.verdicts if name == step_id), None)


class MemoryEntryView(BaseModel):
    """One remembered line, and who wrote it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    text: str
    #: `summariser`, `model` or `operator`. Carried through so a model-authored line cannot be
    #: mistaken for something the desk measured.
    authored_by: str = Field(min_length=1)
    written_at_s: float = Field(ge=0.0)


class MemoryView(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    entries: tuple[MemoryEntryView, ...] = ()


class DropReport(BaseModel):
    """What did not fit. A context that truncated silently would lie by omission."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    things: int = Field(default=0, ge=0)
    memories: int = Field(default=0, ge=0)
    regions: int = Field(default=0, ge=0)
    links: int = Field(default=0, ge=0)
    #: Why anything was dropped, when something was. `None` when nothing was.
    reason: str | None = Field(default=None, min_length=1)

    @property
    def anything(self) -> bool:
        return bool(self.things or self.memories or self.regions or self.links)


class SpatialContext(BaseModel):
    """One assembled, versioned picture of this desk, as a model will see it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Moves by exactly one when the desk's state moves, and not when the clock does. See
    #: `ContextVersioner`.
    context_version: int = Field(ge=0)
    observed_at_s: float = Field(ge=0.0)
    operator: OperatorView
    workspace: WorkspaceView
    things: tuple[ThingView, ...] = ()
    screen: ScreenView | None = None
    #: What this desk believes connects the bench to the screen. Empty on every desk that reads
    #: no screen, which is not the same statement as "nothing is connected" — the reason there
    #: are none is `FusionRuntime.reason`, at the edge, because it is a `core.fusion` value.
    links: tuple[LinkView, ...] = ()
    procedure: ProcedureView | None = None
    memory: MemoryView
    dropped: DropReport


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _thing_from_object(item: ObjectLike) -> ThingView:
    return ThingView(
        id=item.id,
        label=_truncate(item.label, MAX_LABEL_CHARS),
        label_source=LabelSource.object_tracker,
        confidence=item.confidence,
        position_mm=item.position_2d,
        size_mm=item.dimensions_2d,
        reliable_fraction=None,
        observed_at_s=None,
        source_name="world_model",
        visibility=item.visibility,
    )


def _thing_from_perceived(index: int, provider: str, item: PerceivedLike) -> ThingView:
    bounds = item.bounds_mm
    return ThingView(
        id=f"perceived-{provider}-{index}",
        label=_truncate(item.label.for_prompt(), MAX_LABEL_CHARS),
        label_source=LabelSource.vision_model,
        confidence=item.confidence,
        position_mm=(bounds.x_mm, bounds.y_mm),
        size_mm=(bounds.w_mm, bounds.h_mm),
        reliable_fraction=item.reliable_fraction,
        observed_at_s=item.observed_at_s,
        source_name=item.provider,
    )


def _workspace(state: DeskSenseState | None, max_regions: int) -> tuple[WorkspaceView, int]:
    if state is None:
        return WorkspaceView(), 0
    unknown = tuple(r.id for r in state.regions if r.occupancy is Occupancy.unknown)
    occupied = tuple(r.id for r in state.regions if r.occupancy is Occupancy.occupied)
    clear = tuple(r.id for r in state.regions if r.occupancy is Occupancy.free)
    dropped = 0
    if len(unknown) + len(occupied) + len(clear) > max_regions:
        # Unknown first, then occupied, then clear: losing "we cannot see there" is the one
        # truncation that could put a panel on top of somebody's part.
        budget = max(max_regions, len(unknown))
        kept_unknown = unknown[:budget]
        remaining = max(0, budget - len(kept_unknown))
        kept_occupied = occupied[:remaining]
        remaining -= len(kept_occupied)
        kept_clear = clear[:remaining]
        dropped = (len(unknown) + len(occupied) + len(clear)) - (
            len(kept_unknown) + len(kept_occupied) + len(kept_clear)
        )
        unknown, occupied, clear = kept_unknown, kept_occupied, kept_clear
    view = WorkspaceView(
        desk_id=state.desk_id,
        calibration_id=state.calibration_id,
        calibration_measured=state.scale_source is not ScaleSource.assumed,
        accuracy_p95_mm=state.accuracy.p95_mm,
        clear_regions=clear,
        occupied_regions=occupied,
        unknown_regions=unknown,
        needs_recalibration=state.needs_recalibration,
        drift_score=state.drift_score,
    )
    return view, dropped


def _operator(world: WorldSource) -> OperatorView:
    hands = tuple(world.hands.values())
    body = world.bodies.get()
    return OperatorView(
        present=body is not None,
        pose_available=body is not None,
        pose_has_world_frame=body is not None and body.has_3d,
        hand_count=len(hands),
        hands_with_world_frame=sum(1 for hand in hands if hand.has_3d),
        attributed_hand_count=0 if body is None else len(body.hand_ids),
    )


def _procedure(guidance: GuidanceSource | None, verdicts: VerdictSource | None) -> ProcedureView | None:
    if guidance is None:
        return None
    step = guidance.current_step
    if guidance.procedure_digest is None and step is None:
        return None
    return ProcedureView(
        digest=guidance.procedure_digest,
        step_id=None if step is None else step.id,
        step_ordinal=None if step is None else step.ordinal,
        step_title=None if step is None else step.title,
        step_instruction=None if step is None else step.instruction,
        verdicts=() if verdicts is None else verdicts.step_verdicts(),
    )


def assemble(
    *,
    world: WorldSource,
    desk_sense: DeskSource | None = None,
    guidance: GuidanceSource | None = None,
    verification: VerdictSource | None = None,
    screen: ScreenView | None = None,
    links: Sequence[LinkView] = (),
    memory: Sequence[MemoryLike] = (),
    now_s: float,
    version: int = 0,
    max_things: int = MAX_THINGS_IN_CONTEXT,
    max_memories: int = MAX_MEMORIES_IN_CONTEXT,
    max_links: int = MAX_LINKS_IN_CONTEXT,
    max_regions: int = 64,
    max_bytes: int = MAX_SERIALISED_BYTES,
) -> SpatialContext:
    """Build one `SpatialContext` from the owners. Pure: no clock, no socket, no file.

    Every argument is an owner of the state it contributes. `now_s` and `version` are handed
    in for the same reason time is injected throughout `core/do/` — a function that read the
    clock could not be replayed.
    """
    workspace, regions_dropped = _workspace(None if desk_sense is None else desk_sense.state, max_regions)

    tracked = [_thing_from_object(item) for item in world.objects.all()]
    understanding = world.understanding
    perceived: list[ThingView] = []
    if understanding is not None and understanding.refusal is None:
        perceived = [
            _thing_from_perceived(index, understanding.provider, item)
            for index, item in enumerate(understanding.things)
        ]
    # Measurements before guesses; within the guesses, newest first, so the oldest opinion is
    # the first thing the cap takes.
    perceived.sort(key=lambda view: -(view.observed_at_s or 0.0))
    ordered = tracked + perceived
    things = tuple(ordered[:max_things])
    things_dropped = len(ordered) - len(things)

    entries = tuple(
        MemoryEntryView(
            id=record.id,
            text=_truncate(record.text, MAX_MEMORY_CHARS),
            authored_by=str(record.authored_by),
            written_at_s=record.written_at_s,
        )
        for record in memory[:max_memories]
    )
    memories_dropped = max(0, len(memory) - len(entries))

    # Strongest first, so the cap takes the weakest claim rather than whichever the correlators
    # happened to produce last.
    ranked = sorted(links, key=lambda link: (-link.confidence, link.id))
    kept_links = tuple(ranked[:max_links])
    links_dropped = len(ranked) - len(kept_links)

    context = SpatialContext(
        context_version=version,
        observed_at_s=now_s,
        operator=_operator(world),
        workspace=workspace,
        things=things,
        screen=screen,
        links=kept_links,
        procedure=_procedure(guidance, verification),
        memory=MemoryView(entries=entries),
        dropped=_report(
            things_dropped, memories_dropped, regions_dropped, links_dropped, reason=None
        ),
    )
    return _fit(context, max_bytes)


def _report(
    things: int, memories: int, regions: int, links: int, *, reason: str | None
) -> DropReport:
    if things or memories or regions or links:
        return DropReport(
            things=things,
            memories=memories,
            regions=regions,
            links=links,
            reason=reason or "context caps applied",
        )
    return DropReport()


def _fit(context: SpatialContext, max_bytes: int) -> SpatialContext:
    """Drop memories, then things, until the serialised context fits. Count every drop."""
    current = context
    while len(current.model_dump_json()) >= max_bytes:
        if current.memory.entries:
            kept = current.memory.entries[:-1]
            current = current.model_copy(
                update={
                    "memory": MemoryView(entries=kept),
                    "dropped": _report(
                        current.dropped.things,
                        current.dropped.memories + 1,
                        current.dropped.regions,
                        current.dropped.links,
                        reason="serialised context exceeded the byte ceiling",
                    ),
                }
            )
            continue
        if current.things:
            current = current.model_copy(
                update={
                    "things": current.things[:-1],
                    "dropped": _report(
                        current.dropped.things + 1,
                        current.dropped.memories,
                        current.dropped.regions,
                        current.dropped.links,
                        reason="serialised context exceeded the byte ceiling",
                    ),
                }
            )
            continue
        break
    return current


def state_fingerprint(context: SpatialContext) -> str:
    """A digest of everything in a context *except* its version and the moment it was taken.

    This is what makes "stale is stale" enforceable: the clock moving is not the desk moving,
    so `observed_at_s` is excluded, and the version cannot depend on itself.
    """
    payload = context.model_dump_json(exclude={"context_version", "observed_at_s"})
    return sha256(payload.encode("utf-8")).hexdigest()


class ContextVersioner:
    """Holds the version counter, and nothing else.

    The counter moves by exactly one when the fingerprint changes, and does not move when the
    same desk is assembled twice. A version that ticked per assembly would make every context
    look new, and §18.6's rule that a stale answer is dropped would never fire.
    """

    def __init__(self, *, version: int = 0) -> None:
        self._version = version
        self._fingerprint: str | None = None

    @property
    def version(self) -> int:
        return self._version

    def next(self, candidate: SpatialContext) -> SpatialContext:
        """Stamp `candidate` with the version its own state has earned."""
        fingerprint = state_fingerprint(candidate)
        if self._fingerprint is None:
            self._fingerprint = fingerprint
        elif fingerprint != self._fingerprint:
            self._fingerprint = fingerprint
            self._version += 1
        return candidate.model_copy(update={"context_version": self._version})
