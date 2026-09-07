"""The four observer views `proactive_runtime` could not assemble, and where each one is read.

Stage 12 shipped six observers and reached two of them. The other four each needed a view built
from a runtime this seam had no honest way to read, and the carry-forward said so rather than
approximating one. This module is that reading, and it is a module of its own because
`proactive_runtime.py` is at the 400-line budget.

Four decisions, and they are the same decision four times: **noticing must not be the thing that
builds a subsystem.**

- Every source is read out of the runtime *that already holds it* — `context.verify.service`,
  `context.guidance.controller`, `context.fusion.store` — never through `verification_service()`
  or `guidance_controller()`, which construct. A desk with no unit started, no procedure loaded
  and no fusion store yields four empty views and touches nothing, which is what makes a quiet
  desk's zero a measurement rather than a side effect of not having looked.
- `core.proactive` is imported inside each function, exactly as `proactive_runtime` does it: the
  industrial manifest excludes the package, and this module ships in every edition.
- A rectangle is `None` when nothing measured one. An unlocalised part has no position by
  definition, so `part_views` carries bounds only for the parts the detector *did* place — the
  ones no suggestion is made about. `present.py` says the sentence anyway with the absence
  marked, and a `(0, 0)` rectangle would be a ring drawn confidently over the wrong desk.
- Nothing here judges. `ObservedVerdict` carries no `Outcome` — that is the Stage 5.5 → 6A gate
  arriving at the last package in the platform — so the one thing this module decides is whether
  a standing verdict still needs a person, which is a question about *who*, not about *what*.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from apps.spatial_server.verify_runtime import judged_steps, step_signed_off

if TYPE_CHECKING:  # pragma: no cover - import cycle, and no industrial build has this package
    from apps.spatial_server.context import ServerContext
    from core.desk_sense.models import DeskSenseState
    from core.guidance.catalogue import PartCatalogue
    from core.guidance.models import PartId, Point, Procedure, StepId
    from core.proactive.notice import (
        ObservedCell,
        ObservedLink,
        ObservedPart,
        ObservedProcedure,
        ObservedVerdict,
    )
    from core.surface.scene import RectMM
    from core.world.models import WorldObject


def cell_views(state: DeskSenseState | None) -> tuple[ObservedCell, ...]:
    """Desk Sense's own regions as observer views. `unknown` survives as a field of its own.

    The one metres→millimetres conversion on this path, at the edge where every other one is.
    Takes the state rather than the context: whoever calls this has already read it the way
    `proactive_runtime._desk_state` reads it, and a second reader would be a second chance to
    open the camera.
    """
    from core.desk_sense.models import Occupancy
    from core.proactive.notice import ObservedCell
    from core.surface.scene import RectMM

    if state is None:
        return ()
    views: list[ObservedCell] = []
    for region in state.regions:
        x_m, y_m, w_m, h_m = region.bounds_m
        views.append(
            ObservedCell(
                id=region.id,
                bounds=RectMM(
                    x_mm=x_m * 1000.0, y_mm=y_m * 1000.0, w_mm=w_m * 1000.0, h_mm=h_m * 1000.0
                ),
                occupied=region.occupancy is Occupancy.occupied,
                # Never folded into `occupied`: "we cannot see there" is an observation about the
                # camera, and the desk does not interrupt anybody over one.
                unknown=region.occupancy is Occupancy.unknown,
            )
        )
    return tuple(views)


def verdict_views(context: ServerContext) -> tuple[ObservedVerdict, ...]:
    """One view per step the open record has judged, and whether a person still owes it an answer.

    `unresolved` is the standing verdict being something other than a `PASS` *and* nobody having
    signed it. Both halves are needed: a `FAIL` an approver overturned is decided, and a step
    whose last entry is a machine `UNCERTAIN` is not — and a runtime that looked only at the
    outcome would keep interrupting somebody about a step they had already resolved.
    """
    from core.proactive.notice import ObservedVerdict

    controller = context.guidance.controller
    procedure = None if controller is None else controller.procedure
    return tuple(
        ObservedVerdict(
            step_id=step_id,
            # The authored region, and only that: a rectangle centred on a marker sighting is
            # where a *part* was seen, and a verdict is about a step.
            bounds=_authored_region(procedure, step_id),
            unresolved=unresolved,
        )
        for step_id, unresolved in judged_steps(context)
    )


def link_views(context: ServerContext) -> tuple[ObservedLink, ...]:
    """Every link the bounded store holds, with the desk end's rectangle when it has one.

    `confirmed` is `link.basis is LinkBasis.operator_confirmed` and not a threshold, which is the
    rule `notice_confirmed_links` exists to enforce: `BASIS_CEILING`'s bands are non-overlapping
    so that "did a person say so" is answerable without comparing a confidence to a number.
    """
    from core.fusion.models import LinkBasis
    from core.proactive.notice import ObservedLink

    store = context.fusion.store
    if store is None:
        return ()
    objects = {item.id: item for item in context.world.objects.all()}
    return tuple(
        ObservedLink(
            id=link.id,
            bounds=_object_bounds(objects.get(link.desk_object_id)),
            confirmed=link.basis is LinkBasis.operator_confirmed,
        )
        for link in store.links()
    )


def procedure_view(context: ServerContext) -> ObservedProcedure | None:
    """Where the loaded procedure is, and whether it is waiting on a person rather than on itself.

    `awaiting_operator` is the step's *authored* observation kind being `operator_confirm` with no
    `PASS` standing against it. Deliberately not "the advance gate is refusing": the gate refuses
    a step nobody has checked yet, which is every step in progress — a suggestion on that is a
    suggestion at every ordinal, which is the near-miss `notice_procedure_position` names.
    """
    from core.proactive.notice import ObservedProcedure

    controller = context.guidance.controller
    if controller is None:
        return None
    procedure = controller.procedure
    step = controller.current_step
    if procedure is None or step is None:
        return None
    return ObservedProcedure(
        step_id=step.id,
        ordinal=step.ordinal,
        total=len(procedure.steps),
        awaiting_operator=(
            step.expected_observation.kind == "operator_confirm"
            and not step_signed_off(context, step.id)
        ),
    )


def part_views(context: ServerContext) -> tuple[ObservedPart, ...]:
    """This step's parts, as the last marker pass left them.

    `()` when no pass has run, which is every desk in this repository: detection needs a
    normalized frame, a frame needs a projector raster, and `GuidanceController.localisation` is
    `None` until one exists. That empty tuple is the honest answer — "we have not looked" is not
    "every part is missing", and the second reading would put a ring on the desk for each part of
    each step of every procedure loaded on a bench with no camera.
    """
    from core.proactive.notice import ObservedPart

    controller = context.guidance.controller
    if controller is None:
        return ()
    localisation = controller.localisation
    catalogue = controller.catalogue
    step = controller.current_step
    if localisation is None or catalogue is None or step is None:
        return ()
    views: list[ObservedPart] = []
    for part_id in step.parts:
        position = localisation.position(part_id)
        reason = localisation.reason_for(part_id)
        views.append(
            ObservedPart(
                id=part_id,
                bounds=_part_bounds(catalogue, part_id, position),
                localised=position is not None,
                # The reason's value, as a plain id-shaped string. An absence with no reason is
                # not noticed at all — see `notice_unlocalised_parts`.
                unlocalised_reason=None if reason is None else reason.value,
            )
        )
    return tuple(views)


def _authored_region(procedure: Procedure | None, step_id: StepId) -> RectMM | None:
    """A step's authored `region_mm`, or `None` because nobody wrote one down."""
    if procedure is None:
        return None
    for step in procedure.steps:
        if step.id == step_id:
            return step.expected_observation.region_mm
    return None


def _object_bounds(item: WorldObject | None) -> RectMM | None:
    """A world object's rectangle in desk millimetres, centred on its position.

    `position_2d` and `dimensions_2d` are millimetres, which is the reading
    `core.agent.context._thing_from_object` already gives them — not a second convention. An
    object carrying one and not the other has no rectangle, rather than a rectangle of a guessed
    size.
    """
    from core.surface.scene import RectMM

    if item is None:
        return None
    position = item.position_2d
    size = item.dimensions_2d
    if position is None or size is None:
        return None
    return RectMM(
        x_mm=position[0] - size[0] / 2.0,
        y_mm=position[1] - size[1] / 2.0,
        w_mm=size[0],
        h_mm=size[1],
    )


def _part_bounds(
    catalogue: PartCatalogue, part_id: PartId, position: Point | None
) -> RectMM | None:
    """The part's own outline bounds centred on where its marker was seen.

    The same construction `core.verify.base._resolve_region` makes, and for the same stated
    reason: never the desk origin, which is what a `(0, 0)` default would point at while
    appearing to work. `None` when there is no sighting.
    """
    from core.surface.scene import RectMM

    if position is None:
        return None
    try:
        bounds = catalogue.bounds_mm(part_id)
    except KeyError:
        return None
    return RectMM(
        x_mm=position[0] - bounds.w_mm / 2.0,
        y_mm=position[1] - bounds.h_mm / 2.0,
        w_mm=bounds.w_mm,
        h_mm=bounds.h_mm,
    )


__all__ = ["cell_views", "link_views", "part_views", "procedure_view", "verdict_views"]
