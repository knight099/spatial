"""What the desk noticed, what it chose to say, and what it deliberately kept quiet about.

One `ServerContext` field, `proactive`, following `do`, `listen`, `guidance`, `verify`, `advisor`,
`shell`, `cast`, `agent`, `computer` and `fusion` for the same reason those are fields rather than
`cached_property`s: `context.py` is at its size limit.

Five seams are deliberately explicit:

- **`core.proactive` is imported inside the functions that need it.** The industrial manifest
  excludes the package and `scripts/build_edition.py` does not copy it, while this module ships in
  every edition because `routes/__init__.py` imports the route that reads it. Deferred behind
  `proactive_enabled`, an industrial station that turned proactive assistance on gets an
  `ImportError` at start-up rather than a desk that half works — the fail-closed seam the build
  lists, the same trade `fusion_runtime.py` and `computer_runtime.py` make.

- **It rides the slow loop, and nothing else.** `refresh_proactive` is called from
  `perception_cycle`, after `refresh_fusion` (a confirmed link is one of the six bases) and never
  from `fast_loop`. A suggestion is a sentence somebody has to read standing up; re-deciding one at
  camera rate would be a flicker, and the interruption budget's own gap is measured in tens of
  seconds anyway. No row is added to `STAGE0_BUDGETS`, which stays at seven.

- **Nothing here acts.** This module notices, says and offers. `core.proactive.accept` is the only
  thing that reaches the gateway, and it is reached from a skill request an operator made — the
  ledger lives here so one bench has one held acceptance, and nothing in this file calls
  `accept` or `settle`.

- **What cannot be offered is stated, not approximated.** Two bases map to a skill that is always
  registered; the other four are *said and not offered*, because there is no registered skill whose
  argument this desk could compose from the observation. An offer naming a skill nobody registered
  is an offer nobody could accept, and inventing one would put a button on the desk that is refused
  when pressed. `basis_unoffered` is the sentence, and the route publishes it.

- **What it counts, it counts by number.** Through `pilot_runtime.pilot_sink`: `suggestion_made`
  once per suggestion actually put on the desk, and `suggestion_suppressed` for each one it chose
  not to say, naming the budget's own `SuppressionReason` or this module's `CROWDED_OUT`. The
  *sentence* never travels — only the basis and `Suggestion.basis_detail`, validated to be an
  identifier. `suggestion_accepted` and `suggestion_declined` are written by
  `proactive_accept.OfferAnswers`, which is the one caller of `core.proactive.accept` — not from
  here, because this module notices and that one acts. So §21 item 5's real number, accepted over
  made, has both halves, and both are counted at the moment the desk was answered out loud.

All six observers are wired. Each source is read out of the runtime that *already* holds it —
`SpatialWorld.timeline` on every desk, and Desk Sense, verification, guidance and fusion only if
something else built them, because reading `context.desk_sense` opens the camera and
`agent_runtime.py` established that noticing must not be what turns one on. The four views this
module could not assemble at Stage 12 are in `proactive_views.py`, which states where each is read
and why an empty one is an answer rather than a gap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from apps.spatial_server.pilot_runtime import pilot_sink
from core.config import settings

if TYPE_CHECKING:  # pragma: no cover - import cycle, and no industrial build has this package
    from apps.spatial_server.context import ServerContext
    from core.desk_sense.models import DeskSenseState
    from core.do.registry import SkillRegistry
    from core.proactive.accept import AcceptanceLedger
    from core.proactive.budget import InterruptionBudget, SuppressionReason
    from core.proactive.models import Offer, Suggestion, SuggestionBuilder
    from core.proactive.present import Presentation
    from core.surface.scene import RectMM

DISABLED = "proactive assistance is off on this desk (proactive_enabled)"
NO_GATEWAY = (
    "this desk has no gateway, so nothing can be offered: an offer names a registered skill, and "
    "an unprovisioned desk has no registry to read a tier from; see /api/do/state"
)
NO_DESK_STATE = (
    "no desk observation has been made yet, so no occupancy cell has a rectangle to point at"
)
BASIS_UNOFFERED = (
    "said and not offered: no registered skill takes an argument this desk could compose from "
    "that observation, and an offer naming an unregistered skill is one nobody could accept"
)

#: How many suggestions may be outstanding at once. Three, and the bound is the point rather than
#: the number: a fourth ring on the desk is a fourth thing competing with the work.
MAX_OUTSTANDING = 3

#: How long an outstanding suggestion survives without being accepted or declined. Two minutes,
#: after which the desk takes it off the desk rather than leaving a ring over a bolt somebody has
#: already dealt with.
OUTSTANDING_TTL_S = 120.0

#: The rule a `suggestion_suppressed` line names when the budget permitted a suggestion and there
#: was no room for it. Not a `SuppressionReason`: no rule in `core.proactive.budget` refused this
#: one, and borrowing one of its names would put a decision the budget did not make inside the
#: numbers somebody tunes the budget by.
CROWDED_OUT = "outstanding_full"

#: Which skill each basis would offer. Keyed by the basis's **value**, not by `SuggestionBasis`:
#: this module may not import `core.proactive` at import time, and a string key is what a deferred
#: seam can hold. Both are registered by `register_builtin_skills` on every desk, so a mapped
#: basis is offerable whenever there is a gateway at all. The tier is still read off the registry
#: by `offer_for` — a mapping to a name is not a claim about risk.
SKILL_BY_BASIS: dict[str, str] = {
    "occupancy_change": "surface.move_panel",
    "procedure_position": "sop.advance",
}


@dataclass
class Outstanding:
    """One suggestion the desk has said, with the offer it made about it if it made one.

    Held here rather than in `core/proactive/`: it is a *server* bookkeeping row, pairing what is
    currently on the desk with what a person could accept. The `Offer` inside it still holds no
    handle — that is `models.py`'s rule and an architecture test walks its fields.
    """

    presentation: Presentation
    offer: Offer | None
    made_at_s: float
    #: The basis's **value** and the identifier of the thing observed, as plain strings, so the pilot
    #: counters can be written without this module naming `SuggestionBasis` and nothing downstream
    #: reaches back for the `Suggestion`. `Presentation` holds neither — it holds what to draw.
    #: Neither carries a default: a counter keyed on `""` counts nothing and reads as something.
    basis: str
    basis_detail: str


@dataclass
class ProactiveRuntime:
    """The observers, the budget, the outstanding suggestions, and the reason there are none.

    The counters are the falsifiable half. An absence of suggestions is equally consistent with a
    working budget and with an observer that never fired, so `noticed`, `said` and the budget's own
    `suppressed_by_reason` are all published: a quiet desk has to be able to say which of the two
    it is.
    """

    budget: InterruptionBudget | None = None
    builder: SuggestionBuilder | None = None
    #: One held acceptance per bench. Here so the two skills a later stage may add share it.
    ledger: AcceptanceLedger | None = None
    outstanding: tuple[Outstanding, ...] = ()
    unavailable: str | None = None
    #: Why nothing can be *offered*, when suggestions can still be said. A sentence, because it
    #: names a missing gateway rather than a state of the desk.
    offers_unavailable: str | None = NO_GATEWAY
    #: Why four of the six bases are said rather than offered.
    basis_unoffered: str = BASIS_UNOFFERED
    #: Why the occupancy observer produced nothing, when it produced nothing.
    occupancy_unavailable: str | None = NO_DESK_STATE
    built: bool = False
    #: Cycles this ran. Zero on a desk with it off, which is what makes zero suggestions a
    #: measurement rather than a default.
    cycles: int = 0
    #: Suggestions the observers produced, before the budget saw any of them.
    noticed: int = 0
    #: Suggestions the budget permitted and the desk put on the desk.
    said: int = 0
    #: Of those, how many carried an offer.
    offered: int = 0
    #: Outstanding rows taken down because their time ran out.
    expired: int = 0
    #: Suggestions the budget permitted that there was no room for. Counted apart from a
    #: suppression: the budget said yes and the desk still stayed quiet, and a reader who could
    #: not tell those apart would tune the wrong number.
    crowded_out: int = 0
    last_said_at_s: float | None = None
    _registry: SkillRegistry | None = field(default=None, repr=False)

    def ensure(self, context: ServerContext) -> InterruptionBudget | None:
        """Build the budget, the builder and the ledger once, or record the refusal once."""
        if self.built:
            return self.budget
        self.built = True
        if not settings.proactive_enabled:
            self.unavailable = DISABLED
            return None
        from core.proactive.accept import AcceptanceLedger
        from core.proactive.budget import InterruptionBudget
        from core.proactive.models import SuggestionBuilder

        self.budget = InterruptionBudget(
            max_per_minute=settings.proactive_max_per_minute,
            min_gap_s=settings.proactive_min_gap_s,
            silence_during_consequential=settings.proactive_silence_during_consequential,
        )
        self.builder = SuggestionBuilder()
        self.ledger = AcceptanceLedger()
        self.unavailable = None
        return self.budget

    def registry(self, context: ServerContext) -> SkillRegistry | None:
        """The one registry, or `None` on a desk with no gateway.

        `context.do.registry` rather than a second `SkillRegistry` built here: two registries would
        be two answers about a skill's tier, and the tier is exactly what an offer must not restate.
        """
        if self._registry is None:
            context.do.ensure(context)
            self._registry = context.do.registry
        self.offers_unavailable = None if self._registry is not None else NO_GATEWAY
        return self._registry

    def silent_because(self, *, now_s: float) -> SuppressionReason | None:
        """Why the desk would refuse anything right now, or `None`. A read; nothing is counted."""
        if self.budget is None:
            return None
        return self.budget.silent_because(now_s=now_s)


def desk_rect() -> RectMM:
    """The desk, in millimetres, from the one setting that states its size.

    The single metres→millimetres conversion in this stage, and it is at the edge where every other
    one is: `core/proactive/` is millimetres throughout.
    """
    from core.surface.scene import RectMM

    width_m, height_m = settings.desk_size_m
    return RectMM(x_mm=0.0, y_mm=0.0, w_mm=width_m * 1000.0, h_mm=height_m * 1000.0)


def _desk_state(context: ServerContext) -> DeskSenseState | None:
    """The last desk observation, if something else already built the service.

    `context.__dict__.get` rather than `context.desk_sense`, the way `agent_runtime.py` reads it:
    the property opens the camera to learn its resolution, and noticing must not be the thing that
    turns a camera on.
    """
    service = context.__dict__.get("desk_sense")
    if service is None:
        return None
    state: DeskSenseState | None = service.state
    return state


def _notice(
    context: ServerContext, runtime: ProactiveRuntime, *, now_s: float
) -> tuple[tuple[Suggestion, RectMM | None], ...]:
    """Every suggestion all six observers produce, each with the rectangle it points at."""
    from apps.spatial_server.proactive_views import (
        cell_views,
        link_views,
        part_views,
        procedure_view,
        verdict_views,
    )
    from core.proactive.notice import (
        bounds_of,
        notice_confirmed_links,
        notice_lost_objects,
        notice_occupied_cells,
        notice_procedure_position,
        notice_unlocalised_parts,
        notice_unresolved_verdicts,
    )

    builder = runtime.builder
    if builder is None:  # pragma: no cover - `ensure` builds it with the budget
        return ()
    state = _desk_state(context)
    runtime.occupancy_unavailable = None if state is not None else NO_DESK_STATE
    cells = cell_views(state)
    # Read from the runtimes that already hold them, never through a builder — see
    # `proactive_views`. Each is empty on a desk that has not started a unit, loaded a procedure
    # or read a screen, which is every desk in this repository.
    verdicts = verdict_views(context)
    links = link_views(context)
    procedure = procedure_view(context)
    parts = part_views(context)
    produced = (
        notice_lost_objects(context.world.timeline.since(0.0), builder=builder, now_s=now_s)
        + notice_occupied_cells(cells, builder=builder, now_s=now_s)
        + notice_unresolved_verdicts(verdicts, builder=builder, now_s=now_s)
        + notice_confirmed_links(links, builder=builder, now_s=now_s)
        + notice_procedure_position(procedure, builder=builder, now_s=now_s)
        + notice_unlocalised_parts(parts, builder=builder, now_s=now_s)
    )
    return tuple(
        (
            suggestion,
            bounds_of(suggestion, cells=cells, verdicts=verdicts, links=links, parts=parts),
        )
        for suggestion in produced
    )


def _offer(
    suggestion: Suggestion, *, registry: SkillRegistry | None, now_s: float
) -> Offer | None:
    """An offer about this suggestion, or `None` because there is nothing to offer.

    `None` in two situations that are one answer to a caller: no gateway, so no registry to read a
    tier from, or a basis this desk has no skill for. Both are stated as sentences on the runtime,
    because a reader seeing suggestions and no offers would otherwise conclude the desk refuses to
    act rather than that it has nothing to act with.
    """
    from core.proactive.models import offer_for

    if registry is None:
        return None
    skill = SKILL_BY_BASIS.get(suggestion.basis.value)
    if skill is None:
        return None
    return offer_for(suggestion, skill=skill, registry=registry, now_s=now_s)


async def refresh_proactive(context: ServerContext, *, now_s: float) -> None:
    """One noticing pass. Never raises into the loop, and never acts.

    Costs one comparison until `proactive_enabled`: an unconfigured desk builds no budget, reads no
    timeline and writes nothing to the scene, which is what makes zero suggestions a measurement.
    """
    runtime = context.proactive
    budget = runtime.ensure(context)
    if budget is None:
        return
    from core.listen.notice import SceneStorePresenter
    from core.proactive.present import hide, present, show

    runtime.cycles += 1
    presenter = SceneStorePresenter(context.scene_store)

    # Take down what has run out of time first, so a ring over a bolt somebody dealt with two
    # minutes ago is gone before anything new is decided.
    kept: list[Outstanding] = []
    gone: list[Outstanding] = []
    for item in runtime.outstanding:
        (kept if now_s - item.made_at_s < OUTSTANDING_TTL_S else gone).append(item)
    if gone:
        runtime.expired += len(gone)
        hide([item.presentation for item in gone], presenter=presenter)
    runtime.outstanding = tuple(kept)

    # An action a person is part-way through confirming silences the desk. The tier comes from the
    # held offer, which read it off the registry — never from how the idea arose.
    held = None if runtime.ledger is None else runtime.ledger.held
    budget.note_hold(tier=None if held is None else held.offer.tier)

    registry = runtime.registry(context)
    pilot = pilot_sink(context)
    already = {item.presentation.suggestion_id for item in runtime.outstanding}
    fresh: list[Outstanding] = []
    for suggestion, bounds in _notice(context, runtime, now_s=now_s):
        runtime.noticed += 1
        if suggestion.id in already:
            continue
        permission = budget.permits(suggestion, now_s=now_s)
        if not permission.permitted:
            if pilot is not None and permission.refused_by is not None:
                pilot.note_suggestion_suppressed(
                    suggestion.basis.value, permission.refused_by.value, now_s
                )
            continue
        if len(runtime.outstanding) + len(fresh) >= MAX_OUTSTANDING:
            runtime.crowded_out += 1
            # A suppression the budget did not decide: it said yes and there was no room. Recorded
            # under this kind because it is still something the desk chose not to say, and with a
            # rule of its own so the two are never added together while tuning either.
            if pilot is not None:
                pilot.note_suggestion_suppressed(suggestion.basis.value, CROWDED_OUT, now_s)
            continue
        fresh.append(
            Outstanding(
                presentation=present(suggestion, bounds=bounds, desk=desk_rect()),
                offer=_offer(suggestion, registry=registry, now_s=now_s),
                made_at_s=now_s,
                basis=suggestion.basis.value,
                basis_detail=suggestion.basis_detail,
            )
        )
    if not fresh:
        return
    show([item.presentation for item in fresh], presenter=presenter)
    if pilot is not None:
        for item in fresh:
            # After `show`, so a line saying the desk spoke is written only once it has. The
            # sentence itself is not passed: `basis_detail` is validated to be the identifier of the
            # thing observed, which is what makes "no utterance reaches telemetry" structural.
            pilot.note_suggestion_made(item.basis, item.basis_detail, now_s)
    runtime.outstanding = (*runtime.outstanding, *fresh)
    runtime.said += len(fresh)
    runtime.offered += sum(1 for item in fresh if item.offer is not None)
    runtime.last_said_at_s = now_s


__all__ = [
    "BASIS_UNOFFERED",
    "CROWDED_OUT",
    "DISABLED",
    "MAX_OUTSTANDING",
    "NO_DESK_STATE",
    "NO_GATEWAY",
    "OUTSTANDING_TTL_S",
    "SKILL_BY_BASIS",
    "Outstanding",
    "ProactiveRuntime",
    "desk_rect",
    "refresh_proactive",
]
