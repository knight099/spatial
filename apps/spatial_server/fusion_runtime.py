"""What this desk believes connects the bench to the screen beside it.

One `ServerContext` field, `fusion`, following `do`, `listen`, `guidance`, `verify`, `advisor`,
`shell`, `cast`, `agent` and `computer` for the same reason those are fields rather than
`cached_property`s: `context.py` is at its size limit.

Four seams are deliberately explicit:

- **`core.fusion` is imported inside the functions that need it.** The industrial manifest
  excludes the package and `scripts/build_edition.py` does not copy it, while this module ships in
  every edition because `routes/__init__.py` imports the route that reads it. Deferred behind
  `fusion_enabled`, an industrial station that turned fusion on gets an `ImportError` at start-up
  rather than a desk that half works — the fail-closed seam the build lists, the same trade
  `computer_runtime.py` and `cast_runtime.py` make.

- **It rides the slow loop, and nothing else.** `refresh_fusion` is called from
  `perception_cycle`, after `refresh_understanding` and after `refresh_screen` (a link needs the
  screen this cycle read) and before `refresh_agent` (a turn is shown this cycle's links), and
  never from `fast_loop`. It is rate-limited again by `fusion_interval_s` on top of that: a link
  is a claim about two things being the same thing, and re-deciding one at camera rate makes a
  store churn rather than settle.

- **A link is a claim, and the runtime never upgrades one.** The correlators score, `LinkStore`
  holds, and only `fusion.confirm_link` through the gateway can make a link
  `operator_confirmed` — because only a person can say so. Nothing here writes a `Verdict`, a
  timeline event or a world field; the store sits *beside* the world, which is Task 4's decision.

- **What cannot be correlated is stated, not approximated.** Two whole bases are unreachable on
  this repository and each says why rather than being fudged into a number:

  `by_proximity` needs a screen element's position in *display* pixels. `WindowInfo.origin_px`
  carries one when a `core.computer.models.WindowGeometry` reported it, so proximity runs over the
  windows that were *placed* and over no others: an unplaced window is left out rather than
  centred on its display, because that coordinate is a placeholder and a 0.6-band spatial claim
  built out of one is the confident wrong answer the band exists to rank. Two sentences, because
  the halves fail differently — `NO_ELEMENT_GEOMETRY` is an adapter that reported no position,
  `NO_DISPLAY_POSE` a position with no tape-measured display to convert it through.

  `by_serial` needs a serial the camera decoded *off a particular object*, and nothing on this
  desk associates one with a `WorldObject`: `core.verify.identity.UnitIdentity` names the unit on
  the bench, not one of the things the camera happens to be tracking, and attaching it to every
  object would manufacture a serial match — the strongest basis there is — for each of them.

A desk with both halves reaches `by_proximity` at 0.6; every other desk reaches `by_coincidence`
and no further at 0.3, the weakest basis on purpose. No display on this machine has ever been
measured, so `pose_for` answers `None` and `NO_DISPLAY_POSE` is what a reader sees —
`docs/STATUS.md` records that.

`fusion_correlate` is deliberately absent from `STAGE0_BUDGETS`, which stays at seven rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from core.config import settings

if TYPE_CHECKING:  # pragma: no cover - import cycle, and no industrial build has this package
    from apps.spatial_server.context import ServerContext
    from core.agent.context import LinkView
    from core.do.registry import SkillRegistry
    from core.fusion.correlate import DeskObjectView
    from core.fusion.display import DisplayGeometry, ScreenElementView
    from core.fusion.models import LinkResult, UnlinkedReason
    from core.fusion.skills import FusionBroker
    from core.fusion.store import LinkStore

DISABLED = "physical/digital fusion is off on this desk (fusion_enabled)"
NO_SCREEN = "no screen is being read, so half of every link is missing; see /api/computer/state"
NO_ELEMENT_GEOMETRY = (
    "no window on this screen reports a position, so none of them can be placed on the desk; "
    "spatial links need an accessibility adapter that reports an origin, and this one did not"
)
NO_DISPLAY_POSE = (
    "this screen's windows report a position and this station has no pose for their display, so "
    "there is nothing to convert those pixels into desk millimetres; see fusion_display_corners_mm"
)
NO_SERIAL_SOURCE = (
    "no serial on this desk belongs to a tracked object, so serial links are not attempted; "
    "the unit identity names the unit on the bench, not one of the objects the camera sees"
)


class FusionSkills:
    """The fusion broker and its two skills, in the shape `do_runtime.SkillGroup` asks for.

    The same seam `CastSkills` and `ShellSkills` are: `do_runtime` ships in every edition and must
    not name `core.fusion`, so the import lives here, inside the branch `fusion_enabled` guards.
    """

    def __init__(self, broker: FusionBroker) -> None:
        self._broker = broker

    @property
    def broker(self) -> FusionBroker:
        return self._broker

    def register(self, registry: SkillRegistry) -> None:
        from core.fusion import skills as fusion_skills

        fusion_skills.register(registry)


@dataclass
class FusionRuntime:
    """What the desk believes, and why it believes nothing when it believes nothing.

    The counters are the falsifiable half: a desk with fusion off reaches zero correlation
    passes, and a desk with it on reaches more than zero, so neither can be mistaken for the
    other by a test or by an operator.
    """

    store: LinkStore | None = None
    geometry: DisplayGeometry | None = None
    group: FusionSkills | None = None
    unavailable: str | None = None
    #: Why the last pass produced no link, when it produced none. An enumerated
    #: `UnlinkedReason`, never a sentence: "we could not read the screen" and "nothing matched"
    #: are different answers and a caller acts on them differently.
    reason: UnlinkedReason | None = None
    #: Why no spatial link can be made on this machine, or `None` once one can be. A sentence,
    #: because it names a missing adapter or a display nobody measured rather than a state of the
    #: desk — and there are two of them, because the two halves fail differently and a station
    #: fixing the wrong one would still get no spatial link.
    spatial_unavailable: str | None = NO_ELEMENT_GEOMETRY
    #: And why no serial link is attempted. Same shape, same reason.
    serial_unavailable: str = NO_SERIAL_SOURCE
    built: bool = False
    #: Correlation passes run. Zero on a desk with fusion off, which is what makes "it correlates
    #: nothing" a measurement rather than a default.
    passes: int = 0
    #: Links added or re-observed by a pass, counted across the process.
    correlated: int = 0
    #: Links dropped because the element they named has gone, or they aged out.
    expired: int = 0
    #: Cycles inside `fusion_interval_s` that did not correlate.
    throttled: int = 0
    last_correlated_at_s: float | None = None

    def ensure(self, context: ServerContext) -> LinkStore | None:
        """Build the store, the geometry and the skill group once, or record the refusal once."""
        if self.built:
            return self.store
        self.built = True
        if not settings.fusion_enabled:
            self.unavailable = DISABLED
            return None
        from core.fusion.display import MalformedDisplayPose, configured_displays
        from core.fusion.skills import FusionBroker
        from core.fusion.store import LinkStore

        try:
            self.geometry = configured_displays(
                sizes_px=settings.fusion_display_size_px,
                corners_mm=settings.fusion_display_corners_mm,
            )
        except MalformedDisplayPose as error:
            # Half a pose is a mistake, not a station without a monitor. Recorded rather than
            # raised: the loop must not stop because somebody typed seven corner values.
            self.unavailable = f"this desk's display poses are not usable ({error})"
            return None
        store = LinkStore()
        self.store = store
        self.group = FusionSkills(FusionBroker(store))
        self.unavailable = None
        return store


def fusion_group(context: ServerContext) -> FusionSkills | None:
    """The broker and skills the gateway should register, or `None` on a desk with fusion off.

    `None` rather than an empty group, the way `cast_group` answers: every `fusion.*` skill is
    then refused *by name* on a desk that correlates nothing, rather than accepted and answered
    with an empty list.
    """
    context.fusion.ensure(context)
    return context.fusion.group


def _desk_side(context: ServerContext, *, now_s: float) -> tuple[DeskObjectView, ...]:
    """The bench, as `core/fusion/` needs it: ids, millimetres and untrusted words.

    `changed_at_s` is the one clock conversion in this stage, and it is an *anchoring* rather
    than a measurement: `WorldObject.updated_at` is a wall-clock `datetime` and `now_s` is the
    loop's own seconds, so the wall clock's present is pinned to `now_s` and the object's age is
    subtracted from it. Both tick in seconds and `by_coincidence`'s window is one of them, so the
    two agree to far better than the window; what this must never become is a *position*
    conversion, where an offset of a second would be a claim about somewhere else on the desk.

    `serial` is deliberately always `None` — see the module docstring.
    """
    from core.do.untrusted import UntrustedSource, UntrustedText
    from core.fusion.correlate import DeskObjectView

    wall_now_s = datetime.now(UTC).timestamp()
    views: list[DeskObjectView] = []
    for item in context.world.objects.all():
        centre_mm = item.position_2d
        if centre_mm is None:
            # A thing with no place on the desk cannot be half of a spatial or a temporal claim.
            continue
        stamped = item.last_seen or item.updated_at
        age_s = max(0.0, wall_now_s - stamped.timestamp())
        views.append(
            DeskObjectView(
                object_id=item.id,
                # The tracker's own word for it, wrapped: a label reaches a link description and
                # nothing else, and `core/fusion/` has no way to act on one.
                label=UntrustedText(value=item.label, source=UntrustedSource.vision_model),
                centre_mm=(float(centre_mm[0]), float(centre_mm[1])),
                changed_at_s=max(0.0, now_s - age_s),
            )
        )
    return tuple(views)


def _screen_side(context: ServerContext) -> tuple[ScreenElementView, ...] | None:
    """The screen, as `core/fusion/` needs it — or `None` when there is no readable structure.

    `None` covers three situations that are one answer: nobody read a screen, the read came back
    as a `ScreenUnknown`, or it came back describing a screen whose accessibility tree could not
    be read (`elements_available is False`, which is "no tree" and never "an empty screen"). All
    three are `UnlinkedReason.no_tree` to a caller, because in all three this desk has no
    structure on the far side of a link.

    The handle is the window's Stage 10 per-session handle, never its title. `centre_px` is a
    *display* coordinate for a window that reported an origin, and the window's centre in its own
    bounds for one that did not — which is why `placed_handles` exists rather than a caller
    deciding from a coordinate whether it means anything. A view with no origin behind it is still
    built, because `by_coincidence` needs it and asks nothing about where it is.
    """
    from core.fusion.display import ScreenElementView

    snapshot = context.computer.last_snapshot
    if snapshot is None or not snapshot.describing or not snapshot.elements_available:
        return None
    display_id = next(iter(sorted(settings.fusion_display_size_px)), "display-unknown")
    views: list[ScreenElementView] = []
    for window in snapshot.windows:
        left, top = window.origin_px or (0, 0)
        views.append(
            ScreenElementView(
                handle=window.handle,
                display_id=display_id,
                centre_px=(left + window.width_px / 2.0, top + window.height_px / 2.0),
                label=window.title,
                # Whether anybody watched this window change. The snapshot is the only observation
                # this desk has, so its own moment is the moment the window was last seen.
                changed_at_s=snapshot.observed_at_s,
            )
        )
    return tuple(views)


def placed_handles(context: ServerContext) -> frozenset[str]:
    """The handles of the windows an adapter really did report a position for.

    A separate read of the same snapshot rather than a flag on `ScreenElementView`: that type is
    `core/fusion/`'s and every field on it is something the correlators use, and "was this
    coordinate measured" is a question about the *adapter* on this station. Empty on every desk
    with no accessibility geometry, which is what makes a spatial link's absence a measurement.
    """
    snapshot = context.computer.last_snapshot
    if snapshot is None or not snapshot.describing:
        return frozenset()
    return frozenset(
        window.handle for window in snapshot.windows if window.origin_px is not None
    )


async def refresh_fusion(context: ServerContext, *, now_s: float) -> None:
    """One correlation pass, at most once per `fusion_interval_s`. Never raises into the loop.

    Costs one comparison until `fusion_enabled`: an unconfigured desk builds no store, reads no
    snapshot and correlates nothing, which is what makes zero passes a measurement.
    """
    runtime = context.fusion
    store = runtime.ensure(context)
    if store is None:
        return
    last = runtime.last_correlated_at_s
    if last is not None and now_s - last < settings.fusion_interval_s:
        runtime.throttled += 1
        return
    runtime.last_correlated_at_s = now_s
    runtime.passes += 1

    from core.fusion.correlate import by_coincidence
    from core.fusion.models import UnlinkedReason

    screen_side = _screen_side(context)
    if screen_side is None:
        runtime.unavailable = NO_SCREEN
        runtime.reason = UnlinkedReason.no_tree
        return
    runtime.unavailable = None
    # Expire first, so a link naming a window that has since closed is gone before anything is
    # asked about what this desk believes.
    runtime.expired += len(
        store.expire(live_elements={element.handle for element in screen_side}, now_s=now_s)
    )
    desk_side = _desk_side(context, now_s=now_s)
    spatial = _spatial_pass(context, runtime, desk_side, screen_side, now_s=now_s)
    coincident = by_coincidence(desk_side, screen_side, now_s=now_s)
    for result in (spatial, coincident):
        if result is None:
            continue
        for link in result.links:
            store.add(link, now_s=now_s)
            runtime.correlated += 1
    # The reason of the strongest basis that ran and produced nothing, and `None` when either
    # produced something. Strongest first because that is the answer a reader acts on: a spatial
    # ambiguity is a monitor or a pose to move, and a temporal `no_candidate` underneath it is
    # only the weakest basis agreeing that it also saw nothing. It replaces the last pass's
    # either way — a reason nobody refreshed is a reason about a desk that has moved on.
    if (spatial is not None and spatial.links) or coincident.links:
        runtime.reason = None
    elif spatial is not None:
        runtime.reason = spatial.reason
    else:
        runtime.reason = coincident.reason


def _spatial_pass(
    context: ServerContext,
    runtime: FusionRuntime,
    desk_side: tuple[DeskObjectView, ...],
    screen_side: tuple[ScreenElementView, ...],
    *,
    now_s: float,
) -> LinkResult | None:
    """`by_proximity` over the placed windows, or `None` and the sentence saying why not.

    Both halves have to be there and each is missing for its own reason, so each says so: an
    adapter that reported no position, or a position with no display pose to convert it through.
    `None` rather than an empty `LinkResult` — "we did not ask" and "we asked and nothing matched"
    are the distinction the whole package is built on.
    """
    from core.fusion.correlate import by_proximity

    geometry = runtime.geometry
    placed = placed_handles(context)
    usable = tuple(element for element in screen_side if element.handle in placed)
    if not usable:
        runtime.spatial_unavailable = NO_ELEMENT_GEOMETRY
        return None
    if geometry is None or not any(
        geometry.pose_for(element.display_id) is not None for element in usable
    ):
        runtime.spatial_unavailable = NO_DISPLAY_POSE
        return None
    runtime.spatial_unavailable = None
    return by_proximity(desk_side, usable, geometry=geometry, now_s=now_s)


def link_views(context: ServerContext) -> tuple[LinkView, ...]:
    """The agent's `links` block: what this desk believes, with the reasoning attached.

    Every field a reader needs to discount a link travels with it — the basis, the confidence as
    measured, and whether a person confirmed it. Nothing is rounded to a certainty on the way
    through: only `LinkBasis.operator_confirmed` ever reaches 1.0, and only `fusion.confirm_link`
    can produce one.
    """
    from core.agent.context import LinkView
    from core.fusion.models import LinkBasis

    store = context.fusion.store
    if store is None:
        return ()
    return tuple(
        LinkView(
            id=link.id,
            desk_object_id=link.desk_object_id,
            screen_element=link.screen_element,
            basis=link.basis.value,
            confidence=link.confidence,
            observed_at_s=link.observed_at_s,
            operator_confirmed=link.basis is LinkBasis.operator_confirmed,
            # The two endpoints' own words, as display text. There is no other screen content
            # here: no title on its own, no selection, no path, no image.
            description=link.description.as_display_text(),
        )
        for link in store.links()
    )


__all__ = [
    "DISABLED",
    "NO_DISPLAY_POSE",
    "NO_ELEMENT_GEOMETRY",
    "NO_SCREEN",
    "NO_SERIAL_SOURCE",
    "FusionRuntime",
    "FusionSkills",
    "fusion_group",
    "link_views",
    "refresh_fusion",
]
