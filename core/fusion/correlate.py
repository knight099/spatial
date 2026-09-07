"""Three ways to believe a desk object and a screen element are the same thing.

Each rule is a pure function of two sides and a `now_s`, and each returns a `LinkResult` — some
links, or the enumerated reason it produced none. They are ranked by `BASIS_CEILING`, and the
ranking is a property of the *basis* rather than of the scene: no separation however small lets
geometry outrank a serial somebody read, and no coincidence however tight outranks either. A
reader comparing two links has the numbers in front of them.

**`by_serial`** is the strongest and still a hypothesis. `core.verify.identity.IdentityResolver`
already refuses to resolve two labels on one bench, for the reason repeated here: a serial
*pattern* matching in two places is exactly what a wrong answer looks like. The serial itself
arrives as `UntrustedText(source=symbol_scan)` and the screen's text as
`UntrustedText(source=host_screen)`; matching them compares two strings and decides nothing,
which is why it is allowed at all.

**`by_proximity`** needs both frames — a display pose and the desk calibration that produced
the object's millimetres — and produces nothing at all when either is missing. It delegates the
geometry to `core.fusion.display.proximity_link`, so there is one distance calculation in this
package and one place where a missing pose becomes a refusal.

**`by_coincidence`** is the weakest, and it is the one most likely to be confidently wrong: two
things happening inside a second is what a busy bench looks like all day. It is here because a
weak signal a reader can discount is worth more than a strong one nobody stated, and it sits at
the bottom of the ranking by value.

**Ambiguity beats a best guess.** Every rule resolves per desk object, and when that object's
best two candidates are within `AMBIGUITY_MARGIN` of each other it produces *no* link for that
object. A tie broken by iteration order is a wrong answer delivered with full confidence.

Pure: no clock, no I/O, no `apps`, and `now_s` is a parameter on all three.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from core.do.untrusted import UntrustedText
from core.fusion.display import (
    DisplayGeometry,
    ScreenElementView,
    proximity_link,
)
from core.fusion.models import (
    BASIS_CEILING,
    Link,
    LinkBasis,
    LinkResult,
    UnlinkedReason,
    link_description,
)

#: How close two candidates' confidences have to be before neither is chosen. Deliberately
#: generous: the cost of refusing is that a person points at the right one, and the cost of
#: guessing is a link nobody can tell from a measurement.
AMBIGUITY_MARGIN = 0.05

#: The window a desk event and a screen change must both fall inside. One second, because that
#: is roughly how long a person takes to put something down and look up.
COINCIDENCE_WINDOW_S = 1.0

#: The shortest serial worth matching on. A three-character string appears inside half the
#: labels on a screen, and a substring match on one is not evidence of anything.
MIN_SERIAL_CHARS = 4


class DeskObjectView(BaseModel):
    """One physical thing, as this package needs it. Ids and millimetres, never a world type.

    `core/fusion/` does not import `core.world`: an object id is a string here, so nothing in
    this package can reach `WorldObject.identity` and quietly write a screen row into what the
    world believes an object *is*. The runtime builds these.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    object_id: str = Field(min_length=1)
    label: UntrustedText
    #: Desk millimetres. There is no pixel field, and no frame parameter — a view built from a
    #: camera the desk has no calibration for is not built at all.
    centre_mm: tuple[float, float]
    #: A serial a scanner decoded off this object, if one was. `UntrustedText`, from
    #: `core.verify.scan` — the type is what stops it being interpolated into a decision.
    serial: UntrustedText | None = None
    #: When this object last moved or appeared, if anybody noticed. `None` means unobserved.
    changed_at_s: float | None = Field(default=None, ge=0.0)


def _link(
    desk: DeskObjectView,
    element: ScreenElementView,
    *,
    basis: LinkBasis,
    confidence: float,
    now_s: float,
) -> Link:
    """One hypothesis, with a deterministic id: no clock and no counter in this package."""
    return Link(
        id=f"{basis.value}:{desk.object_id}:{element.handle}",
        desk_object_id=desk.object_id,
        screen_element=element.handle,
        basis=basis,
        confidence=confidence,
        observed_at_s=now_s,
        description=link_description(desk.label, element.label),
    )


def _resolve(
    scored: Sequence[tuple[DeskObjectView, ScreenElementView, float]],
    *,
    basis: LinkBasis,
    now_s: float,
) -> LinkResult:
    """Pick at most one element per desk object, and refuse a tie.

    A tie is refused *for that object only*: another object in the same call may still have an
    unambiguous best candidate, and dropping its link because a neighbour was ambiguous would
    lose information the desk had. So the reason only surfaces when the whole call produced
    nothing, which is exactly when a caller has a decision to make about it.
    """
    by_object: dict[str, list[tuple[ScreenElementView, float]]] = {}
    for desk, element, confidence in scored:
        by_object.setdefault(desk.object_id, []).append((element, confidence))
    objects = {desk.object_id: desk for desk, _, _ in scored}

    links: list[Link] = []
    ambiguous = False
    for object_id in sorted(by_object):
        ranked = sorted(by_object[object_id], key=lambda item: (-item[1], item[0].handle))
        best, best_confidence = ranked[0]
        if len(ranked) > 1 and best_confidence - ranked[1][1] < AMBIGUITY_MARGIN:
            ambiguous = True
            continue
        links.append(
            _link(
                objects[object_id],
                best,
                basis=basis,
                confidence=best_confidence,
                now_s=now_s,
            )
        )
    if links:
        return LinkResult(links=tuple(links))
    if ambiguous:
        return LinkResult(reason=UnlinkedReason.ambiguous_candidates)
    return LinkResult(reason=UnlinkedReason.no_candidate)


def by_serial(
    desk_side: Sequence[DeskObjectView],
    screen_side: Sequence[ScreenElementView],
    *,
    now_s: float,
) -> LinkResult:
    """A serial the camera decoded, appearing in a screen element's own words.

    Both strings are untrusted and stay untrusted: `.value` is read to compare them and neither
    reaches a decision, a capability or a path. A screen element that happens to contain the
    serial is evidence that somebody's software is showing this unit — not proof, because a
    second unit of the same part carries a serial of the same shape.
    """
    scored: list[tuple[DeskObjectView, ScreenElementView, float]] = []
    for desk in desk_side:
        if desk.serial is None:
            continue
        serial = desk.serial.value.strip().upper()
        if len(serial) < MIN_SERIAL_CHARS:
            continue
        for element in screen_side:
            if serial in element.label.value.strip().upper():
                scored.append((desk, element, BASIS_CEILING[LinkBasis.serial_match]))
    return _resolve(scored, basis=LinkBasis.serial_match, now_s=now_s)


def by_proximity(
    desk_side: Sequence[DeskObjectView],
    screen_side: Sequence[ScreenElementView],
    *,
    geometry: DisplayGeometry,
    now_s: float,
) -> LinkResult:
    """A desk object near where a screen element is, once both are in desk millimetres.

    The geometry is `core.fusion.display.proximity_link`'s, so a display with no pose refuses
    here for the same reason it refuses there, and there is one distance calculation in the
    package rather than two that can disagree.
    """
    scored: list[tuple[DeskObjectView, ScreenElementView, float]] = []
    reasons: list[UnlinkedReason] = []
    for desk in desk_side:
        for element in screen_side:
            result = proximity_link(
                link_id=f"{LinkBasis.spatial_proximity.value}:{desk.object_id}:{element.handle}",
                desk_object_id=desk.object_id,
                desk_centre_mm=desk.centre_mm,
                desk_label=desk.label,
                element=element,
                geometry=geometry,
                now_s=now_s,
            )
            if result.reason is not None:
                reasons.append(result.reason)
                continue
            scored.append((desk, element, result.links[0].confidence))
    resolved = _resolve(scored, basis=LinkBasis.spatial_proximity, now_s=now_s)
    if resolved.links or UnlinkedReason.no_display_pose not in reasons:
        return resolved
    # Nothing was produced and at least one display had no pose: say *that*, because "we could
    # not place the screen" and "nothing on the screen was near anything" are different answers
    # and only the first one names something a station can fix.
    return LinkResult(reason=UnlinkedReason.no_display_pose)


def by_coincidence(
    desk_side: Sequence[DeskObjectView],
    screen_side: Sequence[ScreenElementView],
    *,
    now_s: float,
) -> LinkResult:
    """Something happened on the desk and something changed on the screen, close together.

    Only for a side that was *observed* changing: a `changed_at_s` of `None` means nobody
    watched, and correlating against it would make every element on a static screen a candidate
    for every object that ever moved. The confidence falls off linearly across the window and
    is scaled into the bottom band, so the weakest basis stays the weakest whatever it measures.
    """
    scored: list[tuple[DeskObjectView, ScreenElementView, float]] = []
    for desk in desk_side:
        if desk.changed_at_s is None:
            continue
        for element in screen_side:
            if element.changed_at_s is None:
                continue
            gap_s = abs(element.changed_at_s - desk.changed_at_s)
            if gap_s > COINCIDENCE_WINDOW_S:
                continue
            within_band = 1.0 - gap_s / COINCIDENCE_WINDOW_S
            confidence = within_band * BASIS_CEILING[LinkBasis.temporal_coincidence]
            scored.append((desk, element, confidence))
    return _resolve(scored, basis=LinkBasis.temporal_coincidence, now_s=now_s)


__all__ = [
    "AMBIGUITY_MARGIN",
    "COINCIDENCE_WINDOW_S",
    "MIN_SERIAL_CHARS",
    "DeskObjectView",
    "by_coincidence",
    "by_proximity",
    "by_serial",
]
