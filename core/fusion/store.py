"""Where links live: beside the world, never inside it.

This module is the central decision of the stage made structural. A link is a *hypothesis*
about two things being the same thing, and `SpatialWorld` holds what the desk believes exists.
So a link is not a field on an object. If it were, every reader of the world would inherit a
belief somebody guessed — `WorldObject.identity` would sometimes mean "a serial we decoded" and
sometimes "a row on a screen that looked about right", and no consumer could tell which.
`tests/test_stage11_store.py::test_the_world_gained_no_link_field` asserts the absence, and
`core/fusion/` importing nothing from `core.world` is what keeps it true.

**Bounded by count and age, like `core.world.timeline.Timeline`.** A link is working memory:
the screen it points at is a per-session handle, the object it points at is a tracked blob, and
both outlive their usefulness quickly. Both bounds are readable, for the reason `Timeline`
publishes both — a store at capacity has *forgotten* something, and a caller that cannot tell
forgetting from quiet will read an empty answer as "these were never related".

A person's confirmation is bounded too, deliberately. It is tempting to exempt a confirmed link
from the bounds — somebody said so, after all — but a set with one exempt member is not bounded,
and the durable record of a person having confirmed something is the audit line `DoGateway`
already wrote. This store is what the desk is currently willing to point at.

Nothing here writes the timeline. There is no `append` and no `Timeline` import: a package that
records links and also writes the history those links would be judged against could not be
wrong, which is the argument `core/verify/` makes about itself.
"""

from __future__ import annotations

from collections.abc import Collection

from core.fusion.models import (
    BASIS_CEILING,
    Link,
    LinkBasis,
    OperatorConfirmation,
)

#: How many links a station holds at once. A desk has a handful of objects and a screen a few
#: dozen elements; a store holding hundreds is holding a correlator's whole search space rather
#: than what the desk believes.
LINK_STORE_MAX_LINKS = 256

#: How long a link survives without being re-observed. Five minutes: long enough to span a step,
#: short enough that a screen element handle from a window somebody closed does not linger.
LINK_STORE_MAX_AGE_S = 300.0


class UnknownLink(KeyError):
    """No link with that id is in the store — or there no longer is one."""


class LinkStore:
    """The links a station currently believes, keyed by both endpoints.

    Keyed both ways because both questions are asked on the desk: "what does this bracket
    correspond to on the screen" when somebody points at the bench, and "what is this row
    about" when somebody points at the monitor. A single-keyed store answers one of those by
    scanning, and a scan that grows with the store is how a fusion pass reaches the fast loop.
    """

    def __init__(
        self,
        *,
        max_links: int = LINK_STORE_MAX_LINKS,
        max_age_s: float = LINK_STORE_MAX_AGE_S,
    ) -> None:
        if max_links < 1:
            raise ValueError("max_links must be at least 1")
        if max_age_s <= 0.0:
            raise ValueError("max_age_s must be positive")
        self._max_links = max_links
        self._max_age_s = max_age_s
        # Insertion-ordered, which is what makes the count bound drop the *oldest* link rather
        # than an arbitrary one. Python guarantees the order; a set would not.
        self._links: dict[str, Link] = {}
        self._by_object: dict[str, list[str]] = {}
        self._by_element: dict[str, list[str]] = {}

    @property
    def max_links(self) -> int:
        """The capacity bound, readable so a caller can tell forgetting from quiet."""
        return self._max_links

    @property
    def max_age_s(self) -> float:
        """The age bound, readable for the same reason."""
        return self._max_age_s

    def add(self, link: Link, *, now_s: float) -> tuple[str, ...]:
        """Hold a link, and say which ones that displaced.

        Re-adding the same id replaces the link in place and keeps its position, so a
        correlator re-observing the same pair every cycle does not push everything else out.
        The ids dropped to stay inside either bound are returned rather than logged, because a
        caller that wanted to know a link is gone should not have to diff two snapshots.
        """
        if link.id in self._links:
            self._unindex(self._links[link.id])
        self._links[link.id] = link
        self._by_object.setdefault(link.desk_object_id, []).append(link.id)
        self._by_element.setdefault(link.screen_element, []).append(link.id)
        return self._prune(now_s=now_s)

    def links(self) -> tuple[Link, ...]:
        """Every link held, oldest first."""
        return tuple(self._links.values())

    def for_object(self, object_id: str) -> tuple[Link, ...]:
        return tuple(
            self._links[link_id]
            for link_id in self._by_object.get(object_id, ())
            if link_id in self._links
        )

    def for_element(self, handle: str) -> tuple[Link, ...]:
        return tuple(
            self._links[link_id]
            for link_id in self._by_element.get(handle, ())
            if link_id in self._links
        )

    def confirm(self, link_id: str, *, principal_id: str, now_s: float) -> Link:
        """A person put their name to a link, so it becomes `operator_confirmed`.

        The basis is replaced rather than the confidence merely raised: what changed is *why*
        anybody believes this, and a proximity link at 1.0 would claim that geometry earned
        certainty. The confidence follows from the new basis's own ceiling.
        """
        held = self._links.get(link_id)
        if held is None:
            raise UnknownLink(link_id)
        confirmed = held.model_copy(
            update={
                "basis": LinkBasis.operator_confirmed,
                "confidence": BASIS_CEILING[LinkBasis.operator_confirmed],
                "confirmed_by": OperatorConfirmation(
                    principal_id=principal_id, confirmed_at_s=now_s
                ),
                "observed_at_s": now_s,
            }
        )
        # Through `add`, so the indexes and the bounds see it: a confirmation is an observation.
        self.add(confirmed, now_s=now_s)
        return confirmed

    def expire(self, *, live_elements: Collection[str], now_s: float) -> tuple[str, ...]:
        """Drop links whose screen element is gone, and say which ones went.

        A handle absent from `live_elements` is a window somebody closed or a session that
        ended; the link still names it, and pointing at it would highlight a thing that is not
        there. The removal is *reported* rather than silent, so a caller can say "that link is
        gone" instead of quietly showing one fewer.
        """
        live = set(live_elements)
        gone = [link.id for link in self._links.values() if link.screen_element not in live]
        for link_id in gone:
            self._remove(link_id)
        return (*gone, *self._prune(now_s=now_s))

    def __len__(self) -> int:
        return len(self._links)

    def _prune(self, *, now_s: float) -> tuple[str, ...]:
        cutoff = now_s - self._max_age_s
        stale = [link.id for link in self._links.values() if link.observed_at_s < cutoff]
        for link_id in stale:
            self._remove(link_id)
        overflowing: list[str] = []
        while len(self._links) > self._max_links:
            oldest = next(iter(self._links))
            overflowing.append(oldest)
            self._remove(oldest)
        return (*stale, *overflowing)

    def _remove(self, link_id: str) -> None:
        link = self._links.pop(link_id, None)
        if link is not None:
            self._unindex(link)

    def _unindex(self, link: Link) -> None:
        for index, key in (
            (self._by_object, link.desk_object_id),
            (self._by_element, link.screen_element),
        ):
            held = index.get(key)
            if held is None:
                continue
            remaining = [item for item in held if item != link.id]
            if remaining:
                index[key] = remaining
            else:
                del index[key]


__all__ = [
    "LINK_STORE_MAX_AGE_S",
    "LINK_STORE_MAX_LINKS",
    "LinkStore",
    "UnknownLink",
]
