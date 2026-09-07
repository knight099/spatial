"""The `fusion.*` skill group: reading links, and putting a person's name to one.

Two skills, and the interesting one is the second.

**`fusion.list_links` is `info` / `surface_read`.** Listing what the desk believes changes
nothing on the host, and the capability is the one a reader of the projected surface already
holds. It is a skill rather than a route because it mints handles, and a handle minted outside
the gateway is a handle nobody audited.

**`fusion.confirm_link` is `consequential`, and it names a link *handle*.** Both halves matter.
The tier, because a confirmation promotes a hypothesis to `operator_confirmed` at the top of
`BASIS_CEILING`, and there is no undoing having said something is so — the same argument
`verify.resolve` makes. The handle, because the alternative is an argument holding a desk object
id and a screen element id, and those are strings a model or a page could compose. A link the
desk never proposed could then be confirmed into existence at full confidence, which is the one
outcome this whole stage is written against. So the broker mints a per-session handle for each
link it surfaces, and a handle for a link that has since expired is refused with a reason.

Neither skill may cause a verdict. A confirmed link is still a link: it has no `Outcome`, it
reaches no `Verdict`, and `tests/test_stage11_architecture.py` is the gate that keeps it that
way.

The broker is here rather than in `core/do/brokers/` for the reason `VerificationBroker` and
`GuidanceBroker` are: it hands over `core.fusion` types, and `core/do/` importing this package
to hold them would point the dependency the wrong way. `ResourceBroker` is a Protocol, so this
satisfies it structurally without either package importing the other.
"""

from __future__ import annotations

import secrets

from core.do.registry import (
    SkillContext,
    SkillRegistry,
    SkillRequest,
    SkillResult,
    SkillSpec,
)
from core.do.risk import RiskTier
from core.do.tokens import Capability
from core.fusion.models import Link
from core.fusion.store import LinkStore, UnknownLink

BROKER_NAME = "fusion"

LIST_SKILL = "fusion.list_links"
CONFIRM_SKILL = "fusion.confirm_link"

NO_STORE = "This desk does not correlate the bench with a screen, so there are no links."
NO_HANDLE = "A link is confirmed by naming one this desk offered."
STALE_HANDLE = (
    "That link is no longer held — the screen element it named has gone, or it aged out. "
    "Nothing was confirmed."
)

_HANDLE_BYTES = 16


class FusionBroker:
    """Handles for the links a station currently believes.

    The store is owned elsewhere (the runtime holds it, one per station); this broker owns only
    the mapping from a per-session handle to a link id, which is what stops a caller naming a
    link the desk never proposed.
    """

    def __init__(self, store: LinkStore) -> None:
        self._store = store
        self._handles: dict[tuple[str, str], str] = {}

    @property
    def name(self) -> str:
        return BROKER_NAME

    @property
    def required_capabilities(self) -> frozenset[Capability]:
        return frozenset({Capability.surface_read})

    @property
    def store(self) -> LinkStore:
        return self._store

    def surface(self, session_id: str) -> tuple[tuple[str, Link], ...]:
        """Every link held, each with a fresh handle for this session."""
        surfaced: list[tuple[str, Link]] = []
        for link in self._store.links():
            handle_id = secrets.token_urlsafe(_HANDLE_BYTES)
            self._handles[(session_id, handle_id)] = link.id
            surfaced.append((handle_id, link))
        return tuple(surfaced)

    def confirm(self, session_id: str, handle_id: str, *, principal_id: str, now_s: float) -> Link:
        """Promote the link this handle names, or refuse a handle that no longer resolves."""
        link_id = self._handles.get((session_id, handle_id))
        if link_id is None:
            raise UnknownLink(handle_id)
        return self._store.confirm(link_id, principal_id=principal_id, now_s=now_s)

    def forget(self, session_id: str) -> None:
        for key in [key for key in self._handles if key[0] == session_id]:
            del self._handles[key]

    def handle_count(self, session_id: str) -> int:
        return sum(1 for key in self._handles if key[0] == session_id)


def _broker(context: SkillContext) -> FusionBroker:
    broker = context.brokers.get(BROKER_NAME)
    if not isinstance(broker, FusionBroker):
        # A LookupError, not a TypeError: the gateway turns this into a refusal an operator can
        # read, and a TypeError would surface as a crash.
        raise LookupError(NO_STORE)  # noqa: TRY004
    return broker


def _fields(handle_id: str, link: Link) -> dict[str, object]:
    """What a caller may know about a link. The handle, never the link's own id.

    The id is this process's key, and handing it out would make the handle indirection
    decorative: a caller holding the id could name a link in a later session's request.
    """
    return {
        "handle": handle_id,
        "desk_object_id": link.desk_object_id,
        "screen_element": link.screen_element,
        "basis": link.basis.value,
        "confidence": link.confidence,
        "observed_at_s": link.observed_at_s,
        "confirmed_by": None if link.confirmed_by is None else link.confirmed_by.principal_id,
        # Rendered, not the object: `UntrustedText` refuses to be formatted, and a caller
        # serialising this must not be the place that discovers it.
        "description": link.description.as_display_text(),
        "evidence_hash": link.evidence_hash,
    }


def list_links(context: SkillContext, request: SkillRequest) -> SkillResult:
    """What the desk currently believes corresponds to what, and how strongly."""
    broker = _broker(context)
    surfaced = broker.surface(context.session.id)
    return SkillResult(
        ok=True,
        summary=(
            f"{len(surfaced)} link(s) held, bounded at {broker.store.max_links} and "
            f"{broker.store.max_age_s:.0f}s."
        ),
        data={
            "links": [_fields(handle_id, link) for handle_id, link in surfaced],
            "max_links": broker.store.max_links,
            "max_age_s": broker.store.max_age_s,
        },
    )


def confirm_link(context: SkillContext, request: SkillRequest) -> SkillResult:
    """A person says these two things are the same thing."""
    broker = _broker(context)
    handle_id = request.arguments.get("link")
    if not isinstance(handle_id, str) or not handle_id:
        return SkillResult(ok=False, summary=NO_HANDLE)
    try:
        confirmed = broker.confirm(
            context.session.id,
            handle_id,
            principal_id=context.session.principal.id,
            now_s=context.now_s,
        )
    except UnknownLink:
        return SkillResult(ok=False, summary=STALE_HANDLE)
    return SkillResult(
        ok=True,
        summary=(
            f"{context.session.principal.id} confirmed "
            f"{confirmed.description.as_display_text()}."
        ),
        data=_fields(handle_id, confirmed),
    )


def register(registry: SkillRegistry) -> None:
    surface_read = frozenset({Capability.surface_read})
    registry.register(
        SkillSpec(
            name=LIST_SKILL,
            tier=RiskTier.info,
            capabilities=surface_read,
            argument_schema={},
            handler=list_links,
            description="List what the desk believes corresponds to what on the screen.",
        )
    )
    registry.register(
        SkillSpec(
            name=CONFIRM_SKILL,
            tier=RiskTier.consequential,
            capabilities=surface_read,
            # One argument, and it is a handle. There is deliberately no `desk_object_id` and no
            # `screen_element` here: a caller able to name both could confirm a link the desk
            # never proposed, at the top of the ranking.
            argument_schema={"link": str},
            handler=confirm_link,
            description="Put a person's name to one of the links the desk is showing.",
        )
    )


__all__ = [
    "BROKER_NAME",
    "CONFIRM_SKILL",
    "LIST_SKILL",
    "NO_HANDLE",
    "NO_STORE",
    "STALE_HANDLE",
    "FusionBroker",
    "confirm_link",
    "list_links",
    "register",
]
