"""What this desk believes connects the bench to the screen — one read, and nothing else.

There is no `POST /api/fusion/*`, and the absence is the design. The one thing a caller might
want to write is "yes, those two are the same thing", and that is `fusion.confirm_link` through
`DoGateway`: a person's confirmation is the only basis that ever reaches a confidence of 1.0, so
it needs a principal, a capability, a tier and an audit line. A route that raised a claim to
certain on the strength of holding a session would be exactly the authority this stage refused —
the same refusal `POST /api/guidance/load`, `POST /api/verify/*`, `POST /api/shell/panels`,
`POST /api/cast/panes` and every `POST /api/computer/*` already are.

What the read publishes is bounded the same way `routes/computer.py`'s is. A link's two endpoints
are an object id and a per-session element *handle*; its description is the two endpoints' own
words as display text, capped by `core.fusion.models.MAX_DESCRIPTION_CHARS` before it ever gets
here. No image, no evidence hash, no path, no selector, and no page text beyond that description
— a link is a claim about which two things are one thing, not a channel for the contents of
somebody's screen.

`core.fusion` is imported nowhere in this module, not even for a type. `routes/__init__.py`
imports every route module, this one therefore ships in every edition, and the industrial artefact
does not contain `core/fusion/` at all. Reading `context.fusion`'s plain fields and
`fusion_runtime.link_views`'s already-projected views is the same trade `routes/computer.py`,
`routes/cast.py` and `routes/shell.py` make.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from apps.spatial_server.auth import SessionDep
from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.fusion_runtime import link_views
from core.config import settings

router = APIRouter()


@router.get("/api/fusion/links")
async def fusion_links(
    context: Annotated[ServerContext, Depends(get_context)],
    session: SessionDep,
) -> dict[str, object]:
    """Every link this desk currently believes, with the reasoning attached to each.

    A session is required for the reason the screen read requires one: a description names a
    window a person has open. `200` with `enabled: false` rather than a `404` — a desk that
    correlates nothing is a normal desk, and every desk in this repository is one.

    `reason` and `unavailable` are two different answers on purpose. `unavailable` is a sentence
    about the station (fusion is off, the poses are malformed, no screen is being read);
    `reason` is an enumerated `UnlinkedReason` from the last pass, so a caller can tell "we could
    not see the screen" from "we looked and nothing matched" without parsing English.
    """
    runtime = context.fusion
    links = link_views(context)
    store = runtime.store
    return {
        "enabled": store is not None,
        "reason": runtime.unavailable,
        # The last pass's enumerated reason, or `None` because it produced links.
        "unlinked_reason": None if runtime.reason is None else runtime.reason.value,
        # Which bases this station cannot reach at all, and why. Sentences, because each names a
        # missing adapter rather than a state of the desk: without them a reader would see zero
        # spatial links and conclude nothing on this desk is near anything on the screen.
        "spatial_reason": runtime.spatial_unavailable,
        "serial_reason": runtime.serial_unavailable,
        "links": [
            {
                "id": link.id,
                "desk_object_id": link.desk_object_id,
                # The per-session handle, never a title, a selector or a path.
                "screen_element": link.screen_element,
                "basis": link.basis,
                # As measured. Only an operator's confirmation ever reads 1.0.
                "confidence": link.confidence,
                "observed_at_s": link.observed_at_s,
                "operator_confirmed": link.operator_confirmed,
                "description": link.description,
            }
            for link in links
        ],
        "counters": {
            "passes": runtime.passes,
            "correlated": runtime.correlated,
            "expired": runtime.expired,
            "throttled": runtime.throttled,
        },
        "last_correlated_at_s": runtime.last_correlated_at_s,
        # The configured cadence and the store's own bounds, so a reader can tell a settled desk
        # from a throttled one, and a short list from a full store that has been pruning.
        "interval_s": settings.fusion_interval_s,
        "max_links": None if store is None else store.max_links,
        "max_age_s": None if store is None else store.max_age_s,
        "session_role": session.principal.role.value,
    }


__all__ = ["router"]
