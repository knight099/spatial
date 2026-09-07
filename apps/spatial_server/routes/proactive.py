"""What the desk noticed, what it said, and what it chose not to say — one read, and nothing else.

There is no `POST /api/proactive/accept`, and the absence is the whole design of the stage. The one
thing a caller might want to write is "yes, do that", and that is a `SkillRequest` through
`DoGateway`: accepting a `consequential` offer needs a principal, a capability, a tier, a
confirmation and an audit line, and a route that acted on the strength of holding a session would be
exactly the authority this stage refused. The same refusal `POST /api/guidance/load`,
`POST /api/verify/*`, `POST /api/shell/panels`, `POST /api/cast/panes`, every `POST /api/computer/*`
and `POST /api/fusion/*` already are.

What it publishes is bounded the way `routes/fusion.py`'s is. A suggestion travels as its
enumerated basis, the *id* of the thing observed, the skill name, the tier and the one line the desk
said — and no handle, because an `Offer` has nowhere to hold one. The counters are the falsifiable
part: an absence of suggestions is equally consistent with a working interruption budget and with an
observer that never fired, so `noticed`, `said` and `suppressed_by_reason` are all here, and
`silent_because` says why the desk would refuse anything right now.

`core.proactive` is imported nowhere in this module, not even for a type. `routes/__init__.py`
imports every route module, this one therefore ships in every edition, and the industrial artefact
does not contain `core/proactive/` at all — so this reads `context.proactive`'s plain fields and
nothing else, the same trade `routes/fusion.py` and `routes/computer.py` make.
"""

from __future__ import annotations

import time
from typing import Annotated

from fastapi import APIRouter, Depends

from apps.spatial_server.auth import SessionDep
from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.proactive_runtime import MAX_OUTSTANDING, OUTSTANDING_TTL_S
from core.config import settings

router = APIRouter()


@router.get("/api/proactive/state")
async def proactive_state(
    context: Annotated[ServerContext, Depends(get_context)],
    session: SessionDep,
) -> dict[str, object]:
    """Every suggestion currently on the desk, and every reason there are not more.

    A session is required for the reason the screen read requires one: a line the desk said is
    something a person at this bench is being shown. `200` with `enabled: false` rather than a
    `404` — a desk that suggests nothing is a normal desk, and every desk in this repository is one.

    `unavailable`, `offers_unavailable`, `occupancy_unavailable` and `basis_unoffered` are four
    different answers on purpose: proactive assistance being off, there being no gateway to offer
    through, there being no desk observation to point at, and four of the six bases having no skill
    to offer. Collapsing them would leave a reader with an empty list and no way to tell which.
    """
    runtime = context.proactive
    budget = runtime.budget
    silent = runtime.silent_because(now_s=_now_s())
    return {
        "enabled": budget is not None,
        "reason": runtime.unavailable,
        "offers_unavailable": runtime.offers_unavailable,
        "occupancy_unavailable": runtime.occupancy_unavailable,
        "basis_unoffered": runtime.basis_unoffered,
        # Why the desk would refuse *anything* right now, enumerated, or `None` because it would
        # not. A read: asking why the desk is quiet must not make it quieter.
        "silent_because": None if silent is None else silent.value,
        "outstanding": [
            {
                "suggestion_id": item.presentation.suggestion_id,
                # The desk's own line, already through `as_display_text()` if a model phrased it.
                "spoken": item.presentation.spoken,
                # Why there is no ring, when there is none. Enumerated, never a sentence.
                "unpointable": (
                    None
                    if item.presentation.unpointable is None
                    else item.presentation.unpointable.value
                ),
                "made_at_s": item.made_at_s,
                # The offer, if the desk had a skill to offer. No handle: an `Offer` has nowhere
                # to hold one, and the handle is minted at acceptance in `core.proactive.accept`.
                "offer": None
                if item.offer is None
                else {
                    "skill": item.offer.skill,
                    "tier": item.offer.tier.value,
                    "needs_confirmation": item.offer.needs_confirmation,
                    "description": item.offer.description,
                    # The enumerated basis and the id of the thing observed — never prose about
                    # why the desk thinks so.
                    "basis": item.offer.suggestion.basis.value,
                    "basis_detail": item.offer.suggestion.basis_detail,
                    "offered_at_s": item.offer.offered_at_s,
                },
            }
            for item in runtime.outstanding
        ],
        "counters": {
            "cycles": runtime.cycles,
            "noticed": runtime.noticed,
            "said": runtime.said,
            "offered": runtime.offered,
            "expired": runtime.expired,
            # Permitted by the budget and still not said, because there was no room. Counted
            # apart from a suppression: the budget said yes and the desk stayed quiet anyway.
            "crowded_out": runtime.crowded_out,
            "permitted": 0 if budget is None else budget.permitted_total,
            "suppressed": 0 if budget is None else budget.suppressed_total,
            "unsubstantiated": 0 if runtime.builder is None else runtime.builder.unsubstantiated,
        },
        # Per rule, so "the desk is quiet" says which rule made it so.
        "suppressed_by_reason": {}
        if budget is None
        else {reason.value: count for reason, count in budget.suppressed_by_reason.items()},
        # Which ideas a person has already said no to, and which no it was.
        "declined": {}
        if budget is None
        else {identifier: reason.value for identifier, reason in budget.declined_ids.items()},
        "muted": False if budget is None else budget.muted,
        "last_said_at_s": runtime.last_said_at_s,
        # The configured budget and the runtime's own bounds, so a reader can tell a settled desk
        # from a throttled one and a short list from a full one.
        "max_per_minute": settings.proactive_max_per_minute,
        "min_gap_s": settings.proactive_min_gap_s,
        "max_outstanding": MAX_OUTSTANDING,
        "outstanding_ttl_s": OUTSTANDING_TTL_S,
        "session_role": session.principal.role.value,
    }


def _now_s() -> float:
    """The same clock the perception loop stamps a suggestion with.

    `time.monotonic()`, because `perception_cycle` hands `refresh_proactive` exactly that: a route
    comparing a wall-clock instant against a grant recorded in loop seconds would report a rate
    limit that expired years ago. Not a second clock — the same one, read.
    """
    return time.monotonic()


__all__ = ["router"]
