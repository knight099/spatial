"""What the desk can see of the machine beside it — one read, and nothing else.

There is no `POST /api/computer/*` of any kind, and that absence is the design rather than an
omission. Moving a cursor, pressing a chord, closing a window, launching an application and
opening a page are the five things this stage added, and every one of them is a `SkillRequest`
through `DoGateway` with a capability, a tier and an audit line. A route that drove somebody's
machine would be authority with none of that behind it — the same refusal Stage 5 made for
`POST /api/guidance/load`, Stage 5.5 for `POST /api/verify/*`, Stage 6B for
`POST /api/shell/panels` and Stage 7 for `POST /api/cast/panes`.

What the read publishes is bounded on purpose too: the application's name, the focused window's
title as display text, whether a tree is available, the basis of the last claim, and the counters.
No image, no hash, no page text, no path, and no element tree — a screen's *contents* reach a
model through the agent's context, which is assembled, capped and fenced, and reach an operator
through their own monitor. A route that served them to anything holding a session would be a
better copy of somebody's screen than the screen is.

`core.computer` is imported nowhere in this module, not even for a type: `routes/__init__.py`
imports every route module, this one ships in every edition, and the industrial artefact does not
contain `core/computer/` at all. Reading `context.computer`'s plain fields is the same trade
`routes/cast.py` and `routes/shell.py` make.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from apps.spatial_server.auth import SessionDep
from apps.spatial_server.computer_runtime import screen_view
from apps.spatial_server.context import ServerContext, get_context
from core.config import settings

router = APIRouter()


@router.get("/api/computer/state")
async def computer_state(
    context: Annotated[ServerContext, Depends(get_context)],
    session: SessionDep,
) -> dict[str, object]:
    """What the desk last read of the host machine, or why it read nothing.

    A session is required for the reason `GET /api/cast/image/{hash}` requires one: even a window
    title is a fact about what a person has open. `200` with `enabled: false` rather than a `404`
    — a desk that reads no screen is a normal desk, and the great majority of them.
    """
    # A read, and a read only: this route does not call `runtime.ensure`, which on a
    # screen-enabled desk opens the capture source. `refresh_screen` on the slow loop is what
    # builds the runtime — the same rule that keeps `context.desk_sense` out of a route, because
    # that property opens the camera. So the branch below is reachable rather than dead: a desk
    # with `computer_use_enabled` off never reaches `ensure` at all, and has no record to read.
    runtime = context.computer
    view = screen_view(context)
    commissioning = runtime.commissioning

    if commissioning is None:
        from core.computer.commissioning import CommissioningCheck

        commissioning_payload = {
            "state": "not_commissioned",
            "missing": tuple(check.value for check in CommissioningCheck),
        }
    else:
        commissioning_payload = {
            "state": commissioning.state.value,
            "missing": tuple(check.value for check in commissioning.missing),
        }

    # Display info: compute targets once and derive both values from it
    display_info = None
    display_unavailable = None
    if runtime.display_host is not None:
        targets = runtime.display_host.targets()
        if targets:
            target = targets[0]
            display_info = {
                "id": target.id,
                "width_px": target.width_px,
                "height_px": target.height_px,
            }
        else:
            from core.computer.displays import NO_DISPLAY

            display_unavailable = NO_DISPLAY

    # Action lock: holder presence as a bool (never the session id), plus counters
    action_lock_info = None
    if runtime.lock is not None:
        action_lock_info = {
            "held": runtime.lock.holder is not None,
            "expiries": runtime.lock.expiries,
            "refusals": runtime.lock.refusals,
        }

    # Emergency stop: engaged state, source, timestamp and count
    stop_info = None
    if runtime.stop is not None:
        stop_info = {
            "stopped": runtime.stop.engaged,
            "stopped_at_s": runtime.stop.engaged_at_s,
            "stopped_by": None if runtime.stop.engaged_by is None else runtime.stop.engaged_by.value,
            "engagements": runtime.stop.engagements,
        }

    return {
        "enabled": runtime.model is not None,
        # A sentence, so an operator can tell "off" from "casting is off" from "no adapter".
        "reason": runtime.unavailable,
        "tree_available": runtime.tree is not None,
        "tree_reason": runtime.tree_unavailable,
        # The application's own name and the focused window's title, as display text. Nothing
        # else of what is on the screen: no summary, no elements, no evidence hash.
        "app_name": None if view is None else view.app_name,
        "window_title": None if view is None else view.window_title,
        # Which kind of claim the two above are. `None` before anything has been read, which is
        # not the same as a claim with no basis — there is no such thing.
        "basis": None if view is None else view.basis,
        "observed_at_s": runtime.last_observed_at_s,
        "counters": {
            "observations": runtime.observations,
            "unknowns": runtime.unknowns,
            "throttled": runtime.throttled,
            "tree_reads": runtime.tree_reads,
            "actions_worked": runtime.actions_worked,
            "actions_failed": runtime.actions_failed,
            "actions_unobserved": runtime.actions_unobserved,
        },
        # The configured cadence, so a reader can tell a still screen from a throttled one.
        "interval_s": settings.computer_screen_interval_s,
        "session_role": session.principal.role.value,
        "commissioning": commissioning_payload,
        "display": display_info,
        "display_unavailable": display_unavailable,
        # Mapping state: basis and accuracy, but not the scale (a scale is not a capability claim)
        "mapping_basis": None if runtime.mapping is None else runtime.mapping.basis.value,
        "mapping_accuracy_px": None if runtime.mapping is None else runtime.mapping.accuracy_px,
        "action_lock": action_lock_info,
        "emergency_stop": stop_info,
    }


__all__ = ["router"]
