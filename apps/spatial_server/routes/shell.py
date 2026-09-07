"""The desk shell over HTTP — reads only.

Two endpoints, and the ones that are *not* here are the design. There is no
`POST /api/shell/panels`, no `PATCH`, no `DELETE` and no `POST /api/shell/setups/recall`:
opening, moving, resizing, closing, pinning, recalling, saving and deleting all change what the
person at the desk is looking at, and nothing acts except through `DoGateway` (CLAUDE.md), whose
only route module is `routes/do.py`. Each is a `shell.*` skill instead — one authorisation path,
one audit line, one tier, one reverser. Stage 5 refused `POST /api/guidance/load` and Stage 5.5
refused `POST /api/verify/*` for exactly this, and `tests/test_server.py` asserts all of their
absences beside these.

What is left is a read of this process's memory: which panels are open and where they actually
landed, and which layouts are saved. Both answer `200` on a desk with no shell — a station that
was never given one is a normal station, and a `404` would read to a dashboard as a fault.

`core.shell` is imported nowhere in this module. The route reads what
`apps/spatial_server/shell_runtime.py` already built, and that module explains why the import
sits inside a function: the industrial artefact does not contain the package.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from apps.spatial_server.context import ServerContext, get_context

router = APIRouter()


@router.get("/api/shell/workspace")
async def shell_workspace(
    context: Annotated[ServerContext, Depends(get_context)],
) -> dict[str, object]:
    """What is open, and where each panel was actually placed.

    A panel's `bounds_mm` is what the operator asked for; `placement` is what the desk had room
    for, `reason` included. They are reported separately and never merged, because a panel that
    was relocated and a panel that was put where it was asked for are different situations, and
    a refused panel carries a `bounds_mm` of `null` rather than a rectangle nobody drew.
    """
    controller = context.shell.controller
    if controller is None:
        return {"enabled": False, "panels": [], "placements": []}
    workspace = controller.workspace
    return {
        "enabled": True,
        "workspace_id": workspace.id,
        "name": workspace.name,
        "focused": workspace.focused,
        "draws": controller.draws,
        "panels": [panel.model_dump(mode="json") for panel in workspace.panels],
        "placements": [
            {
                "panel_id": placement.panel_id,
                "bounds_mm": (
                    None
                    if placement.bounds_mm is None
                    else placement.bounds_mm.model_dump(mode="json")
                ),
                "honoured_preference": placement.honoured_preference,
                "reason": placement.reason,
            }
            for placement in controller.placements
        ],
    }


@router.get("/api/shell/setups")
async def shell_setups(
    context: Annotated[ServerContext, Depends(get_context)],
) -> dict[str, object]:
    """The saved layouts, by name. Recalling one is `shell.recall_setup` through the gateway."""
    controller = context.shell.controller
    if controller is None:
        return {"enabled": False, "setups": []}
    return {
        "enabled": True,
        "setups": [
            {
                "id": setup.id,
                "name": setup.name,
                "panel_count": len(setup.panels),
                "created_at_s": setup.created_at_s,
            }
            for setup in controller.setups.list()
        ],
    }
