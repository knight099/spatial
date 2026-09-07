"""Work instructions over HTTP — reads only.

Two endpoints, and the two that are *not* here are the design:

- **There is no `POST /api/guidance/load`.** Loading a procedure reads a file and replaces
  what the person at the desk is following, which is acting on the host. Nothing acts except
  through `DoGateway` (CLAUDE.md), and `routes/do.py` is the only route module that acts. So
  a procedure is loaded by executing the `guidance.load` skill: one authorisation path, one
  audit line, one confirmation for a `consequential` action. A second route that loaded
  would be a second answer to "who may put a procedure on this desk".
- **There is no `GET /api/guidance/procedures`.** "Which documents may I load" is
  `files.list` through the same gateway, against the root the file broker was given. A route
  that listed a directory itself would reach the disk on its own authority.

What is left is genuinely a read of this process's memory: what the desk is showing, and the
bytes of a reference image it already holds. `GET /api/guidance/content/{hash}` is the URL
`core.guidance.content.content_url` builds, so the browser needs no change and no knowledge
of any of this — it is a `background-image` on an element the server sent.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response

from apps.spatial_server.context import ServerContext, get_context
from core.guidance.content import CONTENT_URL_PREFIX

router = APIRouter()

# The path this module serves must be the path the style says to fetch. Derived from the
# same constant rather than typed twice: a route and a URL that disagreed would show every
# photograph as a broken image and pass every server test.
CONTENT_ROUTE = f"{CONTENT_URL_PREFIX}{{content_hash}}"

PNG_MEDIA_TYPE = "image/png"
# Content is addressed by the hash of its bytes, so a URL can never go stale: the bytes for
# a hash are those bytes or nothing. A year is a browser's practical forever.
CONTENT_CACHE_CONTROL = "public, max-age=31536000, immutable"


@router.get("/api/guidance/state")
async def guidance_state(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    """What the desk is showing, or that it is showing nothing.

    `200` with `loaded: false` rather than a `404`: a desk with no work instruction on it is
    a normal desk, and an error code would read to a dashboard as a fault.
    """
    controller = context.guidance.controller
    procedure = None if controller is None else controller.procedure
    if controller is None or procedure is None:
        return {"loaded": False, "incoming": context.guidance.incoming is not None}
    step = controller.current_step
    view = controller.view
    return {
        "loaded": True,
        "incoming": context.guidance.incoming is not None,
        "procedure_id": procedure.id,
        "revision": procedure.revision,
        "title": procedure.title,
        # What a production record names. Stage 5.5 reads this.
        "digest": controller.procedure_digest,
        "step_count": procedure.total_steps,
        "step": None
        if step is None
        else {
            "id": step.id,
            "ordinal": step.ordinal,
            "title": step.title,
            "instruction": step.instruction,
            "parts": list(step.parts),
            "requires_approver": step.requires_approver,
        },
        "part_states": {part_id: state.value for part_id, state in controller.part_states.items()},
        # Why something is not on the desk, in the words the renderer chose. `None` means
        # everything the step asked for was drawn.
        "message": None if view is None else view.message,
        "scene_version": context.scene_store.version,
        "loads": context.guidance.loads,
    }


@router.get(CONTENT_ROUTE)
async def guidance_content(
    context: Annotated[ServerContext, Depends(get_context)], content_hash: str
) -> Response:
    """The bytes for one content hash, or `404`.

    No path is representable here: the parameter is a hash, and the only hashes that resolve
    are the ones already in the store. There is nothing to traverse.
    """
    store = context.guidance.content
    if not store.has(content_hash):
        raise HTTPException(status_code=404, detail="No reference image is stored for that hash.")
    return Response(
        content=store.get(content_hash),
        media_type=PNG_MEDIA_TYPE,
        headers={"Cache-Control": CONTENT_CACHE_CONTROL},
    )
