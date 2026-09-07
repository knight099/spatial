"""Cast panes over HTTP — reads only, and one of them needs a session.

Two endpoints, and what is *not* here is the design. There is no `POST /api/cast/panes`, no
`PATCH` and no `DELETE`: opening a pane starts grabbing a person's screen, and moving one changes
where a touch through it lands on their host. Nothing acts except through `DoGateway` (CLAUDE.md),
whose only route module is `routes/do.py`, so each is a `cast.*` skill. Stage 5 refused
`POST /api/guidance/load`, Stage 5.5 refused `POST /api/verify/*` and Stage 6B refused
`POST /api/shell/panels` for exactly this.

**`GET /api/cast/image/{hash}` requires a session, and `GET /api/guidance/content/{hash}` does
not.** The difference is what the bytes are. A guidance reference image is a photograph the
customer authored and put in a procedure. A cast frame is a photograph of somebody's screen,
taken ten times a second — their mail, their password field, whatever was open. An unauthenticated
route serving that to anything that can reach the port is the worst read this server could offer,
so it is gated even though the hash is unguessable.

**The consequence is stated rather than worked around: the projector surface cannot fetch a pane
image today.** A `background-image: url(...)` carries no `Authorization` header, so the element
`core.cast.pane.pane_element` builds renders as its title on a dark rectangle rather than as the
window. Casting is therefore *not* end-to-end, and the fix is to authenticate `/ws/surface` and
the fetches that follow it — which is a change to how every surface connects and is not Stage 7's
to make. Widening this route to compensate would trade a real leak for a working demo.

**`core.cast` is imported nowhere in this module**, not even for the URL prefix. `routes/__init__.py`
imports every route module and this one ships in every edition, while the industrial artefact does
not contain `core/cast/` at all — a module-scope import of it would fail that build. So the path is
written out here and `tests/test_stage7_cast.py` asserts it equals what `CAST_URL_PREFIX` builds,
which is the same trade `routes/shell.py` makes and for the same reason.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response

from apps.spatial_server.auth import SessionDep
from apps.spatial_server.context import ServerContext, get_context

router = APIRouter()

# The path this module serves must be the path `core.cast.pane.cast_image_url` builds. Written out
# rather than derived because this module may not import that package — see the docstring — and
# pinned against it by a test, because a route and a URL that disagreed would show every pane as a
# broken image and pass every server test.
IMAGE_ROUTE = "/api/cast/image/{content_hash}"

PNG_MEDIA_TYPE = "image/png"
# A pane frame is addressed by the hash of its bytes, so a URL cannot go stale — but unlike a
# guidance reference it is *evicted* within a couple of grabs, so `immutable` for a year would
# have a browser cache a screenshot of somebody's desktop indefinitely. `no-store` instead: the
# bytes are re-fetched, and nothing keeps them.
IMAGE_CACHE_CONTROL = "no-store"


@router.get("/api/cast/state")
async def cast_state(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    """Which panes are open and where, or why this desk has none.

    `200` with `enabled: false` rather than a `404`: a desk that casts nothing is a normal desk.
    No source *region* is reported and no window title beyond the pane's own — a route that
    listed what is open on the operator's computer would be a read of their host, which this is
    deliberately not.
    """
    controller = context.cast.ensure(context)
    if controller is None:
        return {
            "enabled": False,
            "reason": context.cast.unavailable,
            "panes": [],
            "notices": [],
        }
    return {
        "enabled": True,
        "reason": None,
        "grabs": controller.grabs,
        "sources": list(controller.sources()),
        "panes": [
            {
                "id": pane.id,
                "source_id": pane.source_id,
                "title": pane.label,
                "bounds_mm": pane.bounds_mm.model_dump(mode="json"),
                "source_size_px": list(pane.source_size_px),
                # The scale a touch is mapped by, published so a dashboard can show it. The
                # mapping itself stays in `CastPane`: this is the number, not a second copy of
                # the arithmetic.
                "mm_per_source_px": pane.scale,
                "content_hash": pane.content_hash,
            }
            for pane in controller.panes
        ],
        # Why a pane is no longer there. An operator whose window closed sees this rather than
        # a rectangle that silently disappeared.
        "notices": list(controller.notices),
    }


@router.get(IMAGE_ROUTE)
async def cast_image(
    context: Annotated[ServerContext, Depends(get_context)],
    session: SessionDep,
    content_hash: str,
) -> Response:
    """The bytes for one pane frame, or `404`. Signed in only — the module docstring says why.

    No path is representable here: the parameter is a hash, and the only hashes that resolve are
    the ones the store currently holds. There is nothing to traverse, and nothing to reach after
    the frame has been evicted.
    """
    del session  # Authorisation is the dependency; this handler needs nothing from the session.
    store = context.cast.store
    if store is None or not store.has(content_hash):
        raise HTTPException(status_code=404, detail="No pane frame is stored for that hash.")
    return Response(
        content=store.get(content_hash),
        media_type=PNG_MEDIA_TYPE,
        headers={"Cache-Control": IMAGE_CACHE_CONTROL},
    )
