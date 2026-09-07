"""Casting a host window onto the desk: a capture port, a rectangle, a bounded image store.

Five modules, and the split between them is the point:

- `source` — the port a host window arrives through, its fake, and the refusal when no backend
  exists. The platform adapter is deliberately *not* here; it is `providers/capture/`.
- `pane` — one window's rectangle on the desk, and the only place desk millimetres and source
  pixels meet, in both directions.
- `store` — the frame a pane is showing, addressed by the hash of its bytes, **bounded and
  forgetting**, which is the opposite of `core.guidance.ContentStore` and for a stated reason.
- `controller` — how often a window is grabbed and what reaches the scene when it is; the one
  owner of the `cast-` element namespace.
- `skills` — the only way anything opens, moves or closes a pane: four `cast.*` skills over a
  broker whose queue the perception loop drains. There are no `POST /api/cast/*` routes.

Nothing in this package imports `ai/`, `providers/` or `apps/`, opens a socket or reads a clock.
The whole package is excluded from the industrial edition (`core.editions.manifest.INDUSTRIAL`):
a factory bench does not cast a desktop, and spec §11 says the code is not present rather than
switched off.
"""

from core.cast.controller import (
    MAX_FPS,
    CastController,
    SceneBroadcaster,
    UnknownSource,
    pane_at,
)
from core.cast.pane import (
    CAST_ID_PREFIX,
    CAST_URL_PREFIX,
    MAX_PANES,
    PROJECTED_PX_PER_MM,
    CastPane,
    PointOutsidePane,
    TooManyPanes,
    cast_image_url,
    pane_element,
)
from core.cast.skills import (
    CLOSE_SKILL,
    LIST_SKILL,
    MOVE_SKILL,
    OPEN_SKILL,
    CastBroker,
    PaneCommand,
    PaneHost,
)
from core.cast.source import CAST_EXTRA, CaptureSource, CaptureUnavailable, FakeCaptureSource
from core.cast.store import (
    MAX_FRAME_BYTES,
    RETAINED_PER_PANE,
    FrameTooLarge,
    PaneImageStore,
    downscale,
    encode,
)

__all__ = [
    "CAST_EXTRA",
    "CAST_ID_PREFIX",
    "CAST_URL_PREFIX",
    "CLOSE_SKILL",
    "LIST_SKILL",
    "MAX_FPS",
    "MAX_FRAME_BYTES",
    "MAX_PANES",
    "MOVE_SKILL",
    "OPEN_SKILL",
    "PROJECTED_PX_PER_MM",
    "RETAINED_PER_PANE",
    "CaptureSource",
    "CaptureUnavailable",
    "CastBroker",
    "CastController",
    "CastPane",
    "FakeCaptureSource",
    "FrameTooLarge",
    "PaneCommand",
    "PaneHost",
    "PaneImageStore",
    "PointOutsidePane",
    "SceneBroadcaster",
    "TooManyPanes",
    "UnknownSource",
    "cast_image_url",
    "downscale",
    "encode",
    "pane_at",
    "pane_element",
]
