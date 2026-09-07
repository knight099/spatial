"""What a vision advisor last said about the desk — a read, and only a read.

There is no `POST` here, and that is the design rather than an omission. A model's output may
cause something to be drawn, and drawing is acting on the host: it goes through a `surface.*`
skill and `DoGateway`, the way everything else does. A route that accepted a detection would be
a second way for a model's guess to reach the desk, with no capability check and no audit line —
which is exactly the bypass Task 4 deleted from `ai/tools/base.py`.

Two things this payload is careful about:

- **A label is rendered, never returned raw for reuse.** `UntrustedText.as_display_text()` is
  the documented way out; `str()` on one raises. A dashboard shows it, and nothing decides
  anything from it.
- **A refusal is reported as a refusal.** `things: []` with `refusal: null` means the model
  looked and saw nothing. `things: []` with a `refusal` means we could not ask. Collapsing the
  two would let a broken advisor read as a clear desk.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from apps.spatial_server.context import ServerContext, get_context
from core.config import settings
from core.world.understanding import PerceivedThing

router = APIRouter()


@router.get("/api/understanding/state")
async def understanding_state(
    context: Annotated[ServerContext, Depends(get_context)],
) -> dict[str, object]:
    """The last understanding, its latency, its refusal, and how the advisor has been doing.

    `200` with `configured: false` on a desk that asks no model anything: that is a normal desk,
    and an error code would read to a dashboard as a fault.
    """
    runtime = context.advisor
    understanding = context.world.understanding
    return {
        "configured": bool(settings.vision_advisor),
        "advisor": settings.vision_advisor or None,
        "interval_s": settings.vision_advisor_interval_s,
        "timeout_s": settings.vision_advisor_timeout_s,
        "min_confidence": settings.vision_advisor_min_confidence,
        "calls": runtime.calls,
        "failures": runtime.failures,
        "skipped": runtime.skipped,
        # `False` means nothing has been asked yet, which is not the same as an empty desk.
        "asked": understanding is not None,
        "provider": None if understanding is None else understanding.provider,
        "refusal": None if understanding is None else understanding.refusal,
        "latency_ms": None if understanding is None else understanding.latency_ms,
        "observed_at_s": None if understanding is None else understanding.observed_at_s,
        "things": []
        if understanding is None
        else [_thing(thing) for thing in understanding.things],
    }


def _thing(thing: PerceivedThing) -> dict[str, object]:
    return {
        # Rendered for display. The provider is named beside it so an operator reading a wrong
        # label knows who said it and can disbelieve that advisor rather than the desk.
        "label": thing.label.as_display_text(),
        "label_source": thing.label.source.value,
        "provider": thing.provider,
        "confidence": thing.confidence,
        "reliable_fraction": thing.reliable_fraction,
        "bounds_mm": {
            "x_mm": thing.bounds_mm.x_mm,
            "y_mm": thing.bounds_mm.y_mm,
            "w_mm": thing.bounds_mm.w_mm,
            "h_mm": thing.bounds_mm.h_mm,
        },
    }
