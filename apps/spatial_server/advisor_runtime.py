"""A vision advisor inside the server: what is asked, how often, and where the answer lands.

One `ServerContext` field, `advisor`, following `do`, `listen`, `guidance` and `verify` for the
same reason: `context.py` is at its size limit and the composition belongs where the decisions
are. Five seams are deliberately explicit:

- **The answer lands on the world, not here.** `SpatialWorld.understanding` is the one holder,
  in a slot of its own beside `objects`. Two places holding one understanding could disagree,
  and the plan's own requirement is that a model's things be readable where the agent reads the
  world *and* be distinguishable from `ObjectRegistry`'s calibrated objects. A separate slot is
  both. So this runtime holds the provider, the cadence clock and the counters, and no copy of
  what was said.

- **The advisor rides the slow loop.** `refresh_understanding` is called from
  `perception_cycle`, never from `fast_loop`: asking a model what is on the desk takes hundreds
  of milliseconds and `fast_loop`'s budgets are single-digit milliseconds. It is also rate
  limited on top of that, at `vision_advisor_interval_s` — the perception loop runs at 30 Hz and
  a model does not need to be asked thirty times a second what a desk looks like.

- **The call is bounded here as well as in the adapter.** The remote and multimodal adapters
  each time out on their own, and the local one cannot: an inference call is a thread. So the
  timeout is applied at this seam, where every provider — including an injected fake — passes
  through it. A slow advisor is skipped and counted, never waited for. `vision_advisor_timeout_s`
  is not a latency budget and `STAGE0_BUDGETS` is deliberately unchanged: the desk is not slower
  because a model is.

- **A refusal is published, not swallowed.** A configured provider that failed writes a
  `SceneUnderstanding` carrying the reason, so `GET /api/understanding/state` says "we could not
  ask" rather than returning an empty list that reads like a clear desk.

- **Nothing is constructed until something asks.** The provider is built on first use, and the
  imports for it are inside the branch that needs them: `ultralytics` and `google-genai` are
  optional extras, and a station configured for one must not need the other installed.
"""

from __future__ import annotations

import asyncio
import logging
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from apps.spatial_server import LOGGER_NAME
from core.calibration.models import PlanarCalibration
from core.config import settings
from core.desk_sense.normalize import NormalizedFrame
from core.do.gateway import monotonic_s
from core.perception.rgb import Detection2D
from core.surface.diff import AddOp, RemoveOp, SceneOp, UpdateOp
from core.surface.units import MM_PER_M
from core.world.advisory import ADVISORY_ID_PREFIX, advisory_elements
from devices.sensors.base import Observation
from providers.vision.understanding import SceneUnderstandingProvider, refusal

if TYPE_CHECKING:  # pragma: no cover - import cycle only at type-check time
    from apps.spatial_server.context import ServerContext

logger = logging.getLogger(LOGGER_NAME)

#: A cadence clock that has never ticked. Any monotonic reading is greater than this, so the
#: first cycle always asks; `0.0` would make "asked as the process started" indistinguishable
#: from "never asked", which is the initialiser this constant exists to avoid.
NEVER_ASKED_S = float("-inf")

#: How long a remote endpoint has to answer at the socket level. The adapter's own
#: `asyncio.wait_for` is the deadline that matters; this stops a hung connection pinning a
#: thread for the life of the process after the adapter has already given up.
SOCKET_TIMEOUT_MARGIN_S = 2.0


@dataclass
class AdvisorRuntime:
    """Which model this desk asks, when it last asked, and how that has gone."""

    provider: SceneUnderstandingProvider | None = None
    last_asked_s: float = NEVER_ASKED_S
    #: Cycles where a provider was actually asked about a frame.
    calls: int = 0
    #: Calls that raised, timed out, or came back as a refusal.
    failures: int = 0
    #: Cycles where a provider was configured but the desk had nothing to show it — no
    #: normalized frame, or no calibration. Counted rather than logged, so "the advisor is
    #: configured and has never seen anything" is visible instead of reading as a quiet desk.
    skipped: int = 0


def desk_size_mm() -> tuple[float, float]:
    """The stated desk, in the millimetres `things_from_pixel_boxes` compares against."""
    width_m, height_m = settings.desk_size_m
    return (width_m * MM_PER_M, height_m * MM_PER_M)


def advisor_provider(context: ServerContext) -> SceneUnderstandingProvider | None:
    """The configured advisor, built on first use, or `None` because none is configured."""
    runtime = context.advisor
    if runtime.provider is None and settings.vision_advisor:
        runtime.provider = _build_provider(context)
    return runtime.provider


async def refresh_understanding(
    context: ServerContext,
    *,
    frame: NormalizedFrame | None,
    calibration: PlanarCalibration | None,
) -> None:
    """Ask the advisor, at most every `vision_advisor_interval_s`. Costs nothing if none is set.

    Called from `perception_cycle`. Every path leaves either a `SceneUnderstanding` on the world
    or the world untouched, and every failure moves a counter: an advisor that silently stopped
    working must not read like an advisor that keeps finding an empty desk.
    """
    provider = advisor_provider(context)
    if provider is None:
        return
    runtime = context.advisor
    now_s = monotonic_s()
    if now_s - runtime.last_asked_s < settings.vision_advisor_interval_s:
        return
    runtime.last_asked_s = now_s
    if frame is None or calibration is None:
        runtime.skipped += 1
        context.world.understanding = refusal(
            provider.name, "no normalized frame and calibration to show a model", now_s=now_s
        )
        return
    runtime.calls += 1
    try:
        understanding = await asyncio.wait_for(
            provider.understand(frame, calibration), timeout=settings.vision_advisor_timeout_s
        )
    except TimeoutError:
        runtime.failures += 1
        context.world.understanding = refusal(
            provider.name,
            f"advisor timed out after {settings.vision_advisor_timeout_s:g}s",
            now_s=now_s,
        )
        return
    # Narrow deliberately: a broken endpoint, an unreadable reply and a missing model are what an
    # advisor absorbs. A programming error is not, and one hidden behind a refusal here would
    # leave the desk reporting a degraded model rather than a bug.
    except (RuntimeError, ValueError, OSError, ImportError) as error:
        runtime.failures += 1
        logger.warning("vision advisor %s raised %s", provider.name, type(error).__name__)
        context.world.understanding = refusal(
            provider.name, f"advisor raised {type(error).__name__}", now_s=now_s
        )
        return
    if understanding.refusal is not None:
        runtime.failures += 1
    context.world.understanding = understanding


async def draw_understanding(context: ServerContext) -> int:
    """Write the `advisory-` namespace from the latest answer. Returns elements wanted.

    Read-then-`mutate`, exactly as `GuidanceController._commit` does for `guidance-`: the
    fast loop's `pointer` lives in the same scene, so `set_scene` would blank it. The
    namespace is the whole of what this function may touch, and a cycle where nothing
    changed emits no ops and does not broadcast.
    """
    understanding = context.world.understanding
    wanted = (
        {}
        if understanding is None
        else {
            element.id: element
            for element in advisory_elements(
                understanding,
                min_reliable_fraction=settings.advisory_min_reliable_fraction,
                max_things=settings.advisory_max_things,
            )
        }
    )
    showing = {
        element.id: element
        for element in context.scene_store.scene.elements
        if element.id.startswith(ADVISORY_ID_PREFIX)
    }
    ops: list[SceneOp] = [
        RemoveOp(id=element_id) for element_id in showing if element_id not in wanted
    ]
    for element_id, element in wanted.items():
        previous = showing.get(element_id)
        if previous is None:
            ops.append(AddOp(element=element))
        elif previous != element:
            ops.append(UpdateOp(element=element))
    if context.scene_store.mutate(*ops).ops:
        await context.surface_hub.broadcast()
    return len(wanted)


def _build_provider(context: ServerContext) -> SceneUnderstandingProvider | None:
    """One of the three adapters, wired to whatever this machine can actually call out to."""
    configured = settings.vision_advisor
    if configured == "local":
        return _local_detector()
    if configured == "remote":
        return _remote_detector()
    if configured == "multimodal":
        return _multimodal_detector(context)
    return None


def _local_detector() -> SceneUnderstandingProvider:
    """YOLO on this machine, behind the port. The weights load on the first inference."""
    from providers.vision.understanding_yolo import LocalDetector, detections_from_yolo
    from providers.vision.yolo import YOLOObjectDetector

    detector = YOLOObjectDetector(settings.yolo_model, settings.yolo_confidence)

    async def detect(image: NDArray[np.uint8]) -> Sequence[Detection2D]:
        # The albedo, wrapped as the `Observation` the existing detector takes. A synthesised
        # sensor id, because this is not a camera: nothing may attribute these boxes to one.
        return await detector.detect(
            Observation(sensor_id="vision-advisor", timestamp=datetime.now(UTC), rgb=image)
        )

    return LocalDetector(
        detections_from_yolo(detect),
        desk_size_mm=desk_size_mm(),
        min_confidence=settings.vision_advisor_min_confidence,
    )


def _remote_detector() -> SceneUnderstandingProvider | None:
    """A model at a configured URL, over the standard library. No HTTP client is a dependency."""
    from providers.vision.understanding_remote import RemoteDetector

    endpoint = settings.vision_advisor_endpoint
    if not endpoint:
        logger.warning("vision_advisor=remote with no vision_advisor_endpoint; not asking anyone")
        return None

    async def post(url: str, png: bytes) -> str:
        return await asyncio.to_thread(_post_png, url, png)

    return RemoteDetector(
        post,
        endpoint=endpoint,
        desk_size_mm=desk_size_mm(),
        timeout_s=settings.vision_advisor_timeout_s,
        min_confidence=settings.vision_advisor_min_confidence,
    )


def _post_png(url: str, png: bytes) -> str:
    """The albedo to this station's own configured URL. Blocking, so it runs on a thread."""
    request = urllib.request.Request(
        url, data=png, headers={"Content-Type": "image/png"}, method="POST"
    )
    with urllib.request.urlopen(
        request, timeout=settings.vision_advisor_timeout_s + SOCKET_TIMEOUT_MARGIN_S
    ) as response:
        body = response.read()
    return bytes(body).decode("utf-8", errors="replace")


def _multimodal_detector(context: ServerContext) -> SceneUnderstandingProvider | None:
    """Gemini, asked the one fixed question in `understanding_gemini.PROMPT`."""
    from providers.vision.understanding_gemini import MultimodalDetector

    vision = context.gemini_scene
    if vision is None:
        logger.warning("vision_advisor=multimodal with SPATIAL_GEMINI_SCENE_ENABLED unset")
        return None

    async def ask(payload: Mapping[str, object]) -> str:
        prompt = payload["prompt"]
        image_png = payload["image_png"]
        if not isinstance(prompt, str) or not isinstance(image_png, bytes):
            raise TypeError("A multimodal advisor payload is a prompt and PNG bytes")
        # Decoded because `GeminiOCRProvider.generate` owns how an image reaches this vendor,
        # and it encodes what it is given. The round trip costs a decode and keeps the payload
        # contract — a fixed prompt and the albedo, nothing else — in one asserted place.
        decoded = cv2.imdecode(np.frombuffer(image_png, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("The normalized frame did not survive being encoded as a PNG")
        return await vision.generate(decoded, prompt)

    return MultimodalDetector(
        ask,
        desk_size_mm=desk_size_mm(),
        timeout_s=settings.vision_advisor_timeout_s,
        min_confidence=settings.vision_advisor_min_confidence,
    )


__all__ = [
    "NEVER_ASKED_S",
    "AdvisorRuntime",
    "advisor_provider",
    "desk_size_mm",
    "draw_understanding",
    "refresh_understanding",
]
