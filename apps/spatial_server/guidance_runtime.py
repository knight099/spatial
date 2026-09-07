"""Guidance inside the server: what holds the controller, and what the loop calls.

One `ServerContext` field, `guidance`, following `do` and `listen`. A field rather than a
`cached_property` for the same reason those two are: `context.py` is at its size limit, and
the composition belongs where the decisions are.

Three seams are deliberately explicit:

- **A queue of one.** `install` is called from the `guidance.load` skill, which is
  synchronous, and drawing is `async`. So the skill leaves the procedure in `incoming` and
  the next perception cycle loads it. That is a hand-off, not a second source of truth: the
  field is cleared the moment the controller takes it, and nothing reads it in between.
- **The controller is built on first use, and holds no desk service.** Reading
  `context.desk_sense` opens the camera to learn its resolution, so the desk state is
  *passed in* each cycle by whoever already has it. A desk with no procedure loaded never
  touches the camera on guidance's account.
- **Markers read the frame Desk Sense already normalized.** `DeskSenseService.last_frame` is
  that frame. Normalizing again in this module would cost a second pass per cycle and would
  be a second answer to what the desk looks like. On a desk with no projector raster
  (`desk_projector_image is None`) there is no frame, so detection does not run and the
  parts stay unlocalised with a stated reason — which is Stage 2's open item, not a new one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from apps.spatial_server.content_runtime import guidance_content_store
from apps.spatial_server.do_runtime import WorkflowProcedureHost
from apps.spatial_server.verify_runtime import LazyAdvanceGate
from core.calibration.models import PlanarCalibration
from core.config import settings
from core.guidance.content import ContentStore
from core.guidance.controller import GuidanceController
from core.guidance.markers import MarkerDetection, MarkerDetector
from core.guidance.models import Procedure

if TYPE_CHECKING:  # pragma: no cover - import cycle only at type-check time
    from apps.spatial_server.context import ServerContext


@dataclass
class GuidanceRuntime:
    """Where the server keeps the running work instruction.

    `content` holds reference-image bytes. In memory for the length of the process unless
    `content_persistence_enabled` is set, in which case `content_runtime.guidance_content_store`
    puts them behind a `FileBroker` under `content_root/reference` — the desk's own bookkeeping,
    not the gateway's `files` root. What has not changed is *ingest*: `ContentStore.put`
    validates an image somebody handed the desk, that is an action on a caller's authority, and
    `tests/test_stage5_architecture.py` still asserts no module here calls it.
    """

    incoming: Procedure | None = None
    controller: GuidanceController | None = None
    content: ContentStore = field(default_factory=guidance_content_store)
    detector: MarkerDetector | None = None
    detector_calibration: PlanarCalibration | None = None
    loads: int = 0

    def install(self, procedure: Procedure) -> None:
        """`ProcedureSink`: the skill hands over here, the loop picks it up."""
        self.incoming = procedure


def guidance_controller(context: ServerContext) -> GuidanceController:
    """The one controller, built on first use."""
    runtime = context.guidance
    if runtime.controller is None:
        runtime.controller = GuidanceController(
            # A second `WorkflowProcedureHost` beside the gateway's is not a second answer:
            # the adapter holds no state and both delegate to `context.sop_workflow`, which
            # is the one thing that knows which step we are on.
            WorkflowProcedureHost(context.sop_workflow),
            None,
            context.scene_store,
            context.surface_hub,
            content=runtime.content,
            # Verification holds the procedure where it is until the step being left has been
            # judged. Lazy, because the service is constructed with this controller as its
            # `PartStateSink` — see `verify_runtime.LazyAdvanceGate`.
            gate=LazyAdvanceGate(context),
            image_min_legibility=settings.guidance_min_legibility,
        )
    return runtime.controller


def marker_detections(context: ServerContext) -> tuple[MarkerDetection, ...]:
    """Markers in the frame Desk Sense last normalized, or nothing, with no second pass.

    The detector is rebuilt when the calibration object changes, because its homography is
    read once in `__init__`: a detector holding yesterday's calibration would report
    positions in millimetres of a desk that has since moved.
    """
    runtime = context.guidance
    calibration = context.latest_planar_calibration
    frame = context.desk_sense.last_frame
    if calibration is None or frame is None:
        return ()
    if runtime.detector is None or runtime.detector_calibration is not calibration:
        runtime.detector = MarkerDetector(
            calibration, dictionary=settings.guidance_marker_dictionary
        )
        runtime.detector_calibration = calibration
    return runtime.detector.detect(frame)


async def refresh_guidance(context: ServerContext, *, observed: bool) -> bool:
    """One guidance redraw. Returns whether anything was drawn.

    `observed` is what `observe_desk` just returned. It is passed rather than inferred
    because reading `context.desk_sense` opens the camera to learn its resolution, and a
    desk with no procedure loaded must not be made to do that.

    Cheap on an idle desk by construction: with nothing loaded and nothing incoming this
    returns before it builds a controller, let alone renders. That is what keeps guidance
    off the fast loop's budget — it is not on the fast loop at all, and the slow loop pays
    nothing for it until a procedure exists.
    """
    runtime = context.guidance
    procedure = runtime.incoming
    if procedure is None and runtime.controller is None:
        return False
    controller = guidance_controller(context)
    if procedure is not None:
        runtime.incoming = None
        runtime.loads += 1
        await controller.load(procedure)
        return True
    if controller.procedure is None:
        return False
    if not observed:
        # Nothing was normalized this cycle, so there is no fresher desk state and no frame
        # to find a marker in. The controller redraws against what it already knows.
        await controller.refresh(controller.desk_state)
        return True
    await controller.refresh(context.desk_sense.state, marker_detections(context))
    return True
