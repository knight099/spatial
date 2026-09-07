"""Desk Sense over HTTP: set the desk up, give it a scale, read what it sees.

Every failure here has a message meant for a person standing at the desk, because
that is who reads it. `503` means the desk has no camera or projector in this
process; `422` means calibration ran and could not converge; `409` means something
was asked of geometry the desk does not have yet.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.pilot_runtime import pilot_sink
from apps.spatial_server.schemas import DeskDwellRequest, DeskScaleRequest
from core.desk_sense.autocal import CalibrationFailed
from core.desk_sense.service import DeskSenseNotCalibrated
from core.do.gateway import monotonic_s

router = APIRouter()


@router.post("/api/desk/calibrate")
async def calibrate_desk(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    capture = context.desk_capture
    if capture is None:
        raise HTTPException(status_code=503, detail="No camera or projector is available.")
    # Counted before it runs: minutes spent on a calibration that failed to converge are
    # minutes the shift lost, and this kind carries no outcome to distinguish them by.
    pilot = pilot_sink(context)
    if pilot is not None:
        pilot.note_recalibration(monotonic_s())
    try:
        state = context.desk_sense.calibrate(capture)
    except CalibrationFailed as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "calibration_id": state.calibration_id,
        "accuracy": state.accuracy.model_dump(mode="json"),
        "observation_count": context.desk_sense.last_observation_count,
        "rejected_count": context.desk_sense.last_rejected_count,
    }


@router.post("/api/desk/scale")
async def set_desk_scale(
    context: Annotated[ServerContext, Depends(get_context)],
    request: DeskScaleRequest,
) -> dict[str, object]:
    try:
        state = context.desk_sense.set_scale_from_measurement(
            request.observed_span_m,
            (request.reference_points_camera[0], request.reference_points_camera[1]),
        )
    except DeskSenseNotCalibrated as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        # `scale_from_measurement` refuses a span it cannot believe — two reference
        # points a few pixels apart, say. That is the operator's mistake to see.
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "scale_source": state.scale_source.value,
        "desk_size_m": list(context.desk_sense.desk_size_m),
        "accuracy": state.accuracy.model_dump(mode="json"),
    }


@router.get("/api/desk/state")
async def desk_state(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    state = context.desk_sense.state
    if state is None:
        raise HTTPException(
            status_code=409,
            detail="The desk has not been calibrated yet. Run desk calibration first.",
        )
    payload = state.model_dump(mode="json")
    # Skips are part of the answer, not diagnostics: a state with no regions and a
    # rising skip count means the loop cannot see, which reads nothing like an empty desk.
    payload["observation_skips"] = context.desk_observation_skips
    return payload


@router.post("/api/desk/dwell")
async def retune_dwell(
    context: Annotated[ServerContext, Depends(get_context)],
    request: DeskDwellRequest,
) -> dict[str, object]:
    """Stage 1 carry-forward: tune the dwell feel with a hand on the desk.

    Live rather than restart-and-retry, because the thing being judged is how the
    wait feels, and a restart drops the hand that was judging it.
    """
    return dict(
        context.planar_interaction.retune(
            dwell_ms=request.dwell_ms,
            release_ms=request.release_ms,
            hover_margin_m=request.hover_margin_m,
            jitter_tolerance_m=request.jitter_tolerance_m,
        )
    )
