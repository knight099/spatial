from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from apps.spatial_server.context import ServerContext, get_context
from core.telemetry import STAGE0_BUDGETS

router = APIRouter()


@router.get("/api/diagnostics/camera")
async def camera_diagnostics(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return context.camera.diagnostics().model_dump(mode="json")


@router.get("/api/diagnostics/cameras")
async def cameras_diagnostics(context: Annotated[ServerContext, Depends(get_context)]) -> list[dict[str, object]]:
    return [camera_source.diagnostics().model_dump(mode="json") for camera_source in context.cameras]


@router.get("/api/diagnostics/fusion")
async def fusion_status(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, float | int]:
    return {
        **context.fusion_diagnostics.snapshot(),
        "perception_failures": context.perception_failures,
    }


@router.get("/api/diagnostics/interaction")
async def interaction_diagnostics(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return {
        "three_d_hand_count": sum(1 for hand in context.world.hands.values() if hand.has_3d),
        "state": context.three_d_interaction.engine.state,
        "active_grabs": [
            {"object_id": object_id, "hand_id": constraint.hand_id}
            for object_id, constraint in context.three_d_interaction.engine.constraints.items()
        ],
        "pointing_relationships": [
            relationship.model_dump(mode="json")
            for relationship in context.world.relationships
            if relationship.relation == "pointing_at"
        ],
    }


@router.get("/api/diagnostics/latency")
async def latency_diagnostics(
    context: Annotated[ServerContext, Depends(get_context)],
) -> dict[str, object]:
    """The §3.4 table at runtime: the same numbers the suite asserts.

    An unmeasured budget reports `samples: 0`, `measured_ms: null` and `ok: false`.
    Silently passing an unmeasured budget is how the JPEG transport missed its
    target by 4-6x without anyone noticing.
    """
    results = [budget.check(context.recorder) for budget in STAGE0_BUDGETS]
    return {
        "budgets": [result.model_dump() for result in results],
        "ok": all(result.ok for result in results),
    }
