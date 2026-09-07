"""Request bodies for the server's own endpoints.

Only shapes that exist for the HTTP boundary live here; domain models stay in
`core` and `ai`.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from core.room.plane_patch import PlanePatchSurfaceType


class VisionScanRequest(BaseModel):
    ocr: bool = False


class WorkflowEvidenceRequest(BaseModel):
    note: str = ""
    require_qr: bool = False


class CameraExtrinsicsRequest(BaseModel):
    camera_id: str
    world_frame: str = "CHARUCO_BOARD"


class PlanePatchPromotionRequest(BaseModel):
    surface_id: str = Field(min_length=1, max_length=96)
    surface_type: PlanePatchSurfaceType
    approved: bool = False


class BrowserProjectorRequest(BaseModel):
    projector_id: str = Field(default="browser-projector", min_length=1, max_length=96)
    width: int = Field(default=1920, ge=320, le=7680)
    height: int = Field(default=1080, ge=240, le=4320)


class DeskScaleRequest(BaseModel):
    """One spoken measurement: "that edge is 1.1 metres"."""

    observed_span_m: float = Field(gt=0.0, le=10.0)
    # Camera pixels, because that is where the operator pointed. The desk frame is
    # what this request is about to change, so it cannot be the frame it arrives in.
    reference_points_camera: tuple[tuple[float, float], tuple[float, float]]


class DeskDwellRequest(BaseModel):
    """Live dwell retuning. Every field optional: a caller tunes one thing at a time."""

    dwell_ms: float | None = Field(default=None, gt=0.0, le=5_000.0)
    release_ms: float | None = Field(default=None, ge=0.0, le=5_000.0)
    hover_margin_m: float | None = Field(default=None, gt=0.0, le=0.1)
    jitter_tolerance_m: float | None = Field(default=None, gt=0.0, le=0.1)
