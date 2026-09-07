"""Calibration state resolution and readiness reporting."""

from __future__ import annotations

import json
import logging

from fastapi import HTTPException

from apps.spatial_server import LOGGER_NAME
from apps.spatial_server.context import ServerContext
from core.calibration.charuco import CharucoCameraCalibrator
from core.calibration.models import PlanarCalibration
from core.projection.multi_projector import MultiProjectorOutputSafetyPlanner

logger = logging.getLogger(LOGGER_NAME)


def resolve_planar_calibration(context: ServerContext, calibration_id: str | None = None) -> PlanarCalibration:
    if calibration_id is not None:
        try:
            calibration = context.planar_calibration_repository.load(calibration_id)
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail="Planar calibration not found") from error
        context.camera_planar_calibrations[calibration.camera_id] = calibration
        if calibration.camera_id == context.camera.id:
            context.latest_planar_calibration = calibration
            context.fusion_world_projector.world_desk_id = calibration.desk_id
    if context.latest_planar_calibration is None:
        raise HTTPException(status_code=409, detail="Save a planar calibration before opening the interactive surface")
    if context.latest_planar_calibration.camera_id != context.camera.id:
        raise HTTPException(status_code=409, detail="Planar calibration belongs to a different camera")
    resolution = context.camera.get_resolution()
    intrinsics = context.latest_planar_calibration.intrinsics
    if intrinsics is not None and resolution != (0, 0) and intrinsics.image_size != resolution:
        raise HTTPException(status_code=409, detail="Camera resolution differs from the planar calibration")
    return context.latest_planar_calibration


def calibration_status(context: ServerContext) -> dict[str, object]:
    intrinsics = context.latest_intrinsics
    if intrinsics is None and context.charuco_calibrator is None:
        intrinsics = context.intrinsics_repository.load_optional(context.camera.id)
    return {
        "active": context.charuco_calibrator is not None,
        "observation_count": 0 if context.charuco_calibrator is None else context.charuco_calibrator.observation_count,
        "minimum_observations": CharucoCameraCalibrator.minimum_observations,
        "intrinsics": None if intrinsics is None else intrinsics.model_dump(mode="json"),
        "planar_calibration": None if context.latest_planar_calibration is None else context.latest_planar_calibration.model_dump(mode="json"),
    }


def restore_active_projector_calibrations(context: ServerContext) -> None:
    context.active_projector_calibration_ids.clear()
    for record in context.phase4_repository.list_latest("projector_calibration_selection"):
        if record.record_id in context.active_projector_calibration_ids:
            continue
        try:
            calibration_id = json.loads(record.payload_json)["calibration_id"]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            logger.warning("Ignoring invalid persisted active projector calibration for %s", record.record_id)
            continue
        if isinstance(calibration_id, str) and calibration_id:
            context.active_projector_calibration_ids[record.record_id] = calibration_id


def multi_projector_output_diagnostics(context: ServerContext) -> dict[str, object]:
    return MultiProjectorOutputSafetyPlanner().evaluate(
        context.world.projector_registry.all(),
        context.planar_calibration_repository.load_all(),
        output_enabled=False,
        active_calibration_ids=context.active_projector_calibration_ids,
    ).model_dump(mode="json")


def fusion_calibration_readiness(context: ServerContext) -> dict[str, object]:
    world_frame_values = {item.world_frame for item in context.camera_extrinsics.values()}
    common_world_frame = next(iter(world_frame_values)) if len(world_frame_values) == 1 else None
    cameras_ready: list[dict[str, object]] = []
    for camera_source in context.cameras:
        intrinsics = context.latest_intrinsics if camera_source.id == context.camera.id and context.latest_intrinsics is not None else context.intrinsics_repository.load_optional(camera_source.id)
        planar = context.camera_planar_calibrations.get(camera_source.id)
        extrinsics = context.camera_extrinsics.get(camera_source.id)
        planar_ready = intrinsics is not None and planar is not None and planar.desk_id == context.fusion_world_projector.world_desk_id
        triangulation_ready = intrinsics is not None and extrinsics is not None and common_world_frame is not None
        issues: list[str] = []
        if intrinsics is None:
            issues.append("intrinsics missing")
        if planar is None:
            issues.append("planar mapping missing")
        elif planar.desk_id != context.fusion_world_projector.world_desk_id:
            issues.append("planar mapping uses a different desk")
        if extrinsics is None:
            issues.append("extrinsics missing")
        elif common_world_frame is None:
            issues.append("extrinsics use different world frames")
        cameras_ready.append(
            {
                "camera_id": camera_source.id,
                "planar_ready": planar_ready,
                "triangulation_ready": triangulation_ready,
                "issues": issues,
            }
        )
    return {
        "world_desk_id": context.fusion_world_projector.world_desk_id,
        "world_frame": common_world_frame,
        "ready_for_planar_fusion": len(context.cameras) >= 2 and all(item["planar_ready"] for item in cameras_ready),
        "ready_for_triangulation": len(context.cameras) >= 2 and all(item["triangulation_ready"] for item in cameras_ready),
        "cameras": cameras_ready,
    }
