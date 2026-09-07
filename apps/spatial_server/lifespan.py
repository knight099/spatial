"""Application startup and shutdown."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from apps.spatial_server import LOGGER_NAME
from apps.spatial_server.context import ServerContext
from apps.spatial_server.dev_scene import apply_dev_scene
from apps.spatial_server.devices_runtime import restore_device_profiles
from apps.spatial_server.loops import start_loops
from apps.spatial_server.services.calibration import restore_active_projector_calibrations
from core.config import settings
from core.world.registries import ProjectorDescriptor, SensorDescriptor

logger = logging.getLogger(LOGGER_NAME)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    context: ServerContext = app.state.context
    context.phase4_repository.initialize()
    context.camera_extrinsics.clear()
    context.sensor_extrinsics.clear()
    context.camera_planar_calibrations.clear()
    await restore_device_profiles(context)
    restore_active_projector_calibrations(context)
    configured_camera_ids = {camera_source.id for camera_source in context.cameras}
    for calibration in context.planar_calibration_repository.load_all():
        if calibration.camera_id not in configured_camera_ids:
            continue
        current = context.camera_planar_calibrations.get(calibration.camera_id)
        if current is None or calibration.created_at > current.created_at:
            context.camera_planar_calibrations[calibration.camera_id] = calibration
    context.latest_planar_calibration = context.camera_planar_calibrations.get(context.camera.id)
    context.fusion_world_projector.world_desk_id = None if context.latest_planar_calibration is None else context.latest_planar_calibration.desk_id
    if context.fusion_world_projector.world_desk_id is not None:
        for camera_id, calibration in list(context.camera_planar_calibrations.items()):
            if calibration.desk_id != context.fusion_world_projector.world_desk_id:
                del context.camera_planar_calibrations[camera_id]
    for camera_source in context.cameras:
        intrinsics = context.intrinsics_repository.load_optional(camera_source.id)
        if camera_source.id == context.camera.id and intrinsics is not None:
            context.latest_intrinsics = intrinsics
        extrinsics = context.extrinsics_repository.load_optional(camera_source.id)
        if extrinsics is not None:
            context.camera_extrinsics[camera_source.id] = extrinsics
    for camera_source in context.cameras:
        await camera_source.start()
    await context.projector.start()
    for camera_source in context.cameras:
        context.world.sensors[camera_source.id] = camera_source
        context.world.sensor_registry.register(SensorDescriptor(id=camera_source.id, type="rgb_camera", capabilities=camera_source.capabilities, connected=True))
    context.world.projectors[context.projector.id] = context.projector
    context.world.projector_registry.register(ProjectorDescriptor(id=context.projector.id, resolution=context.projector.resolution, connected=True))
    if settings.surface_dev_scene:
        apply_dev_scene(context)
    context.pipeline_tasks = start_loops(context)
    logger.info("Spatial server started (simulation=%s, vision_backend=%s)", settings.simulation, settings.vision_backend)
    yield
    for camera_source in context.cameras:
        await camera_source.stop()
    await context.projector.stop()
    for task in context.pipeline_tasks:
        task.cancel()
    await asyncio.gather(*context.pipeline_tasks, return_exceptions=True)
