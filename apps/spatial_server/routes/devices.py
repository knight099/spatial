from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.devices_runtime import (
    activate_opencv_camera,
    active_opencv_cameras,
    configure_browser_projector_profile,
    device_onboarding_readiness,
)
from apps.spatial_server.schemas import BrowserProjectorRequest
from apps.spatial_server.services.records import persist_phase4_record
from apps.spatial_server.settings_parsing import parse_camera_network_urls
from core.config import settings
from devices.cameras.discovery import DiscoveredCamera

router = APIRouter()


@router.get("/api/devices/cameras")
async def discover_cameras(context: Annotated[ServerContext, Depends(get_context)],
    max_device_index: int | None = Query(default=None, ge=0, le=64),
) -> list[dict[str, object]]:
    if settings.simulation:
        return [
            DiscoveredCamera(
                device_index=index,
                camera_id=camera_source.id,
                available=True,
                active=camera_source.id == context.camera.id,
                resolution=camera_source.get_resolution() or None,
                driver="simulation",
                limitation="Simulation cameras do not represent a physical UVC device",
            ).model_dump(mode="json")
            for index, camera_source in enumerate(context.cameras)
        ]
    maximum = settings.camera_discovery_max_index if max_device_index is None else max_device_index
    return [
        item.model_dump(mode="json")
        for item in context.camera_discovery.discover(
            maximum,
            active_opencv_cameras(context),
            max_consecutive_unavailable=settings.camera_discovery_max_consecutive_unavailable,
            network_urls=parse_camera_network_urls(),
        )
    ]


@router.post("/api/devices/cameras/{device_index}/connect")
async def connect_camera(context: Annotated[ServerContext, Depends(get_context)], device_index: int) -> dict[str, object]:
    if settings.simulation:
        raise HTTPException(status_code=409, detail="Physical camera selection is unavailable in simulation mode")
    try:
        selected = await activate_opencv_camera(context, device_index)
    except RuntimeError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    persist_phase4_record(
        context,
        "device_camera_selection",
        "primary",
        {"camera_id": selected.id, "device_index": selected.device_index},
    )
    persist_phase4_record(
        context,
        "audit",
        "primary_camera_selected",
        {"camera_id": selected.id, "device_index": selected.device_index},
    )
    return {
        "camera_id": selected.id,
        "device_index": selected.device_index,
        "diagnostics": selected.diagnostics().model_dump(mode="json"),
        "calibration_reset": True,
    }


@router.get("/api/devices/readiness")
async def devices_readiness(context: Annotated[ServerContext, Depends(get_context)]) -> dict[str, object]:
    return device_onboarding_readiness(context)


@router.get("/api/devices/projectors")
async def projector_devices(context: Annotated[ServerContext, Depends(get_context)]) -> list[dict[str, object]]:
    transport = "simulated" if settings.simulation else "browser_display"
    return [
        {
            "projector_id": context.projector.id,
            "resolution": context.projector.get_resolution(),
            "transport": transport,
            "connected": True,
            "calibration_target_url": "/api/calibration/projector/target.svg",
            "projection_url": "/api/projection/preview.svg",
            "instruction": (
                "Open surface.html from the web app on the projector display and enter full-screen mode"
                if transport == "browser_display"
                else "Simulation output is available only inside this Spatial process"
            ),
            "limitation": (
                "Browser-display mode does not control display power, HDMI routing, or vendor projector settings"
                if transport == "browser_display"
                else "No physical projector is connected in simulation mode"
            ),
        }
    ]


@router.put("/api/devices/projectors/browser")
async def configure_browser_projector(context: Annotated[ServerContext, Depends(get_context)], request: BrowserProjectorRequest) -> dict[str, object]:
    if settings.simulation:
        raise HTTPException(status_code=409, detail="Browser projector configuration is unavailable in simulation mode")
    replacement = await configure_browser_projector_profile(
        context,
        request.projector_id,
        (request.width, request.height),
    )
    persist_phase4_record(
        context,
        "device_projector_profile",
        "active",
        {"projector_id": replacement.id, "resolution": replacement.get_resolution()},
    )
    persist_phase4_record(
        context,
        "audit",
        "browser_projector_configured",
        {"projector_id": replacement.id, "resolution": replacement.get_resolution()},
    )
    return {
        "projector_id": replacement.id,
        "resolution": replacement.get_resolution(),
        "transport": "browser_display",
        "calibration_target_url": "/api/calibration/projector/target.svg",
        "projection_url": "/api/projection/preview.svg",
        "instruction": "Open surface.html from the web app on the projector display and enter full-screen mode",
    }
