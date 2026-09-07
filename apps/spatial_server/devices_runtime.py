"""Runtime device selection: primary camera and browser-display projector."""

from __future__ import annotations

import json
import logging

from apps.spatial_server import LOGGER_NAME
from apps.spatial_server.context import ServerContext
from apps.spatial_server.displays import (
    DisplayEnumerator,
    ProjectorChoice,
    choose_projector,
    enumerate_displays,
)
from apps.spatial_server.vision_runtime import build_hand_detector
from core.config import settings
from core.perception import BasicRGBPerception
from core.world.registries import ProjectorDescriptor, SensorDescriptor
from devices.cameras.opencv import OpenCVCamera
from devices.projectors.browser import BrowserProjector

logger = logging.getLogger(LOGGER_NAME)


def active_opencv_cameras(context: ServerContext) -> dict[int, tuple[str, tuple[int, int]]]:
    return {
        camera_source.device_index: (camera_source.id, camera_source.get_resolution())
        for camera_source in context.cameras
        if isinstance(camera_source, OpenCVCamera)
    }


def refresh_primary_camera_calibration(context: ServerContext) -> None:
    context.charuco_calibrator = None
    context.latest_intrinsics = context.intrinsics_repository.load_optional(context.camera.id)
    context.latest_planar_calibration = context.camera_planar_calibrations.get(context.camera.id)
    context.fusion_world_projector.world_desk_id = (
        None if context.latest_planar_calibration is None else context.latest_planar_calibration.desk_id
    )
    context.planar_interaction.reset()
    context.planar_surface.reset()
    context.scene_agent.clear()


async def activate_opencv_camera(context: ServerContext, device_index: int) -> OpenCVCamera:
    """Switch the primary UVC/OpenCV camera without claiming vendor-specific support."""

    async with context.device_runtime_lock:
        selected = next(
            (
                camera_source
                for camera_source in context.cameras
                if isinstance(camera_source, OpenCVCamera)
                and camera_source.device_index == device_index
            ),
            None,
        )
        if selected is None:
            selected = OpenCVCamera(
                camera_id=f"opencv-camera-{device_index}",
                device_index=device_index,
                mirrored=settings.camera_mirrored,
            )
            await selected.start()
        if selected is context.camera:
            return selected
        previous = context.camera
        context.cameras[:] = [
            selected,
            *[
                camera_source
                for camera_source in context.cameras
                if camera_source is not previous and camera_source is not selected
            ],
        ]
        context.camera = selected
        context.perception = BasicRGBPerception(context.detector, max_match_distance=0.3)
        context.perceptions.pop(previous.id, None)
        context.perceptions[selected.id] = BasicRGBPerception(context.detector, max_match_distance=0.3)
        # The swapped-in camera needs its *own* hand detector for the reason the collection
        # is per camera at all: a `VIDEO`-mode instance carries the previous camera's
        # tracking state and its last timestamp. Only when this desk tracks hands at all.
        if context.hand_detectors.pop(previous.id, None) is not None:
            context.hand_detectors[selected.id] = build_hand_detector()
        context.fusion_runtime.engines.pop(previous.id, None)
        context.fusion_runtime.engines[selected.id] = context.perceptions[selected.id]
        context.world.sensors.pop(previous.id, None)
        context.world.sensor_registry.remove(previous.id)
        context.world.sensors[selected.id] = selected
        context.world.sensor_registry.register(
            SensorDescriptor(
                id=selected.id,
                type="rgb_camera",
                capabilities=selected.capabilities,
                connected=True,
                health={"driver": "opencv", "device_index": selected.device_index},
            )
        )
        refresh_primary_camera_calibration(context)
        await previous.stop()
        return selected


async def configure_browser_projector_profile(
    context: ServerContext,
    projector_id: str,
    resolution: tuple[int, int],
) -> BrowserProjector:
    """Replace the browser-display profile without driving physical output."""

    async with context.device_runtime_lock:
        if (
            isinstance(context.projector, BrowserProjector)
            and context.projector.id == projector_id
            and context.projector.get_resolution() == resolution
        ):
            return context.projector
        replacement = BrowserProjector(projector_id, resolution)
        await replacement.start()
        previous = context.projector
        context.projector = replacement
        context.world.projectors.pop(previous.id, None)
        context.world.projector_registry.remove(previous.id)
        context.world.projectors[replacement.id] = replacement
        context.world.projector_registry.register(
            ProjectorDescriptor(
                id=replacement.id,
                resolution=replacement.get_resolution(),
                connected=True,
                health={"transport": "browser_display"},
            )
        )
        await previous.stop()
        return replacement


async def apply_projector_display(
    context: ServerContext, enumerator: DisplayEnumerator | None = None
) -> ProjectorChoice:
    """Adopt the chosen display's resolution as the browser-display profile.

    `BrowserProjector` stays what it has been since Stage 0 — a display *profile*, not an
    output path. Pixels reach the projector through `SurfaceHub`, and giving this class a
    second way to emit them would put two answers behind one `Projector.project`. What it
    owns is the resolution, and that has to be the panel's real one: the server rasterizes
    at `projector_resolution` (`raster_runtime.py`) and the browser warps to the same
    homography, so a profile that disagrees with the panel is a warp that lands wrong.

    The enumerated resolution therefore wins over a persisted profile. The reason for the
    choice is logged either way: a one-display development machine gets no projector, and
    an operator asking why must not have to guess.
    """
    choice = choose_projector(enumerate_displays(enumerator), settings.projector_display_index)
    if choice.display is None:
        logger.warning("No projector display selected: %s", choice.reason)
        return choice
    logger.info(
        "Projector display %dx%d selected: %s",
        choice.display.resolution[0],
        choice.display.resolution[1],
        choice.reason,
    )
    await configure_browser_projector_profile(
        context, context.projector.id, choice.display.resolution
    )
    return choice


async def restore_device_profiles(context: ServerContext) -> None:
    """Restore persisted selections only for physical OpenCV/browser-display mode."""

    if settings.simulation:
        return
    projector_payload = context.phase4_repository.latest("device_projector_profile", "active")
    if projector_payload is not None:
        try:
            payload = json.loads(projector_payload)
            projector_id = payload["projector_id"]
            resolution = payload["resolution"]
            if (
                not isinstance(projector_id, str)
                or not projector_id
                or not isinstance(resolution, list)
                or len(resolution) != 2
            ):
                raise ValueError("Invalid browser projector profile")
            await configure_browser_projector_profile(
                context,
                projector_id,
                (int(resolution[0]), int(resolution[1])),
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            logger.warning("Ignoring invalid persisted browser projector profile")
    await apply_projector_display(context)
    camera_payload = context.phase4_repository.latest("device_camera_selection", "primary")
    if camera_payload is not None:
        try:
            device_index = json.loads(camera_payload)["device_index"]
            if not isinstance(device_index, int) or device_index < 0:
                raise ValueError("Invalid primary camera device index")
            await activate_opencv_camera(context, device_index)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError, RuntimeError):
            logger.warning("Ignoring unavailable persisted primary camera selection")


def device_onboarding_readiness(context: ServerContext) -> dict[str, object]:
    """Summarizes setup prerequisites without authorizing physical projector output."""

    diagnostics = context.camera.diagnostics()
    intrinsics = context.latest_intrinsics or context.intrinsics_repository.load_optional(context.camera.id)
    matching_calibrations = [
        calibration
        for calibration in context.planar_calibration_repository.load_all()
        if calibration.camera_id == context.camera.id and calibration.projector_id == context.projector.id
    ]
    selected_calibration_id = context.active_projector_calibration_ids.get(context.projector.id)
    calibration = (
        next(
            (
                item
                for item in matching_calibrations
                if item.id == selected_calibration_id
            ),
            None,
        )
        if selected_calibration_id is not None
        else matching_calibrations[0]
        if len(matching_calibrations) == 1
        else None
    )
    blockers: list[str] = []
    next_steps: list[str] = []
    if not diagnostics.connected:
        blockers.append("Primary camera is not connected")
        next_steps.append("Connect a supported OpenCV/UVC camera and confirm live frames")
    if intrinsics is None:
        blockers.append("Primary camera intrinsics are not saved")
        next_steps.append("Capture ChArUco views and save primary camera intrinsics")
    if not matching_calibrations:
        blockers.append("No planar calibration matches the selected camera and projector profile")
        next_steps.append("Open the projector target and save a camera-to-desk-to-projector mapping")
    elif len(matching_calibrations) > 1 and selected_calibration_id is None:
        blockers.append("Multiple matching planar calibrations exist without an explicit active selection")
        next_steps.append("Select an explicit active calibration for the projector")
    elif calibration is None:
        blockers.append("The selected projector calibration is unavailable")
        next_steps.append("Choose a saved calibration that matches the selected projector")
    if not blockers:
        next_steps.append("Open the calibrated surface on the projector display and perform live physical validation")
    return {
        "status": "ready_for_browser_surface" if not blockers else "needs_setup",
        "camera_id": context.camera.id,
        "camera_connected": diagnostics.connected,
        "camera_intrinsics_saved": intrinsics is not None,
        "projector_id": context.projector.id,
        "projector_resolution": context.projector.get_resolution(),
        "projector_transport": "simulated" if settings.simulation else "browser_display",
        "planar_calibration_id": None if calibration is None else calibration.id,
        "ready_to_open_calibrated_surface": not blockers,
        "physical_projection_verified": False,
        "requires_operator_validation": True,
        "blockers": blockers,
        "next_steps": next_steps,
    }
