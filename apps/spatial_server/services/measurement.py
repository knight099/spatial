"""Object measurement against the active planar calibration."""

from __future__ import annotations

from apps.spatial_server.context import ServerContext
from apps.spatial_server.services.calibration import resolve_planar_calibration


def measure_object(context: ServerContext, object_id: str) -> dict[str, object]:
    item = context.world.objects.get(object_id)
    if item is None:
        raise ValueError("Object was not found")
    measurement = context.planar_measurement.measure(item, resolve_planar_calibration(context), context.camera.get_resolution())
    return measurement.model_dump(mode="json")


def visible_object_labels(context: ServerContext) -> list[str]:
    return [str(item["label"]) for item in context.spatial_tools.list_objects()]
