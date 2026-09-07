from collections.abc import Mapping

from core.calibration.models import PlanarCalibration
from core.perception.base import PerceptionResult
from core.world.models import Vector3
from devices.sensors.base import Observation


class PlanarWorldProjector:
    """Enriches normalized detections with a shared planar desk-world position."""

    def __init__(self, calibrations: Mapping[str, PlanarCalibration], world_desk_id: str | None = None) -> None:
        self.calibrations = calibrations
        self.world_desk_id = world_desk_id

    def enrich(self, observation: Observation, result: PerceptionResult) -> PerceptionResult:
        calibration = self.calibrations.get(observation.sensor_id)
        if calibration is None or self.world_desk_id is None or calibration.desk_id != self.world_desk_id:
            return result
        resolution = self._resolution(observation)
        if resolution is None:
            return result
        width, height = resolution
        objects = [
            item
            if item.position_3d is not None or item.position_2d is None
            else item.model_copy(update={"position_3d": self._to_world(calibration, item.position_2d, width, height)})
            for item in result.objects
        ]
        return PerceptionResult(objects=objects, surfaces=result.surfaces, sensor_id=result.sensor_id)

    @staticmethod
    def _resolution(observation: Observation) -> tuple[int, int] | None:
        if observation.rgb is None or observation.rgb.ndim < 2:
            return None
        return int(observation.rgb.shape[1]), int(observation.rgb.shape[0])

    @staticmethod
    def _to_world(calibration: PlanarCalibration, position: tuple[float, float], width: int, height: int) -> Vector3:
        desk_x, desk_y = calibration.camera_to_desk().apply((position[0] * width, position[1] * height))
        return Vector3(x=desk_x, y=desk_y, z=0.0)
