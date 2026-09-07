from math import hypot, isfinite

from pydantic import BaseModel, Field

from core.calibration.models import PlanarCalibration
from core.world.models import WorldObject


class PlanarObjectMeasurement(BaseModel):
    object_id: str
    label: str
    width_m: float = Field(gt=0)
    height_m: float = Field(gt=0)
    center_m: tuple[float, float]


class PlanarMeasurementService:
    """Measures a tracked 2D object footprint on a calibrated desk plane."""

    def measure(
        self,
        item: WorldObject,
        calibration: PlanarCalibration,
        camera_resolution: tuple[int, int],
    ) -> PlanarObjectMeasurement:
        if item.visibility == "lost":
            raise ValueError("Object is no longer visible")
        if item.bounding_box is None or len(item.bounding_box) != 4:
            raise ValueError("Object has no usable 2D bounding box")
        width_px, height_px = camera_resolution
        if width_px <= 0 or height_px <= 0:
            raise ValueError("Camera resolution must be positive")
        top_left, top_right, bottom_right, bottom_left = self._desk_corners(item, calibration, camera_resolution)
        measured_width = (self._distance(top_left, top_right) + self._distance(bottom_left, bottom_right)) / 2
        measured_height = (self._distance(top_left, bottom_left) + self._distance(top_right, bottom_right)) / 2
        return PlanarObjectMeasurement(
            object_id=item.id,
            label=item.label,
            width_m=measured_width,
            height_m=measured_height,
            center_m=((top_left[0] + bottom_right[0]) / 2, (top_left[1] + bottom_right[1]) / 2),
        )

    def desk_bounds(
        self,
        item: WorldObject,
        calibration: PlanarCalibration,
        camera_resolution: tuple[int, int],
    ) -> tuple[float, float, float, float]:
        """Return an axis-aligned desk-plane rectangle for a visible tracked object."""

        corners = self._desk_corners(item, calibration, camera_resolution)
        xs = [point[0] for point in corners]
        ys = [point[1] for point in corners]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        return min_x, min_y, max_x - min_x, max_y - min_y

    def _desk_corners(
        self,
        item: WorldObject,
        calibration: PlanarCalibration,
        camera_resolution: tuple[int, int],
    ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]:
        if item.visibility == "lost":
            raise ValueError("Object is no longer visible")
        if item.bounding_box is None or len(item.bounding_box) != 4:
            raise ValueError("Object has no usable 2D bounding box")
        width_px, height_px = camera_resolution
        if width_px <= 0 or height_px <= 0:
            raise ValueError("Camera resolution must be positive")
        left, top, right, bottom = self._normalized_bounds(item.bounding_box)
        homography = calibration.camera_to_desk()
        return (
            homography.apply((left * width_px, top * height_px)),
            homography.apply((right * width_px, top * height_px)),
            homography.apply((right * width_px, bottom * height_px)),
            homography.apply((left * width_px, bottom * height_px)),
        )

    @staticmethod
    def _normalized_bounds(bounds: tuple[float, ...]) -> tuple[float, float, float, float]:
        x, y, width, height = bounds
        if not all(isfinite(value) for value in bounds) or width <= 0 or height <= 0:
            raise ValueError("Object bounding box must contain finite positive dimensions")
        left = min(1.0, max(0.0, x))
        top = min(1.0, max(0.0, y))
        right = min(1.0, max(0.0, x + width))
        bottom = min(1.0, max(0.0, y + height))
        if right <= left or bottom <= top:
            raise ValueError("Object bounding box does not overlap the camera frame")
        return left, top, right, bottom

    @staticmethod
    def _distance(first: tuple[float, float], second: tuple[float, float]) -> float:
        return hypot(first[0] - second[0], first[1] - second[1])
