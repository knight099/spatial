import pytest

from core.calibration.measurement import PlanarMeasurementService
from core.calibration.models import PlanarCalibration
from core.world.models import WorldObject


def _calibration() -> PlanarCalibration:
    return PlanarCalibration(
        id="desk-1",
        camera_id="camera-1",
        desk_id="desk-1",
        projector_id="projector-1",
        camera_to_desk_matrix=[[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 1.0]],
        desk_to_projector_matrix=[[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 1.0]],
        camera_to_desk_error=0.0,
        desk_to_projector_error_px=0.0,
    )


def test_planar_measurement_converts_normalized_object_bounds_to_meters():
    item = WorldObject(
        id="cup-1",
        label="cup",
        confidence=0.9,
        bounding_box=(0.1, 0.2, 0.2, 0.1),
    )

    measurement = PlanarMeasurementService().measure(item, _calibration(), (1000, 500))

    assert measurement.width_m == pytest.approx(2.0)
    assert measurement.height_m == pytest.approx(0.5)
    assert measurement.center_m == pytest.approx((2.0, 1.25))


def test_planar_measurement_rejects_lost_or_outside_objects():
    service = PlanarMeasurementService()

    with pytest.raises(ValueError, match="no longer visible"):
        service.measure(
            WorldObject(id="cup-1", label="cup", confidence=0.9, visibility="lost", bounding_box=(0.1, 0.1, 0.2, 0.2)),
            _calibration(),
            (1000, 500),
        )
    with pytest.raises(ValueError, match="does not overlap"):
        service.measure(
            WorldObject(id="cup-1", label="cup", confidence=0.9, bounding_box=(1.2, 0.1, 0.2, 0.2)),
            _calibration(),
            (1000, 500),
        )
