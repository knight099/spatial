from datetime import datetime

import numpy as np

from devices.cameras.rgb import SimulatedRGBCamera
from devices.sensors.base import Observation, SensorCapabilities
from devices.sensors.replay import RecordedObservationSource


async def test_rgb_only_sensor_has_no_depth_requirement():
    sensor = SimulatedRGBCamera(width=8, height=4)
    await sensor.start()
    observation = sensor.get_observation()
    assert sensor.capabilities == SensorCapabilities(rgb=True)
    assert observation is not None
    assert observation.rgb is not None
    assert observation.depth is None
    assert not observation.has_depth


def test_normalized_observation_can_gain_optional_depth():
    observation = Observation(sensor_id="rgbd-1", timestamp=datetime.fromisoformat("2026-01-01T00:00:00+00:00"), depth=np.ones((1, 1)))
    assert observation.has_depth


def test_recorded_observations_use_the_same_downstream_contract():
    observation = Observation(sensor_id="recorded", timestamp=datetime.fromisoformat("2026-01-01T00:00:00+00:00"))
    replay = RecordedObservationSource("recorded", [observation])
    assert replay.next_observation() == observation
    assert replay.next_observation() is None
