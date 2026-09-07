"""Replay boundary for recorded normalized observations.

Recorded sessions use the same observation contract as live adapters, so downstream
perception and world code does not change when the source switches to replay.
"""

from collections.abc import Iterator, Sequence

from devices.sensors.base import Observation, SensorCapabilities


class RecordedObservationSource:
    def __init__(self, sensor_id: str, observations: Sequence[Observation]) -> None:
        self.id = sensor_id
        self.observations = observations
        self._index = 0
        first = observations[0] if observations else None
        self.capabilities = SensorCapabilities(
            rgb=first is not None and first.rgb is not None,
            depth=first is not None and first.depth is not None,
            point_cloud=first is not None and first.point_cloud is not None,
            imu=first is not None and first.imu is not None,
            audio=first is not None and first.audio is not None,
        )

    async def start(self) -> None:
        self._index = 0

    async def stop(self) -> None:
        pass

    def get_observation(self) -> Observation | None:
        return self.next_observation()

    def next_observation(self) -> Observation | None:
        if self._index >= len(self.observations):
            return None
        observation = self.observations[self._index]
        self._index += 1
        return observation

    def __iter__(self) -> Iterator[Observation]:
        return iter(self.observations)
