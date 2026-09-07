import asyncio
from collections.abc import Mapping

from core.perception.base import PerceptionEngine, PerceptionResult
from core.perception.fusion.multicam import (
    MultiCameraFusionDiagnostics,
    MultiCameraObjectFusion,
    MultiCameraSynchronizer,
)
from core.perception.fusion.planar import PlanarWorldProjector
from devices.sensors.base import Observation


class MultiCameraFusionRuntime:
    """Runs independent camera perception then deterministically fuses aligned results."""

    def __init__(
        self,
        engines: Mapping[str, PerceptionEngine],
        max_skew_ms: float = 50.0,
        object_fusion: MultiCameraObjectFusion | None = None,
        world_projector: PlanarWorldProjector | None = None,
        time_offsets_ms: Mapping[str, float] | None = None,
    ) -> None:
        self.engines = dict(engines)
        self.synchronizer = MultiCameraSynchronizer(max_skew_ms, dict(time_offsets_ms or {}))
        self.object_fusion = object_fusion or MultiCameraObjectFusion()
        self.world_projector = world_projector
        self.diagnostics = MultiCameraFusionDiagnostics(max_skew_ms)

    async def process(self, observations: list[Observation]) -> list[PerceptionResult]:
        fused_results: list[PerceptionResult] = []
        for group in self.synchronizer.group(observations):
            usable_group = [observation for observation in group if observation.sensor_id in self.engines]
            self.diagnostics.rejected_observations += len(group) - len(usable_group)
            if not usable_group:
                continue
            results = await asyncio.gather(*(self.engines[observation.sensor_id].process(observation) for observation in usable_group))
            if self.world_projector is not None:
                results = [
                    self.world_projector.enrich(observation, result)
                    for observation, result in zip(usable_group, results, strict=True)
                ]
            self.diagnostics.last_skew_ms = self._group_skew_ms(usable_group)
            if len(usable_group) == 1:
                self.diagnostics.degraded_groups += 1
            else:
                self.diagnostics.fused_groups += 1
            fused_results.append(self.object_fusion.fuse(results))
        return fused_results

    def _group_skew_ms(self, group: list[Observation]) -> float:
        timestamps = [self.synchronizer.adjusted_timestamp(item) for item in group]
        return (max(timestamps) - min(timestamps)).total_seconds() * 1000
