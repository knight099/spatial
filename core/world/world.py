from collections.abc import Iterable
from datetime import UTC, datetime

from core.capabilities.registry import CapabilityRegistry
from core.config import settings
from core.events.bus import EventBus
from core.events.models import Event, ObjectMovedEvent, ObjectUpdatedEvent, SurfaceUpdatedEvent
from core.geometry.transforms import Transform
from core.identity.registry import IdentityRegistry
from core.interaction.models import HandState
from core.perception.base import PerceptionResult
from core.room.mesh import RoomSurfaceMesh, RoomSurfaceMeshBuilder
from core.room.models import RoomDiagnostics, RoomModel, RoomSceneBuilder
from core.room.occupancy import RoomOccupancyBuilder, RoomOccupancyGrid
from core.room.plane_detection import DominantPlaneEstimator, RoomPlaneDiagnostics
from core.room.plane_patch import (
    DominantPlanePatchExtractor,
    PlanePatchPromoter,
    PlanePatchPromotionReadiness,
    PlanePatchSurfaceType,
    RoomPlanePatchDiagnostics,
)
from core.room.plane_segmentation import IterativePlaneSegmenter, RoomPlaneSegmentationDiagnostics
from core.room.plane_semantic_review import (
    RoomPlaneSemanticReview,
    RoomPlaneSemanticReviewEvaluator,
)
from core.room.plane_semantics import PlanePatchSemanticHint, PlanePatchSemanticHintEvaluator
from core.room.point_cloud import (
    RoomPointCloudDiagnostics,
    RoomPointCloudFrame,
    RoomPointCloudRegistrar,
    RoomPointCloudStore,
)
from core.room.point_cloud_fusion import RoomFusedPointCloud, RoomPointCloudFusion
from core.room.reconstruction_evidence import (
    RoomReconstructionEvidence,
    RoomReconstructionEvidenceEvaluator,
)
from core.room.safety import RoomSafetyZoneBuilder, RoomSafetyZones
from core.room.scan_coverage import RoomScanCoverageAnalyzer, RoomScanCoverageDiagnostics
from core.room.scan_readiness import RoomScanReadiness, RoomScanReadinessEvaluator
from core.room.scan_session import (
    RoomPointCloudScanStore,
    RoomScanSessionDiagnostics,
    RoomScanSnapshot,
)
from core.room.semantic_validation import (
    RoomSurfaceSemanticValidation,
    RoomSurfaceSemanticValidator,
)
from core.room.spatial import RoomObjectDiagnostics, RoomSpatialValidator
from core.world.bodies import BodyRegistry, BodyState
from core.world.models import SpatialRelation, Surface, WorldObject, WorldRelationship
from core.world.registries import ProjectorRegistry, SensorRegistry
from core.world.scene_graph import SceneGraph
from core.world.timeline import Timeline, attach_timeline
from core.world.understanding import SceneUnderstanding


class ObjectRegistry:
    def __init__(self) -> None:
        self._items: dict[str, WorldObject] = {}

    def upsert(self, item: WorldObject) -> WorldObject:
        self._items[item.id] = item
        return item

    def mark_lost_for_sensor(self, sensor_id: str, observed_ids: set[str]) -> None:
        for object_id, item in list(self._items.items()):
            if sensor_id in item.observation_sources and object_id not in observed_ids and item.visibility != "lost":
                self._items[object_id] = item.model_copy(update={"visibility": "lost"})

    def get(self, object_id: str) -> WorldObject | None:
        return self._items.get(object_id)

    def find(self, label: str) -> list[WorldObject]:
        return [item for item in self._items.values() if item.label.lower() == label.lower()]

    def all(self) -> Iterable[WorldObject]:
        return self._items.values()


class SurfaceRegistry:
    def __init__(self) -> None:
        self._items: dict[str, Surface] = {}

    def upsert(self, item: Surface) -> Surface:
        self._items[item.id] = item
        return item

    def get(self, surface_id: str) -> Surface | None:
        return self._items.get(surface_id)

    def remove(self, surface_id: str) -> Surface | None:
        return self._items.pop(surface_id, None)

    def find(self, surface_type: str) -> list[Surface]:
        return [item for item in self._items.values() if item.type == surface_type]

    def all(self) -> Iterable[Surface]:
        return self._items.values()


class SpatialWorld:
    """The shared, device-independent representation of the physical world."""

    def __init__(self, events: EventBus | None = None) -> None:
        self.objects = ObjectRegistry()
        self.surfaces = SurfaceRegistry()
        self.people: dict[str, object] = {}
        self.hands: dict[str, HandState] = {}
        # One operator at a station, so one body. `core/world/bodies.py` owns that decision
        # and the reasoning; this is the slot the perception loop writes it into.
        self.bodies = BodyRegistry()
        self.room: RoomModel | None = None
        self.room_point_clouds = RoomPointCloudStore()
        self.room_scan = RoomPointCloudScanStore()
        self.relationships: list[WorldRelationship] = []
        # What a vision advisor last said it saw, or `None` because nobody asked one. A slot of
        # its own and deliberately not `objects`: a `PerceivedThing` is a model's guess and a
        # `WorldObject` is a calibrated observation, and merging the two is how a guess becomes a
        # fact. Nothing reads this to decide anything; the state route publishes it.
        self.understanding: SceneUnderstanding | None = None
        self.identity = IdentityRegistry()
        self.scene_graph = SceneGraph()
        self.capabilities = CapabilityRegistry()
        self.events = events or EventBus()
        self.timeline = Timeline(
            max_events=settings.world_timeline_max_events,
            max_age_s=settings.world_timeline_max_age_s,
        )
        attach_timeline(self, self.timeline)
        self.sensor_registry = SensorRegistry()
        self.projector_registry = ProjectorRegistry()
        self.sensors: dict[str, object] = {}
        self.cameras: dict[str, object] = {}
        self.projectors: dict[str, object] = {}

    def apply_perception(self, result: PerceptionResult) -> list[Event]:
        """Apply semantic perception output and emit world-change events."""
        emitted: list[Event] = []
        if result.sensor_id is not None:
            self.objects.mark_lost_for_sensor(result.sensor_id, {item.id for item in result.objects})
        for item in result.objects:
            previous = self.objects.get(item.id)
            identity = self.identity.get(item.id) or self.identity.create(
                "object",
                item.id,
                created_at=item.updated_at,
            )
            if item.identity is None:
                item = item.model_copy(update={"identity": identity})
            self.objects.upsert(item)
            if item.surface_id is not None and self.surfaces.get(item.surface_id) is not None:
                self.scene_graph.attach(item.id, item.surface_id)
            if previous is None:
                event: Event = ObjectUpdatedEvent(object_id=item.id, current=item)
            elif previous.position_2d != item.position_2d or previous.position_3d != item.position_3d:
                event = ObjectMovedEvent(object_id=item.id, previous=previous, current=item)
            else:
                event = ObjectUpdatedEvent(object_id=item.id, previous=previous, current=item)
            self.events.publish_nowait(event)
            emitted.append(event)
        for surface in result.surfaces:
            self.surfaces.upsert(surface)
            event = SurfaceUpdatedEvent(surface_id=surface.id, current=surface)
            self.events.publish_nowait(event)
            emitted.append(event)
        return emitted

    def set_relationship(self, relationship: WorldRelationship) -> None:
        self.relationships = [item for item in self.relationships if not (item.subject_id == relationship.subject_id and item.object_id == relationship.object_id and item.relation == relationship.relation)]
        self.relationships.append(relationship)
        self.events.publish_nowait(Event(type="relationship.updated", payload=relationship.model_dump(mode="json")))

    def clear_relationships(self, subject_id: str, relation: SpatialRelation | str) -> None:
        relation_value = relation.value if isinstance(relation, SpatialRelation) else relation
        self.relationships = [item for item in self.relationships if not (item.subject_id == subject_id and item.relation == relation_value)]

    def update_hands(self, hands: list[HandState]) -> None:
        self.hands = {hand.id: hand for hand in hands}

    def update_body(self, body: BodyState) -> BodyState:
        return self.bodies.upsert(body)

    def upsert_room_surface(self, surface: Surface) -> Surface:
        self.surfaces.upsert(surface)
        self.events.publish_nowait(SurfaceUpdatedEvent(surface_id=surface.id, current=surface))
        self.rebuild_room("room" if self.room is None else self.room.id)
        return surface

    def remove_room_surface(self, surface_id: str) -> Surface | None:
        removed = self.surfaces.remove(surface_id)
        if removed is None:
            return None
        self.scene_graph.detach(surface_id)
        for item in self.objects.all():
            if item.surface_id != surface_id:
                continue
            updated = item.model_copy(update={"surface_id": None})
            self.objects.upsert(updated)
            self.scene_graph.detach(item.id)
            self.events.publish_nowait(
                ObjectUpdatedEvent(object_id=item.id, previous=item, current=updated)
            )
        self.events.publish_nowait(Event(type="surface.removed", payload={"surface_id": surface_id}))
        if self.room is not None:
            self.rebuild_room(self.room.id)
        return removed

    def rebuild_room(self, room_id: str = "room") -> RoomModel:
        self.room = RoomSceneBuilder().build(
            room_id,
            list(self.surfaces.all()),
            source_sensor_ids=sorted(self.sensors),
        )
        self._synchronize_room_scene_graph()
        self.events.publish_nowait(Event(type="room.updated", payload=self.room.model_dump(mode="json")))
        return self.room

    def restore_room(self, room: RoomModel) -> RoomModel:
        self.room = room
        self._synchronize_room_scene_graph()
        self.events.publish_nowait(Event(type="room.restored", payload=room.model_dump(mode="json")))
        return room

    def room_diagnostics(self) -> RoomDiagnostics:
        return RoomSceneBuilder().diagnostics(self.room)

    def room_object_diagnostics(self) -> RoomObjectDiagnostics:
        return RoomSpatialValidator().diagnose_objects(self.room, list(self.objects.all()))

    def room_occupancy(self) -> RoomOccupancyGrid:
        return RoomOccupancyBuilder().build(self.room, list(self.objects.all()))

    def room_mesh(self) -> RoomSurfaceMesh:
        return RoomSurfaceMeshBuilder().build(self.room, list(self.surfaces.all()))

    def room_safety_zones(self) -> RoomSafetyZones:
        return RoomSafetyZoneBuilder().build(self.room, list(self.surfaces.all()))

    def room_semantic_validation(self) -> RoomSurfaceSemanticValidation:
        return RoomSurfaceSemanticValidator().validate(self.room, list(self.surfaces.all()))

    def ingest_room_point_cloud(self, frame: RoomPointCloudFrame) -> RoomPointCloudFrame:
        stored = self.room_point_clouds.upsert(frame)
        self.events.publish_nowait(
            Event(
                type="room.point_cloud.updated",
                payload={
                    "sensor_id": stored.sensor_id,
                    "frame_id": stored.frame_id,
                    "point_count": len(stored.points),
                },
            )
        )
        return stored

    def register_room_point_cloud(
        self,
        frame: RoomPointCloudFrame,
        transform_to_world: Transform,
    ) -> RoomPointCloudFrame:
        return self.ingest_room_point_cloud(
            RoomPointCloudRegistrar().register(frame, transform_to_world)
        )

    def room_point_cloud_diagnostics(self) -> RoomPointCloudDiagnostics:
        return self.room_point_clouds.diagnostics(self.room)

    def fused_room_point_cloud(self) -> RoomFusedPointCloud:
        return RoomPointCloudFusion().fuse(
            self.room_point_clouds.frames(),
            room_id=None if self.room is None else self.room.id,
        )

    def start_room_scan(self, scan_id: str) -> RoomScanSessionDiagnostics:
        diagnostics = self.room_scan.start(scan_id)
        self.events.publish_nowait(
            Event(type="room.scan.started", payload={"scan_id": diagnostics.scan_id})
        )
        return diagnostics

    def capture_room_scan(self) -> RoomScanSessionDiagnostics:
        diagnostics = self.room_scan.capture(self.room_point_clouds.frames())
        self.events.publish_nowait(
            Event(
                type="room.scan.captured",
                payload={
                    "scan_id": diagnostics.scan_id,
                    "captured_frame_count": diagnostics.captured_frame_count,
                    "total_point_count": diagnostics.total_point_count,
                },
            )
        )
        return diagnostics

    def room_scan_diagnostics(self) -> RoomScanSessionDiagnostics:
        return self.room_scan.diagnostics()

    def room_scan_coverage(self) -> RoomScanCoverageDiagnostics:
        return RoomScanCoverageAnalyzer().analyze(
            self.room_scan_diagnostics(),
            self.room_scan.frames(),
            self.room,
        )

    def room_scan_reconstruction_evidence(self) -> RoomReconstructionEvidence:
        return RoomReconstructionEvidenceEvaluator().evaluate(
            self.room_scan_diagnostics(),
            self.room_scan.frames(),
        )

    def save_room_scan(self) -> RoomScanSnapshot:
        return self.room_scan.snapshot()

    def restore_room_scan(self, snapshot: RoomScanSnapshot) -> RoomScanSessionDiagnostics:
        diagnostics = self.room_scan.restore(snapshot)
        self.events.publish_nowait(
            Event(
                type="room.scan.restored",
                payload={
                    "scan_id": diagnostics.scan_id,
                    "captured_frame_count": diagnostics.captured_frame_count,
                },
            )
        )
        return diagnostics

    def fused_room_scan(self) -> RoomFusedPointCloud:
        return RoomPointCloudFusion().fuse(
            self.room_scan.frames(),
            room_id=None if self.room is None else self.room.id,
        )

    def room_scan_dominant_plane(self) -> RoomPlaneDiagnostics:
        return DominantPlaneEstimator().estimate(self.fused_room_scan())

    def room_scan_dominant_plane_patch(self) -> RoomPlanePatchDiagnostics:
        return DominantPlanePatchExtractor().extract(self.fused_room_scan())

    def room_scan_plane_segments(self) -> RoomPlaneSegmentationDiagnostics:
        return IterativePlaneSegmenter().segment(self.fused_room_scan())

    def room_scan_plane_semantic_review(self) -> RoomPlaneSemanticReview:
        return RoomPlaneSemanticReviewEvaluator().evaluate(self.room_scan_plane_segments())

    def room_scan_plane_patch_promotion_readiness(self) -> PlanePatchPromotionReadiness:
        return PlanePatchPromoter().readiness(self.fused_room_scan())

    def room_scan_plane_patch_semantic_hint(self) -> PlanePatchSemanticHint:
        plane = self.room_scan_dominant_plane()
        patch = self.room_scan_dominant_plane_patch()
        return PlanePatchSemanticHintEvaluator().evaluate(plane.candidate, patch.patch, self.room)

    def promote_room_scan_plane_patch(
        self,
        surface_id: str,
        surface_type: PlanePatchSurfaceType,
    ) -> Surface:
        return self.upsert_room_surface(
            PlanePatchPromoter().promote(
                self.fused_room_scan(),
                surface_id,
                surface_type,
            )
        )

    def promote_room_scan_plane_segment(
        self,
        segment_index: int,
        surface_id: str,
        surface_type: PlanePatchSurfaceType,
    ) -> Surface:
        return self.upsert_room_surface(
            self._promote_plane_segment(
                self.room_scan_plane_segments(),
                segment_index,
                surface_id,
                surface_type,
            )
        )

    def room_dominant_plane(self) -> RoomPlaneDiagnostics:
        return DominantPlaneEstimator().estimate(self.fused_room_point_cloud())

    def room_dominant_plane_patch(self) -> RoomPlanePatchDiagnostics:
        return DominantPlanePatchExtractor().extract(self.fused_room_point_cloud())

    def room_plane_segments(self) -> RoomPlaneSegmentationDiagnostics:
        return IterativePlaneSegmenter().segment(self.fused_room_point_cloud())

    def room_plane_semantic_review(self) -> RoomPlaneSemanticReview:
        return RoomPlaneSemanticReviewEvaluator().evaluate(self.room_plane_segments())

    def room_scan_readiness(self) -> RoomScanReadiness:
        point_cloud = self.room_point_cloud_diagnostics()
        fused = self.fused_room_point_cloud()
        return RoomScanReadinessEvaluator().evaluate(
            point_cloud,
            fused,
            IterativePlaneSegmenter().segment(fused),
        )

    def room_plane_patch_promotion_readiness(self) -> PlanePatchPromotionReadiness:
        return PlanePatchPromoter().readiness(self.fused_room_point_cloud())

    def room_plane_patch_semantic_hint(self) -> PlanePatchSemanticHint:
        plane = self.room_dominant_plane()
        patch = self.room_dominant_plane_patch()
        return PlanePatchSemanticHintEvaluator().evaluate(plane.candidate, patch.patch, self.room)

    def promote_room_plane_patch(
        self,
        surface_id: str,
        surface_type: PlanePatchSurfaceType,
    ) -> Surface:
        return self.upsert_room_surface(
            PlanePatchPromoter().promote(
                self.fused_room_point_cloud(),
                surface_id,
                surface_type,
            )
        )

    def promote_room_plane_segment(
        self,
        segment_index: int,
        surface_id: str,
        surface_type: PlanePatchSurfaceType,
    ) -> Surface:
        return self.upsert_room_surface(
            self._promote_plane_segment(
                self.room_plane_segments(),
                segment_index,
                surface_id,
                surface_type,
            )
        )

    @staticmethod
    def _promote_plane_segment(
        segments: RoomPlaneSegmentationDiagnostics,
        segment_index: int,
        surface_id: str,
        surface_type: PlanePatchSurfaceType,
    ) -> Surface:
        candidate = next(
            (item for item in segments.candidates if item.index == segment_index),
            None,
        )
        if candidate is None:
            raise ValueError(f"Segmented plane #{segment_index} is not available for promotion")
        return PlanePatchPromoter(min_inlier_ratio=0.05).promote_candidate(
            candidate.plane,
            candidate.patch,
            surface_id,
            surface_type,
        )

    def _synchronize_room_scene_graph(self) -> None:
        if self.room is None:
            return
        for surface_id in self.room.surface_ids:
            if self.surfaces.get(surface_id) is not None:
                self.scene_graph.attach(surface_id, self.room.id)
        for item in self.objects.all():
            if item.surface_id in self.room.surface_ids:
                self.scene_graph.attach(item.id, item.surface_id)

    def relationships_for(self, entity_id: str) -> list[WorldRelationship]:
        return [item for item in self.relationships if item.subject_id == entity_id or item.object_id == entity_id]

    def snapshot(self) -> dict[str, object]:
        return {
            "timestamp": datetime.now(UTC).isoformat(),
            "objects": [item.model_dump(mode="json") for item in self.objects.all()],
            "surfaces": [item.model_dump(mode="json") for item in self.surfaces.all()],
            "sensors": list(self.sensors),
            "sensor_registry": [item.model_dump(mode="json") for item in self.sensor_registry.all()],
            "projector_registry": [item.model_dump(mode="json") for item in self.projector_registry.all()],
            "relationships": [item.model_dump(mode="json") for item in self.relationships],
            "room": None if self.room is None else self.room.model_dump(mode="json"),
            "hands": [hand.model_dump(mode="json") for hand in self.hands.values()],
            "bodies": [body.model_dump(mode="json") for body in self.bodies.all()],
            "cameras": list(self.cameras),
            "projectors": list(self.projectors),
        }
