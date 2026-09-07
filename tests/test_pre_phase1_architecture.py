from datetime import datetime

import numpy as np

from core.geometry.frames import CoordinateFrame
from core.geometry.transforms import Transform
from core.health.metrics import MetricsRecorder
from core.projection.feedback import ProjectionFeedback
from core.world.models import WorldObject


def test_named_frames_compose_only_when_connected():
    first = Transform(np.eye(4), CoordinateFrame.camera, CoordinateFrame.world)
    second = Transform(np.eye(4), CoordinateFrame.world, CoordinateFrame.desk)
    composed = first.then(second)
    assert composed.source == "CAMERA"
    assert composed.target == "DESK"


def test_world_object_has_visibility_and_extensible_motion_fields():
    item = WorldObject(id="cup_001", label="cup", confidence=.9, scale=1.0, visibility="occluded", last_seen=datetime.fromisoformat("2026-01-01T00:00:00+00:00"), covariance_3d=(0.0,) * 9)
    assert item.visibility == "occluded"
    assert item.covariance_3d is not None
    assert len(item.covariance_3d) == 9


def test_latency_metrics_report_budget_status():
    metric = MetricsRecorder().record("tracking", 12)
    assert metric.within_budget


def test_projection_feedback_can_carry_reprojection_error():
    feedback = ProjectionFeedback(projector_id="p1", sensor_id="camera_01", timestamp=datetime.fromisoformat("2026-01-01T00:00:00+00:00"), reprojection_error_px=1.2)
    assert feedback.reprojection_error_px == 1.2
