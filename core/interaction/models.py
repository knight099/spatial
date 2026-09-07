from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.world.models import Vector3

Point2D = tuple[float, float]
Quaternion = tuple[float, float, float, float]


class Handedness(StrEnum):
    left = "left"
    right = "right"
    unknown = "unknown"


FingerName = Literal["thumb", "index", "middle", "ring", "pinky"]


class HandState(BaseModel):
    """Normalized full hand skeleton with optional 3D enrichment."""

    model_config = ConfigDict(frozen=True)
    id: str
    landmarks_2d: dict[str, Point2D] = Field(default_factory=dict)
    # World-frame metres. Written by `MultiViewHandTriangulator` alone, because two
    # calibrated cameras are the only way to earn it, and `has_3d` means *this* frame.
    landmarks_3d: dict[str, Vector3] | None = None
    # Hand-local metres: MediaPipe's `hand_world_landmarks`, origin at the hand's approximate
    # geometric centre, axes aligned to the image. A *shape*, never a position — the desk does
    # not appear in this frame at all, so it can say a pinch is 18 mm across or which way a
    # finger points, and cannot say where on the desk that is. One camera produces it.
    #
    # Never copy it into `landmarks_3d`. The two are different frames, both `dict[str, Vector3]`
    # in metres, so nothing would raise: a hand-centred coordinate would reach the 3D hit-test
    # and answer a question about the desk with a plausible wrong number. `has_3d` deliberately
    # does not read this field, and `tests/test_stage5_9_metric_landmarks.py` reads the source
    # to assert no module assigns one to the other.
    landmarks_metric: dict[str, Vector3] | None = None
    palm_position_2d: Point2D | None = None
    palm_position_3d: Vector3 | None = None
    wrist_position_3d: Vector3 | None = None
    orientation_2d: float | None = None
    orientation_3d: Quaternion | None = None
    handedness: Handedness = Handedness.unknown
    # How sure the provider is of the *handedness label*, which is what MediaPipe scores.
    # It is not a measure of whether a hand is there, and reading it as one is the defect
    # `detection_confidence` exists to separate out.
    confidence: float = Field(ge=0, le=1)
    # How sure the provider is that this is a hand at all. `None` on every MediaPipe path,
    # legacy and Tasks alike: neither result carries a per-hand detection or presence score,
    # only suppression below `min_hand_detection_confidence`. Nothing may copy `confidence`
    # into it — a left/right label scored 0.99 says nothing about the hand's existence, and a
    # caller ranking views by "confidence" was the reason both fields are now named.
    detection_confidence: float | None = Field(default=None, ge=0, le=1)
    # The canned gesture the Tasks API recognised for this hand, verbatim from the bundle's
    # own label set, and `None` on the legacy path or below `gesture_score_threshold`. A
    # *category*, not a `Gesture`: deciding that a category means something happened on this
    # desk belongs to `core/interaction/gestures`, and a name here has decided nothing.
    gesture_category: str | None = None
    gesture_category_score: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def validate_complete_skeleton(self) -> "HandState":
        missing = REQUIRED_HAND_JOINTS - self.landmarks_2d.keys()
        if missing:
            raise ValueError(f"Hand skeleton is missing joints: {sorted(missing)}")
        return self

    @property
    def has_3d(self) -> bool:
        return self.landmarks_3d is not None and self.palm_position_3d is not None


class FingerState(BaseModel):
    model_config = ConfigDict(frozen=True)
    hand_id: str
    finger: FingerName
    tip_2d: Point2D | None = None
    tip_3d: Vector3 | None = None
    direction_2d: Point2D | None = None
    direction_3d: Vector3 | None = None
    velocity_2d: Point2D | None = None
    velocity_3d: Vector3 | None = None


class Gesture(BaseModel):
    model_config = ConfigDict(frozen=True)
    type: str
    hand_id: str | None = None
    confidence: float = Field(ge=0, le=1)
    position_2d: Point2D | None = None
    position_3d: Vector3 | None = None
    parameters: dict[str, float | str | bool] = Field(default_factory=dict)


class HandJoint(StrEnum):
    wrist = "wrist"
    thumb_cmc = "thumb_cmc"
    thumb_mcp = "thumb_mcp"
    thumb_ip = "thumb_ip"
    thumb_tip = "thumb_tip"
    index_mcp = "index_mcp"
    index_pip = "index_pip"
    index_dip = "index_dip"
    index_tip = "index_tip"
    middle_mcp = "middle_mcp"
    middle_pip = "middle_pip"
    middle_dip = "middle_dip"
    middle_tip = "middle_tip"
    ring_mcp = "ring_mcp"
    ring_pip = "ring_pip"
    ring_dip = "ring_dip"
    ring_tip = "ring_tip"
    pinky_mcp = "pinky_mcp"
    pinky_pip = "pinky_pip"
    pinky_dip = "pinky_dip"
    pinky_tip = "pinky_tip"


REQUIRED_HAND_JOINTS = frozenset(joint.value for joint in HandJoint)
