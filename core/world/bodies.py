"""The person at the desk: one body, and which hands belong to it.

**One operator at a station.** That is the answer to Stage 5.9 Task 6's first question, and
everything in this module is shaped by it: `core/verify/` records one unit at a time at one
station, a procedure is authored for the person standing in front of it, and a second person at
the same bench is somebody watching. So the body here is singular — `BodyRegistry` holds one —
and MediaPipe's single-person `HolisticLandmarker` is enough. The multi-person alternatives
(`PoseLandmarker` with `num_poses > 1`, or person crops from a multi-person detector) would buy
a capability nothing on this desk asks for, which is why `YOLOPoseDetector` was deleted rather
than given the job.

A `BodyState` is a *pose*, not an identity: nothing here names anybody, and the id is a slot
name. Nothing decides anything from it either. It exists so hands can be attributed to the
person holding them, which is what makes "the operator's left hand" a thing the desk can say
when two hands are visible and one of them belongs to somebody leaning in.
"""

from __future__ import annotations

from collections.abc import Iterable
from math import sqrt

from pydantic import BaseModel, ConfigDict, Field

from core.interaction.models import HandState, Point2D
from core.world.models import Vector3

#: The one slot a single-operator desk has. A name rather than a counter, because a second
#: body would not be a second operator — see the module docstring.
OPERATOR_ID = "operator"

#: The pose joints hands are attached by. MediaPipe's pose model reports a wrist on each side,
#: and the wrist is the one landmark a hand and a body agree on.
POSE_WRISTS = ("left_wrist", "right_wrist")


class BodyState(BaseModel):
    """One person's pose: normalized image landmarks, optionally a world-frame skeleton.

    `landmarks_3d` follows the same contract `HandState` does and for the same reason: it is
    world metres, so it is only ever written from two calibrated cameras. A single camera's
    pose is `landmarks_2d` and nothing else. There is deliberately no metric-shape field —
    the holistic bundle's pose landmarks are image-normalized with a depth *estimate*, and a
    per-person estimate in a field named like a measurement is how a guess becomes a fact.
    """

    model_config = ConfigDict(frozen=True)
    id: str = OPERATOR_ID
    landmarks_2d: dict[str, Point2D] = Field(default_factory=dict)
    landmarks_3d: dict[str, Vector3] | None = None
    #: Hand ids attributed to this body by `attach_hands`, and empty when nothing could be:
    #: an empty tuple means "no hand was attributed", never "this person has no hands".
    hand_ids: tuple[str, ...] = ()
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @property
    def has_3d(self) -> bool:
        """World-frame, the same meaning `HandState.has_3d` carries."""
        return self.landmarks_3d is not None


class BodyRegistry:
    """The one body a station has, or none because nobody has been seen.

    A registry rather than a bare field so it reads like `objects` and `surfaces` next to it,
    and so the single-body decision lives in one place that a future multi-person desk would
    have to change deliberately.
    """

    def __init__(self) -> None:
        self._body: BodyState | None = None

    def upsert(self, body: BodyState) -> BodyState:
        self._body = body
        return body

    def get(self) -> BodyState | None:
        return self._body

    def all(self) -> Iterable[BodyState]:
        return () if self._body is None else (self._body,)

    def clear(self) -> None:
        self._body = None


def attach_hands(body: BodyState, hands: Iterable[HandState], *, max_wrist_distance_m: float) -> BodyState:
    """The same body, saying which hands are its own.

    Attributed by 3D wrist proximity, which needs a world frame on *both* sides: a body
    triangulated from two calibrated cameras, and a hand triangulated the same way. Without
    that this returns the body with no hands attached rather than guessing — a normalized
    image coordinate and a world metre are not comparable, and pretending they are would
    attribute whichever hand happened to be nearest in the wrong units.

    Each hand goes to the nearer of the two pose wrists and only if it is within
    `max_wrist_distance_m` of it, so a bystander's hand in frame is not attributed to the
    operator. Two hands may attach to one pose wrist: which of a person's hands is which is
    handedness's question, and this one is only about whose hands they are.
    """
    if body.landmarks_3d is None:
        return body.model_copy(update={"hand_ids": ()})
    wrists = [point for joint in POSE_WRISTS if (point := body.landmarks_3d.get(joint)) is not None]
    if not wrists:
        return body.model_copy(update={"hand_ids": ()})
    attached = tuple(
        hand.id
        for hand in hands
        if hand.wrist_position_3d is not None
        and min(_distance(hand.wrist_position_3d, wrist) for wrist in wrists) <= max_wrist_distance_m
    )
    return body.model_copy(update={"hand_ids": attached})


def _distance(first: Vector3, second: Vector3) -> float:
    return sqrt((first.x - second.x) ** 2 + (first.y - second.y) ** 2 + (first.z - second.z) ** 2)


__all__ = ["OPERATOR_ID", "POSE_WRISTS", "BodyRegistry", "BodyState", "attach_hands"]
