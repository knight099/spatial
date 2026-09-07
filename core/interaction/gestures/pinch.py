from math import hypot, sqrt

from core.interaction.models import Gesture, HandState

# Millimetres per metre, spelled out because every number in `landmarks_metric` is in metres
# and every aperture a procedure or a threshold is authored in is in millimetres.
MM_PER_M = 1000.0


class PinchRecognizer:
    """Thumb-to-index aperture, in the best units the hand can currently support.

    Three branches, in this order, and the order is the point:

    1. **`landmarks_3d`** — world-frame metres from two calibrated cameras. `distance` in
       metres, `dimension="3d"`, and a world `position_3d`, which is the only branch
       `ThreeDManipulationController` will act on because it is the only one that knows
       *where* on the desk the pinch happened.
    2. **`landmarks_metric`** — hand-local metres from one camera. `distance_mm`, because a
       real aperture in millimetres is exactly what this buys and the frame's origin is the
       hand, so there is no `position_3d` to report. A shape, not a place.
    3. **`landmarks_2d`** — normalized image units. `distance` is not a length in any unit:
       the same pinch reads half as wide when the hand is twice as far from the camera, so a
       threshold tuned at one distance is wrong at every other. Last, and only because a
       desk with one legacy camera has nothing else.

    The metric branch sits above the 2D one rather than replacing it: `hands_backend="legacy"`
    is still the default, and that graph produces no metric skeleton at all.
    """

    name = "pinch"

    def recognize(self, hands: list[HandState]) -> list[Gesture]:
        gestures: list[Gesture] = []
        for hand in hands:
            thumb = hand.landmarks_3d.get("thumb_tip") if hand.landmarks_3d else None
            index = hand.landmarks_3d.get("index_tip") if hand.landmarks_3d else None
            if thumb is not None and index is not None:
                distance = ((thumb.x - index.x) ** 2 + (thumb.y - index.y) ** 2 + (thumb.z - index.z) ** 2) ** 0.5
                gestures.append(Gesture(type="pinch", hand_id=hand.id, confidence=hand.confidence, position_3d=thumb, parameters={"distance": distance, "dimension": "3d"}))
                continue
            thumb_metric = hand.landmarks_metric.get("thumb_tip") if hand.landmarks_metric else None
            index_metric = hand.landmarks_metric.get("index_tip") if hand.landmarks_metric else None
            if thumb_metric is not None and index_metric is not None:
                aperture_m = sqrt(
                    (thumb_metric.x - index_metric.x) ** 2
                    + (thumb_metric.y - index_metric.y) ** 2
                    + (thumb_metric.z - index_metric.z) ** 2
                )
                gestures.append(
                    Gesture(
                        type="pinch",
                        hand_id=hand.id,
                        confidence=hand.confidence,
                        # The thumb's place on the *image*, which is the only place this
                        # branch knows. Its metric coordinate is relative to the hand.
                        position_2d=hand.landmarks_2d.get("thumb_tip"),
                        parameters={
                            "distance_mm": aperture_m * MM_PER_M,
                            "dimension": "metric",
                        },
                    )
                )
                continue
            thumb_2d = hand.landmarks_2d.get("thumb_tip")
            index_2d = hand.landmarks_2d.get("index_tip")
            if thumb_2d is not None and index_2d is not None:
                distance = hypot(thumb_2d[0] - index_2d[0], thumb_2d[1] - index_2d[1])
                gestures.append(Gesture(type="pinch", hand_id=hand.id, confidence=hand.confidence, position_2d=thumb_2d, parameters={"distance": distance, "dimension": "2d"}))
        return gestures
