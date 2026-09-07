from math import sqrt

from core.interaction.models import Gesture, HandState


class PointRecognizer:
    """Which way the index finger points, from whichever frame the hand can support.

    Two branches. The world-frame one needs two calibrated cameras and reports a ray with a
    place on the desk (`position_3d`) as well as a direction. The metric one needs **one**
    camera: `landmarks_metric` is hand-local metres, so the wrist→fingertip vector in it is a
    genuine direction even though nothing in that frame says where the hand is.

    That distinction is the defect this fixes. A single camera used to produce no `point`
    gesture at all, because the only branch here required `landmarks_3d` — so a one-camera
    desk, which is every desk today, could not report a direction it plainly had. The metric
    branch reports `dimension="metric"` and **no** `position_3d`, so a caller that needs a
    place on the desk still cannot mistake this for one; combining the direction with a
    homography-projected fingertip is Stage 5.9 Task 4, at the edge, where the desk is known.
    """

    name = "point"

    def recognize(self, hands: list[HandState]) -> list[Gesture]:
        gestures: list[Gesture] = []
        for hand in hands:
            wrist = hand.wrist_position_3d or hand.palm_position_3d
            fingertip = None if hand.landmarks_3d is None else hand.landmarks_3d.get("index_tip")
            if wrist is not None and fingertip is not None:
                direction_x = fingertip.x - wrist.x
                direction_y = fingertip.y - wrist.y
                direction_z = fingertip.z - wrist.z
                magnitude = sqrt(direction_x**2 + direction_y**2 + direction_z**2)
                if magnitude <= 1e-9:
                    continue
                gestures.append(
                    Gesture(
                        type="point",
                        hand_id=hand.id,
                        confidence=hand.confidence,
                        position_3d=fingertip,
                        parameters={
                            "dimension": "3d",
                            "direction_x": direction_x / magnitude,
                            "direction_y": direction_y / magnitude,
                            "direction_z": direction_z / magnitude,
                        },
                    )
                )
                continue
            metric = hand.landmarks_metric
            if metric is None:
                continue
            metric_wrist = metric.get("wrist")
            metric_tip = metric.get("index_tip")
            if metric_wrist is None or metric_tip is None:
                continue
            direction_x = metric_tip.x - metric_wrist.x
            direction_y = metric_tip.y - metric_wrist.y
            direction_z = metric_tip.z - metric_wrist.z
            magnitude = sqrt(direction_x**2 + direction_y**2 + direction_z**2)
            if magnitude <= 1e-9:
                continue
            gestures.append(
                Gesture(
                    type="point",
                    hand_id=hand.id,
                    confidence=hand.confidence,
                    # The fingertip on the *image*. No `position_3d`: this frame's origin is
                    # the hand, and a hand-centred coordinate reaching a desk hit-test is
                    # exactly the plausible wrong answer the frames are kept apart to prevent.
                    position_2d=hand.landmarks_2d.get("index_tip"),
                    parameters={
                        "dimension": "metric",
                        "direction_x": direction_x / magnitude,
                        "direction_y": direction_y / magnitude,
                        "direction_z": direction_z / magnitude,
                    },
                )
            )
        return gestures
