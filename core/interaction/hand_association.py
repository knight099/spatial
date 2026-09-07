"""Which camera's hand is which other camera's hand, decided by geometry.

The previous rule was a label match: hands were bucketed by handedness and a bucket was
dropped unless it held **exactly one** hand per camera. Two failures, both of which this
module exists to fix (defect 6).

Two people at one desk means a camera sees two left hands, so the left bucket was dropped —
for everybody, including the person whose hands were unambiguous. And with handedness as the
only cue, a mirrored camera paired with an unmirrored one cross-pairs a real left hand in A
with a real right hand in B: triangulation then returns a confident point floating between two
real hands, because triangulating two rays that do not meet only fails when they are parallel.

So the cue is now geometry, and handedness is a *weighted term* rather than a gate: a
disagreeing label makes a pairing more expensive, and a pairing that is geometrically
impossible is refused however confident either label was.

Two hard gates, and the reason there are exactly two:

* **Reprojection error of the wrist.** Triangulate the pairing, project the world point back
  into both cameras, and measure how far it lands from the pixels it was triangulated from.
  For a two-view pairing this *is* the epipolar test — the residual is zero exactly when the
  two rays meet, which is exactly when the pair satisfies the epipolar constraint — measured
  in the pixels of both images rather than as an algebraic distance to a line. A second path
  through a fundamental matrix would be a rival for the same question, and the projection
  matrices are already built.
* **The span of the triangulated hand.** Wrist to middle fingertip, in world metres. A
  cross-paired phantom sits between two real hands and its span is nothing like a hand's, so
  one distance rejects it. The anatomical range is about 0.14-0.24 m; the default band here is
  wider, because how much triangulation error a real desk contributes is unmeasured until
  Stage 5.7 Task 2 gets a bench, and a gate tuned against no measurement should be the loose
  one.

Everything else is a cost, in pixel-equivalent units so the terms can be added: reprojection
error as itself, disagreeing handedness and disagreeing gesture category as fixed penalties,
and the metric shape distance scaled into pixels. Lowest cost wins, greedily, and no hand is
used twice.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from math import sqrt

from core.interaction.hand_triangulation import MultiViewHandTriangulator
from core.interaction.models import Handedness, HandState
from core.world.models import Vector3

#: The joints the gates are measured over. `wrist` because it is the one landmark every hand
#: has in every pose, and `middle_tip` because wrist-to-middle-tip is the length a hand has.
_GATE_JOINTS = ("wrist", "middle_tip")


class MultiViewHandAssociator:
    """Associates hands across calibrated cameras by triangulating candidate pairings."""

    def __init__(
        self,
        *,
        max_reprojection_error_px: float = 25.0,
        min_span_m: float = 0.10,
        max_span_m: float = 0.30,
        handedness_disagreement_px: float = 40.0,
        gesture_disagreement_px: float = 10.0,
        shape_scale_px_per_m: float = 500.0,
    ) -> None:
        if max_reprojection_error_px <= 0:
            raise ValueError("Maximum reprojection error must be positive")
        if not 0 < min_span_m < max_span_m:
            raise ValueError("Hand span band must be positive and ordered")
        self.max_reprojection_error_px = max_reprojection_error_px
        self.min_span_m = min_span_m
        self.max_span_m = max_span_m
        self.handedness_disagreement_px = handedness_disagreement_px
        self.gesture_disagreement_px = gesture_disagreement_px
        self.shape_scale_px_per_m = shape_scale_px_per_m
        #: Pairings a gate refused since this associator was built, by reason. Counted rather
        #: than logged: "association found nothing" and "association rejected four phantoms"
        #: look identical from the outside otherwise, and only one of them is a quiet desk.
        self.rejected: dict[str, int] = {"ungeometric": 0, "reprojection": 0, "span": 0}

    def associate(
        self,
        hands_by_camera: Mapping[str, list[HandState]],
        geometry: MultiViewHandTriangulator,
    ) -> list[dict[str, HandState]]:
        """Every group of views this desk believes is one physical hand.

        `geometry` is required and carries the intrinsics, extrinsics and resolutions, because
        without them there is no honest answer — a label match is what this replaced. It is
        the same object that will triangulate the result, so the pairing is accepted by the
        arithmetic that produced it.
        """
        scored = sorted(
            self._candidates(hands_by_camera, geometry),
            # Cost first; then camera and index, so two equally good pairings resolve the same
            # way on every desk rather than in dict order.
            key=lambda item: (item[0], item[1], item[2], item[3], item[4]),
        )
        groups: list[dict[str, HandState]] = []
        owner: dict[tuple[str, int], int] = {}
        for _, camera_a, index_a, camera_b, index_b in scored:
            key_a, key_b = (camera_a, index_a), (camera_b, index_b)
            group_a, group_b = owner.get(key_a), owner.get(key_b)
            if group_a is not None and group_b is not None:
                # Both already placed: either they are already in one group, or a cheaper
                # pairing claimed each of them and this one loses.
                continue
            hand_a, hand_b = hands_by_camera[camera_a][index_a], hands_by_camera[camera_b][index_b]
            if group_a is None and group_b is None:
                owner[key_a] = owner[key_b] = len(groups)
                groups.append({camera_a: hand_a, camera_b: hand_b})
                continue
            index = group_a if group_a is not None else group_b
            if index is None:
                # Unreachable — the both-unplaced case returned above — and a guard rather
                # than an assertion, so the types are honest without a runtime claim.
                continue
            key, camera, hand = (key_b, camera_b, hand_b) if group_a is not None else (key_a, camera_a, hand_a)
            if camera in groups[index]:
                # A third camera may join a group; a second hand from a camera already in it
                # may not, because one physical hand is one hand in one image.
                continue
            groups[index][camera] = hand
            owner[key] = index
        return [dict(sorted(group.items())) for group in groups]

    def _candidates(
        self,
        hands_by_camera: Mapping[str, list[HandState]],
        geometry: MultiViewHandTriangulator,
    ) -> list[tuple[float, str, int, str, int]]:
        candidates: list[tuple[float, str, int, str, int]] = []
        for camera_a, camera_b in combinations(sorted(hands_by_camera), 2):
            for index_a, hand_a in enumerate(hands_by_camera[camera_a]):
                for index_b, hand_b in enumerate(hands_by_camera[camera_b]):
                    cost = self.cost({camera_a: hand_a, camera_b: hand_b}, geometry)
                    if cost is not None:
                        candidates.append((cost, camera_a, index_a, camera_b, index_b))
        return candidates

    def cost(
        self,
        views: Mapping[str, HandState],
        geometry: MultiViewHandTriangulator,
    ) -> float | None:
        """What this pairing costs in pixel-equivalent units, or `None` if a gate refused it.

        Public because a caller diagnosing a desk that associates nothing needs to be able to
        ask about one pairing rather than infer it from an empty list.
        """
        try:
            points = {joint: geometry.triangulate_joint(joint, views) for joint in _GATE_JOINTS}
            error = self._reprojection_error_px(views, points["wrist"], geometry)
        except (ValueError, KeyError):
            # No calibration, a joint this hand does not carry, rays that do not resolve to a
            # finite point, or a world point one of the two cameras cannot see at all — a
            # cross-pairing can triangulate to a point *behind* a camera, which has no pixel
            # to measure a residual against. Not a hand, and not a number to compare either,
            # which is why this is counted apart from the two gates below.
            self.rejected["ungeometric"] += 1
            return None
        if error > self.max_reprojection_error_px:
            self.rejected["reprojection"] += 1
            return None
        span = _distance(points["wrist"], points["middle_tip"])
        if not self.min_span_m <= span <= self.max_span_m:
            self.rejected["span"] += 1
            return None
        hands = list(views.values())
        return (
            error
            + self.shape_scale_px_per_m * _shape_distance_m(hands)
            + (self.handedness_disagreement_px if _handedness_disagrees(hands) else 0.0)
            + (self.gesture_disagreement_px if _gesture_disagrees(hands) else 0.0)
        )

    def _reprojection_error_px(
        self,
        views: Mapping[str, HandState],
        world_point: Vector3,
        geometry: MultiViewHandTriangulator,
    ) -> float:
        """The worst of the two views' residuals, not the mean.

        A cross-pairing can put nearly all of its error into one camera, and a mean halves it.
        """
        errors = []
        for camera_id, hand in views.items():
            observed = geometry.pixel_of(camera_id, hand, "wrist")
            projected = geometry.triangulator.project_to_pixel(camera_id, world_point)
            errors.append(sqrt((observed[0] - projected[0]) ** 2 + (observed[1] - projected[1]) ** 2))
        return max(errors)


def _handedness_disagrees(hands: list[HandState]) -> bool:
    """Two known and different labels. An `unknown` disagrees with nothing."""
    labels = {hand.handedness for hand in hands if hand.handedness is not Handedness.unknown}
    return len(labels) > 1


def _gesture_disagrees(hands: list[HandState]) -> bool:
    """Two recognised and different categories. A hand doing nothing in particular agrees."""
    categories = {hand.gesture_category for hand in hands if hand.gesture_category is not None}
    return len(categories) > 1


def _shape_distance_m(hands: list[HandState]) -> float:
    """How differently shaped two hands are, in metres, ignoring how they are turned.

    Compared as the distance from the wrist to each joint, which is invariant to rotation of
    the hand: two cameras looking at one hand from different sides see the same set of
    distances, and two *different* hands do not. `0.0` when either view has no metric skeleton
    — the legacy backend produces none, and an absent measurement must not act as a penalty.
    """
    skeletons = [hand.landmarks_metric for hand in hands]
    present = [skeleton for skeleton in skeletons if skeleton is not None]
    if len(present) != len(skeletons):
        return 0.0
    shapes = []
    for skeleton in present:
        wrist = skeleton.get("wrist")
        if wrist is None:
            return 0.0
        shapes.append({joint: _distance(wrist, point) for joint, point in skeleton.items()})
    shared = set(shapes[0]).intersection(*(set(shape) for shape in shapes[1:]))
    if not shared:
        return 0.0
    return sum(abs(shapes[0][joint] - shapes[1][joint]) for joint in shared) / len(shared)


def _distance(first: Vector3, second: Vector3) -> float:
    return sqrt(
        (first.x - second.x) ** 2 + (first.y - second.y) ** 2 + (first.z - second.z) ** 2
    )
