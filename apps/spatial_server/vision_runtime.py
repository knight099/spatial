"""The vision models a running server may hold, and nothing else.

Five lazy members: the object detector, the single-camera perception engine, the
per-camera collection of them, the hand detector, and the multi-camera fusion runtime
that reads that collection. Each one either loads model weights or is built from
something that does, which is why every one of them is a `cached_property` and why
`ServerContext.create()` must never touch them.

They live here rather than on `ServerContext` for the reason `providers_runtime.py` and
`assistants_runtime.py` exist — that file is at its 400-line ceiling. Stage 5.9 needs a
*per-camera* hand detector collection and a holistic detector beside it, and ten spare
lines would not hold either with the comments they need. Moving the whole vision group out
first means those two land in a file that is about vision models, next to the collection
whose construction they copy.

A mixin, not a runtime object, and for the stated reason: `DoRuntime` and `VerifyRuntime`
are fields because they own state a route asks about, whereas these own nothing but a
cache. Keeping them as attributes means `context.hand_detector` is what it was at every
call site, and the `context.__dict__["hand_detector"] = None` idiom the suite uses to say
"no hands on this desk" still works — a `cached_property` on a base class caches into the
instance's `__dict__`, the same place it did before.

`fusion_runtime` reads four things off its host, so it asserts what that host is rather
than narrowing `self` in an annotation: mypy rejects a self type narrower than the class,
and it is right to — a mixin cannot promise it is only ever mixed into one thing. The
check runs once, because the member is cached. `assistants_runtime.spatial_tools` reads
this way for the same reason.
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

from core.config import settings
from core.perception import BasicRGBPerception
from core.perception.fusion import MultiCameraFusionRuntime
from providers.vision.contours import ContourObjectDetector
from providers.vision.hands import MediaPipeHandDetector
from providers.vision.hands_tasks import MediaPipeGestureHandDetector
from providers.vision.holistic import MediaPipeHolisticProvider
from providers.vision.yolo import YOLOObjectDetector

# Not `providers.vision.base.ObjectDetector`, which is the Protocol both of these satisfy.
# This is the closed set of detectors *this server* selects between, so mypy can tell which
# one a `settings.vision_backend` value produces.
ObjectDetector = YOLOObjectDetector | ContourObjectDetector

# The two hand providers this server selects between, both satisfying the same `detect`.
HandDetector = MediaPipeHandDetector | MediaPipeGestureHandDetector

# The Tasks API bundle `hands_backend="tasks"` needs, under `settings.models_directory`.
GESTURE_BUNDLE = "gesture_recognizer.task"

# The bundle `holistic_enabled` needs, in the same place and fetched by the same script.
HOLISTIC_BUNDLE = "holistic_landmarker.task"


def gesture_bundle_path() -> Path:
    return settings.models_directory / GESTURE_BUNDLE


def holistic_bundle_path() -> Path:
    return settings.models_directory / HOLISTIC_BUNDLE


def build_hand_detector() -> HandDetector:
    """One detector, configured the one way. Also the seam a swapped camera builds through.

    Falls back to the legacy graph when `hands_backend` asks for the Tasks API and the
    bundle is not on disk. A commissioned appliance fetches it with
    `scripts/fetch_models.py`; until then a desk that asked for gestures tracks hands
    without them, which is the same way `hand_tracking` already degrades. The fallback logs
    nothing here because this function has no logger — `hands_backend_unavailable` on the
    context is what a caller reads.
    """
    if settings.hands_backend == "tasks" and gesture_bundle_path().is_file():
        return MediaPipeGestureHandDetector(
            gesture_bundle_path(),
            max_hands=settings.hand_max_hands,
            confidence=settings.hand_confidence,
            mirrored=settings.hand_camera_mirrored,
            gesture_threshold=settings.gesture_score_threshold,
        )
    return MediaPipeHandDetector(
        max_num_hands=settings.hand_max_hands, confidence=settings.hand_confidence
    )


class VisionMixin:
    """Detectors and perception engines, constructed on first use and never at import."""

    @cached_property
    def detector(self) -> ObjectDetector:
        if settings.vision_backend == "yolo":
            return YOLOObjectDetector(settings.yolo_model, settings.yolo_confidence)
        return ContourObjectDetector()

    @cached_property
    def perception(self) -> BasicRGBPerception:
        return BasicRGBPerception(self.detector, max_match_distance=0.3)

    @cached_property
    def perceptions(self) -> dict[str, BasicRGBPerception]:
        from apps.spatial_server.context import ServerContext

        assert isinstance(self, ServerContext)
        return {
            camera_source.id: BasicRGBPerception(self.detector, max_match_distance=0.3)
            for camera_source in self.cameras
        }

    @cached_property
    def hand_detectors(self) -> dict[str, HandDetector]:
        """One detector per camera, built the way `perceptions` is, and empty when off.

        Not one shared instance: MediaPipe's `VIDEO` mode carries a tracking ROI between
        calls and requires each frame's timestamp to be greater than the last one *that
        instance* was given, so two cameras through one object either raise
        `Input timestamp must be monotonically increasing` or — on the legacy graph —
        silently cross-contaminate their tracking state.

        Empty rather than a mapping of `None`: "this desk does not track hands" is one
        answer, and a per-camera `None` would make every caller ask it per camera.
        """
        from apps.spatial_server.context import ServerContext

        assert isinstance(self, ServerContext)
        if not settings.hand_tracking:
            return {}
        return {camera_source.id: build_hand_detector() for camera_source in self.cameras}

    @cached_property
    def holistic(self) -> MediaPipeHolisticProvider | None:
        """The pose provider, or `None` because this desk does not run one.

        `None` when `holistic_enabled` is off — which is every desk today — and also when the
        bundle is not on disk, the same way `build_hand_detector` degrades rather than
        refusing to start: a desk missing a model tracks hands without a pose, and
        `holistic_unavailable` is what says so.

        One instance, not one per camera: there is one operator, and the pose is read from the
        primary camera's frames only, so the `VIDEO`-mode timestamp rule is satisfied by there
        being a single stream through it.
        """
        if not settings.holistic_enabled or not holistic_bundle_path().is_file():
            return None
        return MediaPipeHolisticProvider(
            holistic_bundle_path(),
            every_n_cycles=settings.holistic_every_n_cycles,
            confidence=settings.hand_confidence,
        )

    @property
    def holistic_unavailable(self) -> bool:
        """This desk asked for a pose and the bundle is not there.

        Derived for the same reason `hands_backend_unavailable` is: the answer changes the
        moment `scripts/fetch_models.py` writes the file.
        """
        return settings.holistic_enabled and not holistic_bundle_path().is_file()

    @property
    def hands_backend_unavailable(self) -> bool:
        """This desk asked for the Tasks API and the bundle is not there.

        Derived, not a flag: the answer changes the moment `fetch_models.py` writes the
        file, and a cached one would keep saying no long after the desk could.
        """
        return settings.hands_backend == "tasks" and not gesture_bundle_path().is_file()

    @cached_property
    def fusion_runtime(self) -> MultiCameraFusionRuntime:
        # Deferred because `context` imports this module.
        from apps.spatial_server.context import ServerContext

        # Lazy because it consumes `perceptions`, which loads detector weights.
        assert isinstance(self, ServerContext)
        return MultiCameraFusionRuntime(
            self.perceptions,
            settings.fusion_max_skew_ms,
            world_projector=self.fusion_world_projector,
            time_offsets_ms=self.camera_time_offsets_ms,
        )


__all__ = [
    "GESTURE_BUNDLE",
    "HOLISTIC_BUNDLE",
    "HandDetector",
    "ObjectDetector",
    "VisionMixin",
    "gesture_bundle_path",
    "holistic_bundle_path",
]
