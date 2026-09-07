"""Pointer interaction over calibrated desk UI.

Selection is dwell-first: resting a fingertip on an element for `dwell_ms` selects it.
A pinch still selects, as an accelerator for operators who prefer it — but it is no
longer required, because a hand seen by one RGB camera cannot be relied on to pinch
legibly, and a desk that only responds to pinches is a desk most people cannot use.

Fingertip positions are smoothed before hit-testing (`Point2DFilter`) and hover is
hysteretic (`hit_test`), so a still finger reads as still and an edge does not flicker.
The dwell timer itself lives in `DwellTracker`; this class only turns its state into
events.

Where the fingertip *is* has two routes, and `_desk_position` picks between them: a
world-frame fingertip is reprojected into the primary camera and put through the desk
homography, and a hand with no world frame goes through the same homography from its own
image coordinates. Where a pinch is *judged* has two routes too, and `_is_pinching` picks
between them: millimetres from a metric skeleton, or normalized image units, which mean
nothing in particular but are all a legacy desk has.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from math import hypot, sqrt
from typing import Protocol

from core.calibration.models import PlanarCalibration
from core.events.bus import EventBus
from core.events.models import Event, EventType
from core.interaction.dwell import DwellPhase, DwellState, DwellTracker
from core.interaction.hittest import hit_test
from core.interaction.models import HandState
from core.interaction.smoothing import Point2DFilter
from core.projection.planar import PlanarUIElement
from core.world.models import Vector3

_PINCH_PRESS = "pinch"
_DWELL_PRESS = "dwell"
# Millimetres per metre. `landmarks_metric` is in metres and a pinch threshold is authored in
# millimetres, the same way every aperture in `core/guidance/` is.
MM_PER_M = 1000.0


class WorldPixelProjector(Protocol):
    """Where a world point lands in the *primary* camera's image.

    One camera's worth of projection, bound to that camera at the edge, so this controller
    never has to know a camera id. `MultiViewTriangulator.project_to_pixel` satisfies it once
    a camera id is applied; `ValueError` for a point the camera cannot see is part of the
    contract, because a pixel for a fingertip behind the lens is a plausible wrong answer.
    """

    def project_to_pixel(self, point: Vector3) -> tuple[float, float]: ...


class PlanarInteractionController:
    """Deterministic RGB-only pointer interaction over calibrated desk UI."""

    def __init__(
        self,
        events: EventBus,
        *,
        dwell_ms: float = 700.0,
        release_ms: float = 150.0,
        hover_margin_m: float = 0.004,
        jitter_tolerance_m: float = 0.012,
        pinch_threshold: float = 0.055,
        pinch_threshold_mm: float = 35.0,
        drag_threshold_m: float = 0.01,
        camera_hz: float = 60.0,
    ) -> None:
        if pinch_threshold <= 0:
            raise ValueError("Pinch threshold must be positive")
        if pinch_threshold_mm <= 0:
            raise ValueError("Pinch threshold in millimetres must be positive")
        if drag_threshold_m <= 0:
            raise ValueError("Drag threshold must be positive")
        if hover_margin_m <= 0:
            raise ValueError("Hover margin must be positive")
        if camera_hz <= 0:
            raise ValueError("Camera rate must be positive")
        self.events = events
        self.pinch_threshold = pinch_threshold
        self.pinch_threshold_mm = pinch_threshold_mm
        self.drag_threshold_m = drag_threshold_m
        self.hover_margin_m = hover_margin_m
        self.camera_hz = camera_hz
        self._dwell = DwellTracker(dwell_ms, release_ms, jitter_tolerance_m)
        self._filters: dict[str, Point2DFilter] = {}
        self._hovered: dict[str, str | None] = {}
        self._pressed: dict[str, str | None] = {}
        self._press_source: dict[str, str] = {}
        self._pinching: dict[str, bool] = {}
        self._dragging: dict[str, str] = {}
        self._drag_offsets: dict[str, tuple[float, float]] = {}
        self._drag_origins: dict[str, tuple[float, float]] = {}
        self._drag_moved: set[str] = set()
        self._recent_events: list[Event] = []

    def update(
        self,
        hands: list[HandState],
        calibration: PlanarCalibration,
        camera_resolution: tuple[int, int],
        elements: list[PlanarUIElement],
        t_ms: float | None = None,
        projector: WorldPixelProjector | None = None,
    ) -> list[Event]:
        now_ms = time.monotonic() * 1000.0 if t_ms is None else t_ms
        emitted: list[Event] = []
        visible_ids = {hand.id for hand in hands}
        for hand_id in set(self._hovered) - visible_ids:
            emitted.extend(self._transition(hand_id, None, None, DwellState(), False, False))
            self._forget(hand_id)
        for hand in hands:
            desk_position = self._desk_position(hand, calibration, camera_resolution, projector)
            smoothed = self._filter_for(hand.id).filter(desk_position, now_ms / 1000.0)
            target_id = hit_test(smoothed, elements, self._hovered.get(hand.id), self.hover_margin_m)
            dragging_id = self._dragging.get(hand.id)
            if dragging_id is not None and self._press_source.get(hand.id) == _PINCH_PRESS:
                # A pinch-held drag keeps its grip even if the element slides out from
                # under the fingertip; the dwell path relies on hover hysteresis instead.
                target_id = dragging_id if any(item.id == dragging_id for item in elements) else target_id
            target = next((item for item in elements if item.id == target_id), None)
            dwell_state = self._dwell.update(hand.id, target_id, smoothed, now_ms)
            emitted.extend(
                self._transition(
                    hand.id,
                    target,
                    smoothed,
                    dwell_state,
                    self._is_pinching(hand),
                    self._dwell.activated(hand.id),
                )
            )
        self._recent_events = (self._recent_events + emitted)[-20:]
        for event in emitted:
            self.events.publish_nowait(event)
        return emitted

    def snapshot(self) -> dict[str, object]:
        return {
            "hovered": {hand_id: target_id for hand_id, target_id in self._hovered.items() if target_id is not None},
            "dragging": dict(self._dragging),
            "dwell": {hand_id: state.model_dump(mode="json") for hand_id, state in self.dwell_states().items()},
            "recent_events": [event.model_dump(mode="json") for event in self._recent_events],
        }

    def hovered_target_ids(self) -> set[str]:
        return {target_id for target_id in self._hovered.values() if target_id is not None}

    def dwell_state(self, hand_id: str) -> DwellState:
        return self._dwell.state(hand_id)

    def dwell_states(self) -> Mapping[str, DwellState]:
        """Every tracked hand's dwell state, so a renderer need not guess hand ids."""
        return {hand_id: self._dwell.state(hand_id) for hand_id in self._hovered}

    def retune(
        self,
        *,
        dwell_ms: float | None = None,
        release_ms: float | None = None,
        hover_margin_m: float | None = None,
        jitter_tolerance_m: float | None = None,
    ) -> dict[str, float]:
        """Change the dwell feel without restarting the server, and report the result.

        Stage 1's carry-forward asks for this: the right dwell duration is a matter of
        how the desk feels under a real hand, and finding it by editing a setting and
        restarting loses the hand. `DwellTracker` reads these three values on every
        `update`, so assignment is enough — no in-flight dwell is dropped, which is why
        this is not `reset` plus new construction.
        """
        if dwell_ms is not None:
            self._dwell.dwell_ms = dwell_ms
        if release_ms is not None:
            self._dwell.release_ms = release_ms
        if jitter_tolerance_m is not None:
            self._dwell.jitter_tolerance_m = jitter_tolerance_m
        if hover_margin_m is not None:
            self.hover_margin_m = hover_margin_m
        return {
            "dwell_ms": self._dwell.dwell_ms,
            "release_ms": self._dwell.release_ms,
            "hover_margin_m": self.hover_margin_m,
            "jitter_tolerance_m": self._dwell.jitter_tolerance_m,
        }

    def reset(self) -> None:
        self._dwell.reset()
        self._filters.clear()
        self._hovered.clear()
        self._pressed.clear()
        self._press_source.clear()
        self._pinching.clear()
        self._dragging.clear()
        self._drag_offsets.clear()
        self._drag_origins.clear()
        self._drag_moved.clear()
        self._recent_events.clear()

    def _filter_for(self, hand_id: str) -> Point2DFilter:
        filter_ = self._filters.get(hand_id)
        if filter_ is None:
            filter_ = Point2DFilter(self.camera_hz)
            self._filters[hand_id] = filter_
        return filter_

    def _forget(self, hand_id: str) -> None:
        self._hovered.pop(hand_id, None)
        self._pressed.pop(hand_id, None)
        self._press_source.pop(hand_id, None)
        self._pinching.pop(hand_id, None)
        self._filters.pop(hand_id, None)
        self._dwell.forget(hand_id)
        self._clear_drag(hand_id)

    def _transition(
        self,
        hand_id: str,
        target: PlanarUIElement | None,
        desk_position: tuple[float, float] | None,
        dwell_state: DwellState,
        pinching: bool,
        dwell_activated: bool,
    ) -> list[Event]:
        target_id = None if target is None else target.id
        previous_target_id = self._hovered.get(hand_id)
        previous_pinching = self._pinching.get(hand_id, False)
        emitted: list[Event] = []
        if previous_target_id != target_id:
            if previous_target_id is not None:
                emitted.append(self._event(EventType.pointer_leave, hand_id, previous_target_id, None, desk_position))
            if target is not None:
                emitted.append(self._event(EventType.pointer_enter, hand_id, target.id, target.action, desk_position))
        if target is not None and dwell_state.phase is DwellPhase.charging:
            # The charge has to be visible or withdrawal is not a usable cancel.
            emitted.append(
                self._event(
                    EventType.pointer_dwell_progress,
                    hand_id,
                    target.id,
                    target.action,
                    desk_position,
                    progress=dwell_state.progress,
                )
            )
        pinch_pressed = pinching and not previous_pinching and target is not None
        pressed_now = False
        if target is not None and (pinch_pressed or dwell_activated):
            source = _PINCH_PRESS if pinch_pressed else _DWELL_PRESS
            pressed_now = True
            self._pressed[hand_id] = target.id
            self._press_source[hand_id] = source
            emitted.append(self._event(EventType.pointer_down, hand_id, target.id, target.action, desk_position))
            if source == _PINCH_PRESS:
                # Otherwise the finger still resting on the element charges a dwell and
                # selects it a second time.
                self._dwell.suppress(hand_id, target.id)
            if target.draggable and desk_position is not None:
                x, y, _, _ = target.bounds_m
                self._dragging[hand_id] = target.id
                self._drag_offsets[hand_id] = (desk_position[0] - x, desk_position[1] - y)
                self._drag_origins[hand_id] = desk_position
        dragging_id = self._dragging.get(hand_id)
        instant_release = pressed_now and self._press_source.get(hand_id) == _DWELL_PRESS and dragging_id is None
        releasing = instant_release or self._should_release(hand_id, target_id, previous_pinching, pinching)
        if dragging_id is not None and not pressed_now and not releasing and desk_position is not None:
            # Not on the releasing frame: the gesture that ends there is a release, not a
            # further drag, and emitting both would move the element as it was let go.
            emitted.extend(self._continue_drag(hand_id, target, dragging_id, desk_position))
        if releasing:
            # A dwell activation is an instant, not a held gesture: unless it opened a
            # drag, the press it opened closes on the same frame.
            emitted.extend(self._release(hand_id, target, target_id, desk_position))
        self._hovered[hand_id] = target_id
        self._pinching[hand_id] = pinching
        return emitted

    def _should_release(
        self,
        hand_id: str,
        target_id: str | None,
        previous_pinching: bool,
        pinching: bool,
    ) -> bool:
        source = self._press_source.get(hand_id)
        if source == _PINCH_PRESS:
            return previous_pinching and not pinching
        if source == _DWELL_PRESS:
            # A dwell-opened drag ends when the hover it was holding is gone.
            return target_id is None or target_id != self._pressed.get(hand_id)
        return False

    def _continue_drag(
        self,
        hand_id: str,
        target: PlanarUIElement | None,
        dragging_id: str,
        desk_position: tuple[float, float],
    ) -> list[Event]:
        drag_origin = self._drag_origins[hand_id]
        if hypot(desk_position[0] - drag_origin[0], desk_position[1] - drag_origin[1]) < self.drag_threshold_m:
            return []
        self._drag_moved.add(hand_id)
        if target is None or target.id != dragging_id:
            return []
        return [
            self._event(
                EventType.pointer_drag,
                hand_id,
                target.id,
                target.action,
                desk_position,
                self._drag_offsets[hand_id],
            )
        ]

    def _release(
        self,
        hand_id: str,
        target: PlanarUIElement | None,
        target_id: str | None,
        desk_position: tuple[float, float] | None,
    ) -> list[Event]:
        pressed_target_id = self._pressed.pop(hand_id, None)
        self._press_source.pop(hand_id, None)
        dragged = hand_id in self._drag_moved
        self._clear_drag(hand_id)
        if pressed_target_id is None:
            return []
        emitted = [self._event(EventType.pointer_up, hand_id, pressed_target_id, None, desk_position)]
        if not dragged and pressed_target_id == target_id and target is not None:
            emitted.append(self._event(EventType.pointer_click, hand_id, target.id, target.action, desk_position))
        return emitted

    def _desk_position(
        self,
        hand: HandState,
        calibration: PlanarCalibration,
        camera_resolution: tuple[int, int],
        projector: WorldPixelProjector | None,
    ) -> tuple[float, float]:
        """Where this hand's index tip is on the desk, in desk metres.

        Two routes to the same answer, and which one is taken depends on what the desk could
        see. A hand carrying `landmarks_3d` was triangulated from two calibrated cameras, so
        its fingertip is a world point: reprojecting it into the primary camera's image and
        putting *that* pixel through the desk homography is what makes a second camera worth
        its cost, because the primary camera no longer has to have detected the hand itself —
        only to be calibrated. That is defect 7.

        A hand with no world frame — every hand on a one-camera desk — goes straight through
        the homography from its own image coordinates, exactly as before. The homography is
        the single-camera special case rather than a separate code path.

        A projection that fails (a fingertip behind the primary camera, an uncalibrated
        primary) falls back to the image landmark rather than raising: the hand is still on
        the desk, and the older answer is the worse one, not a wrong one.
        """
        width, height = camera_resolution
        if width <= 0 or height <= 0:
            raise ValueError("Camera resolution must be positive")
        fingertip_3d = None if hand.landmarks_3d is None else hand.landmarks_3d.get("index_tip")
        if projector is not None and fingertip_3d is not None:
            try:
                pixel = projector.project_to_pixel(fingertip_3d)
            except ValueError:
                pixel = None
            if pixel is not None:
                return calibration.camera_to_desk().apply(pixel)
        index_x, index_y = hand.landmarks_2d["index_tip"]
        return calibration.camera_to_desk().apply((index_x * width, index_y * height))

    def _is_pinching(self, hand: HandState) -> bool:
        """Whether the thumb and index finger are closed, in millimetres where possible.

        `landmarks_metric` is hand-local metres from one camera, so the aperture in it is a
        real length: a 35 mm threshold means 35 mm whether the hand is near the camera or far
        from it. The normalized-image comparison below it does not mean anything in
        particular — the same pinch reads half as wide from twice the distance, so a threshold
        tuned at one distance is wrong at every other, and this is what drives clicks. That is
        defect 8.

        The image fallback stays because `hands_backend="legacy"` is still the default and
        that graph produces no metric skeleton at all.
        """
        metric = hand.landmarks_metric
        if metric is not None:
            thumb_metric = metric.get("thumb_tip")
            index_metric = metric.get("index_tip")
            if thumb_metric is not None and index_metric is not None:
                aperture_mm = sqrt(
                    (thumb_metric.x - index_metric.x) ** 2
                    + (thumb_metric.y - index_metric.y) ** 2
                    + (thumb_metric.z - index_metric.z) ** 2
                ) * MM_PER_M
                return aperture_mm <= self.pinch_threshold_mm
        thumb_x, thumb_y = hand.landmarks_2d["thumb_tip"]
        index_x, index_y = hand.landmarks_2d["index_tip"]
        return hypot(thumb_x - index_x, thumb_y - index_y) <= self.pinch_threshold

    @staticmethod
    def _event(
        event_type: str,
        hand_id: str,
        target_id: str,
        action: str | None,
        desk_position: tuple[float, float] | None,
        drag_offset: tuple[float, float] | None = None,
        progress: float | None = None,
    ) -> Event:
        payload: dict[str, object] = {"hand_id": hand_id, "target_id": target_id}
        if action is not None:
            payload["action"] = action
        if desk_position is not None:
            payload["desk_position_m"] = {"x": desk_position[0], "y": desk_position[1]}
        if drag_offset is not None:
            payload["drag_offset_m"] = {"x": drag_offset[0], "y": drag_offset[1]}
        if progress is not None:
            payload["progress"] = progress
        return Event(type=event_type, payload=payload)

    def _clear_drag(self, hand_id: str) -> None:
        self._dragging.pop(hand_id, None)
        self._drag_offsets.pop(hand_id, None)
        self._drag_origins.pop(hand_id, None)
        self._drag_moved.discard(hand_id)
