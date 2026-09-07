"""Dwell-to-select.

Resting a fingertip on an element charges an activation; the caller renders the
progress as a filling ring. The visible fill is not decoration — it is what makes
withdrawal a usable cancel, which is the whole reason dwell beats a hidden timer.

Pure and deterministic: takes positions and target ids, returns state. No events,
no clock, no I/O, so it is trivially testable and cannot stall the fast loop.

Two rules are worth stating because they are what the tests pin down. Drifting past
`jitter_tolerance_m` cancels to `idle` with zero progress rather than quietly holding
the charge — the ring the operator is watching must fall to zero when the dwell it
represents is gone. And `activated()` is true for exactly one frame, so a caller that
reads it once per tick emits one event per activation; anything that latches would make
a resting finger fire forever.
"""

from __future__ import annotations

from enum import StrEnum
from math import hypot

from pydantic import BaseModel, ConfigDict, Field


class DwellPhase(StrEnum):
    idle = "idle"
    charging = "charging"
    activated = "activated"
    cooldown = "cooldown"


class DwellState(BaseModel):
    model_config = ConfigDict(frozen=True)

    phase: DwellPhase = DwellPhase.idle
    target_id: str | None = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    position_m: tuple[float, float] | None = None


_IDLE = DwellState()


class _HandRecord:
    __slots__ = (
        "charge_started_ms",
        "fired",
        "last_progress",
        "left_at_ms",
        "origin_m",
        "phase",
        "target_id",
    )

    def __init__(self) -> None:
        self.target_id: str | None = None
        self.charge_started_ms: float = 0.0
        self.origin_m: tuple[float, float] = (0.0, 0.0)
        self.phase: DwellPhase = DwellPhase.idle
        self.left_at_ms: float | None = None
        self.fired: bool = False
        self.last_progress: float = 0.0


class DwellTracker:
    def __init__(
        self,
        dwell_ms: float = 700.0,
        release_ms: float = 150.0,
        jitter_tolerance_m: float = 0.012,
    ) -> None:
        if dwell_ms <= 0.0:
            raise ValueError("dwell_ms must be positive")
        if release_ms < 0.0:
            raise ValueError("release_ms cannot be negative")
        if jitter_tolerance_m <= 0.0:
            raise ValueError("jitter_tolerance_m must be positive")
        self.dwell_ms = dwell_ms
        self.release_ms = release_ms
        self.jitter_tolerance_m = jitter_tolerance_m
        self._hands: dict[str, _HandRecord] = {}
        self._activated_now: set[str] = set()

    def update(
        self,
        hand_id: str,
        target_id: str | None,
        position_m: tuple[float, float],
        t_ms: float,
    ) -> DwellState:
        self._activated_now.discard(hand_id)
        record = self._hands.setdefault(hand_id, _HandRecord())

        if target_id is None:
            return self._leave(record, t_ms)

        if record.target_id != target_id:
            self._begin_charge(record, target_id, position_m, t_ms)
            return self._state(record, t_ms)

        if record.phase is DwellPhase.cooldown:
            record.left_at_ms = None
            return self._state(record, t_ms)

        drift = hypot(position_m[0] - record.origin_m[0], position_m[1] - record.origin_m[1])
        if drift > self.jitter_tolerance_m:
            # Intent to move, not to select. Cancelled to idle with zero progress, which
            # the ring shows immediately; the next frame still sees the finger on the
            # element, so a finger that settles charges again from zero.
            return self._cancel(record)

        record.left_at_ms = None
        if record.phase is DwellPhase.charging and self._progress(record, t_ms) >= 1.0:
            record.phase = DwellPhase.activated
            record.fired = True
            self._activated_now.add(hand_id)
            return self._state(record, t_ms)
        if record.phase is DwellPhase.activated:
            record.phase = DwellPhase.cooldown
        return self._state(record, t_ms)

    def activated(self, hand_id: str) -> bool:
        """True only on the frame activation occurred, so one dwell means one event."""
        return hand_id in self._activated_now

    def suppress(self, hand_id: str, target_id: str) -> None:
        """Treat `target_id` as already activated for this hand without charging a dwell.

        The caller uses this when something else selected the element — a pinch, say.
        The fingertip is still resting there, and without the cooldown the dwell would
        charge to completion and select the same element a second time.
        """
        record = self._hands.setdefault(hand_id, _HandRecord())
        record.target_id = target_id
        record.phase = DwellPhase.cooldown
        record.left_at_ms = None
        record.fired = True
        record.last_progress = 1.0
        self._activated_now.discard(hand_id)

    def state(self, hand_id: str) -> DwellState:
        record = self._hands.get(hand_id)
        return _IDLE if record is None else self._state(record)

    def forget(self, hand_id: str) -> None:
        self._hands.pop(hand_id, None)
        self._activated_now.discard(hand_id)

    def reset(self) -> None:
        self._hands.clear()
        self._activated_now.clear()

    def _begin_charge(
        self,
        record: _HandRecord,
        target_id: str,
        position_m: tuple[float, float],
        t_ms: float,
    ) -> None:
        record.target_id = target_id
        record.charge_started_ms = t_ms
        record.origin_m = position_m
        record.phase = DwellPhase.charging
        record.left_at_ms = None
        record.fired = False
        record.last_progress = 0.0

    def _cancel(self, record: _HandRecord) -> DwellState:
        record.phase = DwellPhase.idle
        record.target_id = None
        record.fired = False
        record.last_progress = 0.0
        return _IDLE

    def _leave(self, record: _HandRecord, t_ms: float) -> DwellState:
        if record.left_at_ms is None:
            record.left_at_ms = t_ms
        if record.phase is DwellPhase.cooldown:
            # The cooldown clears only after the hand has been away for the release
            # window: leaving and returning inside it must not re-fire.
            if t_ms - record.left_at_ms >= self.release_ms:
                return self._cancel(record)
            return self._state(record)
        return self._cancel(record)

    def _progress(self, record: _HandRecord, t_ms: float) -> float:
        elapsed = t_ms - record.charge_started_ms
        return min(1.0, max(0.0, elapsed / self.dwell_ms))

    def _state(self, record: _HandRecord, t_ms: float | None = None) -> DwellState:
        if record.phase is DwellPhase.idle:
            record.last_progress = 0.0
            return _IDLE
        if record.phase is DwellPhase.charging:
            # `t_ms is None` means this is a read via `state()`, not a tick via
            # `update()`. Recomputing from a missing timestamp would report 0.0 and
            # contradict what the last tick returned, so a read reports the cached value.
            if t_ms is not None:
                record.last_progress = self._progress(record, t_ms)
        else:
            record.last_progress = 1.0
        return DwellState(
            phase=record.phase,
            target_id=record.target_id,
            progress=record.last_progress,
            position_m=record.origin_m,
        )
