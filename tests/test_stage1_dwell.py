import pytest

from core.interaction.dwell import DwellPhase, DwellTracker

AT = (0.30, 0.20)
STEP_MS = 1000.0 / 60.0


def charge(
    tracker: DwellTracker,
    target: str | None,
    until_ms: float,
    start_ms: float = 0.0,
    hz: float = 60.0,
    position: tuple[float, float] = AT,
    hand: str = "h1",
) -> list[float]:
    """Tick the tracker at `hz`, returning the timestamps at which activation fired.

    Returning the timestamps rather than asserting on the state after the loop is what
    makes the activation assertions frame-independent: `activated()` is true for exactly
    one frame, so which frame the loop happens to stop on must not decide the result.
    """
    step = 1000.0 / hz
    t = start_ms
    fired: list[float] = []
    while t < until_ms:
        t += step
        tracker.update(hand, target, position, t)
        if tracker.activated(hand):
            fired.append(t)
    return fired


def test_idle_with_no_target() -> None:
    tracker = DwellTracker()
    state = tracker.update("h1", None, AT, 0.0)
    assert state.phase is DwellPhase.idle
    assert state.progress == 0.0


def test_progress_grows_while_resting_on_target() -> None:
    tracker = DwellTracker(dwell_ms=700.0)
    charge(tracker, "file-a", until_ms=350.0)
    state = tracker.state("h1")
    assert state.phase is DwellPhase.charging
    assert 0.4 < state.progress < 0.6
    assert state.target_id == "file-a"


def test_state_matches_the_last_update() -> None:
    """`state()` is a read: it reports what the last tick computed, not zero."""
    tracker = DwellTracker(dwell_ms=700.0)
    charge(tracker, "file-a", until_ms=350.0)
    ticked = tracker.update("h1", "file-a", AT, 350.0 + STEP_MS)
    first_read = tracker.state("h1")
    second_read = tracker.state("h1")
    assert 0.0 < ticked.progress < 1.0
    assert first_read.progress == ticked.progress
    assert second_read.progress == ticked.progress


def test_activation_fires_once_at_full_progress() -> None:
    tracker = DwellTracker(dwell_ms=700.0)
    fired = charge(tracker, "file-a", until_ms=1200.0)
    # Exactly once, and at the dwell duration: a tracker that fired every frame while
    # resting would activate about thirty times over this window.
    assert len(fired) == 1
    # Bounded both sides. The charge starts on the first tick, so activation lands within
    # one frame after 700 ms of resting.
    assert 700.0 + STEP_MS <= fired[0] <= 700.0 + 2.0 * STEP_MS
    # Resting on past activation holds the hand in cooldown rather than re-firing.
    assert tracker.state("h1").phase is DwellPhase.cooldown


def test_withdrawing_before_completion_cancels_and_zeroes_progress() -> None:
    tracker = DwellTracker(dwell_ms=700.0)
    charge(tracker, "file-a", until_ms=400.0)
    state = tracker.update("h1", None, AT, 420.0)
    assert state.phase is DwellPhase.idle
    assert state.progress == 0.0
    assert tracker.activated("h1") is False


def test_drifting_beyond_jitter_tolerance_cancels() -> None:
    tracker = DwellTracker(dwell_ms=700.0, jitter_tolerance_m=0.012)
    charge(tracker, "file-a", until_ms=400.0)
    state = tracker.update("h1", "file-a", (AT[0] + 0.05, AT[1]), 420.0)
    assert state.phase is DwellPhase.idle
    assert state.progress == 0.0


def test_a_cancelled_dwell_recharges_from_zero_rather_than_locking_out() -> None:
    """Cancelling is not a punishment: the finger that stays gets a fresh charge."""
    tracker = DwellTracker(dwell_ms=700.0, jitter_tolerance_m=0.012)
    charge(tracker, "file-a", until_ms=400.0)
    tracker.update("h1", "file-a", (AT[0] + 0.05, AT[1]), 420.0)
    resumed = tracker.update("h1", "file-a", (AT[0] + 0.05, AT[1]), 440.0)
    assert resumed.phase is DwellPhase.charging
    assert resumed.progress == 0.0
    fired = charge(tracker, "file-a", until_ms=1400.0, start_ms=440.0, position=(AT[0] + 0.05, AT[1]))
    assert len(fired) == 1
    # The new charge is timed from the cancel, not from the original touch.
    assert fired[0] >= 440.0 + 700.0


def test_small_jitter_does_not_cancel() -> None:
    """A resting finger is never perfectly still; 12 mm of wobble must be tolerated."""
    tracker = DwellTracker(dwell_ms=700.0, jitter_tolerance_m=0.012)
    step = 1000.0 / 60.0
    t = 0.0
    offsets = (0.0, 0.004, -0.006, 0.008, -0.003)
    fired: list[float] = []
    while t < 720.0:
        t += step
        offset = offsets[int(t / step) % len(offsets)]
        tracker.update("h1", "file-a", (AT[0] + offset, AT[1]), t)
        if tracker.activated("h1"):
            fired.append(t)
    assert len(fired) == 1


def test_cooldown_prevents_immediate_reactivation_on_same_target() -> None:
    tracker = DwellTracker(dwell_ms=700.0, release_ms=150.0)
    assert len(charge(tracker, "file-a", until_ms=740.0)) == 1
    assert charge(tracker, "file-a", until_ms=2000.0, start_ms=740.0) == []
    assert tracker.state("h1").phase is DwellPhase.cooldown


def test_leaving_for_release_window_permits_reactivation() -> None:
    tracker = DwellTracker(dwell_ms=700.0, release_ms=150.0)
    assert len(charge(tracker, "file-a", until_ms=900.0)) == 1
    # Away for longer than release_ms, which is what clears the cooldown.
    assert charge(tracker, None, until_ms=1100.0, start_ms=900.0) == []
    assert tracker.state("h1").phase is DwellPhase.idle
    assert len(charge(tracker, "file-a", until_ms=2000.0, start_ms=1100.0)) == 1


def test_leaving_for_less_than_the_release_window_does_not_permit_reactivation() -> None:
    """The other side of the cooldown: a flick away and back must not re-fire."""
    tracker = DwellTracker(dwell_ms=700.0, release_ms=150.0)
    assert len(charge(tracker, "file-a", until_ms=900.0)) == 1
    assert charge(tracker, None, until_ms=980.0, start_ms=900.0) == []
    assert tracker.state("h1").phase is DwellPhase.cooldown
    assert charge(tracker, "file-a", until_ms=2000.0, start_ms=980.0) == []


def test_moving_to_a_different_target_starts_a_fresh_charge() -> None:
    tracker = DwellTracker(dwell_ms=700.0)
    charge(tracker, "file-a", until_ms=400.0)
    state = tracker.update("h1", "file-b", AT, 420.0)
    assert state.target_id == "file-b"
    assert state.progress < 0.1


def test_hands_are_tracked_independently() -> None:
    tracker = DwellTracker(dwell_ms=700.0)
    charge(tracker, "file-a", until_ms=740.0, hand="left")
    charge(tracker, "file-b", until_ms=200.0, hand="right")
    assert tracker.state("left").phase is DwellPhase.cooldown
    assert tracker.state("right").phase is DwellPhase.charging


def test_forget_removes_hand_state() -> None:
    tracker = DwellTracker()
    charge(tracker, "file-a", until_ms=300.0)
    tracker.forget("h1")
    assert tracker.state("h1").phase is DwellPhase.idle


def test_reset_removes_every_hand() -> None:
    tracker = DwellTracker()
    charge(tracker, "file-a", until_ms=300.0, hand="left")
    charge(tracker, "file-b", until_ms=300.0, hand="right")
    tracker.reset()
    assert tracker.state("left").phase is DwellPhase.idle
    assert tracker.state("right").phase is DwellPhase.idle


def test_rejects_non_positive_dwell() -> None:
    with pytest.raises(ValueError, match="dwell_ms"):
        DwellTracker(dwell_ms=0.0)


def test_rejects_negative_release_and_non_positive_jitter_tolerance() -> None:
    with pytest.raises(ValueError, match="release_ms"):
        DwellTracker(release_ms=-1.0)
    with pytest.raises(ValueError, match="jitter_tolerance_m"):
        DwellTracker(jitter_tolerance_m=0.0)


def test_settings_expose_dwell_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.config import Settings

    defaults = Settings()
    assert defaults.dwell_ms == 700
    assert defaults.dwell_release_ms == 150
    assert defaults.hover_margin_m == pytest.approx(0.004)
    assert defaults.dwell_jitter_tolerance_m == pytest.approx(0.012)

    monkeypatch.setenv("SPATIAL_DWELL_MS", "450")
    assert Settings().dwell_ms == 450


def test_dwell_progress_event_type_exists() -> None:
    from core.events.models import EventType

    assert EventType.pointer_dwell_progress == "pointer.dwell_progress"


def test_suppress_puts_a_charging_hand_into_cooldown_without_firing() -> None:
    """What the controller calls when a pinch already selected: no second selection."""
    tracker = DwellTracker(dwell_ms=700.0, release_ms=150.0)
    charge(tracker, "file-a", until_ms=100.0)
    tracker.suppress("h1", "file-a")
    assert tracker.activated("h1") is False
    assert tracker.state("h1").phase is DwellPhase.cooldown
    assert charge(tracker, "file-a", until_ms=3000.0, start_ms=100.0) == []
    # And it is a cooldown, not a lockout: leaving for the release window rearms.
    assert charge(tracker, None, until_ms=3300.0, start_ms=3000.0) == []
    assert len(charge(tracker, "file-a", until_ms=4200.0, start_ms=3300.0)) == 1
