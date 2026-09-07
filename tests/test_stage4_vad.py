"""Stage 4 Task 2: voice activity detection.

Every threshold here is asserted from both sides — the tone that triggers and the
noise at the same energy that does not — because a detector that says "speech" to
everything passes any one-sided test, and a workshop is loud all day.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from core.listen.models import FRAME_SAMPLES, SAMPLE_RATE_HZ, AudioFrame
from core.listen.vad import (
    NOISE_MARGIN,
    VoiceActivityDetector,
    frame_energy,
    is_speech,
    zero_crossing_rate,
)


def tone(amplitude: float, *, hz: float = 400.0, modulation_hz: float = 200.0) -> NDArray[np.float32]:
    """A voiced-speech-shaped signal: a low carrier with an envelope on it."""
    t = np.arange(FRAME_SAMPLES, dtype=np.float64) / SAMPLE_RATE_HZ
    envelope = 0.6 + 0.4 * np.sin(2.0 * np.pi * modulation_hz * t)
    return (amplitude * envelope * np.sin(2.0 * np.pi * hz * t)).astype(np.float32)


def noise(amplitude: float, *, seed: int = 7) -> NDArray[np.float32]:
    generator = np.random.default_rng(seed)
    return (generator.uniform(-amplitude, amplitude, FRAME_SAMPLES)).astype(np.float32)


def silence() -> NDArray[np.float32]:
    return np.zeros(FRAME_SAMPLES, dtype=np.float32)


def framed(samples: NDArray[np.float32], index: int = 0) -> AudioFrame:
    return AudioFrame(samples=samples, t_s=index * 0.02)


def test_silence_is_not_speech() -> None:
    assert frame_energy(silence()) == 0.0
    assert not is_speech(silence(), energy_threshold=0.012, zcr_ceiling=0.35)


def test_a_voiced_tone_is_speech_and_a_quiet_one_is_not() -> None:
    assert is_speech(tone(0.2), energy_threshold=0.012, zcr_ceiling=0.35)
    assert not is_speech(tone(0.002), energy_threshold=0.012, zcr_ceiling=0.35)


def test_broadband_noise_is_rejected_by_the_zero_crossing_ceiling() -> None:
    """A factory is loud. Loudness alone must not open an utterance."""
    hiss = noise(0.4)
    assert frame_energy(hiss) > 0.05  # louder than the tone that does pass
    assert zero_crossing_rate(hiss) > 0.35
    assert zero_crossing_rate(tone(0.2)) < 0.1
    assert not is_speech(hiss, energy_threshold=0.012, zcr_ceiling=0.35)


def test_attack_requires_two_frames() -> None:
    detector = VoiceActivityDetector()
    assert detector.update(framed(tone(0.2), 0)) is False  # one loud click is not speech
    assert detector.update(framed(tone(0.2), 1)) is True


def test_hangover_keeps_speech_active_through_a_short_pause() -> None:
    detector = VoiceActivityDetector(hangover_frames=8)
    for index in range(4):
        detector.update(framed(tone(0.2), index))
    assert detector.active
    for index in range(4, 8):  # four silent frames inside the sentence
        assert detector.update(framed(silence(), index)) is True
    assert detector.update(framed(tone(0.2), 8)) is True


def test_hangover_eventually_ends_the_utterance() -> None:
    detector = VoiceActivityDetector(hangover_frames=3)
    for index in range(3):
        detector.update(framed(tone(0.2), index))
    results = [detector.update(framed(silence(), index)) for index in range(3, 8)]
    assert results == [True, True, True, False, False]


def test_calibration_raises_the_threshold_in_a_noisy_room() -> None:
    detector = VoiceActivityDetector()
    quiet_tone = tone(0.06)
    assert detector.update(framed(quiet_tone, 0)) is False  # attack
    assert detector.update(framed(quiet_tone, 1)) is True  # heard on a quiet desk

    detector = VoiceActivityDetector()
    ambient = [framed(noise(0.05, seed=index), index) for index in range(10)]
    detector.calibrate(ambient)
    assert detector.noise_floor > 0.0
    assert detector.energy_threshold == pytest.approx(detector.noise_floor * NOISE_MARGIN)
    assert detector.energy_threshold > 0.012
    for index in range(4):
        assert detector.update(framed(quiet_tone, index)) is False  # too quiet now
    louder = tone(0.4)
    detector.update(framed(louder, 4))
    assert detector.update(framed(louder, 5)) is True  # and a raised voice still works


def test_calibration_never_lowers_the_configured_threshold() -> None:
    detector = VoiceActivityDetector(energy_threshold=0.05)
    detector.calibrate([framed(silence(), 0)])
    assert detector.energy_threshold == pytest.approx(0.05)


def test_calibration_with_no_frames_is_refused() -> None:
    with pytest.raises(ValueError, match="ambient audio"):
        VoiceActivityDetector().calibrate([])


def test_reset_clears_hangover_and_attack() -> None:
    detector = VoiceActivityDetector(hangover_frames=8)
    for index in range(3):
        detector.update(framed(tone(0.2), index))
    assert detector.active
    detector.reset()
    assert detector.active is False
    # And the attack counter went with it: one loud frame is not enough again.
    assert detector.update(framed(tone(0.2), 3)) is False


def test_bad_configuration_is_refused() -> None:
    with pytest.raises(ValueError, match="silence speech"):
        VoiceActivityDetector(energy_threshold=0.0)
    with pytest.raises(ValueError, match="fraction"):
        VoiceActivityDetector(zcr_ceiling=1.5)
    with pytest.raises(ValueError, match="at least one frame"):
        VoiceActivityDetector(attack_frames=0)


def test_zero_crossing_rate_is_bounded() -> None:
    alternating = np.array([1.0, -1.0] * (FRAME_SAMPLES // 2), dtype=np.float32)
    assert zero_crossing_rate(alternating) == pytest.approx(1.0)
    assert zero_crossing_rate(np.ones(FRAME_SAMPLES, dtype=np.float32)) == 0.0
