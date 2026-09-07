"""A coordinate quotes the observation it was read from, or it does not actuate.

`version` answers "has what I am looking at changed?"; `content_hash` answers
"which image was it?". They are separate because a version that moved with no
pixel change is a caller's problem to see, and a hash that matched across two
versions is how a re-observation of a still desktop is recognised.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.computer.models import Basis, ScreenSnapshot, ScreenUnknown
from core.computer.observation import (
    STALE_OBSERVATION,
    ScreenVersioner,
    StaleObservation,
    observation_fresh,
)


def test_a_version_moves_by_exactly_one_when_the_content_moves() -> None:
    versioner = ScreenVersioner()
    first = versioner.next("aaa")
    second = versioner.next("bbb")
    assert first == 1
    assert second == 2
    assert versioner.current == 2


def test_a_version_does_not_move_when_the_content_is_identical() -> None:
    # A still desktop must not invalidate a coordinate the model already holds.
    # N1: Three calls, not two — the third is where the hash-derivation bug lives.
    versioner = ScreenVersioner()
    first = versioner.next("aaa")
    again = versioner.next("aaa")
    third = versioner.next("aaa")
    assert first == 1
    assert again == 1
    assert third == 1
    assert versioner.current == 1


def test_an_unhashable_observation_always_moves_the_version() -> None:
    # `None` means we could not digest what we saw. Treating that as "unchanged"
    # would authorise a coordinate against an image nobody identified.
    versioner = ScreenVersioner()
    assert versioner.next(None) == 1
    assert versioner.next(None) == 2


def test_the_matching_version_is_fresh_and_every_other_answer_is_not() -> None:
    assert observation_fresh(7, 7) is None
    stale = observation_fresh(6, 7)
    assert stale is not None
    assert STALE_OBSERVATION in stale
    assert StaleObservation.superseded.value in stale


def test_a_screen_nobody_has_observed_is_a_different_refusal() -> None:
    refusal = observation_fresh(1, None)
    assert refusal is not None
    assert StaleObservation.never_observed.value in refusal
    assert StaleObservation.superseded.value not in refusal


def test_a_future_version_is_refused_rather_than_trusted() -> None:
    # A quoted version ahead of the desk's own is not freshness; it is a caller
    # holding something this station never produced.
    refusal = observation_fresh(9, 7)
    assert refusal is not None
    assert StaleObservation.superseded.value in refusal


def test_the_two_stale_reasons_do_not_collapse() -> None:
    assert len(list(StaleObservation)) == 2
    assert observation_fresh(1, None) != observation_fresh(1, 2)


def test_a_describing_snapshot_must_carry_a_version() -> None:
    with pytest.raises(ValidationError):
        ScreenSnapshot(observed_at_s=1.0, basis=Basis.pixels)


def test_a_snapshot_that_could_not_look_must_not_carry_a_version() -> None:
    # The defect: a non-describing snapshot with a version would let a caller
    # quote an observation of nothing and get a click.
    with pytest.raises(ValidationError):
        ScreenSnapshot(
            observed_at_s=1.0,
            basis=Basis.pixels,
            unknown=ScreenUnknown.capture_unavailable,
            version=3,
        )
    blind = ScreenSnapshot(
        observed_at_s=1.0,
        basis=Basis.pixels,
        unknown=ScreenUnknown.capture_unavailable,
    )
    assert blind.describing is False
    assert blind.version is None
    assert blind.content_hash is None
