"""Stage 6A Task 4: the pilot's numbers, and what they structurally cannot contain.

Two things are asserted here that a reading of the code cannot establish on its own.

The first is that a telemetry export is *unable* to carry a recording or a name. That is a
property of the type, so it is asserted over the type's annotations rather than over one
constructed event: a test that only checked "the event I built has no image in it" would pass
for as long as nobody put one in.

The second is that a machine `PASS` and an operator resolution are never added together. They
both let a unit continue, so a summary that merged them would report a station as more
automatic than it is — which is the single number the pilot exists to establish.

Every rate here is bounded from both sides, and every fixture that feeds a rate contains both
halves: a run of nothing but hits would make a hit-rate of 1.0 indistinguishable from a
hard-coded 1.0.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_type_hints

import pytest
from pydantic import SecretStr, ValidationError

from apps.spatial_server.context import ServerContext
from core.config import Settings, settings
from core.telemetry.pilot import (
    MIN_SALT_BYTES,
    UNATTRIBUTED,
    MetricsSink,
    PilotEvent,
    PilotEventKind,
    PilotSummary,
    pseudonym_for,
    summarise,
)
from core.verify.defects import DefectSeverity, Disposition
from core.verify.models import Outcome, UncertainReason

SALT = b"a-customers-own-salt-16+"
OTHER_SALT = b"another-customers-salt!!"
STATION = "bench-3"

#: Everything an event's fields may be made of. Deliberately a whitelist: adding a field whose
#: type is not here fails this file, which is the only moment at which "why is a `bytes` field on
#: a telemetry event?" gets asked.
ALLOWED_LEAVES = {
    bool,
    float,
    int,
    str,
    type(None),
    PilotEventKind,
    Outcome,
    UncertainReason,
    DefectSeverity,
    Disposition,
}

#: Substrings that would name a recording. A field called any of these is the failure mode.
RECORDING_WORDS = (
    "image",
    "frame",
    "crop",
    "audio",
    "sample",
    "recording",
    "photo",
    "bytes",
    "payload",
    "transcript",
)


def _leaves(annotation: object) -> set[object]:
    """Every concrete type inside an annotation, flattened through unions and generics."""
    args = getattr(annotation, "__args__", ())
    if not args:
        return {annotation}
    found: set[object] = set()
    for arg in args:
        found |= _leaves(arg)
    return found


def event(kind: PilotEventKind, **kwargs: object) -> PilotEvent:
    fields: dict[str, object] = {
        "kind": kind,
        "station_id": STATION,
        "operator_pseudonym": pseudonym_for("operator-1", SALT),
        "at_s": 100.0,
    }
    fields.update(kwargs)
    return PilotEvent.model_validate(fields)


def test_no_event_carries_a_principal_id() -> None:
    """The only identifier on an event is a digest, and there is nowhere to put a name."""
    names = set(PilotEvent.model_fields)
    assert "operator_pseudonym" in names
    for forbidden in ("principal_id", "principal", "operator", "operator_id", "user", "name"):
        assert forbidden not in names, forbidden

    # `extra="forbid"`, so a caller cannot smuggle one in beside the pseudonym.
    with pytest.raises(ValidationError):
        event(PilotEventKind.session_login, principal_id="alice@example.com")

    # And the pseudonym field will not accept a name: it has to look like a digest.
    with pytest.raises(ValidationError):
        event(PilotEventKind.session_login, operator_pseudonym="alice@example.com")
    # Paired positive: a real pseudonym, and the station's own unattributed one, are accepted.
    assert event(PilotEventKind.session_login).operator_pseudonym == pseudonym_for(
        "operator-1", SALT
    )
    assert (
        event(PilotEventKind.recalibration_triggered, operator_pseudonym=UNATTRIBUTED)
        .operator_pseudonym
        == UNATTRIBUTED
    )


def test_no_event_carries_an_image_or_audio_field() -> None:
    """Asserted over the annotations: the type cannot hold a recording, today or later."""
    hints = get_type_hints(PilotEvent)
    checked = 0
    for name, annotation in hints.items():
        if name.startswith("model_") or name == "model_config":
            continue
        checked += 1
        assert not any(word in name for word in RECORDING_WORDS), name
        for leaf in _leaves(annotation):
            origin = getattr(leaf, "__origin__", leaf)
            if origin is dict or str(origin).endswith("Mapping"):
                continue
            assert leaf in ALLOWED_LEAVES, (name, leaf)
    # Bounded both ways, so an empty `get_type_hints` cannot satisfy the loop above.
    assert checked == len(PilotEvent.model_fields) == 11, checked

    # The one open-ended field is scalars only, at runtime as well as in the annotation.
    with pytest.raises(ValidationError):
        event(PilotEventKind.step_completed, detail={"crop": [1, 2, 3]})
    with pytest.raises(ValidationError):
        event(PilotEventKind.step_completed, detail={"audio": {"nested": 1}})
    assert event(PilotEventKind.step_completed, detail={"torque_nm": 4.5}).detail == {
        "torque_nm": 4.5
    }


def test_pseudonym_is_stable_within_a_pilot_and_unusable_across_pilots() -> None:
    first = pseudonym_for("operator-1", SALT)
    assert first == pseudonym_for("operator-1", SALT)  # stable: the pilot can compare shifts
    assert first != pseudonym_for("operator-2", SALT)  # discriminating: two people, two values
    assert first != pseudonym_for("operator-1", OTHER_SALT)  # not portable between sites
    assert len(first) == 12
    assert first != UNATTRIBUTED
    # Not reversible, and not derivable from a short salt somebody could brute-force.
    assert "operator-1" not in first
    with pytest.raises(ValueError, match="at least"):
        pseudonym_for("operator-1", b"short")
    with pytest.raises(ValueError, match="nobody"):
        pseudonym_for("", SALT)
    assert MIN_SALT_BYTES == 16


def test_uncertain_rate_is_broken_down_by_reason() -> None:
    """"12 % uncertain" is not actionable; "9 % because the region was occluded" is."""
    events = [
        event(PilotEventKind.verdict_recorded, outcome=Outcome.PASS),
        event(PilotEventKind.verdict_recorded, outcome=Outcome.PASS),
        event(
            PilotEventKind.verdict_recorded,
            outcome=Outcome.UNCERTAIN,
            uncertain_reason=UncertainReason.occluded,
        ),
        event(
            PilotEventKind.verdict_recorded,
            outcome=Outcome.UNCERTAIN,
            uncertain_reason=UncertainReason.occluded,
        ),
        event(
            PilotEventKind.verdict_recorded,
            outcome=Outcome.UNCERTAIN,
            uncertain_reason=UncertainReason.sensor_unavailable,
        ),
    ]
    summary = summarise(events)

    assert summary.outcomes[Outcome.UNCERTAIN] == 3
    assert summary.uncertain_by_reason[UncertainReason.occluded] == 2
    assert summary.uncertain_by_reason[UncertainReason.sensor_unavailable] == 1
    # Every reason is a key, at zero, so a breakdown never implies a reason was impossible.
    assert set(summary.uncertain_by_reason) == set(UncertainReason)
    assert summary.uncertain_by_reason[UncertainReason.occluded] != summary.uncertain_by_reason[
        UncertainReason.region_unknown
    ]
    assert summary.uncertain_by_reason[UncertainReason.region_unknown] == 0
    assert sum(summary.uncertain_by_reason.values()) == 3


def test_an_uncertain_outcome_must_carry_a_reason_and_others_must_not() -> None:
    """A reason on a `PASS` is a category error, and an `UNCERTAIN` without one is unusable."""
    with pytest.raises(ValidationError, match="carries a reason"):
        event(PilotEventKind.verdict_recorded, outcome=Outcome.UNCERTAIN)
    with pytest.raises(ValidationError, match="carries a reason"):
        event(
            PilotEventKind.verdict_recorded,
            outcome=Outcome.PASS,
            uncertain_reason=UncertainReason.occluded,
        )
    with pytest.raises(ValidationError, match="not measured"):
        event(PilotEventKind.step_completed, duration_ms=-1.0)
    # Paired positives: each of the three shapes the validator permits.
    assert event(PilotEventKind.verdict_recorded, outcome=Outcome.FAIL).uncertain_reason is None
    assert (
        event(
            PilotEventKind.verdict_recorded,
            outcome=Outcome.UNCERTAIN,
            uncertain_reason=UncertainReason.occluded,
        ).uncertain_reason
        is UncertainReason.occluded
    )
    assert event(PilotEventKind.step_completed, duration_ms=0.0).duration_ms == 0.0


def test_summary_distinguishes_machine_passes_from_operator_resolutions() -> None:
    """The pilot's central question: how often did the desk defer to a person?"""
    events = [
        event(PilotEventKind.verdict_recorded, outcome=Outcome.PASS),
        event(PilotEventKind.verdict_recorded, outcome=Outcome.PASS),
        event(PilotEventKind.verdict_recorded, outcome=Outcome.PASS),
        event(PilotEventKind.verdict_recorded, outcome=Outcome.FAIL),
        event(
            PilotEventKind.verdict_recorded,
            outcome=Outcome.UNCERTAIN,
            uncertain_reason=UncertainReason.not_yet_observed,
        ),
        event(PilotEventKind.uncertain_resolved),
    ]
    summary = summarise(events)

    assert summary.machine_pass == 3
    assert summary.operator_resolved == 1
    # Neither is derived from the other, and neither is the sum: 3/5 and 1/5 over five verdicts.
    assert summary.machine_pass != summary.operator_resolved
    assert summary.machine_pass_rate == pytest.approx(0.6)
    assert summary.operator_resolution_rate == pytest.approx(0.2)
    assert summary.machine_pass_rate + summary.operator_resolution_rate == pytest.approx(0.8)
    assert summary.outcomes[Outcome.FAIL] == 1
    # A resolution is not a `PASS`: nothing added it to the outcome counts.
    assert sum(summary.outcomes.values()) == 5
    assert summary.events == 6


def test_step_durations_are_reported_as_a_median_and_a_p95_in_seconds() -> None:
    """Time per step, from the events, in the unit a pilot report is written in."""
    durations_ms = [1000.0, 2000.0, 3000.0, 4000.0, 60_000.0]
    events = [
        event(PilotEventKind.step_completed, step_id=f"step-{index}", duration_ms=ms)
        for index, ms in enumerate(durations_ms)
    ]
    summary = summarise([*events, event(PilotEventKind.unit_started)])

    assert summary.steps_completed == 5
    assert summary.median_step_s == pytest.approx(3.0)
    # The slow step is in the p95 and out of the median, which is the whole point of both.
    assert summary.p95_step_s == pytest.approx(60.0)
    assert summary.p95_step_s > summary.median_step_s
    assert summary.units_started == 1
    # Started is not completed: nothing here was sealed.
    assert summary.units_completed == 0
    # A finished unit is a second line, not an amendment to the first: the sink appends, so
    # the line saying a unit began is written before anyone knows whether it will be sealed.
    completed = summarise(
        [event(PilotEventKind.unit_started), event(PilotEventKind.unit_sealed)]
    )
    assert completed.units_completed == 1
    assert completed.units_started == 1


def test_dwell_and_fast_phrase_rates_count_both_halves() -> None:
    """A rate over hits alone is always 1.0, so both fixtures contain misses."""
    events = [
        event(PilotEventKind.dwell_activated),
        event(PilotEventKind.dwell_activated),
        event(PilotEventKind.dwell_activated),
        event(PilotEventKind.dwell_abandoned),
        event(PilotEventKind.fast_phrase_hit),
        event(PilotEventKind.fast_phrase_missed),
        event(PilotEventKind.fast_phrase_missed),
        event(PilotEventKind.fast_phrase_missed),
        event(PilotEventKind.surface_disconnected),
        event(PilotEventKind.surface_reconnected),
        event(PilotEventKind.surface_reconnected),
        event(PilotEventKind.recalibration_triggered),
        event(PilotEventKind.advance_blocked),
        event(PilotEventKind.safe_mode_entered),
        event(PilotEventKind.session_login),
    ]
    summary = summarise(events)

    assert summary.dwell_activation_rate == pytest.approx(0.75)
    assert summary.fast_phrase_hit_rate == pytest.approx(0.25)
    assert summary.dwell_activation_rate != summary.fast_phrase_hit_rate
    # Uptime: a disconnect and a reconnect are separate counts, so a desk that dropped the
    # surface and never got it back is visible.
    assert summary.surface_disconnects == 1
    assert summary.surface_reconnects == 2
    assert summary.recalibrations == 1
    assert summary.advances_blocked == 1
    assert summary.safe_mode_entries == 1
    assert summary.logins == 1


def test_defects_are_counted_by_severity_and_by_disposition() -> None:
    events = [
        event(
            PilotEventKind.defect_raised,
            defect_severity=DefectSeverity.safety,
        ),
        event(
            PilotEventKind.defect_raised,
            defect_severity=DefectSeverity.cosmetic,
        ),
        event(
            PilotEventKind.defect_disposed,
            defect_severity=DefectSeverity.safety,
            defect_disposition=Disposition.scrap,
        ),
    ]
    summary = summarise(events)

    assert summary.defects_by_severity[DefectSeverity.safety] == 2
    assert summary.defects_by_severity[DefectSeverity.cosmetic] == 1
    assert summary.defects_by_disposition[Disposition.scrap] == 1
    # Every key present at zero, and the two breakdowns are not the same count.
    assert set(summary.defects_by_severity) == set(DefectSeverity)
    assert set(summary.defects_by_disposition) == set(Disposition)
    assert summary.defects_by_disposition[Disposition.rework] == 0
    assert sum(summary.defects_by_severity.values()) == 3
    assert sum(summary.defects_by_disposition.values()) == 1


def test_sink_is_append_only(tmp_path: Path) -> None:
    """No delete, no prune, no rewrite — a pilot that could drop its worst shift measures nothing."""
    sink = MetricsSink(tmp_path / "nested" / "pilot.jsonl")
    first = event(PilotEventKind.unit_started, step_id="step-1")
    second = event(PilotEventKind.step_completed, step_id="step-1", duration_ms=1500.0)
    sink.append(first)
    sink.append(second)

    lines = sink.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["kind"] == "unit_started"
    assert json.loads(lines[1])["duration_ms"] == 1500.0
    # A third append adds, and keeps order — it does not replace the file.
    sink.append(event(PilotEventKind.session_login))
    read_back = sink.read_all()
    assert [item.kind for item in read_back] == [
        PilotEventKind.unit_started,
        PilotEventKind.step_completed,
        PilotEventKind.session_login,
    ]
    assert read_back[1] == second
    assert sink.summarise() == summarise(read_back)

    # And there is no way to remove one. Both halves: the write surface exists, the erase
    # surface does not.
    public = {name for name in dir(sink) if not name.startswith("_")}
    assert {"append", "extend", "read_all", "summarise", "path"} <= public
    for erase in ("delete", "remove", "prune", "clear", "truncate", "rewrite", "purge"):
        assert erase not in public, erase

    # A second sink over the same path appends to it rather than starting over.
    MetricsSink(sink.path).append(event(PilotEventKind.safe_mode_entered))
    assert len(sink.read_all()) == 4


def test_telemetry_is_disabled_by_default() -> None:
    """Measuring how long each operator takes is something a customer agrees to."""
    fresh = Settings()
    assert fresh.pilot_telemetry_enabled is False
    assert fresh.pilot_telemetry_salt is None
    # Paired positive: the setting exists and can be turned on, so the `False` above is a
    # default rather than a missing field.
    assert Settings(pilot_telemetry_enabled=True).pilot_telemetry_enabled is True


def test_the_context_builds_a_sink_only_when_it_is_configured_and_salted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enabled *and* salted: a sink with no salt could only ever write `UNATTRIBUTED`."""
    monkeypatch.setattr(settings, "pilot_telemetry_path", tmp_path / "pilot.jsonl")
    monkeypatch.setattr(settings, "pilot_telemetry_enabled", False)
    monkeypatch.setattr(settings, "pilot_telemetry_salt", None)
    assert ServerContext.create().pilot_metrics is None

    monkeypatch.setattr(settings, "pilot_telemetry_enabled", True)
    assert ServerContext.create().pilot_metrics is None  # enabled but unsalted

    monkeypatch.setattr(settings, "pilot_telemetry_salt", SecretStr(SALT.decode("utf-8")))
    sink = ServerContext.create().pilot_metrics
    assert sink is not None
    assert sink.path == tmp_path / "pilot.jsonl"
    sink.append(event(PilotEventKind.unit_started))
    assert len(sink.read_all()) == 1


def test_summary_over_an_empty_sink_returns_zeros_not_an_error(tmp_path: Path) -> None:
    """A pilot that has not started yet has zeros, and a missing file is not a crash."""
    sink = MetricsSink(tmp_path / "never-written.jsonl")
    assert not sink.path.exists()
    assert sink.read_all() == []

    summary = sink.summarise()
    assert isinstance(summary, PilotSummary)
    assert summary.events == 0
    assert summary.units_started == 0
    assert summary.units_completed == 0
    assert summary.steps_completed == 0
    assert summary.median_step_s == 0.0
    assert summary.p95_step_s == 0.0
    # Rates over nothing are 0.0 rather than a division error or a misleading 1.0.
    assert summary.machine_pass_rate == 0.0
    assert summary.operator_resolution_rate == 0.0
    assert summary.dwell_activation_rate == 0.0
    assert summary.fast_phrase_hit_rate == 0.0
    assert sum(summary.outcomes.values()) == 0
    assert sum(summary.uncertain_by_reason.values()) == 0
    assert set(summary.uncertain_by_reason) == set(UncertainReason)
    # Paired positive over the same sink: one event moves the numbers off zero, so the zeros
    # above are a measurement of an empty pilot rather than an unreachable summariser.
    sink.append(event(PilotEventKind.step_completed, duration_ms=2500.0))
    moved = sink.summarise()
    assert moved.events == 1
    assert moved.steps_completed == 1
    assert moved.median_step_s == pytest.approx(2.5)
