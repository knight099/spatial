"""Stage 6A carry-forward item 2: the pilot's numbers are measurements, not constructions.

`tests/test_stage6a_telemetry.py` asserts what a `PilotEvent` may hold and what `summarise`
makes of a list somebody wrote. Nothing there proves a running desk ever appends one, and a
report whose events were all hand-built is a spreadsheet rather than a measurement. Everything
below drives the real `VerificationService` through the real `DoGateway` and then reads the
JSONL file back.

Four claims carry the weight:

- **An operator resolution is not a machine pass.** `summarise` counts every event carrying
  `PASS` as automatic verification, so `note_resolution` must emit no outcome. This is the one
  number spec §13.1 exists to establish, and getting it wrong would report a station as more
  automatic than it is — in the customer's favour, which is worse.
- **No name reaches the file.** The principal id crosses the `PilotSink` boundary and becomes a
  pseudonym here, at the edge, and the file is read as text to check it.
- **Nothing is written until the customer asks.** Both settings, through the real
  `ServerContext.pilot_metrics` gate, with a paired positive so "wrote nothing" cannot be an
  absent code path.
- **Time per step is time on work that was finished.** A step the operator retreated from is not
  a completed step, and counting it would put the same work in the distribution twice.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import cast

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from apps.spatial_server import loops
from apps.spatial_server.app import create_app
from apps.spatial_server.context import ServerContext
from apps.spatial_server.do_runtime import DoRuntime
from apps.spatial_server.dwell_metrics import DwellMetrics
from apps.spatial_server.pilot_runtime import PilotMetrics, pilot_sink
from apps.spatial_server.verify_runtime import LazyAdvanceGate, note_step_progress
from core.config import settings
from core.do.credentials import write_credential
from core.do.identity import Role
from core.editions import sign_licence
from core.simulation.desk import VirtualDesk
from core.telemetry.pilot import (
    UNATTRIBUTED,
    MetricsSink,
    PilotEventKind,
    pseudonym_for,
    summarise,
)
from core.verify.defects import DefectSeverity, Disposition
from core.verify.models import Outcome, UncertainReason
from core.verify.skills import (
    DISPOSITION_SKILL,
    RAISE_DEFECT_SKILL,
    RESOLVE_SKILL,
    SEAL_SKILL,
)
from tests.test_stage2_desk_sense_e2e import CAMERA as CAMERA2
from tests.test_stage2_desk_sense_e2e import DESK as DESK2
from tests.test_stage2_desk_sense_e2e import PROJECTOR as PROJECTOR2
from tests.test_stage2_desk_sense_e2e import capture_from
from tests.test_stage5_5_service import (
    BOLT_STEP,
    GASKET_STEP,
    PARTIAL_STEM,
    STATION_ID,
    STEM_STEP,
    FakeDesk,
    Station,
    StubContext,
    desk,
    evidence,
    virtual,
)
from tests.test_stage6a_licence_wiring import (
    LICENCE_SECRET,
    Desk,
    commission,
    licence_for,
)

#: Fixtures borrowed from Task 7's module. Re-exported so a reader knows they are deliberate.
__all__ = ["desk", "evidence", "virtual"]

#: The customer's salt. `pseudonym_for` refuses anything shorter than sixteen bytes, so this is
#: also the shortest one a station could be commissioned with.
SALT_TEXT = "a pilot salt of at least sixteen bytes"
SALT = SALT_TEXT.encode("utf-8")

#: The principal every `Station` signs in as (`tests.test_stage4_sop_skills.credentials`).
PRINCIPAL = "who"

SCRATCH_NOTE = "Light scratch across the flange face, cosmetic only."

#: A gateway of this repository's own, so the login route is not a `503`. The secret is the
#: operators'; `CHEAP_ITERATIONS` keeps the KDF out of the suite's runtime.
GATEWAY_SECRET = "sixteen bytes at least, honestly"
LOGIN_SECRET = "correct horse battery staple"
CHEAP_ITERATIONS = 12


def pilot_at(tmp_path: Path) -> tuple[MetricsSink, PilotMetrics]:
    """A sink and the `PilotSink` over it, wired the way `pilot_sink` wires them."""
    sink = MetricsSink(tmp_path / "pilot.jsonl")
    return sink, PilotMetrics(sink, station_id=STATION_ID, salt=SALT)


def kinds(sink: MetricsSink) -> list[PilotEventKind]:
    return [event.kind for event in sink.read_all()]


def pass_every_step(station: Station) -> None:
    """Judge the three judgeable steps correctly, so the record has no gaps to seal over."""
    for offset, step in enumerate((STEM_STEP, GASKET_STEP, BOLT_STEP)):
        assert station.check(step, 2.0 + offset).data["outcome"] == Outcome.PASS.value


# --- a whole unit ------------------------------------------------------------


def test_a_unit_from_start_to_seal_writes_the_pilot_its_numbers(
    tmp_path: Path, desk: FakeDesk
) -> None:
    """Every kind, in the order it happened, with the moment the gateway stamped on it."""
    sink, pilot = pilot_at(tmp_path)
    # An approver, because `use_as_is` is an approver's decision and this unit is dispositioned
    # rather than reworked — a cosmetic defect left open does not block the seal.
    station = Station(tmp_path, desk, role=Role.approver, pilot=pilot)
    station.start(1.0)
    pass_every_step(station)
    raised = station.run(
        RAISE_DEFECT_SKILL,
        6.0,
        step_id=STEM_STEP.id,
        code="SCRATCH",
        severity=DefectSeverity.cosmetic.value,
        note=SCRATCH_NOTE,
    )
    assert raised.ok is True
    defect_id = raised.data["defect_id"]
    assert isinstance(defect_id, str)
    disposed = station.run(
        DISPOSITION_SKILL,
        7.0,
        defect_id=defect_id,
        disposition=Disposition.use_as_is.value,
        note="Cosmetic only, on a hidden face; accepted.",
    )
    assert disposed.ok is True
    assert station.run(SEAL_SKILL, 8.0).ok is True

    events = sink.read_all()
    assert [event.kind for event in events] == [
        PilotEventKind.unit_started,
        PilotEventKind.verdict_recorded,
        PilotEventKind.verdict_recorded,
        PilotEventKind.verdict_recorded,
        PilotEventKind.defect_raised,
        PilotEventKind.defect_disposed,
        PilotEventKind.unit_sealed,
    ]
    assert [event.at_s for event in events] == [1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0]
    assert [event.step_id for event in events] == [
        None,
        STEM_STEP.id,
        GASKET_STEP.id,
        BOLT_STEP.id,
        STEM_STEP.id,
        STEM_STEP.id,
        None,
    ]

    summary = summarise(events)
    assert summary.events == 7
    assert summary.units_started == 1
    # A sealed record is what "finished" means, and it is a kind of its own: the line saying the
    # unit began was written before anyone knew this.
    assert summary.units_completed == 1
    assert summary.machine_pass == 3
    assert summary.operator_resolved == 0
    assert summary.machine_pass_rate == 1.0
    assert summary.operator_resolution_rate == 0.0
    assert summary.defects_by_severity[DefectSeverity.cosmetic] == 1
    assert summary.defects_by_disposition[Disposition.use_as_is] == 1
    assert summary.defects_by_disposition[Disposition.undecided] == 0
    # Nothing here judged a step twice, so the outcome counts are the three verdicts alone.
    assert summary.outcomes[Outcome.PASS] == 3
    assert summary.outcomes[Outcome.FAIL] == 0
    assert summary.outcomes[Outcome.UNCERTAIN] == 0


def test_a_unit_carried_off_the_bench_unfinished_is_started_and_not_completed(
    tmp_path: Path, desk: FakeDesk
) -> None:
    """The pair to the above: `units_started` must be able to exceed `units_completed`."""
    sink, pilot = pilot_at(tmp_path)
    station = Station(tmp_path, desk, pilot=pilot)
    station.start(1.0)
    assert station.check(STEM_STEP, 2.0).data["outcome"] == Outcome.PASS.value
    # No seal: the reference procedure's other two steps were never judged.
    assert station.run(SEAL_SKILL, 3.0).ok is False

    summary = summarise(sink.read_all())
    assert summary.units_started == 1
    assert summary.units_completed == 0
    assert PilotEventKind.unit_sealed not in kinds(sink)


# --- the number the pilot exists to establish --------------------------------


def test_an_operator_resolution_is_never_counted_as_a_machine_pass(
    tmp_path: Path, desk: FakeDesk
) -> None:
    """A signed `PASS` let the unit continue. It did not verify itself.

    `summarise` counts every event carrying `Outcome.PASS`, so the resolution event carries no
    outcome at all. What the approver resolved it *to* is in the production record, under their
    name, which is where a signature belongs.
    """
    sink, pilot = pilot_at(tmp_path)
    station = Station(tmp_path, desk, role=Role.approver, pilot=pilot)
    station.start(1.0)
    assert station.check(STEM_STEP, 2.0, objects=()).data["outcome"] == Outcome.FAIL.value
    signed = station.run(
        RESOLVE_SKILL,
        3.0,
        step_id=STEM_STEP.id,
        outcome=Outcome.PASS.value,
        note="Measured by hand and it is seated.",
    )
    assert signed.ok is True
    assert signed.data["outcome"] == Outcome.PASS.value

    events = sink.read_all()
    assert [event.kind for event in events] == [
        PilotEventKind.unit_started,
        PilotEventKind.verdict_recorded,
        PilotEventKind.uncertain_resolved,
    ]
    resolution = events[-1]
    assert resolution.outcome is None
    assert resolution.uncertain_reason is None
    assert resolution.step_id == STEM_STEP.id

    summary = summarise(events)
    assert summary.machine_pass == 0
    assert summary.operator_resolved == 1
    assert summary.machine_pass_rate == 0.0
    assert summary.operator_resolution_rate == 1.0
    assert summary.outcomes[Outcome.FAIL] == 1
    assert summary.outcomes[Outcome.PASS] == 0


def test_an_uncertain_verdict_carries_the_reason_the_report_breaks_it_down_by(
    tmp_path: Path, desk: FakeDesk
) -> None:
    """"12 % uncertain" with no reason is a number nobody can act on."""
    sink, pilot = pilot_at(tmp_path)
    station = Station(tmp_path, desk, pilot=pilot)
    station.start(1.0)
    # A third of the stem's footprint: the desk sees something and will not say what.
    partial = station.check(STEM_STEP, 2.0, objects=(PARTIAL_STEM,))
    assert partial.data["outcome"] == Outcome.UNCERTAIN.value
    # A FAIL beside it, so a summary that reported one reason per verdict would be caught.
    assert station.check(GASKET_STEP, 3.0, objects=()).data["outcome"] == Outcome.FAIL.value

    events = sink.read_all()
    assert [event.outcome for event in events] == [None, Outcome.UNCERTAIN, Outcome.FAIL]
    assert events[1].uncertain_reason is UncertainReason.ambiguous_observation
    assert events[2].uncertain_reason is None

    summary = summarise(events)
    assert summary.outcomes[Outcome.UNCERTAIN] == 1
    assert summary.outcomes[Outcome.FAIL] == 1
    assert summary.uncertain_by_reason[UncertainReason.ambiguous_observation] == 1
    assert sum(summary.uncertain_by_reason.values()) == 1
    assert summary.machine_pass == 0
    assert summary.machine_pass_rate == 0.0


# --- what a telemetry file may contain ---------------------------------------


def test_no_principal_id_reaches_the_telemetry_file(tmp_path: Path, desk: FakeDesk) -> None:
    """The boundary hands over a name; the file gets a pseudonym. Read as text, deliberately."""
    sink, pilot = pilot_at(tmp_path)
    station = Station(tmp_path, desk, pilot=pilot)
    station.start(1.0)
    pass_every_step(station)

    expected = pseudonym_for(PRINCIPAL, SALT)
    written = sink.path.read_text(encoding="utf-8")
    assert PRINCIPAL not in written
    assert "Who" not in written  # the display name, which is a name too
    # The paired positive: the file was not empty, and it names the operator the only way it may.
    assert expected in written
    assert expected != UNATTRIBUTED
    assert [event.operator_pseudonym for event in sink.read_all()] == [expected] * 4
    # A pilot's numbers are per-operator, so an attributed act must not read as the station's.
    assert UNATTRIBUTED not in written


# --- off unless the customer asked -------------------------------------------


def test_a_station_writes_nothing_until_the_customer_turns_telemetry_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both settings, through the real gate, with a paired positive at the end."""
    path = tmp_path / "pilot.jsonl"
    monkeypatch.setattr(settings, "pilot_telemetry_path", path)
    monkeypatch.setattr(settings, "verify_station_id", "bench-2")

    # The switch off, salt or no salt.
    monkeypatch.setattr(settings, "pilot_telemetry_enabled", False)
    monkeypatch.setattr(settings, "pilot_telemetry_salt", SecretStr(SALT_TEXT))
    assert pilot_sink(ServerContext.create()) is None

    # The switch on with no salt: a sink could only write `UNATTRIBUTED`, so every operator's
    # numbers would silently be one operator's.
    monkeypatch.setattr(settings, "pilot_telemetry_enabled", True)
    monkeypatch.setattr(settings, "pilot_telemetry_salt", None)
    assert pilot_sink(ServerContext.create()) is None
    assert path.exists() is False

    # Asked of `pilot_sink` directly, too, with the context gate held open: a desk holding a
    # sink and no salt is refused here rather than given a default one, because a salt this
    # repository chose would make every pilot's pseudonyms the same guessable digest.
    unsalted = StubContext()
    unsalted.pilot_metrics = MetricsSink(path)
    assert pilot_sink(cast(ServerContext, unsalted)) is None
    assert path.exists() is False

    # Both: one sink, at the station this desk is, salted with what the customer holds.
    monkeypatch.setattr(settings, "pilot_telemetry_salt", SecretStr(SALT_TEXT))
    sink = pilot_sink(ServerContext.create())
    assert sink is not None
    sink.note_unit_started(PRINCIPAL, 5.0)
    written = MetricsSink(path).read_all()
    assert [event.kind for event in written] == [PilotEventKind.unit_started]
    assert [event.station_id for event in written] == ["bench-2"]
    assert [event.operator_pseudonym for event in written] == [pseudonym_for(PRINCIPAL, SALT)]
    assert [event.at_s for event in written] == [5.0]


# --- what the server itself measures -----------------------------------------


def running_desk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[StubContext, MetricsSink]:
    """A `ServerContext` stand-in with telemetry on, and the sink it appends to."""
    sink = MetricsSink(tmp_path / "pilot.jsonl")
    monkeypatch.setattr(settings, "pilot_telemetry_salt", SecretStr(SALT_TEXT))
    monkeypatch.setattr(settings, "verify_station_id", STATION_ID)
    stub = StubContext()
    stub.pilot_metrics = sink
    return stub, sink


def test_time_per_step_is_measured_going_forward_and_not_going_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec §13.1's third number, taken off the step window the server already keeps."""
    stub, sink = running_desk(tmp_path, monkeypatch)
    context = cast(ServerContext, stub)

    # A step going up finishes nothing: there is no earlier step to have taken any time.
    stub.show(STEM_STEP)
    note_step_progress(context, 20.0)
    assert sink.read_all() == []

    stub.show(GASKET_STEP)
    note_step_progress(context, 32.5)
    events = sink.read_all()
    assert [event.kind for event in events] == [PilotEventKind.step_completed]
    assert events[0].step_id == STEM_STEP.id
    assert events[0].duration_ms == pytest.approx(12_500.0)
    # A step boundary is the perception loop's observation, not a signed-in person's act.
    assert events[0].operator_pseudonym == UNATTRIBUTED

    # Back to step 1: the operator retreated, so nothing was finished. Counting it would put
    # step 2's work in the distribution twice.
    stub.show(STEM_STEP)
    note_step_progress(context, 40.0)
    assert kinds(sink) == [PilotEventKind.step_completed]

    # Forward again, and it counts again.
    stub.show(GASKET_STEP)
    note_step_progress(context, 45.0)
    durations = [event.duration_ms for event in sink.read_all()]
    assert durations == [pytest.approx(12_500.0), pytest.approx(5_000.0)]

    summary = summarise(sink.read_all())
    assert summary.steps_completed == 2
    assert 5.0 <= summary.median_step_s <= 12.5
    assert summary.p95_step_s == pytest.approx(12.5)


def test_the_advance_gate_records_being_held_and_nothing_when_it_permits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, desk: FakeDesk
) -> None:
    """A procedure the desk would not let the operator leave is uptime the pilot has to see."""
    stub, sink = running_desk(tmp_path, monkeypatch)
    station = Station(tmp_path, desk, pilot=PilotMetrics(sink, station_id=STATION_ID, salt=SALT))
    # The service the gate resolves to on call, so no camera is opened building one.
    stub.verify.service = station.service
    gate = LazyAdvanceGate(cast(ServerContext, stub))

    station.start(1.0)
    assert gate.may_advance(STEM_STEP) is not None
    held = sink.read_all()
    assert [event.kind for event in held] == [
        PilotEventKind.unit_started,
        PilotEventKind.advance_blocked,
    ]
    assert held[-1].step_id == STEM_STEP.id
    assert held[-1].operator_pseudonym == UNATTRIBUTED
    assert held[-1].at_s > 0.0

    assert station.check(STEM_STEP, 2.0).data["outcome"] == Outcome.PASS.value
    assert gate.may_advance(STEM_STEP) is None
    # The permitted advance added nothing: only the verdict did.
    assert kinds(sink) == [
        PilotEventKind.unit_started,
        PilotEventKind.advance_blocked,
        PilotEventKind.verdict_recorded,
    ]
    assert summarise(sink.read_all()).advances_blocked == 1


# --- uptime: the fifth number in spec §13.1 ----------------------------------


def desk_with_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[TestClient, ServerContext, MetricsSink]:
    """A live app whose pilot is on, and the sink it appends to.

    The settings are set before the app is built because `ServerContext.pilot_metrics` is a
    `cached_property`: a desk decides once, at start-up, whether it is part of a pilot.
    """
    path = tmp_path / "pilot.jsonl"
    monkeypatch.setattr(settings, "pilot_telemetry_enabled", True)
    monkeypatch.setattr(settings, "pilot_telemetry_salt", SecretStr(SALT_TEXT))
    monkeypatch.setattr(settings, "pilot_telemetry_path", path)
    monkeypatch.setattr(settings, "calibration_directory", tmp_path / "calibrations")
    # These tests are about connections and calibration, not about the pointer: the fast
    # loop's tip source would otherwise mutate the scene under every socket assertion.
    monkeypatch.setattr(loops, "default_tip_source", loops.NullTipSource)
    # The context is built here rather than read back off `app.state`, which is typed as a bare
    # ASGI callable: a test that has to reach through `Any` to find the desk it is asserting on.
    context = ServerContext.create()
    return TestClient(create_app(context)), context, MetricsSink(path)


def test_the_surface_going_away_and_coming_back_is_the_uptime_a_pilot_asks_about(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A drop is counted where it is noticed; a reconnection is a *second* arrival."""
    client, _context, sink = desk_with_telemetry(tmp_path, monkeypatch)
    with client as live:
        with live.websocket_connect("/ws/surface"):
            # The first surface of the shift is the desk coming up, not coming back.
            assert sink.read_all() == []
        assert kinds(sink) == [PilotEventKind.surface_disconnected]

        with live.websocket_connect("/ws/surface"):
            assert kinds(sink) == [
                PilotEventKind.surface_disconnected,
                PilotEventKind.surface_reconnected,
            ]

    events = sink.read_all()
    assert [event.kind for event in events] == [
        PilotEventKind.surface_disconnected,
        PilotEventKind.surface_reconnected,
        PilotEventKind.surface_disconnected,
    ]
    # The desk's own events: nobody was signed in to a WebSocket.
    assert [event.operator_pseudonym for event in events] == [UNATTRIBUTED] * 3
    assert all(event.at_s > 0.0 for event in events)
    assert all(event.step_id is None for event in events)

    summary = summarise(events)
    assert summary.surface_disconnects == 2
    assert summary.surface_reconnects == 1


def test_a_second_display_alongside_a_live_one_is_not_a_reconnection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One surface per display: two of them up at once is a fleet, not a recovery."""
    client, _context, sink = desk_with_telemetry(tmp_path, monkeypatch)
    with client as live:
        with live.websocket_connect("/ws/surface"):
            pass
        with live.websocket_connect("/ws/surface"):
            # The desk had none, so this one is a reconnection…
            assert kinds(sink)[-1] is PilotEventKind.surface_reconnected
            with live.websocket_connect("/ws/surface"):
                # …and this one, arriving beside it, is not.
                assert kinds(sink)[-1] is PilotEventKind.surface_reconnected

    summary = summarise(sink.read_all())
    assert summary.surface_reconnects == 1
    assert summary.surface_disconnects == 3


def test_every_calibration_attempt_is_counted_and_a_desk_with_no_camera_makes_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Spec §13.1 asks about uptime *including recalibration*, so an attempt is the unit.

    A desk with no capture seam is the paired negative: it answers `503` and nothing is
    recorded, because no calibration was attempted and no time was lost to one.
    """
    client, context, sink = desk_with_telemetry(tmp_path, monkeypatch)
    with client as live:
        blind = live.post("/api/desk/calibrate")
        assert blind.status_code == 503
        assert sink.read_all() == []

        context.desk_capture = capture_from(VirtualDesk(DESK2, CAMERA2, PROJECTOR2, noise_sigma=1.0))
        context.desk_sense.desk_id = "virtual"
        first = live.post("/api/desk/calibrate")
        assert first.status_code == 200
        assert 0.0 < first.json()["accuracy"]["p95_mm"] < 5.0
        assert live.post("/api/desk/calibrate").status_code == 200

    events = sink.read_all()
    assert [event.kind for event in events] == [PilotEventKind.recalibration_triggered] * 2
    assert [event.operator_pseudonym for event in events] == [UNATTRIBUTED] * 2
    assert all(event.at_s > 0.0 for event in events)
    assert summarise(events).recalibrations == 2


# --- who used the desk -------------------------------------------------------


def test_signing_in_is_counted_under_a_pseudonym_and_a_refused_attempt_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`session_login` is the one attributed event outside verification.

    Spec §13.1 asks how many people used the desk, so this event has to carry *who* — as a
    pseudonym. A refused attempt is not a login: counting one would overstate the number and,
    worse, write a pseudonym for a principal id nobody authenticated, so a pilot report would
    name an operator who never signed in.
    """
    monkeypatch.setattr(settings, "do_token_secret", SecretStr(GATEWAY_SECRET))
    monkeypatch.setattr(settings, "do_file_root", tmp_path / "files")
    monkeypatch.setattr(settings, "do_audit_path", tmp_path / "audit.jsonl")
    monkeypatch.setattr(settings, "do_credentials_path", tmp_path / "credentials.json")
    monkeypatch.setattr(settings, "do_licensed_capabilities", "")
    for principal_id in ("ada", "grace"):
        write_credential(
            settings.do_credentials_path,
            principal_id,
            LOGIN_SECRET,
            Role.operator,
            display_name=principal_id.title(),
            iterations=CHEAP_ITERATIONS,
        )

    client, context, sink = desk_with_telemetry(tmp_path, monkeypatch)
    context.do = DoRuntime()
    with client as live:
        assert live.post(
            "/api/do/login", json={"principal_id": "ada", "secret": LOGIN_SECRET}
        ).status_code == 200
        assert live.post(
            "/api/do/login", json={"principal_id": "ada", "secret": "not it"}
        ).status_code == 401
        assert live.post(
            "/api/do/login", json={"principal_id": "nobody", "secret": LOGIN_SECRET}
        ).status_code == 401
        assert live.post(
            "/api/do/login", json={"principal_id": "grace", "secret": LOGIN_SECRET}
        ).status_code == 200
        # A second session for the same person is a second login: the number is uses of the
        # desk, and the pseudonym is what makes it divisible by the people behind it.
        assert live.post(
            "/api/do/login", json={"principal_id": "ada", "secret": LOGIN_SECRET}
        ).status_code == 200

    events = sink.read_all()
    assert [event.kind for event in events] == [PilotEventKind.session_login] * 3
    assert [event.operator_pseudonym for event in events] == [
        pseudonym_for("ada", SALT),
        pseudonym_for("grace", SALT),
        pseudonym_for("ada", SALT),
    ]
    # Two people, three logins — and neither refused attempt is either.
    assert len({event.operator_pseudonym for event in events}) == 2
    assert UNATTRIBUTED not in {event.operator_pseudonym for event in events}
    assert summarise(events).logins == 3

    # The names themselves are nowhere in the file, and neither is the one that failed. A
    # text-level backstop over the exact pseudonyms asserted above, which are fixed by the salt.
    written = settings.pilot_telemetry_path.read_text(encoding="utf-8")
    for name in ("ada", "grace", "Ada", "Grace", "nobody"):
        assert name not in written


# --- going read-only ---------------------------------------------------------


def commissioned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, wire: str | None, bench: str
) -> tuple[Desk, MetricsSink]:
    """A licensed station whose pilot is on, and the one file it appends to.

    The pilot settings are applied before `commission` builds the app, because
    `ServerContext.pilot_metrics` is a `cached_property`. Every bench in a test shares the
    telemetry path — one pilot, several desks — while `commission`'s `bench` keeps their audit
    logs apart.
    """
    monkeypatch.setattr(settings, "pilot_telemetry_enabled", True)
    monkeypatch.setattr(settings, "pilot_telemetry_salt", SecretStr(SALT_TEXT))
    monkeypatch.setattr(settings, "pilot_telemetry_path", tmp_path / "pilot.jsonl")
    desk = commission(tmp_path, monkeypatch, wire=wire, bench=bench)
    return desk, MetricsSink(settings.pilot_telemetry_path)


def test_going_read_only_is_counted_once_per_transition_and_a_valid_licence_counts_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`safe_mode_entered` counts transitions into read-only, not cycles spent there.

    The suppression is the whole point: `LicenceState._enter` ignores a repeat of the reason it
    is already holding, so a desk that re-read the same expired licence every perception cycle
    writes one line rather than one per cycle. A pilot number that grew with uptime would say
    a stable desk failed more often than a flapping one.
    """
    good, sink = commissioned(
        tmp_path,
        monkeypatch,
        wire=sign_licence(licence_for(), LICENCE_SECRET),
        bench="good",
    )
    # The paired positive: this desk is licensed, running, and writes nothing.
    assert good.licence is not None
    assert good.licence.safe_mode is None
    assert sink.read_all() == []

    lapsed, sink = commissioned(
        tmp_path,
        monkeypatch,
        wire=sign_licence(licence_for(expired=True), LICENCE_SECRET),
        bench="expired",
    )
    assert lapsed.licence is not None
    assert lapsed.licence.safe_mode is not None
    assert kinds(sink) == [PilotEventKind.safe_mode_entered]

    # The same reason again is not a transition; a different one is.
    lapsed.licence.revoke("the licence expired while the shift was running", 10.0)
    lapsed.licence.revoke("the licence expired while the shift was running", 11.0)
    assert len(sink.read_all()) == 2
    lapsed.licence.revoke("the vendor withdrew this station", 12.0)

    events = sink.read_all()
    assert [event.kind for event in events] == [PilotEventKind.safe_mode_entered] * 3
    # The station's own event: a licence lapses without anybody doing anything.
    assert [event.operator_pseudonym for event in events] == [UNATTRIBUTED] * 3
    assert [event.at_s for event in events][1:] == [10.0, 12.0]
    # Wall clock, because a licence expires at a moment a vendor wrote rather than at an uptime.
    assert events[0].at_s > 1_700_000_000.0
    assert summarise(events).safe_mode_entries == 3


def test_the_reason_a_licence_failed_never_reaches_the_pilot_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A safe-mode reason is free text naming a path, a licence id or a customer.

    `SafeModeSink` takes no reason, so this is structural rather than a filter — but the file
    is read as text anyway, because "the sink cannot carry it" is only true while no method
    grows an argument.
    """
    # No wire written, so the reason is the unreadable path itself.
    blind, sink = commissioned(tmp_path, monkeypatch, wire=None, bench="unreadable")
    assert blind.licence is not None
    safe_mode = blind.licence.safe_mode
    assert safe_mode is not None
    assert str(settings.licence_path) in safe_mode.reason

    assert kinds(sink) == [PilotEventKind.safe_mode_entered]
    written = settings.pilot_telemetry_path.read_text(encoding="utf-8")
    assert str(settings.licence_path) not in written
    assert "licence" not in written
    for fragment in ("A Factory", "lic-6a", "could not be read"):
        assert fragment not in written


# --- dwell and the phrase table -----------------------------------------------
#
# The four kinds Stage 6A declared and nothing emitted. Each pair is counted apart
# rather than derived from the other, because the number spec §13.1 asks for is a
# *ratio*: a desk whose rings charged four hundred times and fired twice, and a desk
# that answered every phrase locally, are the two answers these pairs exist to give.


def test_a_charge_that_fired_and_a_charge_that_was_lost_are_counted_apart(
    tmp_path: Path,
) -> None:
    """Driven through the real `PlanarInteractionController`, not a hand-made state.

    `DwellPhase.activated` is true for exactly one update, so an emitter that read the
    states one cycle late would see `cooldown` and count nothing — which is why this
    goes through `_rest` at 60 Hz rather than constructing the two phases directly.
    """
    from core.events.bus import EventBus
    from core.interaction.dwell import DwellPhase
    from core.interaction.planar import PlanarInteractionController
    from tests.test_phase3_projection import _calibration, _folder, _rest

    sink, pilot = pilot_at(tmp_path)
    metrics = DwellMetrics()

    # A charge in flight: rested for 100 ms of a 400 ms dwell.
    controller = PlanarInteractionController(EventBus(), dwell_ms=400.0)
    _rest(controller, 100.0, [_folder()])
    assert controller.dwell_state("hand-1").phase is DwellPhase.charging
    metrics.observe(controller.dwell_states(), sink=pilot, at_s=1.0)
    # Nothing has resolved yet, so nothing is counted and nothing is written.
    assert (metrics.activated, metrics.abandoned) == (0, 0)
    assert kinds(sink) == []
    assert set(metrics.charging) == {"hand-1"}

    # The hand withdraws before the ring fills: the charge is gone, and that is the
    # number that says the dwell duration is wrong.
    controller.update([], _calibration(), (1000, 1000), [_folder()], t_ms=200.0)
    metrics.observe(controller.dwell_states(), sink=pilot, at_s=2.0)
    assert (metrics.activated, metrics.abandoned) == (0, 1)
    assert kinds(sink) == [PilotEventKind.dwell_abandoned]
    lost = sink.read_all()[0]
    assert lost.at_s == 2.0
    # A measured fraction of the wait, bounded both sides: 100 ms of 400 ms, and an
    # unmeasured progress would be 0.0.
    assert 0.15 < float(lost.detail["progress"]) < 0.45
    # No id, no title, no milliseconds — the whole line is the fact and the fraction.
    assert set(lost.detail) == {"progress"}
    assert lost.duration_ms is None
    assert lost.operator_pseudonym == UNATTRIBUTED
    assert metrics.charging == {}

    # And the other half: a ring that fills is an activation, counted once. One frame per
    # `observe`, the way `perception_cycle` reads it, because `activated` is true for
    # exactly one update and a reader that batched frames would miss it.
    fired = PlanarInteractionController(EventBus(), dwell_ms=200.0)
    step_ms = 1000.0 / 60.0
    t_ms = 0.0
    while fired.dwell_state("hand-1").phase is not DwellPhase.activated:
        assert t_ms < 400.0, "the ring never filled"
        _rest(fired, t_ms, [_folder()], start_ms=t_ms)
        metrics.observe(fired.dwell_states(), sink=pilot, at_s=3.0 + t_ms / 1000.0)
        t_ms += step_ms
    assert (metrics.activated, metrics.abandoned) == (1, 1)
    assert kinds(sink) == [PilotEventKind.dwell_abandoned, PilotEventKind.dwell_activated]
    assert metrics.charging == {}
    # The activation popped the charge, so the `cooldown` frame that follows it — a hand
    # still resting on an element it has already fired — is not a second abandonment.
    _rest(fired, t_ms, [_folder()], start_ms=t_ms)
    assert fired.dwell_state("hand-1").phase is DwellPhase.cooldown
    metrics.observe(fired.dwell_states(), sink=pilot, at_s=6.0)
    assert (metrics.activated, metrics.abandoned) == (1, 1)
    assert len(kinds(sink)) == 2

    # The third way a charge is lost, and the one a withdrawn hand cannot show: the hand
    # is still on the desk and the element under it is gone, so `dwell_states` still
    # carries `hand-1` and its phase has fallen to idle.
    drifting = PlanarInteractionController(EventBus(), dwell_ms=400.0)
    _rest(drifting, 100.0, [_folder()])
    metrics.observe(drifting.dwell_states(), sink=pilot, at_s=7.0)
    assert set(metrics.charging) == {"hand-1"}
    _rest(drifting, 116.0, [], start_ms=116.0)
    assert set(drifting.dwell_states()) == {"hand-1"}
    assert drifting.dwell_state("hand-1").phase is DwellPhase.idle
    metrics.observe(drifting.dwell_states(), sink=pilot, at_s=8.0)
    assert (metrics.activated, metrics.abandoned) == (1, 2)
    assert kinds(sink)[-1] is PilotEventKind.dwell_abandoned
    assert 0.15 < float(sink.read_all()[-1].detail["progress"]) < 0.45


async def test_the_perception_loop_is_where_a_lost_charge_is_noticed() -> None:
    """The wiring, through the real `perception_cycle` on a desk with no telemetry.

    Counted whether or not a sink is configured, which is the point: every desk in this
    repository has telemetry off, so an emitter asserted only through a `MetricsSink`
    would be an emitter asserted on no desk at all.
    """
    from apps.spatial_server.perception import perception_cycle
    from core.interaction.dwell import DwellPhase
    from tests.test_phase3_projection import _calibration, _folder, _rest
    from tests.test_stage0_pipeline import FakeCamera, context_with_camera

    context = context_with_camera(FakeCamera())
    context.latest_planar_calibration = _calibration()
    _rest(context.planar_interaction, 100.0, [_folder()])
    assert context.planar_interaction.dwell_state("hand-1").phase is DwellPhase.charging
    # The cycle before this one, which is where the memory an abandonment needs comes
    # from: a charge in flight on `hand-1`, a quarter of the way through its wait.
    context.dwell_metrics.charging["hand-1"] = ("folder", 0.25)
    assert (context.dwell_metrics.activated, context.dwell_metrics.abandoned) == (0, 0)

    # This desk's camera sees no hand, so the cycle's own controller update loses the
    # charge — and the loop is the only thing that could notice.
    await perception_cycle(context)

    assert context.dwell_metrics.abandoned == 1
    assert context.dwell_metrics.activated == 0
    assert context.dwell_metrics.charging == {}
    # And a second cycle counts nothing further: an abandonment is a transition, not a
    # state, so a desk left alone does not accumulate one per frame.
    await perception_cycle(context)
    assert context.dwell_metrics.abandoned == 1
    # Telemetry is off on this desk, so nothing was written anywhere.
    assert pilot_sink(context) is None


def test_the_phrase_table_answering_and_failing_are_counted_once_each(
    tmp_path: Path,
) -> None:
    """One count per lookup, at the one place the table is consulted."""
    from core.do.untrusted import UntrustedSource, UntrustedText
    from core.listen.models import Utterance
    from core.listen.router import FastPathRouter, RouteOutcome
    from tests.test_stage4_router import FakeControl, FakeStatus
    from tests.test_stage4_sop_skills import Desk

    sink, pilot = pilot_at(tmp_path)
    desk = Desk(tmp_path)
    router = FastPathRouter(desk.gateway, FakeStatus(), FakeControl(), sink=pilot)

    def said(text: str, at_s: float) -> RouteOutcome:
        utterance = Utterance(
            text=UntrustedText(value=text, source=UntrustedSource.user_speech),
            confidence=1.0,
            started_at_s=at_s,
            ended_at_s=at_s,
            engine="test",
        )
        return router.route(utterance, desk.wire, at_s).outcome

    assert said("which step am i on", 1.0) is RouteOutcome.fast_path
    assert said("tell me about the fixture in your own words", 2.0) is RouteOutcome.needs_model
    assert kinds(sink) == [PilotEventKind.fast_phrase_hit, PilotEventKind.fast_phrase_missed]
    assert [event.at_s for event in sink.read_all()] == [1.0, 2.0]
    # Nothing about what was said reaches the file: the detail is empty on both.
    assert [event.detail for event in sink.read_all()] == [{}, {}]

    # A phrase the desk recognised and *refused* is still a hit — the table answered
    # without a model, and whether it was allowed is the audit log's question.
    assert said("which step am i on", 3.0) is RouteOutcome.fast_path
    unarmed = Utterance(
        text=UntrustedText(value="which step am i on", source=UntrustedSource.user_speech),
        confidence=1.0,
        started_at_s=4.0,
        ended_at_s=4.0,
        engine="test",
    )
    assert router.route(unarmed, None, 4.0).outcome is RouteOutcome.unarmed
    assert kinds(sink).count(PilotEventKind.fast_phrase_hit) == 3
    assert kinds(sink).count(PilotEventKind.fast_phrase_missed) == 1


def test_a_held_phrase_and_a_model_turn_are_each_counted_exactly_once(
    tmp_path: Path,
) -> None:
    """`RepairPolicy` decides two kinds of turn without ever reaching `route`.

    Both must be counted, and a phrase that *does* reach the router must not be counted
    twice — which is the half an implementation that simply counted in both places would
    fail.
    """
    from core.listen.notice import DegradedMode, SceneStorePresenter
    from core.listen.repair import HeldAction, RepairPolicy
    from core.listen.router import FastPathRouter, RouteResult
    from core.surface.store import SceneStore
    from tests.test_stage4_router import FakeControl, FakeStatus
    from tests.test_stage4_sop_skills import Desk

    sink, pilot = pilot_at(tmp_path)
    desk = Desk(tmp_path)
    router = FastPathRouter(desk.gateway, FakeStatus(), FakeControl(), sink=pilot)
    # No agent, deliberately: what a missed phrase *costs* is the model call, and this desk
    # cannot make one — so the turn degrades and is still counted as a miss, which is the
    # number a pilot needs. This module also deliberately borrows no fake model from the
    # voice suite: those fixtures live in a module the industrial build prunes, and naming
    # one here would take this file and five others out of that artefact's suite with it.
    policy = RepairPolicy(
        desk.gateway,
        router,
        None,
        presenter=SceneStorePresenter(SceneStore()),
        hold_s=4.0,
    )

    async def turn(text: str, at_s: float) -> object:
        return await policy.run_turn(text, desk.wire, at_s, session_id=desk.session.id)

    # A mutating phrase, held for its window: the table answered, so no model was needed.
    held = asyncio.run(turn("next step", 1.0))
    assert isinstance(held, HeldAction)
    assert kinds(sink) == [PilotEventKind.fast_phrase_hit]
    # Running the held action is not a second turn.
    assert policy.settle(desk.wire, 10.0) is not None
    assert kinds(sink) == [PilotEventKind.fast_phrase_hit]

    # A non-mutating phrase goes through `route`, which counts it there — once.
    spoken = asyncio.run(turn("which step am i on", 11.0))
    assert isinstance(spoken, RouteResult)
    assert kinds(sink).count(PilotEventKind.fast_phrase_hit) == 2

    # And an utterance the table could not answer left the table behind: on this desk that
    # is a degradation rather than an answer, and either way it is a miss.
    handed_on = asyncio.run(turn("tell me about the fixture in your own words", 12.0))
    assert isinstance(handed_on, DegradedMode)
    assert kinds(sink) == [
        PilotEventKind.fast_phrase_hit,
        PilotEventKind.fast_phrase_hit,
        PilotEventKind.fast_phrase_missed,
    ]
    # A repair phrase never reaches the table at all, so it is counted as neither: the
    # ratio this pair reports is therefore conservative — it under-states how often the
    # desk answered on its own rather than over-stating it.
    assert asyncio.run(turn("scratch that", 13.0)) is not None
    assert len(kinds(sink)) == 3
