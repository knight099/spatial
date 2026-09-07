"""Stage 6A Task 6: the commissioning smoke suite, run on the station itself.

This is the suite a commissioning engineer runs in the factory, on the built artefact, with the
real camera, the real projector and a real unit on the bench. Every number it measures becomes a
line in the pilot report's baseline, so every test **prints** what it measured rather than only
passing — a green tick tells the engineer nothing about whether this fanless mini PC under a
bench is as quick as the laptop CI ran on.

**It is deselected by default and it never skips.** `pyproject.toml` carries
`addopts = "-m 'not smoke'"`, so the repository suite does not collect it; on the station the
engineer runs it explicitly:

    python3 -m pytest -q -s -m smoke

`-s` matters: without it pytest swallows the measurements. Nothing here degrades when the
hardware is absent — a missing camera, an unset credential or a simulated server is a *failure*
with a message naming what to fix, because a smoke suite that passed on a desk with no projector
would certify a station that cannot work.

What the engineer sets up first, and what each is for:

| Environment variable | Why |
|---|---|
| `SPATIAL_SMOKE_BASE_URL` | the station's own server, already serving the kiosk surface (default `http://127.0.0.1:8000`) |
| `SPATIAL_SMOKE_PRINCIPAL`, `SPATIAL_SMOKE_SECRET` | a commissioned operator; the gateway is a `503` until the station is provisioned |
| `SPATIAL_SMOKE_PROCEDURE` | the pilot procedure's JSON, to read its tightest tolerance |
| `SPATIAL_SMOKE_UNIT_SERIAL` | the serial on the unit that is on the bench |
| `SPATIAL_SMOKE_WINDOW_S` | how long each scripted operator step waits (default 180 s) |

Three tests need a person at the desk: the dwell run, the clutter regression and the deliberate
wrong action. They print an instruction, wait a bounded window, and fail if what they asked for
did not happen — which is also what makes them able to fail. Reading a count of zero as "no
false positives" is the exact mistake `docs/STATUS.md` records.

This file has never been run: this repository has no projector, no bench and no provisioned
principal. That is stated in the Stage 6A plan rather than hidden behind a skip.
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest
from websockets.sync.client import connect

from core.config import settings
from core.desk_sense.models import CalibrationAccuracy, ScaleSource
from core.editions import Edition, current_edition
from core.guidance.loader import load_procedure
from core.verify.models import Outcome
from core.verify.record import ProductionRecord, verify_seal

pytestmark = pytest.mark.smoke

#: The §3.4 stages the station has to meet on its own hardware, and the shape of the answer.
LATENCY_ROUTE = "/api/diagnostics/latency"

#: How long a first surface snapshot may take. The kiosk is already connected, so this measures
#: a second connection: a handshake and a full scene, not a page load.
SURFACE_BUDGET_S = 1.0

#: Desk calibration on real hardware. Twenty seconds is the plan's number; a station that needs
#: longer is one an operator will interrupt.
CALIBRATION_BUDGET_S = 20.0

#: The scripted dwell run. Thirty-five attempts, thirty of which must activate: the rate this
#: establishes is the one Stage 1 chose dwell over pinch for.
DWELL_ATTEMPTS = 35
DWELL_REQUIRED = 30


def _env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    assert value, (
        f"{name} is not set. The smoke suite runs on a commissioned station; see this module's "
        "docstring for the five variables it needs."
    )
    return value


def _window_s() -> float:
    return float(os.environ.get("SPATIAL_SMOKE_WINDOW_S", "180"))


def report(label: str, value: object) -> None:
    """Print one measured number. These lines *are* the pilot report's baseline."""
    print(f"SMOKE {label} = {value}", flush=True)


def instruct(text: str) -> None:
    print(f"SMOKE OPERATOR: {text}", flush=True)


@pytest.fixture(scope="module")
def station() -> Iterator[httpx.Client]:
    """The station's own server, asserted to be a station and not a simulation."""
    base_url = os.environ.get("SPATIAL_SMOKE_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    with httpx.Client(base_url=base_url, timeout=30.0) as client:
        try:
            health = client.get("/api/health")
        except httpx.HTTPError as error:
            pytest.fail(
                f"nothing answered at {base_url}: {error}. Boot the appliance "
                "(packaging/appliance-boot.sh) and let the kiosk surface connect first; see "
                "docs/commissioning.md. This suite does not simulate a station."
            )
        assert health.status_code == 200, f"{base_url} did not answer: {health.text}"
        body = health.json()
        assert body["status"] == "ok", body
        assert body["simulation"] is False, (
            "this server is in simulation. A smoke suite against a simulated desk certifies "
            "nothing about the bench it is standing on."
        )
        # A camera and a projector, named. An empty list here is the whole failure.
        assert len(body["sensors"]) >= 1, body
        assert len(body["projectors"]) >= 1, body
        report("sensors", body["sensors"])
        report("projectors", body["projectors"])
        yield client


@pytest.fixture(scope="module")
def token(station: httpx.Client) -> str:
    """A signed-in operator's action token. The gateway is a `503` until commissioning."""
    login = station.post(
        "/api/do/login",
        json={"principal_id": _env("SPATIAL_SMOKE_PRINCIPAL"), "secret": _env("SPATIAL_SMOKE_SECRET")},
    )
    assert login.status_code == 200, f"sign-in failed: {login.status_code} {login.text}"
    session_id = login.json()["session_id"]
    station.headers["Authorization"] = f"Bearer {session_id}"
    issued = station.post("/api/do/token")
    assert issued.status_code == 200, issued.text
    body = issued.json()
    assert len(body["capabilities"]) >= 1, body
    report("capabilities", body["capabilities"])
    wire: str = body["token"]
    return wire


def execute(
    station: httpx.Client, token: str, skill: str, arguments: Mapping[str, object] | None = None
) -> dict[str, Any]:
    """One skill through the gateway, confirming first when the tier asks for one."""
    payload: dict[str, object] = {"token": token, "skill": skill, "arguments": dict(arguments or {})}
    tiers = {item["name"]: item["tier"] for item in station.get("/api/do/skills").json()["skills"]}
    assert skill in tiers, f"{skill} is not registered on this station: {sorted(tiers)}"
    if tiers[skill] == "consequential":
        confirmed = station.post("/api/do/confirm", json={"skill": skill, "arguments": payload["arguments"]})
        assert confirmed.status_code == 200, confirmed.text
        payload["confirmation_id"] = confirmed.json()["confirmation_id"]
    response = station.post("/api/do/execute", json=payload)
    assert response.status_code == 200, f"{skill}: {response.status_code} {response.text}"
    body: dict[str, Any] = response.json()
    return body


def accuracy_of(station: httpx.Client) -> CalibrationAccuracy:
    state = station.get("/api/desk/state")
    assert state.status_code == 200, f"the desk is not calibrated: {state.text}"
    return CalibrationAccuracy.model_validate(state.json()["accuracy"])


def test_health_and_edition(station: httpx.Client) -> None:
    """The artefact says what it is, and a development checkout could not have said it."""
    edition = current_edition()
    report("edition", edition.value)
    assert edition is Edition.industrial, edition
    assert station.get("/api/health").json()["status"] == "ok"


def test_surface_connects_and_renders_within_a_second(station: httpx.Client) -> None:
    """A handshake and a full scene, measured. The projector is the only display there is."""
    url = str(station.base_url).replace("http://", "ws://").replace("https://", "wss://")
    started = time.monotonic()
    with connect(f"{url}/ws/surface", open_timeout=SURFACE_BUDGET_S) as socket:
        first = json.loads(socket.recv(timeout=SURFACE_BUDGET_S))
    elapsed_s = time.monotonic() - started
    report("surface_first_snapshot_s", round(elapsed_s, 4))
    assert first["type"] == "snapshot", first
    # Bounded both ways: a zero would mean the clock, not the socket, was measured.
    assert 0.0 < elapsed_s < SURFACE_BUDGET_S, elapsed_s
    assert int(first["version"]) >= 0, first


def test_latency_budgets_pass_on_this_hardware(station: httpx.Client) -> None:
    """The §3.4 table on the station. An unmeasured budget is a failure, not a pass."""
    body = station.get(LATENCY_ROUTE).json()
    budgets = body["budgets"]
    assert len(budgets) >= 7, budgets
    for budget in budgets:
        report(f"latency.{budget['stage']}_ms", budget["measured_ms"])
        assert budget["samples"] > 0, f"{budget['stage']} was never measured: {budget}"
        measured = budget["measured_ms"]
        assert measured is not None, budget
        assert 0.0 < float(measured) <= float(budget["limit_ms"]), budget
        assert budget["ok"] is True, budget
    assert body["ok"] is True, body


def test_calibration_completes_and_reports_accuracy(station: httpx.Client) -> None:
    """Real projector, real camera, and the accuracy every tolerance is judged against."""
    started = time.monotonic()
    response = station.post("/api/desk/calibrate", timeout=CALIBRATION_BUDGET_S + 10.0)
    elapsed_s = time.monotonic() - started
    assert response.status_code == 200, f"calibration failed: {response.status_code} {response.text}"
    body = response.json()
    accuracy = CalibrationAccuracy.model_validate(body["accuracy"])
    report("calibration_s", round(elapsed_s, 3))
    report("calibration_rms_mm", accuracy.rms_mm)
    report("calibration_p95_mm", accuracy.p95_mm)
    report("calibration_inliers", f"{accuracy.inlier_count}/{accuracy.sample_count}")
    report("calibration_observations", body["observation_count"])

    assert 0.0 < elapsed_s < CALIBRATION_BUDGET_S, elapsed_s
    # A p95 of exactly zero is a fit that measured nothing, not a perfect projector.
    assert 0.0 < accuracy.p95_mm < 20.0, accuracy
    assert 0.0 < accuracy.rms_mm <= accuracy.p95_mm, accuracy
    assert accuracy.sample_count >= 8, accuracy
    assert accuracy.inlier_count > accuracy.sample_count / 2, accuracy
    assert body["rejected_count"] < accuracy.sample_count, body


def test_scale_source_is_not_assumed(station: httpx.Client) -> None:
    """Nobody pilots against a guessed desk size: a millimetre has to come from somewhere."""
    state = station.get("/api/desk/state")
    assert state.status_code == 200, state.text
    source = ScaleSource(state.json()["scale_source"])
    report("scale_source", source.value)
    assert source is not ScaleSource.assumed, (
        "this desk's size was assumed, so every millimetre it reports is a guess. Measure the "
        "desk (POST /api/desk/scale) or show it a ChArUco board before piloting."
    )
    assert source in (ScaleSource.charuco, ScaleSource.spoken_measurement), source
    report("calibration_id", state.json()["calibration_id"])


def test_tightest_pilot_tolerance_is_resolvable(station: httpx.Client) -> None:
    """The station has to be able to judge the tightest thing the pilot procedure asks for."""
    procedure = load_procedure(json.loads(Path(_env("SPATIAL_SMOKE_PROCEDURE")).read_text("utf-8")))
    tolerances = [
        step.expected_observation.tolerance_mm
        for step in procedure.steps
        if step.expected_observation.tolerance_mm is not None
    ]
    assert tolerances, (
        f"{procedure.id} authors no tolerance at all, so this test cannot establish that the "
        "station can meet one. A measurement step without a tolerance is unjudgeable."
    )
    tightest = min(tolerances)
    accuracy = accuracy_of(station)
    report("tightest_tolerance_mm", tightest)
    report("accuracy_p95_mm", accuracy.p95_mm)
    assert accuracy.is_sufficient_for(tightest), (
        f"the desk's p95 is {accuracy.p95_mm} mm, which cannot substantiate a {tightest} mm "
        "tolerance. Recalibrate, or the pilot's tightest step is UNCERTAIN by construction."
    )
    # Paired negative over the same accuracy: it is not sufficient for everything, so the
    # assertion above is a comparison rather than a method that always agrees.
    assert not accuracy.is_sufficient_for(accuracy.p95_mm / 4.0), accuracy


def test_dwell_activates_thirty_times_out_of_thirty_five(station: httpx.Client) -> None:
    """The number Stage 1 chose dwell for. Counted from the desk's own events."""
    url = str(station.base_url).replace("http://", "ws://").replace("https://", "wss://")
    instruct(
        f"dwell on any projected control {DWELL_ATTEMPTS} times, pausing between attempts. "
        f"At least {DWELL_REQUIRED} must activate."
    )
    activations = 0
    deadline = time.monotonic() + _window_s()
    with connect(f"{url}/ws/events", open_timeout=5.0) as socket:
        while activations < DWELL_ATTEMPTS and time.monotonic() < deadline:
            try:
                event = json.loads(socket.recv(timeout=max(1.0, deadline - time.monotonic())))
            except TimeoutError:
                break
            if event["type"] == "pointer.click":
                activations += 1
                report("dwell_activations", activations)
    report("dwell_activation_rate", round(activations / DWELL_ATTEMPTS, 3))
    # Bounded both ways: fewer than thirty is the failure the plan names, and more than
    # thirty-five means the run was not the scripted one, so the rate means nothing.
    assert DWELL_REQUIRED <= activations <= DWELL_ATTEMPTS, activations


def test_clutter_does_not_include_the_projected_ui(station: httpx.Client) -> None:
    """The §4.4 regression, on the hardware most likely to disagree with simulation."""
    guidance = station.get("/api/guidance/state").json()
    assert guidance["loaded"] is True, (
        "load the pilot procedure before this test: with nothing projected there is no "
        "projected UI to mistake for clutter, and the test would pass by measuring nothing."
    )
    instruct("clear the desk completely, leaving the projected instructions showing.")
    time.sleep(min(20.0, _window_s()))

    clear = station.get("/api/desk/state").json()
    regions = clear["regions"]
    assert len(regions) >= 1, clear
    occupied = [region["id"] for region in regions if region["occupancy"] == "occupied"]
    report("occupied_regions_under_projection", occupied)
    report("observation_skips", clear["observation_skips"])
    assert occupied == [], (
        f"{occupied} read as occupied on a clear desk. The camera is differencing our own "
        "projected light: see core/desk_sense/normalize.py."
    )
    # At least one region is positively `free`, not merely not-occupied: an all-`unknown`
    # desk would satisfy the assertion above while seeing nothing at all.
    assert any(region["occupancy"] == "free" for region in regions), regions
    assert max(float(region["legibility"]) for region in regions) > 0.0, regions

    instruct("now place one real part anywhere on the desk.")
    deadline = time.monotonic() + _window_s()
    while time.monotonic() < deadline:
        regions = station.get("/api/desk/state").json()["regions"]
        if any(region["occupancy"] == "occupied" for region in regions):
            break
        time.sleep(1.0)
    seen = [region["id"] for region in regions if region["occupancy"] == "occupied"]
    report("occupied_regions_with_a_part", seen)
    # The paired positive, and the whole reason the empty answer above means anything: this
    # camera can see a part on this desk under this projector.
    assert seen != [], "a real part on the desk changed nothing, so the desk is not seeing."


def test_a_deliberately_wrong_action_produces_a_fail_with_evidence(
    station: httpx.Client, token: str
) -> None:
    """A `FAIL` a person can be shown. A verdict with no crop cannot be argued with."""
    serial = _env("SPATIAL_SMOKE_UNIT_SERIAL")
    started = execute(station, token, "verify.start_unit", {"unit_serial": serial})
    assert started["ok"] is True, started
    instruct("place the WRONG part for the step the desk is showing, then step back.")
    time.sleep(min(30.0, _window_s()))

    result = execute(station, token, "verify.check")
    assert result["ok"] is True, result
    data = result["data"]
    report("wrong_action_outcome", data["outcome"])
    report("wrong_action_reason", data["reason"])
    report("wrong_action_evidence", data["evidence_hash"])
    assert data["outcome"] == Outcome.FAIL.value, (
        f"a deliberately wrong part was judged {data['outcome']}. An UNCERTAIN here means the "
        "station cannot substantiate a FAIL, which is the pilot's whole premise."
    )
    assert data["reason"] is None, data  # only an UNCERTAIN carries one
    assert isinstance(data["evidence_hash"], str) and len(data["evidence_hash"]) == 64, data
    crop = station.get(f"/api/guidance/content/{data['evidence_hash']}")
    report("wrong_action_evidence_bytes", len(crop.content))
    assert crop.status_code == 200, crop.status_code
    assert len(crop.content) > 1000, len(crop.content)


def test_no_provider_or_shell_module_is_importable() -> None:
    """Spec §11 on the artefact: the code is not there, so nothing can enable it."""
    for absent in (
        "providers.vision.gemini",
        "providers.language.gemini",
        "providers.vision.understanding_gemini",
        "providers.vision.understanding_remote",
        "core.do.brokers.process",
    ):
        assert importlib.util.find_spec(absent) is None, f"{absent} is importable on this station"
        report(f"absent.{absent}", "not importable")
    # The paired positive: the desk's own vision and file modules are importable, so the
    # five absences above are removals rather than a broken import path.
    for present in ("providers.vision.qr", "core.do.brokers.files", "core.verify.service"):
        assert importlib.util.find_spec(present) is not None, present


def test_unit_seals_and_the_record_verifies(station: httpx.Client, token: str) -> None:
    """The artefact a pilot ships with the unit, and its signature, checked here."""
    serial = _env("SPATIAL_SMOKE_UNIT_SERIAL")
    state = station.get("/api/verify/state").json()
    assert state["recording"] is True, state
    assert state["unit_serial"] == serial, state
    report("record_entries", state["entries"])
    report("record_overall", state["overall"])
    report("record_machine_pass", state["machine_pass"])
    report("record_operator_resolved", state["operator_resolved"])
    assert state["can_seal"] is True, f"this unit cannot be sealed yet: {state['seal_blocked_by']}"

    sealed = execute(station, token, "verify.seal")
    assert sealed["ok"] is True, sealed

    stored = station.get(f"/api/verify/record/{serial}")
    assert stored.status_code == 200, stored.text
    records = stored.json()["records"]
    record = ProductionRecord.model_validate(records[-1])
    report("sealed_record_id", record.id)
    report("sealed_entries", len(record.entries))
    assert record.sealed is not None, record
    assert len(record.entries) >= 1, record

    secret = settings.verify_seal_secret
    assert secret is not None, (
        "this station has no verify_seal_secret, so the record it just sealed cannot be "
        "checked here. A signature nobody can verify evidences nothing."
    )
    assert verify_seal(record, secret.get_secret_value().encode("utf-8")) is True, record
    # The paired negative: the same check with the wrong key says False rather than raising,
    # so the True above is a verification and not a function that always agrees.
    assert verify_seal(record, b"not-this-station's-key") is False, record
    assert record.summary().overall is not Outcome.UNCERTAIN, record.summary()
