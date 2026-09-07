"""Stage 12 Task 6: noticing on the slow loop, bounded outstanding offers, and one read.

Three traps, and the first is the one every disabled feature sets.

**Zero is the default.** Every counter on `ProactiveRuntime` starts at zero and its budget starts
at `None`, so a desk nobody wired reads exactly like one that correctly stayed quiet. Every "it
said nothing" assertion below is therefore paired with the identical cycles on a desk with proactive
assistance *on* and something real to notice, and both counts are exact rather than bounded from one
side.

**A quiet desk has to say which kind of quiet it is.** An absence of suggestions is equally
consistent with a working interruption budget and with an observer that never fired. So the
suppression counts are asserted by value against a desk that permitted exactly one suggestion and
refused exactly two, and the paired positive is a second desk, identically observed, whose budget
allows everything and which therefore reports no silence at all.

**An offer holds no handle.** The route is where that claim would quietly stop being true, because a
payload is the one place a handle could be added without touching `models.py`. So the offer block's
key set is asserted *exactly*, and the body is searched for the handle prefixes the brokers mint.
"""

from __future__ import annotations

import ast
import asyncio
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import SecretStr

from apps.spatial_server.app import create_app
from apps.spatial_server.context import ServerContext
from apps.spatial_server.do_runtime import DoRuntime
from apps.spatial_server.proactive_runtime import (
    CROWDED_OUT,
    DISABLED,
    MAX_OUTSTANDING,
    NO_DESK_STATE,
    NO_GATEWAY,
    OUTSTANDING_TTL_S,
    refresh_proactive,
)
from apps.spatial_server.proactive_views import (
    link_views,
    part_views,
    procedure_view,
    verdict_views,
)
from apps.spatial_server.verify_runtime import judged_steps, step_signed_off
from core.config import settings
from core.desk_sense.models import (
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.do.credentials import write_credential
from core.do.identity import Role
from core.fusion.store import LinkStore
from core.guidance.controller import GuidanceController
from core.guidance.loader import procedure_digest
from core.guidance.markers import UnlocalisedReason
from core.guidance.models import ExpectedObservation, Procedure, ProcedureStep
from core.proactive.budget import SuppressionReason
from core.proactive.models import BASIS_DETAIL_PATTERN, SuggestionBasis
from core.proactive.present import NAMESPACE, SPOKEN_BY_BASIS, UnpointableReason
from core.surface.scene import RectMM
from core.telemetry.pilot import UNATTRIBUTED, MetricsSink, PilotEvent, PilotEventKind
from core.verify.models import Outcome
from core.verify.persistence import ProductionRecordStore
from core.verify.service import VerificationService
from core.world.models import WorldObject
from core.world.timeline import EventKind, TimelineEvent
from tests.test_stage5_5_base import (
    NOW_S,
    PART,
    PLAIN_PART,
    REGION,
    detection,
)
from tests.test_stage5_5_base import context as verification_context
from tests.test_stage5_controller import FakeHost, session
from tests.test_stage11_store import a_link

REPO = Path(__file__).resolve().parent.parent
SERVER = REPO / "apps" / "spatial_server"

SECRET = "correct horse battery staple"
CHEAP = 12
GATEWAY_SECRET = "sixteen bytes at least, honestly"

#: The cell Desk Sense says is covered, and the panel skill an `occupancy_change` would offer.
COVERED_CELL = "cell-3-2"
MOVE_PANEL = "surface.move_panel"

#: Three things that left the desk and did not come back. Three, so a budget that permits one has
#: two to refuse and the suppression count is a number rather than a boolean.
LOST = ("bolt-1", "bolt-2", "bracket-9")


@dataclass
class DeskSenseStandIn:
    """The one attribute `proactive_runtime._desk_state` reads.

    A stand-in rather than a `DeskSenseService`, because building one opens the camera to learn its
    resolution — which is the thing `_desk_state` reads through `context.__dict__` to avoid. What is
    under test is what the runtime does with a state, not how the state was measured.
    """

    state: DeskSenseState | None


def desk_state(*, occupied: bool) -> DeskSenseState:
    """One cell the camera can see, covered or clear, and one it cannot see at all.

    The `unknown` cell is the near-miss carried all the way out here: "we cannot see there" is an
    observation about the camera, and a runtime that folded it into `occupied` would interrupt
    somebody about a patch of desk nobody has looked at.
    """
    return DeskSenseState(
        desk_id="desk-1",
        calibration_id="cal-1",
        accuracy=CalibrationAccuracy(rms_mm=1.0, p95_mm=2.0, inlier_count=30, sample_count=35),
        scale_source=ScaleSource.charuco,
        regions=(
            SurfaceRegion(
                id=COVERED_CELL,
                bounds_m=(0.30, 0.20, 0.05, 0.05),
                occupancy=Occupancy.occupied if occupied else Occupancy.free,
                legibility=0.8,
            ),
            SurfaceRegion(
                id="cell-0-0",
                bounds_m=(0.0, 0.0, 0.05, 0.05),
                occupancy=Occupancy.unknown,
                legibility=0.0,
            ),
        ),
    )


def wired(
    *,
    enabled: bool,
    monkeypatch: pytest.MonkeyPatch,
    max_per_minute: int = 2,
    min_gap_s: float = 20.0,
    lost: tuple[str, ...] = LOST,
    at_s: float = 0.0,
    cells: DeskSenseState | None = None,
) -> ServerContext:
    """A desk with proactive assistance configured and something real to notice."""
    monkeypatch.setattr(settings, "proactive_enabled", enabled)
    monkeypatch.setattr(settings, "proactive_max_per_minute", max_per_minute)
    monkeypatch.setattr(settings, "proactive_min_gap_s", min_gap_s)
    context = ServerContext.create()
    for object_id in lost:
        context.world.timeline.append(
            TimelineEvent(kind=EventKind.object_lost, at_s=at_s, object_id=object_id)
        )
    if cells is not None:
        context.__dict__["desk_sense"] = DeskSenseStandIn(state=cells)
    return context


async def cycles(context: ServerContext, count: int, *, start_s: float = 0.0) -> None:
    for index in range(count):
        await refresh_proactive(context, now_s=start_s + float(index))


def proactive_ids(context: ServerContext) -> tuple[str, ...]:
    return tuple(
        element.id
        for element in context.scene_store.scene.elements
        if element.id.startswith(NAMESPACE)
    )


def configure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Enough gateway for `/api/do/login` to answer, and for a skill to have a tier."""
    root = tmp_path / "do"
    monkeypatch.setattr(settings, "do_token_secret", SecretStr(GATEWAY_SECRET))
    monkeypatch.setattr(settings, "do_file_root", root / "files")
    monkeypatch.setattr(settings, "do_audit_path", root / "audit.jsonl")
    monkeypatch.setattr(settings, "do_credentials_path", root / "credentials.json")
    write_credential(
        settings.do_credentials_path,
        "ada",
        SECRET,
        Role.operator,
        display_name="Ada",
        iterations=CHEAP,
    )


@contextmanager
def desk_client(context: ServerContext) -> Iterator[tuple[TestClient, dict[str, str]]]:
    app = create_app(context)
    context.do = DoRuntime()
    with TestClient(app) as client:
        response = client.post("/api/do/login", json={"principal_id": "ada", "secret": SECRET})
        assert response.status_code == 200, response.text
        yield client, {"Authorization": f"Bearer {response.json()['session_id']}"}


# --- The loop ------------------------------------------------------------------------------


def test_nothing_proactive_is_in_the_fast_loop() -> None:
    """`loops.py` names nothing about noticing; `perception.py` calls it once, after fusion."""
    loop_names: set[str] = set()
    for node in ast.walk(ast.parse((SERVER / "loops.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.Name):
            loop_names.add(node.id)
        elif isinstance(node, ast.Attribute):
            loop_names.add(node.attr)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            loop_names.add(node.module)
            loop_names.update(alias.name for alias in node.names)
    for forbidden in (
        "refresh_proactive",
        "proactive_runtime",
        "ProactiveRuntime",
        "InterruptionBudget",
        "notice_lost_objects",
        "proactive",
    ):
        assert forbidden not in loop_names, forbidden
    # Paired positive over the same walk: the fast loop does call the cycle that owns noticing, so
    # a parse that found nothing at all could not satisfy the six assertions above.
    assert "perception_cycle" in loop_names
    assert "apps.spatial_server.perception" in loop_names

    perception = ast.parse((SERVER / "perception.py").read_text(encoding="utf-8"))
    called: list[tuple[str, int]] = [
        (node.func.id, node.lineno)
        for node in ast.walk(perception)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    lines = dict(called)
    # Once, not twice: two noticing passes a cycle would double every count on the route.
    assert [name for name, _ in called].count("refresh_proactive") == 1
    # After fusion, because a confirmed link is one of the six bases a suggestion may cite.
    assert lines["refresh_fusion"] < lines["refresh_proactive"]


# --- Off means off ---------------------------------------------------------------------------


def test_a_desk_with_it_off_says_nothing_over_many_cycles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Twenty cycles, three lost objects, and exactly nothing — against a desk that speaks."""
    off = wired(enabled=False, monkeypatch=monkeypatch, cells=desk_state(occupied=True))
    before = off.scene_store.version
    asyncio.run(cycles(off, 20))
    assert off.proactive.budget is None
    assert off.proactive.unavailable == DISABLED
    assert off.proactive.cycles == 0
    assert off.proactive.noticed == 0
    assert off.proactive.said == 0
    assert off.proactive.offered == 0
    assert off.proactive.outstanding == ()
    # Not one `proactive-` id, and not one version bump: the fast loop's `pointer` shares this
    # scene, so "wrote nothing" has to mean the store did not move at all.
    assert proactive_ids(off) == ()
    assert off.scene_store.version == before

    # The paired positive: identical cycles, identical desk, proactive assistance on. The budget
    # permits one suggestion per gap, so twenty cycles at one second apart say exactly one thing —
    # bounded and non-zero, which is what makes the zeros above measurements.
    on = wired(enabled=True, monkeypatch=monkeypatch, cells=desk_state(occupied=True))
    asyncio.run(cycles(on, 20))
    assert on.proactive.cycles == 20
    assert on.proactive.said == 1
    assert len(on.proactive.outstanding) == 1
    # Four things to notice every cycle — three lost objects and one covered cell — and the
    # `unknown` cell is never one of them.
    assert on.proactive.noticed == 80
    assert on.scene_store.version > before
    # A lost object is first in the noticing order and has no current rectangle by definition, so
    # the desk says the line and marks the absence rather than dropping the suggestion.
    said = proactive_ids(on)
    assert said == (f"{NAMESPACE}{on.proactive.outstanding[0].presentation.suggestion_id}-line",)
    assert on.proactive.outstanding[0].presentation.unpointable is UnpointableReason.no_rectangle
    assert on.proactive.occupancy_unavailable is None

    # And the same desk with nothing lost points at the covered cell: two elements, one of them a
    # ring. So the single element above is "there was nothing to point at" and not a presenter that
    # never draws a marker.
    pointing = wired(enabled=True, monkeypatch=monkeypatch, lost=(), cells=desk_state(occupied=True))
    asyncio.run(cycles(pointing, 1))
    marked = proactive_ids(pointing)
    assert len(marked) == 2, marked
    assert any(identifier.endswith("-marker") for identifier in marked)
    assert pointing.proactive.outstanding[0].presentation.unpointable is None

    # The `unknown` cell is never noticed: this desk sees one covered cell and one it cannot see,
    # and says exactly one thing about the one it can.
    assert pointing.proactive.noticed == 1

    # And a desk whose Desk Sense has never observed anything says so, rather than reporting a
    # clear desk it never looked at.
    blind = wired(enabled=True, monkeypatch=monkeypatch)
    asyncio.run(cycles(blind, 1))
    assert blind.proactive.occupancy_unavailable == NO_DESK_STATE
    # No gateway on this desk, so the one thing it said carries no offer — and says why.
    assert blind.proactive.said == 1
    assert blind.proactive.offered == 0
    assert blind.proactive.offers_unavailable == NO_GATEWAY


# --- The bounds ------------------------------------------------------------------------------


def test_outstanding_offers_are_bounded_and_expire(monkeypatch: pytest.MonkeyPatch) -> None:
    """The count bound and the age bound, separately, each by exact surviving count."""
    # A budget that refuses nothing, so the only thing bounding the list is the list's own bound.
    context = wired(
        enabled=True,
        monkeypatch=monkeypatch,
        max_per_minute=30,
        min_gap_s=0.0,
        lost=("part-1", "part-2", "part-3", "part-4", "part-5"),
    )
    asyncio.run(cycles(context, 1))
    budget = context.proactive.budget
    assert budget is not None
    # Five noticed, five permitted, three said: the two that did not fit are counted apart from a
    # suppression, because the budget said yes and the desk stayed quiet anyway.
    assert context.proactive.noticed == 5
    assert budget.permitted_total == 5
    assert budget.suppressed_total == 0
    assert len(context.proactive.outstanding) == MAX_OUTSTANDING == 3
    assert context.proactive.said == 3
    assert context.proactive.crowded_out == 2
    # One line each, and nothing outside the namespace: a lost object has no rectangle, so there
    # are three elements rather than six and every one of them was written here.
    assert len(proactive_ids(context)) == 3
    assert len(context.scene_store.scene.elements) == 3

    # The age bound, separately: one cycle past the TTL takes all three down and leaves the scene
    # empty. The lost events are older than `RECENT_S` by then, so nothing replaces them and the
    # surviving count is exact rather than "at most".
    asyncio.run(refresh_proactive(context, now_s=OUTSTANDING_TTL_S + 1.0))
    assert context.proactive.expired == 3
    assert context.proactive.outstanding == ()
    assert proactive_ids(context) == ()
    assert context.scene_store.scene.elements == ()

    # And the boundary is `<`, not `<=`: one cycle just inside the window keeps all three, so the
    # three removals above are the bound biting rather than any cycle clearing the desk.
    inside = wired(
        enabled=True,
        monkeypatch=monkeypatch,
        max_per_minute=30,
        min_gap_s=0.0,
        lost=("part-1", "part-2", "part-3"),
    )
    asyncio.run(cycles(inside, 1))
    assert len(inside.proactive.outstanding) == 3
    asyncio.run(refresh_proactive(inside, now_s=OUTSTANDING_TTL_S - 0.001))
    assert inside.proactive.expired == 0
    assert len(inside.proactive.outstanding) == 3


# --- The read --------------------------------------------------------------------------------


def test_the_route_is_a_read() -> None:
    """One `/api/proactive/*` path, `GET` only, and no mutating decorator in the module."""
    context = ServerContext.create()
    app = create_app(context)
    paths = {
        (route.path, method)
        for route in app.routes
        if isinstance(route, APIRoute)
        for method in route.methods
    }
    proactive = {(path, method) for path, method in paths if path.startswith("/api/proactive")}
    assert proactive == {("/api/proactive/state", "GET")}
    # The one thing a caller might want to write is "yes, do that", and that is a `SkillRequest`
    # through the gateway. Named explicitly, because it is the route somebody would add.
    for verb in ("POST", "PUT", "PATCH", "DELETE"):
        assert ("/api/proactive/accept", verb) not in paths
        assert ("/api/proactive/decline", verb) not in paths
        assert ("/api/proactive/mute", verb) not in paths
    # Paired positive over the same set: the inventory really was read, and other stages' routes
    # are in it, so an empty parse could not satisfy the equality above.
    assert ("/api/fusion/links", "GET") in paths
    assert len(paths) > 60, len(paths)

    module = ast.parse((SERVER / "routes" / "proactive.py").read_text(encoding="utf-8"))
    verbs = {
        node.func.attr
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "router"
    }
    assert verbs == {"get"}

    # And it is in the server suite's exact inventory, so a second one fails there too.
    inventory = (REPO / "tests" / "test_server.py").read_text(encoding="utf-8")
    assert '("/api/proactive/state", "GET")' in inventory


def test_the_route_publishes_no_handle_and_no_prose_basis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The enumerated basis, the id of the thing observed, the tier — and no handle."""
    configure(tmp_path, monkeypatch)
    # A covered cell, because `occupancy_change` is one of the two bases this desk has a registered
    # skill for; the three lost objects are outnumbered by the budget and stay unsaid.
    context = wired(
        enabled=True,
        monkeypatch=monkeypatch,
        lost=(),
        cells=desk_state(occupied=True),
    )
    asyncio.run(cycles(context, 1))
    assert context.proactive.said == 1
    assert context.proactive.offered == 1

    with desk_client(context) as (client, headers):
        assert client.get("/api/proactive/state").status_code == 401
        response = client.get("/api/proactive/state", headers=headers)
        assert response.status_code == 200, response.text
        payload = response.json()

    # The paired positive first: the payload really describes this desk's one suggestion, so the
    # absences below are not the absences of an empty answer.
    assert payload["enabled"] is True
    assert payload["reason"] is None
    assert payload["offers_unavailable"] is None
    assert payload["occupancy_unavailable"] is None
    assert len(payload["outstanding"]) == 1
    item = payload["outstanding"][0]
    assert item["spoken"] == SPOKEN_BY_BASIS[SuggestionBasis.occupancy_change]
    # A rectangle to point at, so nothing is unpointable.
    assert item["unpointable"] is None
    offer = item["offer"]
    # The key set exactly: a handle added to this block would fail here rather than passing
    # unnoticed, which is the one place the "an offer holds no handle" claim could quietly stop
    # being true.
    assert set(offer) == {
        "skill",
        "tier",
        "needs_confirmation",
        "description",
        "basis",
        "basis_detail",
        "offered_at_s",
    }
    assert offer["skill"] == MOVE_PANEL
    # Read off the registry, not restated here: `surface.move_panel` is `reversible`, so the desk
    # does not claim a confirmation is needed. An implementation that said "anything above `info`
    # is confirmed" fails on this pair.
    assert offer["tier"] == "reversible"
    assert offer["needs_confirmation"] is False
    assert offer["basis"] == SuggestionBasis.occupancy_change.value
    # The id of the cell, which a reader can go and look at — never a sentence about why.
    assert offer["basis_detail"] == COVERED_CELL
    assert offer["description"] == "Move a panel to a place on the desk."

    body = response.text
    for forbidden in (
        # The handle prefixes the brokers mint. An offer that carried one would be an action
        # waiting for somebody to call `.execute()` on it.
        "handle",
        "panel-",
        "file-",
        "session_id",
        "Bearer",
        GATEWAY_SECRET,
        # Prose about why the desk believes something. The basis is an enumerated value and the
        # detail is an id; there is no third field.
        "seems",
        "probably",
    ):
        assert forbidden not in body, forbidden


def test_the_budget_numbers_on_the_route_are_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One permitted, two refused, by value — and a paired desk that refuses nothing."""
    configure(tmp_path, monkeypatch)
    # The runtime is stamped with `time.monotonic()` by `perception_cycle`, and the route reads the
    # same clock. Cycling at loop-zero would leave the route comparing a real instant against a
    # grant recorded at 0.0 and reporting a rate limit that expired years ago.
    base = time.monotonic()
    context = wired(enabled=True, monkeypatch=monkeypatch, at_s=base)
    asyncio.run(refresh_proactive(context, now_s=base))

    with desk_client(context) as (client, headers):
        payload = client.get("/api/proactive/state", headers=headers).json()

    counters = payload["counters"]
    # Three noticed, one said, and the other two refused by name. Neither number can be the
    # initial value: zero permitted would mean nothing was ever granted, and zero suppressed would
    # mean the budget never refused anything.
    assert counters["noticed"] == 3
    assert counters["said"] == 1
    assert counters["permitted"] == 1
    assert counters["suppressed"] == 2
    assert counters["crowded_out"] == 0
    assert counters["unsubstantiated"] == 0
    assert payload["suppressed_by_reason"] == {
        SuppressionReason.operator_muted.value: 0,
        SuppressionReason.consequential_in_flight.value: 0,
        SuppressionReason.declined_permanently.value: 0,
        SuppressionReason.already_declined.value: 0,
        # The gap, which is the rule that bit: one thing said, and twenty seconds have not passed.
        SuppressionReason.rate_limited.value: 2,
    }
    # And the desk says it would refuse anything right now, by rule.
    assert payload["silent_because"] == SuppressionReason.rate_limited.value
    assert payload["muted"] is False
    assert payload["declined"] == {}
    assert payload["last_said_at_s"] == pytest.approx(base)
    assert payload["max_per_minute"] == 2
    assert payload["min_gap_s"] == pytest.approx(20.0)
    assert payload["max_outstanding"] == MAX_OUTSTANDING
    assert payload["outstanding_ttl_s"] == pytest.approx(OUTSTANDING_TTL_S)

    # The paired positive: the same three observations against a budget that refuses nothing. All
    # three are said, nothing is suppressed, and the desk is not silent — so the numbers above are
    # this budget's decisions rather than a projection that always reports one and two.
    loud = wired(
        enabled=True, monkeypatch=monkeypatch, max_per_minute=30, min_gap_s=0.0, at_s=base
    )
    asyncio.run(refresh_proactive(loud, now_s=base))
    with desk_client(loud) as (client, headers):
        generous = client.get("/api/proactive/state", headers=headers).json()
    assert generous["counters"]["said"] == 3
    assert generous["counters"]["permitted"] == 3
    assert generous["counters"]["suppressed"] == 0
    assert generous["silent_because"] is None


# --- What a pilot may learn from it -------------------------------------------------------


def telemetry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Turn pilot telemetry on for this desk, and say where the file goes.

    Called *before* `wired`, because `ServerContext.pilot_metrics` is a `cached_property` and a
    desk that read the settings first would hold `None` for the whole test.
    """
    path = tmp_path / "pilot.jsonl"
    monkeypatch.setattr(settings, "pilot_telemetry_enabled", True)
    monkeypatch.setattr(settings, "pilot_telemetry_salt", SecretStr("a salt of sixteen plus bytes"))
    monkeypatch.setattr(settings, "pilot_telemetry_path", path)
    return path


def pilot_lines(path: Path, kind: PilotEventKind) -> list[PilotEvent]:
    return [event for event in MetricsSink(path).read_all() if event.kind is kind]


def test_a_suggestion_the_desk_says_is_counted_and_never_quoted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§21 item 5's numerator-and-denominator problem, and the rule that keeps prose out.

    Three lost objects, a budget that refuses nothing, so three lines — a count, not a boolean.
    What must *not* be in the file is the sentence the desk said, and that is asserted against the
    real `SPOKEN_BY_BASIS` line rather than against a word somebody chose here.
    """
    path = telemetry(tmp_path, monkeypatch)
    context = wired(enabled=True, monkeypatch=monkeypatch, max_per_minute=30, min_gap_s=0.0)
    asyncio.run(refresh_proactive(context, now_s=0.0))

    assert context.proactive.said == 3
    made = pilot_lines(path, PilotEventKind.suggestion_made)
    assert len(made) == 3
    assert {event.detail["subject_id"] for event in made} == set(LOST)
    assert {event.detail["basis"] for event in made} == {SuggestionBasis.timeline_event.value}
    # Unattributed: noticing is the station's own act, and a pseudonym here would credit whoever
    # happened to be signed in with something they did not do.
    assert {event.operator_pseudonym for event in made} == {UNATTRIBUTED}
    assert all(event.step_id is None and event.outcome is None for event in made)

    # No sentence. The desk's own words for this basis are in `SPOKEN_BY_BASIS`, they are on the
    # desk right now, and none of them is in the file.
    spoken = SPOKEN_BY_BASIS[SuggestionBasis.timeline_event]
    assert spoken in " ".join(item.presentation.spoken for item in context.proactive.outstanding)
    body = path.read_text(encoding="utf-8")
    assert spoken not in body
    # Stronger than "the sentence is absent", which a rephrasing would satisfy: every value in
    # every `detail` is either an enumerated basis or an identifier, so there is nowhere for a
    # sentence to be. A word-by-word search cannot do this — `come` is a substring of `outcome`.
    for event in made:
        assert set(event.detail) == {"basis", "subject_id"}
        assert event.detail["basis"] in {basis.value for basis in SuggestionBasis}
        assert BASIS_DETAIL_PATTERN.match(str(event.detail["subject_id"]))

    # And the two kinds nothing in this repository can honestly emit are absent, while the one it
    # can is present — so this is a statement about callers rather than about an unwritten branch.
    assert pilot_lines(path, PilotEventKind.suggestion_accepted) == []
    assert pilot_lines(path, PilotEventKind.suggestion_declined) == []


def test_the_desk_going_quiet_is_counted_by_the_rule_that_refused_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A suppression names the budget's rule; being crowded out names a different one.

    Both directions are asserted on one file: one line said, two refused by `rate_limited`, and a
    second desk where the budget said yes three times and the third had nowhere to go.
    """
    path = telemetry(tmp_path, monkeypatch)
    strict = wired(enabled=True, monkeypatch=monkeypatch, max_per_minute=2, min_gap_s=20.0)
    asyncio.run(refresh_proactive(strict, now_s=0.0))

    assert len(pilot_lines(path, PilotEventKind.suggestion_made)) == 1
    suppressed = pilot_lines(path, PilotEventKind.suggestion_suppressed)
    assert len(suppressed) == 2
    assert {event.detail["rule"] for event in suppressed} == {SuppressionReason.rate_limited.value}
    assert {event.detail["basis"] for event in suppressed} == {
        SuggestionBasis.timeline_event.value
    }

    # Crowded out is not a suppression the budget decided, and it does not borrow one of its names.
    crowded = telemetry(tmp_path / "second", monkeypatch)
    generous = wired(
        enabled=True,
        monkeypatch=monkeypatch,
        max_per_minute=30,
        min_gap_s=0.0,
        lost=("bolt-1", "bolt-2", "bolt-3", "bolt-4"),
    )
    asyncio.run(refresh_proactive(generous, now_s=0.0))
    assert generous.proactive.said == MAX_OUTSTANDING
    assert generous.proactive.crowded_out == 1
    assert len(pilot_lines(crowded, PilotEventKind.suggestion_made)) == MAX_OUTSTANDING
    overflow = pilot_lines(crowded, PilotEventKind.suggestion_suppressed)
    assert len(overflow) == 1
    assert overflow[0].detail["rule"] == CROWDED_OUT
    assert CROWDED_OUT not in {reason.value for reason in SuppressionReason}


def test_a_desk_whose_customer_asked_for_no_telemetry_still_speaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The paired negative: nothing written, and the suggestions happened anyway.

    Without the second half this would pass on a desk where noticing itself was broken.
    """
    path = tmp_path / "pilot.jsonl"
    monkeypatch.setattr(settings, "pilot_telemetry_enabled", False)
    monkeypatch.setattr(settings, "pilot_telemetry_path", path)
    context = wired(enabled=True, monkeypatch=monkeypatch, max_per_minute=30, min_gap_s=0.0)
    asyncio.run(refresh_proactive(context, now_s=0.0))

    assert context.proactive.said == 3
    assert len(proactive_ids(context)) > 0
    assert not path.exists()


# --- The four observers that had no view at Stage 12 ---------------------------------------
#
# Each of these was reachable code with no reachable input: `notice_unresolved_verdicts`,
# `notice_confirmed_links`, `notice_procedure_position` and `notice_unlocalised_parts` were
# always handed `()` or `None`, so their tests in `test_stage12_notice.py` proved the function
# and nothing about the desk. Every test below therefore asserts the *view* by value and then
# the suggestion it produced, and every one carries its documented near-miss — because the
# reading that fires on everything is the reading each of these observers was written against.


STATION = "station-12"
UNIT = "unit-0001"
CONFIRM_STEP = "confirm-torque"
FIT_STEP = "fit-stem"
#: Where the stem's marker was seen. Off-origin deliberately: a rectangle centred on `(0, 0)`
#: is what a defaulted position looks like, and it looks like a correct answer.
SIGHTING = (200.0, 150.0)
LINKED_OBJECT = "object-1"
RESOLUTION = "checked against the calibrated wrench and signed"


def two_step_procedure() -> Procedure:
    """One step the desk can only ask a person about, one it judges for itself.

    The second step is what makes the first one's `awaiting_operator` a measurement: both are
    steps in progress, and only one of them is the desk waiting on somebody.
    """
    return Procedure(
        id="stage-12",
        revision="A",
        title="Valve assembly",
        product="valve",
        steps=(
            ProcedureStep(
                id=CONFIRM_STEP,
                ordinal=1,
                title="Confirm the torque",
                instruction="Confirm the torque wrench reading.",
                expected_observation=ExpectedObservation(kind="operator_confirm"),
            ),
            ProcedureStep(
                id=FIT_STEP,
                ordinal=2,
                title="Fit the stem",
                instruction="Fit the valve stem, then the gasket.",
                parts=(PART.id, PLAIN_PART.id),
                expected_observation=ExpectedObservation(
                    kind="part_present", part_id=PART.id, region_mm=REGION
                ),
            ),
        ),
        parts=(PART, PLAIN_PART),
    )


def recording(context: ServerContext, document: Procedure) -> VerificationService:
    """A real service with a real open record, put where the runtime reads it.

    `context.verify.service` is assigned rather than `verification_service(context)` called,
    which is the claim `proactive_views` makes: noticing reads the service somebody else built
    and never builds one, because building one starts nothing but reading one might.
    """
    service = VerificationService(ProductionRecordStore(), None, station_id=STATION)
    service.start_unit(UNIT, document, procedure_digest(document), session(), NOW_S)
    context.verify.service = service
    return service


async def guiding(
    context: ServerContext, document: Procedure, *, index: int = 0
) -> GuidanceController:
    """A controller holding `document`, showing the step at `index`, on this desk's scene."""
    controller = GuidanceController(
        FakeHost(len(document.steps), index=index), None, context.scene_store, None
    )
    context.guidance.controller = controller
    await controller.load(document)
    return controller


def basis_details(context: ServerContext) -> set[tuple[str, str]]:
    """What the desk actually said, as (basis, id-of-the-thing-observed) pairs."""
    return {(item.basis, item.basis_detail) for item in context.proactive.outstanding}


def loud(monkeypatch: pytest.MonkeyPatch) -> ServerContext:
    """A desk with nothing lost, no Desk Sense, and a budget that refuses nothing.

    So every count below is the observer under test and not the interruption budget: a desk
    that said nothing here said nothing because nothing was noticed.
    """
    return wired(
        enabled=True, monkeypatch=monkeypatch, max_per_minute=30, min_gap_s=0.0, lost=()
    )


@pytest.mark.asyncio
async def test_a_verdict_and_a_step_waiting_on_a_person_are_both_noticed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`verdict_views` and `procedure_view`, against the same open record.

    The `operator_confirm` verifier can only ever return `UNCERTAIN(not_yet_observed)` — a
    machine may not sign a person's name — so this is the state a real station sits in, and
    `unresolved` has to be true for exactly as long as nobody has signed it.
    """
    document = two_step_procedure()
    context = loud(monkeypatch)
    await guiding(context, document)
    service = recording(context, document)
    verdict = service.check(document.steps[0], verification_context(), session())
    assert verdict.outcome is Outcome.UNCERTAIN

    # The reduction that lives beside `core.verify` because this package may not name an
    # `Outcome`: one judged step, and a person still owes it an answer.
    assert judged_steps(context) == ((CONFIRM_STEP, True),)
    assert step_signed_off(context, CONFIRM_STEP) is False
    views = verdict_views(context)
    assert len(views) == 1
    assert views[0].step_id == CONFIRM_STEP
    assert views[0].unresolved is True
    # `operator_confirm` authors no region, so there is nothing to point at — and the view says
    # so rather than pointing at the desk origin.
    assert views[0].bounds is None

    showing = procedure_view(context)
    assert showing is not None
    assert (showing.step_id, showing.ordinal, showing.total) == (CONFIRM_STEP, 1, 2)
    assert showing.awaiting_operator is True

    await refresh_proactive(context, now_s=NOW_S)
    assert context.proactive.noticed == 2
    assert context.proactive.said == 2
    assert basis_details(context) == {
        (SuggestionBasis.recorded_verdict.value, CONFIRM_STEP),
        (SuggestionBasis.procedure_position.value, CONFIRM_STEP),
    }
    # Neither has a rectangle, and both were said anyway: a desk that only spoke about things it
    # could point at would be silent about exactly the steps somebody has to come back to.
    assert {item.presentation.unpointable for item in context.proactive.outstanding} == {
        UnpointableReason.no_rectangle
    }

    # The near-miss, and it is the same desk one signature later: an operator resolves the step
    # to a `PASS`, and both observers go quiet. Without this half, a `verdict_views` that
    # reported every judged step — or a `procedure_view` that read the advance gate, which
    # refuses every unchecked step — would pass everything above.
    settled = loud(monkeypatch)
    await guiding(settled, document)
    resolved = recording(settled, document)
    resolved.check(document.steps[0], verification_context(), session())
    resolved.resolve(CONFIRM_STEP, Outcome.PASS, RESOLUTION, session(), NOW_S + 1.0)

    assert judged_steps(settled) == ((CONFIRM_STEP, False),)
    assert step_signed_off(settled, CONFIRM_STEP) is True
    assert verdict_views(settled)[0].unresolved is False
    quiet = procedure_view(settled)
    assert quiet is not None
    assert quiet.awaiting_operator is False
    await refresh_proactive(settled, now_s=NOW_S + 1.0)
    assert settled.proactive.noticed == 0
    assert settled.proactive.said == 0
    assert proactive_ids(settled) == ()

    # And the half a `PASS` cannot measure: an operator resolves the step to a `FAIL`. The
    # standing outcome is still not a `PASS`, so the outcome alone would keep saying the step
    # needs somebody — but somebody has already been, and said no. Without this desk, dropping
    # `not standing.decided_by_operator` from `judged_steps` changes nothing above.
    refused = loud(monkeypatch)
    await guiding(refused, document)
    decided = recording(refused, document)
    decided.check(document.steps[0], verification_context(), session())
    decided.resolve(CONFIRM_STEP, Outcome.FAIL, RESOLUTION, session(), NOW_S + 1.0)

    assert judged_steps(refused) == ((CONFIRM_STEP, False),)
    assert step_signed_off(refused, CONFIRM_STEP) is False
    assert verdict_views(refused)[0].unresolved is False
    await refresh_proactive(refused, now_s=NOW_S + 1.0)
    # The procedure observer still speaks — nothing has signed this step off, and a step whose
    # verdict is a refused `FAIL` is exactly one somebody has to come back to. The verdict
    # observer is the one that has gone quiet, which is what these bases assert.
    assert basis_details(refused) == {
        (SuggestionBasis.procedure_position.value, CONFIRM_STEP),
    }


@pytest.mark.asyncio
async def test_only_a_link_a_person_confirmed_is_noticed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`link_views`, and the near-miss is the only link this repository can produce.

    An unconfirmed claim is not news at any confidence: `confirmed` is
    `basis is LinkBasis.operator_confirmed`, so the gate is *why* the desk believes something
    rather than a number somebody could tune down.
    """
    context = loud(monkeypatch)
    context.world.objects.upsert(
        WorldObject(
            id=LINKED_OBJECT,
            label="bracket",
            confidence=0.9,
            position_2d=(300.0, 200.0),
            dimensions_2d=(60.0, 40.0),
        )
    )
    store = LinkStore()
    store.add(a_link(1, at_s=NOW_S, object_id=LINKED_OBJECT), now_s=NOW_S)
    context.fusion.store = store

    # The near-miss first: a `spatial_proximity` claim at 0.4 that nobody confirmed. The view
    # exists, carries the object's rectangle, and is still not something to interrupt anybody
    # about — so the silence below is the observer's rule and not an empty store.
    unconfirmed = link_views(context)
    assert len(unconfirmed) == 1
    assert unconfirmed[0].confirmed is False
    assert unconfirmed[0].bounds == RectMM(x_mm=270.0, y_mm=180.0, w_mm=60.0, h_mm=40.0)
    await refresh_proactive(context, now_s=NOW_S)
    assert context.proactive.noticed == 0
    assert proactive_ids(context) == ()

    # And now a person says so. Through `LinkStore.confirm`, which is the only path to
    # `operator_confirmed` — a test that constructed one directly would not prove the store's
    # own rule that a confirmation names who.
    store.confirm("link-1", principal_id="ada", now_s=NOW_S)
    confirmed = link_views(context)
    assert confirmed[0].confirmed is True
    assert confirmed[0].bounds == unconfirmed[0].bounds

    await refresh_proactive(context, now_s=NOW_S + 1.0)
    assert context.proactive.noticed == 1
    assert context.proactive.said == 1
    assert basis_details(context) == {(SuggestionBasis.confirmed_link.value, "link-1")}
    # It points at the thing on the desk, so the ring is drawn: the bounds really did reach the
    # presentation rather than being computed and dropped.
    item = context.proactive.outstanding[0]
    assert item.presentation.unpointable is None
    assert any(identifier.endswith("-marker") for identifier in proactive_ids(context))


@pytest.mark.asyncio
async def test_a_part_the_detector_could_not_place_is_noticed_with_its_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`part_views`, and both of its near-misses.

    The first is a desk nobody has looked at. `GuidanceController.localisation` is `None` until
    a marker pass runs, which on this repository is never, and a runtime that read that as "no
    part was found" would put a ring on the desk for every part of every step.
    """
    document = two_step_procedure()
    context = loud(monkeypatch)
    controller = await guiding(context, document, index=1)
    assert controller.current_step is not None
    assert controller.current_step.id == FIT_STEP

    assert controller.localisation is None
    assert part_views(context) == ()
    await refresh_proactive(context, now_s=NOW_S)
    assert context.proactive.noticed == 0

    # One marker pass. The stem's fiducial is on the desk; the gasket carries no marker at all,
    # which is a reason, so it is the one thing worth saying.
    await controller.refresh(None, (detection(SIGHTING, marker_id=PART.marker_id or 7),))
    views = {view.id: view for view in part_views(context)}
    assert set(views) == {PART.id, PLAIN_PART.id}
    assert views[PART.id].localised is True
    assert views[PART.id].unlocalised_reason is None
    # The outline's own bounds centred on the sighting — the construction
    # `core.verify.base._resolve_region` makes, and never the desk origin.
    assert views[PART.id].bounds == RectMM(x_mm=180.0, y_mm=137.5, w_mm=40.0, h_mm=25.0)
    assert views[PLAIN_PART.id].localised is False
    assert views[PLAIN_PART.id].unlocalised_reason == UnlocalisedReason.no_marker.value
    assert views[PLAIN_PART.id].bounds is None

    await refresh_proactive(context, now_s=NOW_S + 1.0)
    assert context.proactive.noticed == 1
    assert context.proactive.said == 1
    assert basis_details(context) == {(SuggestionBasis.unlocalised_part.value, PLAIN_PART.id)}
    # An unlocalised part has no position by definition, so the line is said and the absence is
    # marked. The part that *was* found is the paired positive: it has a rectangle and no
    # suggestion, so this is a statement about which parts are worth saying and not about
    # whether any rectangle survives the trip.
    assert context.proactive.outstanding[0].presentation.unpointable is (
        UnpointableReason.no_rectangle
    )

    # And the second near-miss, on the same desk: the step it is showing is one the desk judges
    # for itself, so nothing here claims it is waiting on a person.
    showing = procedure_view(context)
    assert showing is not None
    assert showing.step_id == FIT_STEP
    assert showing.awaiting_operator is False
