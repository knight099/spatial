"""The edge that turns "go ahead" into an argument, against a real gateway.

`apps/spatial_server/proactive_accept.py` is the one thing in this repository that calls
`core.proactive.accept`, so this file is what makes Stage 12's acceptance path a path rather than a
module. Everything runs through a real `DoGateway`, a real `SkillRegistry` with the builtin skills,
a real `SurfaceBroker` over a panel host and a real `AuditLog` on disk — the effect asserted is the
panel's own position and the procedure's own step index, not a call on a double.

Four claims carry the weight.

**A handle is asked for, through the gateway.** Composing `surface.move_panel`'s arguments executes
`surface.list_panels`, so there is an audit line for the read as well as for the move. A minter that
reached into the broker would leave the second line and not the first.

**Ambiguity is refused.** Two panels over the cell the desk offered to clear is `CannotCompose`, and
nothing is spent — the operator's yes is still theirs.

**Neither offerable skill needs a confirmation.** `surface.move_panel` and `sop.advance` are both
`reversible` in the registry, so "go ahead" acts on the word and *no offer this desk can make is ever
held*. That is asserted rather than assumed, and `settle_outstanding` — the drain `ListenPipeline`
runs every frame — is exercised against a hold placed in the ledger directly, because nothing else
can place one here.

**A decline releases a held acceptance.** That is the offer path's "no, not that", and the procedure
not having moved is how it is read.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest
from pydantic import SecretStr

from apps.spatial_server.context import ServerContext
from apps.spatial_server.proactive_accept import (
    ADVANCE_SKILL,
    CANNOT_COMPOSE,
    LIST_SKILL,
    MOVE_SKILL,
    CannotCompose,
    DeskArgumentMinter,
    OfferAnswers,
    PanelHandle,
    offer_answers,
    panels_from,
)
from apps.spatial_server.proactive_runtime import SKILL_BY_BASIS, Outstanding, ProactiveRuntime
from core.config import settings
from core.desk_sense.models import (
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.brokers.history import UndoBroker
from core.do.brokers.procedure import ProcedureBroker
from core.do.brokers.surface import SurfaceBroker
from core.do.gateway import DoGateway
from core.do.identity import Role
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry, SkillRequest
from core.do.risk import RiskTier
from core.do.session import SessionStore
from core.do.skills import register_builtin_skills
from core.do.tokens import EVERY_CAPABILITY, TokenMinter
from core.do.undo import UndoJournal
from core.listen.offers import OfferSink
from core.proactive.accept import (
    Acceptance,
    AcceptanceLedger,
    ArgumentMinter,
    HeldAcceptance,
)
from core.proactive.budget import InterruptionBudget
from core.proactive.models import (
    DeclineReason,
    Offer,
    Suggestion,
    SuggestionBasis,
    offer_for,
    suggestion_id,
)
from core.proactive.present import Presentation
from core.surface.scene import RectMM, SceneElement
from core.surface.store import SceneStore
from core.telemetry.pilot import MetricsSink, PilotEventKind
from tests.test_stage3_gateway import SECRET, TOKEN_SECRET, FakePanelHost, credentials
from tests.test_stage4_sop_skills import FakeProcedureHost

#: A salt at least sixteen bytes, which is what `pseudonym_for` insists on.
SALT_TEXT = "a pilot salt of at least sixteen bytes"

CELL = 0.1
GRID = 6
ACCURACY = CalibrationAccuracy(rms_mm=0.8, p95_mm=1.2, inlier_count=40, sample_count=44)

#: The cell the desk offers to clear. It overlaps the "SOP" panel of `FakePanelHost`, whose bounds
#: are (0.1, 0.2, 0.3, 0.2), and nothing else.
TARGET = "c1-2"

#: Where `core.desk_sense.placement.place` puts a 0.3 x 0.2 panel when the band it is sitting in is
#: occupied: the nearest whole-panel-sized clear rectangle to its own origin, in a 0.6 m grid.
MOVED_TO = (0.1, 0.0)


def state_with(*, occupied: frozenset[str], legibility: float = 0.9) -> DeskSenseState:
    """A 6 x 6 grid of 100 mm cells, free and legible except where the test says otherwise."""
    regions = tuple(
        SurfaceRegion(
            id=f"c{col}-{row}",
            bounds_m=(col * CELL, row * CELL, CELL, CELL),
            occupancy=(
                Occupancy.occupied if f"c{col}-{row}" in occupied else Occupancy.free
            ),
            legibility=legibility,
        )
        for row in range(GRID)
        for col in range(GRID)
    )
    return DeskSenseState(
        desk_id="desk-1",
        calibration_id="cal-1",
        accuracy=ACCURACY,
        scale_source=ScaleSource.charuco,
        regions=regions,
    )


#: The cells the "SOP" panel covers, so the preferred origin is refused and the panel moves.
UNDER_SOP = frozenset(f"c{col}-{row}" for col in (1, 2, 3) for row in (2, 3))
EVERY_CELL = frozenset(f"c{col}-{row}" for col in range(GRID) for row in range(GRID))


class StubDeskSense:
    """Only the one thing `_desk_state` reads off the service."""

    def __init__(self, state: DeskSenseState | None) -> None:
        self.state = state


class StubDo:
    def __init__(self, gateway: DoGateway) -> None:
        self._gateway = gateway

    def ensure(self, context: object) -> DoGateway:
        return self._gateway


class StubListen:
    def __init__(self, session_id: str | None) -> None:
        self.armed_session_id = session_id


class StubContext:
    """The five attributes `OfferAnswers` and `DeskArgumentMinter` read, and nothing else.

    A stand-in rather than a real `ServerContext` because a real one opens a camera to answer
    `desk_sense` — which is the very reason the code under test reads `context.__dict__`. The
    gateway, the ledger, the budget, the scene store and the telemetry sink are all real.
    """

    def __init__(
        self,
        *,
        gateway: DoGateway,
        session_id: str | None,
        proactive: ProactiveRuntime,
        scene_store: SceneStore,
        state: DeskSenseState | None,
        pilot_metrics: MetricsSink | None,
    ) -> None:
        self.do = StubDo(gateway)
        self.listen = StubListen(session_id)
        self.proactive = proactive
        self.scene_store = scene_store
        self.pilot_metrics = pilot_metrics
        if state is not None:
            # The same key `_desk_state` looks under, set only when the desk has looked.
            self.__dict__["desk_sense"] = StubDeskSense(state)


class Bench:
    """A gateway with a surface broker and a procedure broker, and the stub context over it."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        state: DeskSenseState | None = None,
        session: bool = True,
        pilot: bool = False,
    ) -> None:
        self.host = FakePanelHost()
        self.procedure_host = FakeProcedureHost()
        self.surface = SurfaceBroker(self.host)
        self.journal = UndoJournal()
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        self.registry = SkillRegistry()
        register_builtin_skills(self.registry)
        brokers: dict[str, ResourceBroker] = {
            "surface": self.surface,
            "procedure": ProcedureBroker(self.procedure_host),
            "undo": UndoBroker(self.journal),
        }
        self.gateway = DoGateway(
            SessionStore(credentials(Role.approver)),
            TokenMinter(TOKEN_SECRET),
            self.registry,
            PolicyEngine(self.registry, licensed=EVERY_CAPABILITY),
            brokers,
            self.audit,
            self.journal,
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)
        self.ledger = AcceptanceLedger()
        self.scene_store = SceneStore()
        self.runtime = ProactiveRuntime(
            budget=InterruptionBudget(max_per_minute=6, min_gap_s=1.0),
            ledger=self.ledger,
            built=True,
        )
        self.sink = MetricsSink(tmp_path / "pilot.jsonl") if pilot else None
        self.stub = StubContext(
            gateway=self.gateway,
            session_id=self.session.id if session else None,
            proactive=self.runtime,
            scene_store=self.scene_store,
            state=state,
            pilot_metrics=self.sink,
        )
        self.context = cast(ServerContext, self.stub)
        self.answers = OfferAnswers(self.context)

    # --- building the thing the operator is answering ------------------------------------

    def offer(self, *, skill: str, detail: str = TARGET) -> Offer:
        basis = SuggestionBasis.occupancy_change
        suggestion = Suggestion(
            id=suggestion_id(basis, detail), basis=basis, basis_detail=detail, made_at_s=1.0
        )
        return offer_for(suggestion, skill=skill, registry=self.registry, now_s=1.0)

    def outstanding(self, offer: Offer | None, *, detail: str = TARGET) -> Outstanding:
        identifier = (
            offer.suggestion.id
            if offer is not None
            else suggestion_id(SuggestionBasis.occupancy_change, detail)
        )
        element = SceneElement(
            id=f"proactive-{identifier}-marker",
            kind="ring",
            bounds=RectMM(x_mm=100.0, y_mm=200.0, w_mm=100.0, h_mm=100.0),
        )
        presentation = Presentation(
            suggestion_id=identifier, spoken="That cell is blocked.", elements=(element,)
        )
        self.scene_store.set_scene(self.scene_store.scene.with_element(element))
        row = Outstanding(
            presentation=presentation,
            offer=offer,
            made_at_s=1.0,
            basis=SuggestionBasis.occupancy_change.value,
            basis_detail=detail,
        )
        self.runtime.outstanding = (*self.runtime.outstanding, row)
        return row

    def hold(self, offer: Offer, *, at_s: float) -> Acceptance:
        """Put an acceptance in the hold window by hand.

        `accept` only holds a `consequential` offer, and neither skill a basis maps to is one, so
        this is how the drain path is reached. The `HeldAcceptance` is built exactly as `accept`
        builds it, `confirmation_id` included — `None`, because a reversible skill needs none.
        """
        acceptance = Acceptance(
            offer_id=offer.suggestion.id, principal_id="who", at_s=at_s
        )
        self.ledger.hold(
            HeldAcceptance(
                offer=offer,
                acceptance=acceptance,
                request=SkillRequest(skill=offer.skill),
                confirmation_id=None,
                settles_at_s=at_s + settings.listen_hold_s,
            )
        )
        return acceptance

    def minter(self) -> DeskArgumentMinter:
        return DeskArgumentMinter(self.context, self.gateway, self.wire)

    # --- what the tests read --------------------------------------------------------------

    def panel(self, label: str) -> tuple[float, float, float, float]:
        for panel in self.host.panels():
            if panel.label == label:
                return panel.bounds_m
        raise AssertionError(f"no panel labelled {label}")

    def executed(self) -> list[str]:
        return [
            str(line.get("skill"))
            for line in self.audit.read_all()
            if line.get("event") == "execute"
        ]

    def step_index(self) -> int:
        view = self.procedure_host.view()
        assert view is not None
        return view.step_index

    def kinds(self) -> list[PilotEventKind]:
        assert self.sink is not None
        return [event.kind for event in self.sink.read_all()]

    def element_ids(self) -> set[str]:
        return {element.id for element in self.scene_store.scene.elements}

    def declines(self) -> dict[str, DeclineReason]:
        assert self.runtime.budget is not None
        return dict(self.runtime.budget.declined_ids)


@pytest.fixture
def pilot_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both settings `pilot_sink` gates on, so a `Bench(pilot=True)` really writes."""
    monkeypatch.setattr(settings, "pilot_telemetry_salt", SecretStr(SALT_TEXT))
    monkeypatch.setattr(settings, "pilot_telemetry_enabled", True)


# --- narrowing what came back over the wire ---------------------------------------------


def test_panels_from_drops_a_row_it_cannot_place() -> None:
    """Four numbers and a string, or the row is not a panel. Counts exact on both sides."""
    good = {
        "panels": [
            {"handle_id": "a", "label": "SOP", "visible": True, "bounds_m": [0.1, 0.2, 0.3, 0.2]},
            {"handle_id": "b", "label": "Parts", "visible": False, "bounds_m": [0, 0, 1, 1]},
        ]
    }
    handles = panels_from(good)
    assert handles == (
        PanelHandle(handle_id="a", bounds_m=(0.1, 0.2, 0.3, 0.2)),
        PanelHandle(handle_id="b", bounds_m=(0.0, 0.0, 1.0, 1.0)),
    )

    # And every shape that is not that, each dropped rather than defaulted.
    assert panels_from(None) == ()
    assert panels_from({"panels": "one"}) == ()
    assert panels_from({}) == ()
    assert panels_from({"panels": ["a handle"]}) == ()
    assert panels_from({"panels": [{"handle_id": "a"}]}) == ()
    assert panels_from({"panels": [{"handle_id": 7, "bounds_m": [0, 0, 1, 1]}]}) == ()
    assert panels_from({"panels": [{"handle_id": "a", "bounds_m": [0, 0, 1]}]}) == ()
    assert panels_from({"panels": [{"handle_id": "a", "bounds_m": [0, 0, 1, True]}]}) == ()
    # A malformed row does not take a good one with it.
    mixed = {"panels": [{"handle_id": "a", "bounds_m": [0, 0, 1]}, good["panels"][0]]}
    assert len(panels_from(mixed)) == 1


# --- composing the argument -------------------------------------------------------------


def test_neither_offerable_skill_needs_a_confirmation_today(tmp_path: Path) -> None:
    """Both are `reversible`, so **no offer on this desk is held** — which is worth stating.

    `hold_window_s` is asserted for both tiers, so this reads as "the two skills a basis maps to
    happen to be reversible" rather than as "holding is not implemented". `settle_outstanding`
    therefore has no caller that can reach it through `accept_outstanding` on this repository, and
    the test below reaches it by holding an acceptance directly.
    """
    from core.proactive.accept import hold_window_s

    bench = Bench(tmp_path)
    assert set(SKILL_BY_BASIS.values()) == {MOVE_SKILL, ADVANCE_SKILL}
    assert bench.registry.get(MOVE_SKILL).tier is RiskTier.reversible
    assert bench.registry.get(ADVANCE_SKILL).tier is RiskTier.reversible
    assert bench.registry.get(LIST_SKILL).tier is RiskTier.info
    assert isinstance(bench.minter(), ArgumentMinter)

    hold_s = settings.listen_hold_s
    assert hold_s > 0.0
    assert hold_window_s(RiskTier.reversible, hold_s=hold_s) == 0.0
    assert hold_window_s(RiskTier.consequential, hold_s=hold_s) == hold_s


def test_a_zero_argument_skill_mints_nothing_and_reads_nothing(tmp_path: Path) -> None:
    """`sop.advance` takes no arguments, so nothing is executed to compose them."""
    bench = Bench(tmp_path, state=state_with(occupied=UNDER_SOP))
    minted = bench.minter().mint(
        bench.offer(skill=ADVANCE_SKILL), session_id=bench.session.id, now_s=2.0
    )
    assert minted == {}
    assert bench.executed() == []

    # The control: the panel skill does execute the read, so the empty list above is about this
    # skill rather than about a minter that never reaches the gateway.
    bench.minter().mint(bench.offer(skill=MOVE_SKILL), session_id=bench.session.id, now_s=2.0)
    assert bench.executed() == [LIST_SKILL]


def test_the_destination_is_the_deciders_and_the_read_is_audited(tmp_path: Path) -> None:
    """One `surface.list_panels` line, and the origin `place` chose."""
    bench = Bench(tmp_path, state=state_with(occupied=UNDER_SOP))
    before = bench.panel("SOP")
    minted = bench.minter().mint(
        bench.offer(skill=MOVE_SKILL), session_id=bench.session.id, now_s=2.0
    )
    assert bench.executed() == [LIST_SKILL]
    assert set(minted) == {"handle_id", "x_m", "y_m"}
    assert minted["x_m"] == pytest.approx(MOVED_TO[0])
    assert minted["y_m"] == pytest.approx(MOVED_TO[1])
    # Somewhere else, and the read did not itself move anything.
    assert (minted["x_m"], minted["y_m"]) != (before[0], before[1])
    assert bench.panel("SOP") == before


def test_two_panels_over_the_cell_is_a_refusal_rather_than_a_guess(tmp_path: Path) -> None:
    """A desk that picked one would move somebody's work half the time."""
    bench = Bench(tmp_path, state=state_with(occupied=UNDER_SOP))
    assert bench.host.set_position("parts", 0.1, 0.2) is True
    with pytest.raises(CannotCompose, match="2 panels"):
        bench.minter().mint(
            bench.offer(skill=MOVE_SKILL), session_id=bench.session.id, now_s=2.0
        )

    # The control: with that panel back where it was, the same offer composes.
    assert bench.host.set_position("parts", 0.5, 0.6) is True
    assert bench.minter().mint(
        bench.offer(skill=MOVE_SKILL), session_id=bench.session.id, now_s=2.0
    )["handle_id"]


def test_every_reason_the_arguments_cannot_be_composed_is_said(tmp_path: Path) -> None:
    """A desk that has not looked, a cell that went away, a full desk, and an unmapped skill."""
    unlooked = Bench(tmp_path / "a")
    with pytest.raises(CannotCompose, match="not looked at the desk"):
        unlooked.minter().mint(
            unlooked.offer(skill=MOVE_SKILL), session_id=unlooked.session.id, now_s=2.0
        )

    bench = Bench(tmp_path / "b", state=state_with(occupied=UNDER_SOP))
    with pytest.raises(CannotCompose, match="no longer has a region called c9-9"):
        bench.minter().mint(
            bench.offer(skill=MOVE_SKILL, detail="c9-9"), session_id=bench.session.id, now_s=2.0
        )
    with pytest.raises(CannotCompose, match="nothing composes arguments for files.list"):
        bench.minter().mint(
            bench.offer(skill="files.list"), session_id=bench.session.id, now_s=2.0
        )

    cluttered = Bench(tmp_path / "c", state=state_with(occupied=EVERY_CELL))
    with pytest.raises(CannotCompose, match="too cluttered"):
        cluttered.minter().mint(
            cluttered.offer(skill=MOVE_SKILL), session_id=cluttered.session.id, now_s=2.0
        )

    # And the one that is not a failure of the desk: the panel is already where it would go, so
    # there is nothing to do and the desk says so rather than moving it zero millimetres.
    settled = Bench(tmp_path / "d", state=state_with(occupied=frozenset()))
    with pytest.raises(CannotCompose, match="already where I would put it"):
        settled.minter().mint(
            settled.offer(skill=MOVE_SKILL), session_id=settled.session.id, now_s=2.0
        )


# --- answering -------------------------------------------------------------------------


def test_going_ahead_on_a_reversible_offer_moves_the_panel_once(
    tmp_path: Path, pilot_on: None
) -> None:
    """A move is undoable, so it happens now — and it happens exactly once."""
    bench = Bench(tmp_path, state=state_with(occupied=UNDER_SOP), pilot=True)
    row = bench.outstanding(bench.offer(skill=MOVE_SKILL))
    assert row.presentation.suggestion_id in "".join(bench.element_ids())

    outcome = bench.answers.accept_outstanding(wire_token=bench.wire, now_s=5.0)
    assert outcome is not None
    assert outcome.acted is True
    assert "Moved" in outcome.spoken_reply
    assert bench.panel("SOP")[:2] == pytest.approx(MOVED_TO)
    assert bench.executed() == [LIST_SKILL, MOVE_SKILL]
    assert bench.ledger.spent_total == 1
    # The ring came off the desk, and the row with it.
    assert bench.runtime.outstanding == ()
    assert bench.element_ids() == set()
    assert bench.kinds() == [PilotEventKind.suggestion_accepted]

    # A second "go ahead" answers an offer that is no longer there.
    assert bench.answers.accept_outstanding(wire_token=bench.wire, now_s=6.0) is None
    assert bench.executed() == [LIST_SKILL, MOVE_SKILL]
    assert bench.ledger.spent_total == 1


def test_advancing_a_procedure_needs_no_second_word(tmp_path: Path, pilot_on: None) -> None:
    """`sop.advance` is reversible too, so the step moves on the word and nothing is held."""
    bench = Bench(tmp_path, pilot=True)
    bench.outstanding(bench.offer(skill=ADVANCE_SKILL))

    outcome = bench.answers.accept_outstanding(wire_token=bench.wire, now_s=10.0)
    assert outcome is not None
    assert outcome.acted is True
    assert bench.step_index() == 1
    assert bench.executed() == [ADVANCE_SKILL]
    assert bench.ledger.held is None
    assert bench.ledger.spent_total == 1
    assert bench.kinds() == [PilotEventKind.suggestion_accepted]


def test_a_held_acceptance_drains_only_after_its_window(
    tmp_path: Path, pilot_on: None
) -> None:
    """The window the pipeline drains every frame, and the take-back it exists for.

    Reached by holding an acceptance directly, because — as the tier test above states — no offer
    this desk can make is `consequential`, so `accept_outstanding` never holds one today. Testing
    the drain against a hold nobody placed would be testing nothing at all.
    """
    bench = Bench(tmp_path, pilot=True)
    offer = bench.offer(skill=ADVANCE_SKILL)
    bench.outstanding(offer)
    bench.hold(offer, at_s=10.0)
    ready_at_s = 10.0 + settings.listen_hold_s

    # Inside the window: nothing runs, and the hold survives to be taken back.
    assert bench.answers.settle_outstanding(wire_token=bench.wire, now_s=11.0) is None
    assert bench.step_index() == 0
    assert bench.executed() == []
    assert bench.ledger.held is not None
    assert bench.kinds() == []

    settled = bench.answers.settle_outstanding(wire_token=bench.wire, now_s=ready_at_s)
    assert settled is not None
    assert settled.acted is True
    assert bench.step_index() == 1
    assert bench.executed() == [ADVANCE_SKILL]
    assert bench.ledger.spent_total == 1
    assert bench.ledger.held is None
    assert bench.runtime.outstanding == ()
    assert bench.element_ids() == set()
    assert bench.kinds() == [PilotEventKind.suggestion_accepted]

    # And nothing is left to drain, so the step does not advance twice.
    assert bench.answers.settle_outstanding(wire_token=bench.wire, now_s=99.0) is None
    assert bench.step_index() == 1


def test_declining_releases_a_held_acceptance(tmp_path: Path, pilot_on: None) -> None:
    """"No, not that" on the offer path: nothing runs, and the budget knows which no it was."""
    bench = Bench(tmp_path, pilot=True)
    offer = bench.offer(skill=ADVANCE_SKILL)
    bench.outstanding(offer)
    bench.hold(offer, at_s=10.0)
    assert bench.ledger.held is not None

    outcome = bench.answers.decline_outstanding("not_now", now_s=11.0)
    assert outcome is not None
    assert outcome.acted is False
    assert outcome.spoken_reply == "Alright — not now."
    assert bench.ledger.held is None
    assert bench.runtime.outstanding == ()
    assert bench.element_ids() == set()
    assert bench.kinds() == [PilotEventKind.suggestion_declined]
    assert bench.declines() == {offer.suggestion.id: DeclineReason.not_now}

    # The window passes and nothing runs, which is the whole point.
    assert bench.answers.settle_outstanding(
        wire_token=bench.wire, now_s=10.0 + settings.listen_hold_s
    ) is None
    assert bench.step_index() == 0
    assert bench.executed() == []
    assert bench.ledger.spent_total == 0


def test_a_desk_that_cannot_compose_spends_nothing_and_says_why(tmp_path: Path) -> None:
    """The refusal reaches the operator, the offer stays up, and the yes is still theirs."""
    bench = Bench(tmp_path, state=state_with(occupied=EVERY_CELL))
    row = bench.outstanding(bench.offer(skill=MOVE_SKILL))
    before = bench.panel("SOP")

    outcome = bench.answers.accept_outstanding(wire_token=bench.wire, now_s=5.0)
    assert outcome is not None
    assert outcome.acted is False
    assert outcome.spoken_reply.startswith(CANNOT_COMPOSE)
    assert "too cluttered" in outcome.spoken_reply
    assert bench.panel("SOP") == before
    assert bench.ledger.spent_total == 0
    assert bench.ledger.held is None
    # Still outstanding: the desk failed, so the offer is not withdrawn on the operator's behalf.
    assert bench.runtime.outstanding == (row,)
    assert bench.executed() == [LIST_SKILL]


def test_nothing_outstanding_and_nobody_armed_are_both_no_answer(tmp_path: Path) -> None:
    """Three different absences, one behaviour: `None`, which the caller reads as no offer."""
    empty = Bench(tmp_path / "a", state=state_with(occupied=UNDER_SOP))
    assert empty.answers.accept_outstanding(wire_token=empty.wire, now_s=5.0) is None
    assert empty.answers.decline_outstanding("not_now", now_s=5.0) is None
    assert empty.answers.settle_outstanding(wire_token=empty.wire, now_s=5.0) is None

    # A suggestion that was said but carried no offer: there is nothing to accept, and declining it
    # still works, because a decline acts on nothing.
    said = Bench(tmp_path / "b", state=state_with(occupied=UNDER_SOP))
    said.outstanding(None)
    assert said.answers.accept_outstanding(wire_token=said.wire, now_s=5.0) is None
    assert said.answers.decline_outstanding("never_again", now_s=5.0) is not None

    # Nobody armed the desk, so the edge has no session to read a principal off.
    unarmed = Bench(tmp_path / "c", state=state_with(occupied=UNDER_SOP), session=False)
    unarmed.outstanding(unarmed.offer(skill=MOVE_SKILL))
    assert unarmed.answers.accept_outstanding(wire_token=unarmed.wire, now_s=5.0) is None
    assert unarmed.executed() == []


def test_the_sink_exists_only_on_a_desk_with_the_feature_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`offer_answers` is `None` by default, so "go ahead" is not recognised at all."""
    bench = Bench(tmp_path)
    assert settings.proactive_enabled is False
    assert offer_answers(bench.context) is None

    monkeypatch.setattr(settings, "proactive_enabled", True)
    answers = offer_answers(bench.context)
    assert isinstance(answers, OfferAnswers)
    assert isinstance(answers, OfferSink)


def test_an_acceptance_acts_as_the_person_who_answered(tmp_path: Path) -> None:
    """The armed session is what acts, so the audit line names its principal and its moment.

    `Acceptance.principal_id` comes off `gateway.session(armed_session_id)`, and the only place
    that is observable from outside is the line the execution wrote — which is the right place for
    it to be observable from.
    """
    bench = Bench(tmp_path, state=state_with(occupied=UNDER_SOP))
    bench.outstanding(bench.offer(skill=ADVANCE_SKILL))
    assert bench.answers.accept_outstanding(wire_token=bench.wire, now_s=10.0) is not None

    executions = [
        line for line in bench.audit.read_all() if line.get("event") == "execute"
    ]
    assert len(executions) == 1
    assert executions[0]["skill"] == ADVANCE_SKILL
    assert executions[0]["principal_id"] == "who"
    assert executions[0]["session_id"] == bench.session.id
    assert executions[0]["at_s"] == 10.0
    assert executions[0]["allowed"] is True
