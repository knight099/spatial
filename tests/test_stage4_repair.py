"""Stage 4 Task 9: what the desk does when voice goes wrong.

Every gateway call here goes through the real `DoGateway` over the real SOP skills, so
"the procedure did not move" is a claim about the host's state and not about a mock's
call list. The model is the only fake, because a slow cloud and a broken cloud are the
two things that cannot be arranged honestly in a test.

Three assertions in this file are about something *not* happening — a held action that
did not run, a withdrawal that did not happen, a degradation that was not announced
twice — so each one is paired with the case where it does happen, in the same test.
An implementation that never held, never withdrew or never announced would fail the
other half.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from core.desk_sense.models import (
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.do.registry import SkillRequest, SkillResult
from core.do.untrusted import UntrustedSource, UntrustedText
from core.listen.agent import AgentLimits, BoundedAgent
from core.listen.notice import (
    CANDIDATE_PREFIX,
    DEGRADED_ID,
    MAX_CANDIDATES,
    NARROW_IT_DOWN,
    NOTHING_NUMBERED,
    TRANSCRIPT_ID,
    Candidate,
    DegradedMode,
    DegradedReason,
    Disambiguator,
    NoSuchCandidate,
    SceneStorePresenter,
    candidate_elements,
)
from core.listen.repair import (
    NO_MATCH_OFFLINE,
    HeldAction,
    RepairPhrase,
    RepairPolicy,
    RepairResult,
    TurnLike,
    local_repair,
)
from core.listen.router import FastPathRouter, RouteOutcome, RouteResult
from core.surface.scene import RectMM, Scene, SceneElement
from core.surface.store import SceneStore
from providers.language.base import LanguageModel
from tests.test_stage4_agent import (
    BrokenLanguageModel,
    ScriptedLanguageModel,
    SlowLanguageModel,
)
from tests.test_stage4_router import FakeControl, FakeStatus
from tests.test_stage4_sop_skills import Desk

HOLD_S = 4.0
DEADLINE_S = 0.05
WINDOW_S = 60.0
# Freeform: not a fast phrase under any normalization, so the model is the only thing
# that could answer it. `test_repair_phrases_are_matched_before_any_network_call`
# depends on this reaching the model.
FREEFORM = "tell me about the fixture on the bench in your own words"
UNIT = RectMM(x_mm=0.0, y_mm=0.0, w_mm=10.0, h_mm=10.0)
GOOD_ACCURACY = CalibrationAccuracy(rms_mm=0.8, p95_mm=1.2, inlier_count=40, sample_count=44)
BAD_ACCURACY = CalibrationAccuracy(rms_mm=6.0, p95_mm=9.0, inlier_count=12, sample_count=44)


class SpyPresenter:
    """A `ScenePresenter` that keeps the order things landed in, and the versions.

    The version is what makes "shown before acting" provable: it rises on every show,
    so a transcript that landed at a lower version than the skill call really was on
    the desk first.
    """

    def __init__(self) -> None:
        self.version = 0
        self.shown: list[tuple[int, tuple[str, ...]]] = []
        self.hidden: list[str] = []
        self.withdrawals = 0

    def show(self, *elements: SceneElement) -> int:
        self.version += 1
        self.shown.append((self.version, tuple(element.id for element in elements)))
        return self.version

    def hide(self, *element_ids: str) -> int:
        self.version += 1
        self.hidden.extend(element_ids)
        return self.version

    def withdraw_interactive(self) -> int:
        self.version += 1
        self.withdrawals += 1
        return self.version

    def ids_shown(self, element_id: str) -> int:
        return sum(1 for _version, ids in self.shown if element_id in ids)


class ExecuteSpy:
    """Records the skill and the scene version at the moment the gateway ran it."""

    def __init__(self, desk: Desk, presenter: SpyPresenter | None = None) -> None:
        self._real = desk.gateway.execute
        self._presenter = presenter
        self.calls: list[str] = []
        self.versions: list[int] = []

    def __call__(self, wire_token: str, request: SkillRequest, now_s: float) -> SkillResult:
        self.calls.append(request.skill)
        self.versions.append(0 if self._presenter is None else self._presenter.version)
        return self._real(wire_token, request, now_s)


class Rig:
    """A repair policy over the real gateway, the real router and a real desk state."""

    def __init__(
        self,
        desk: Desk,
        *,
        model: LanguageModel | None = None,
        state: DeskSenseState | None = None,
        with_desk_state: bool = False,
        hold_s: float = HOLD_S,
        deadline_s: float = DEADLINE_S,
    ) -> None:
        self.desk = desk
        self.state = state
        self.presenter = SpyPresenter()
        self.status = FakeStatus()
        self.control = FakeControl()
        self.router = FastPathRouter(desk.gateway, self.status, self.control)
        agent = (
            None
            if model is None
            else BoundedAgent(
                desk.gateway, model, limits=AgentLimits(max_turns=2, deadline_s=5.0)
            )
        )
        self.policy = RepairPolicy(
            desk.gateway,
            self.router,
            agent,
            desk_state=(lambda: self.state) if (with_desk_state or state) else None,
            presenter=self.presenter,
            cloud_deadline_s=deadline_s,
            hold_s=hold_s,
            announce_window_s=WINDOW_S,
        )

    def turn(self, text: str, now_s: float, *, wire: str | None = "") -> TurnLike:
        token = self.desk.wire if wire == "" else wire
        return asyncio.run(
            self.policy.run_turn(text, token, now_s, session_id=self.desk.session.id)
        )

    def step_index(self, at_s: float) -> object:
        """Where the procedure actually is, read through the gateway like anyone else."""
        return self.desk.run("sop.describe", at_s)[2]

    def listen_events(self) -> list[str]:
        return [
            str(line["event"])
            for line in self.desk.audit.read_all()
            if str(line.get("event", "")).startswith("listen_")
        ]


def state_with(
    *occupancies: Occupancy,
    accuracy: CalibrationAccuracy = GOOD_ACCURACY,
    needs_recalibration: bool = False,
) -> DeskSenseState:
    """A desk state with one region per occupancy, each 100 mm square, in a row."""
    regions = tuple(
        SurfaceRegion(
            id=f"r{index}",
            bounds_m=(0.1 * index, 0.2, 0.1, 0.1),
            occupancy=occupancy,
            legibility=0.9,
        )
        for index, occupancy in enumerate(occupancies)
    )
    return DeskSenseState(
        desk_id="desk-1",
        calibration_id="cal-1",
        accuracy=accuracy,
        scale_source=ScaleSource.charuco,
        regions=regions,
        needs_recalibration=needs_recalibration,
    )


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


def test_repair_phrases_are_matched_before_any_network_call(desk: Desk) -> None:
    model = ScriptedLanguageModel([{"say": "the model answered"}])
    rig = Rig(desk, model=model)
    expected = {
        "scratch that": RepairPhrase.discard,
        "no not that": RepairPhrase.discard,
        "undo that": RepairPhrase.undo,
        "stop": RepairPhrase.stop,
        "say that again": RepairPhrase.repeat,
    }
    for at_s, (text, phrase) in enumerate(expected.items(), start=1):
        result = rig.turn(text, float(at_s))
        assert isinstance(result, RepairResult), text
        assert result.phrase is phrase, text
        assert local_repair(text) is phrase
    assert model.calls_made == 0
    # Nothing was even projected: a repair is not a transcript to read back.
    assert rig.presenter.shown == []
    # The other half — freeform text does reach the model, so the count above is a
    # measurement and not the number a model that is never called would show.
    assert rig.turn(FREEFORM, 10.0) is not None
    assert model.calls_made == 1
    assert rig.presenter.ids_shown(TRANSCRIPT_ID) == 1


def test_recognized_text_is_shown_before_the_action_takes_effect(desk: Desk) -> None:
    rig = Rig(desk)
    spy = ExecuteSpy(desk, rig.presenter)
    desk.gateway.execute = spy  # type: ignore[method-assign]
    held = rig.turn("next step", 10.0)
    assert isinstance(held, HeldAction)
    assert held.request.skill == "sop.advance"
    # On the desk, at version 1, with the text the operator has to be able to read.
    assert rig.presenter.shown == [(1, (TRANSCRIPT_ID,))]
    assert spy.calls == []
    assert rig.policy.transcript is not None
    assert rig.policy.transcript.accepted is False
    # Halfway through the window: still nothing has happened on the host.
    assert rig.policy.settle(desk.wire, 10.0 + HOLD_S / 2.0) is None
    assert spy.calls == []
    settled = rig.policy.settle(desk.wire, 10.0 + HOLD_S + 0.1)
    assert isinstance(settled, SkillResult)
    assert settled.ok is True
    assert spy.calls == ["sop.advance"]
    # It ran with the transcript already showing, not before it.
    assert spy.versions == [1]
    assert rig.policy.held is None
    assert rig.policy.transcript is not None
    assert rig.policy.transcript.accepted is True
    # And settling twice does not advance twice.
    assert rig.policy.settle(desk.wire, 20.0) is None
    assert spy.calls == ["sop.advance"]


def test_discard_within_the_hold_window_cancels_the_turn(desk: Desk) -> None:
    rig = Rig(desk)
    spy = ExecuteSpy(desk, rig.presenter)
    desk.gateway.execute = spy  # type: ignore[method-assign]
    assert isinstance(rig.turn("next step", 10.0), HeldAction)
    # A real caller settles on every frame, so the drop has to survive that: mid-window
    # the settle must decline, or the action would already have run by the time the
    # operator got the words out.
    assert rig.policy.settle(desk.wire, 10.0 + HOLD_S / 2.0) is None
    dropped = rig.turn("no not that", 10.0 + HOLD_S / 2.0)
    assert isinstance(dropped, RepairResult)
    assert dropped.phrase is RepairPhrase.discard
    assert dropped.acted is True
    assert rig.policy.held is None
    # The window passing changes nothing now: there is nothing left to run.
    assert rig.policy.settle(desk.wire, 10.0 + HOLD_S + 1.0) is None
    assert spy.calls == []
    del desk.gateway.execute  # read the real step index, not the spy's
    assert rig.step_index(30.0) == 0
    assert "listen_discarded" in rig.listen_events()


def test_discard_after_the_window_falls_back_to_undo(desk: Desk) -> None:
    rig = Rig(desk)
    assert isinstance(rig.turn("next step", 10.0), HeldAction)
    settled = rig.policy.settle(desk.wire, 10.0 + HOLD_S + 0.1)
    assert isinstance(settled, SkillResult)
    assert rig.step_index(15.0) == 1
    # The same words as the test above, later. The timing chose undo, not a cancel.
    undone = rig.turn("no not that", 16.0)
    assert isinstance(undone, RepairResult)
    assert undone.phrase is RepairPhrase.discard
    assert undone.acted is True
    assert rig.step_index(17.0) == 0
    events = rig.listen_events()
    assert "listen_discarded" not in events  # nothing was held to discard
    assert [line["event"] for line in desk.audit.read_all()].count("undo") == 1


def test_cloud_timeout_falls_back_to_fast_paths_within_the_deadline(desk: Desk) -> None:
    model = SlowLanguageModel(delay_s=5.0)
    rig = Rig(desk, model=model, deadline_s=DEADLINE_S)
    started = time.monotonic()
    result = rig.turn(FREEFORM, 10.0)
    elapsed = time.monotonic() - started
    assert model.calls == 1  # it really tried
    assert isinstance(result, DegradedMode)
    assert result.reason is DegradedReason.cloud_slow
    # Bounded both sides: it waited for the deadline, and nothing like the model's 5 s.
    assert DEADLINE_S <= elapsed < 1.0
    # And the desk is still a fast-phrase desk: a table phrase is answered locally.
    spoken = rig.turn("which step am i on", 11.0)
    assert isinstance(spoken, RouteResult)
    assert spoken.outcome is RouteOutcome.fast_path
    assert "Step 1 of 3" in (spoken.spoken_reply or "")
    assert model.calls == 1  # the local answer cost no round trip
    assert rig.presenter.ids_shown(DEGRADED_ID) == 1


def test_guidance_and_touch_keep_working_with_the_cloud_down(desk: Desk) -> None:
    rig = Rig(desk, model=BrokenLanguageModel(), state=state_with(Occupancy.free))
    calibrated = rig.turn("is it calibrated", 10.0)
    assert isinstance(calibrated, RouteResult)
    assert calibrated.outcome is RouteOutcome.fast_path
    assert "Calibration held" in (calibrated.spoken_reply or "")
    assert rig.status.reads == 1
    # Guidance still moves the procedure, held and then run.
    assert isinstance(rig.turn("next step", 11.0), HeldAction)
    assert isinstance(rig.policy.settle(desk.wire, 11.0 + HOLD_S + 0.1), SkillResult)
    assert rig.step_index(16.0) == 1
    # Freeform is the only thing that fails, and it fails with a sentence.
    broken = rig.turn(FREEFORM, 17.0)
    assert isinstance(broken, DegradedMode)
    assert broken.reason is DegradedReason.cloud_unreachable
    # Touch is untouched: an unreachable cloud says nothing about where the desk is,
    # so the interactive elements stay exactly where they were.
    assert rig.presenter.withdrawals == 0


def test_ambiguous_reference_numbers_physical_objects_not_ui_elements() -> None:
    # Five interactive rectangles the desk drew, and two things actually on the bench.
    store = SceneStore()
    store.set_scene(
        Scene(
            elements=tuple(
                SceneElement(
                    id=f"panel-{index}",
                    kind="rect",
                    bounds=RectMM(x_mm=10.0 * index, y_mm=10.0, w_mm=50.0, h_mm=50.0),
                    interactive=True,
                )
                for index in range(5)
            )
        )
    )
    assert len(store.scene.elements) == 5
    state = state_with(
        Occupancy.occupied, Occupancy.free, Occupancy.occupied, Occupancy.unknown
    )
    disambiguator = Disambiguator(lambda: state)
    referent = UntrustedText(value="that one", source=UntrustedSource.user_speech)
    candidates = disambiguator.candidates(referent)
    # Two, because two regions are occupied — not five, and not four.
    assert [candidate.index for candidate in candidates] == [1, 2]
    assert [candidate.region_id for candidate in candidates] == ["r0", "r2"]
    assert all(not candidate.region_id.startswith("panel") for candidate in candidates)
    # The marker sits on the object, in desk millimetres: region r0 spans 0–100 mm.
    assert candidates[0].centroid_mm == (50.0, 250.0)
    elements = candidate_elements(candidates)
    assert [element.id for element in elements] == [
        f"{CANDIDATE_PREFIX}1",
        f"{CANDIDATE_PREFIX}2",
    ]
    assert {element.kind for element in elements} == {"ring"}
    assert [element.content for element in elements] == ["1", "2"]
    # An empty bench numbers nothing, rather than numbering the desk's own panels.
    assert Disambiguator(lambda: None).candidates(referent) == ()
    assert Disambiguator(lambda: state_with(Occupancy.free)).spoken_prompt() == NOTHING_NUMBERED


def test_candidates_are_capped_and_the_cap_is_spoken() -> None:
    crowded = state_with(*([Occupancy.occupied] * (MAX_CANDIDATES + 3)))
    disambiguator = Disambiguator(lambda: crowded)
    referent = UntrustedText(value="that one", source=UntrustedSource.camera_ocr)
    candidates = disambiguator.candidates(referent)
    assert len(candidates) == MAX_CANDIDATES
    assert candidates[-1].index == MAX_CANDIDATES
    assert disambiguator.truncated is True
    assert disambiguator.spoken_prompt() == NARROW_IT_DOWN
    # The other half: under the cap nothing is dropped and the count is spoken.
    sparse = Disambiguator(lambda: state_with(Occupancy.occupied, Occupancy.occupied))
    assert len(sparse.candidates(referent)) == 2
    assert sparse.truncated is False
    prompt = sparse.spoken_prompt()
    assert prompt != NARROW_IT_DOWN
    assert "2" in prompt


def test_resolving_a_number_with_no_candidate_is_refused_not_guessed() -> None:
    state = state_with(Occupancy.occupied, Occupancy.occupied)
    disambiguator = Disambiguator(lambda: state)
    disambiguator.candidates(UntrustedText(value="that", source=UntrustedSource.user_speech))
    assert disambiguator.resolve(2).region_id == "r1"
    for absent in (3, 7):
        with pytest.raises(NoSuchCandidate) as refusal:
            disambiguator.resolve(absent)
        # The refusal says how many there were, so the operator can choose again.
        assert f"no number {absent}" in str(refusal.value)
        assert "2 thing" in str(refusal.value)
    # Nothing numbered at all still refuses rather than resolving to the only object.
    empty = Disambiguator(lambda: None)
    empty.candidates(UntrustedText(value="that", source=UntrustedSource.user_speech))
    with pytest.raises(NoSuchCandidate):
        empty.resolve(1)


def test_calibration_lost_withdraws_interactive_elements_and_holds_the_procedure(
    desk: Desk,
) -> None:
    lost = state_with(Occupancy.free, accuracy=BAD_ACCURACY, needs_recalibration=True)
    rig = Rig(desk, state=lost)
    blocked = rig.turn("next step", 10.0)
    assert isinstance(blocked, DegradedMode)
    assert blocked.reason is DegradedReason.calibration_lost
    assert rig.policy.held is None
    assert rig.policy.settle(desk.wire, 20.0) is None
    assert rig.step_index(21.0) == 0  # the procedure held where it was
    assert rig.presenter.withdrawals == 1
    assert rig.presenter.ids_shown(DEGRADED_ID) == 1
    # The other half: a calibrated desk holds the action instead, and withdraws nothing.
    rig.state = state_with(Occupancy.free, accuracy=GOOD_ACCURACY)
    assert isinstance(rig.turn("next step", 30.0), HeldAction)
    assert rig.presenter.withdrawals == 1
    # And withdrawal over the real presenter keeps everything that is not interactive.
    store = SceneStore()
    store.set_scene(
        Scene(
            elements=(
                SceneElement(id="target", kind="ring", bounds=UNIT, interactive=True),
                SceneElement(id="notice", kind="text", bounds=UNIT, content="hello"),
            )
        )
    )
    version = SceneStorePresenter(store).withdraw_interactive()
    assert version > 1
    assert [element.id for element in store.scene.elements] == ["notice"]


def test_degraded_mode_is_announced_once_not_per_utterance(desk: Desk) -> None:
    rig = Rig(desk, model=BrokenLanguageModel())
    first = rig.turn(FREEFORM, 10.0)
    assert isinstance(first, DegradedMode)
    assert first.announced is True
    assert first.spoken_reply != ""
    for at_s in (11.0, 12.0, 20.0):
        again = rig.turn(FREEFORM, at_s)
        assert isinstance(again, RouteResult), at_s
        # The actionable half, not the complaint again.
        assert again.spoken_reply == NO_MATCH_OFFLINE
    assert rig.listen_events().count("listen_degraded") == 1
    # The notice is projected every time even so: an operator who walked up a minute
    # later still has to be able to see why the desk is refusing.
    assert rig.presenter.ids_shown(DEGRADED_ID) == 4
    # Past the window it is said aloud again, which is what makes the count above real.
    later = rig.turn(FREEFORM, 10.0 + WINDOW_S + 1.0)
    assert isinstance(later, DegradedMode)
    assert later.announced is True
    assert rig.listen_events().count("listen_degraded") == 2


def test_candidate_labels_are_untrusted() -> None:
    state = state_with(Occupancy.occupied)
    referent = UntrustedText(value="the <b>red</b> one", source=UntrustedSource.camera_ocr)
    candidate = Disambiguator(lambda: state).candidates(referent)[0]
    assert isinstance(candidate, Candidate)
    assert isinstance(candidate.label, UntrustedText)
    # The source travels with it: a label built from camera text is camera text.
    assert candidate.label.source is UntrustedSource.camera_ocr
    with pytest.raises(TypeError):
        str(candidate.label)  # the guard: an untrusted label cannot become a string
    assert "the <b>red</b> one" in candidate.label.as_display_text()
    assert "untrusted" in candidate.label.for_prompt()
    # And the region id is in there, so the label says which object it names.
    assert "r0" in candidate.label.as_display_text()


def test_every_degradation_and_repair_is_audited(desk: Desk) -> None:
    rig = Rig(desk, model=BrokenLanguageModel(), with_desk_state=True)
    assert isinstance(rig.turn("next step", 10.0), HeldAction)  # listen_action_held
    assert isinstance(rig.turn("scratch that", 11.0), RepairResult)  # listen_discarded
    assert isinstance(rig.turn("stop", 12.0), RepairResult)  # listen_stopped
    assert isinstance(rig.turn("undo", 13.0), RepairResult)  # listen_undo_failed
    assert isinstance(rig.turn(FREEFORM, 14.0), DegradedMode)  # listen_degraded
    # A held action nobody armed: audited as a refusal rather than silently dropped.
    assert isinstance(rig.turn("next step", 20.0), HeldAction)
    assert rig.policy.settle(None, 20.0 + HOLD_S + 0.1) is None
    assert rig.listen_events() == [
        "listen_action_held",
        "listen_discarded",
        "listen_stopped",
        "listen_undo_failed",
        "listen_degraded",
        "listen_action_held",
        "listen_held_action_unarmed",
    ]
    # Every line carries the four fields a reader needs, and says whether it was allowed.
    lines = [line for line in desk.audit.read_all() if str(line["event"]).startswith("listen_")]
    assert all({"at_s", "event", "reason", "allowed"} <= set(line) for line in lines)
    assert [line["allowed"] for line in lines] == [True, True, True, False, False, True, False]
