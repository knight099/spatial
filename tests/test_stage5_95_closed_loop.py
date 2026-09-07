"""Stage 5.95 Task 4: spoken → gateway → verifier → answer, with no model in it.

This is the alpha's loop minus the hardware. What it proves is that a phrase reaches
`verify.check` through the audited gateway, that the verdict recorded is the service's
own, and that the phrase buys no authority: with nothing armed, the same words produce a
refusal and the record stays empty.

The station is the Stage 5.5 one, deliberately — a real gateway, a real registry, a real
`VerificationService` over a simulated desk. A second fake gateway here would prove the
phrase table matches itself.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from core.do.registry import SkillRegistry
from core.do.risk import RiskTier
from core.do.skills import register_builtin_skills
from core.do.tokens import Capability
from core.do.untrusted import UntrustedSource, UntrustedText
from core.listen.models import Utterance
from core.listen.phrases import PhraseKind, lookup, normalize
from core.listen.router import FastPathRouter, RouteOutcome
from core.simulation.desk import VirtualDesk
from core.verify import skills as verify_skills
from core.verify.evidence import EvidenceStore
from core.verify.models import Outcome
from core.verify.skills import CHECK_SKILL
from tests.test_stage4_router import FakeStatus
from tests.test_stage5_5_service import STEM_STEP, FakeDesk, Station, open_record
from tests.test_stage5_markers import CAMERA, DESK, PROJECTOR, calibration_for

SPOKEN = "check this step"


class _NoControl:
    """The router wants a `ControlSink`; nothing here says a control phrase."""

    def stop(self) -> None: ...

    def cancel_turn(self) -> None: ...

    def mute(self) -> None: ...

    def unmute(self) -> None: ...

    def repeat(self) -> str | None:
        return None


def _utterance(at_s: float) -> Utterance:
    return Utterance(
        text=UntrustedText(value=SPOKEN, source=UntrustedSource.user_speech),
        confidence=1.0,
        started_at_s=at_s,
        ended_at_s=at_s,
        engine="typed",
    )


@pytest.fixture
def desk() -> FakeDesk:
    """The Stage 5.5 desk, built here rather than imported: a fixture is not importable
    without aliasing it, and one line of construction is cheaper than that."""
    virtual = VirtualDesk(DESK, CAMERA, PROJECTOR, noise_sigma=1.0)
    return FakeDesk(
        virtual, calibration_for(virtual, calibration_id="cal-verify"), EvidenceStore()
    )


@pytest.fixture
def registry() -> SkillRegistry:
    """Both halves: the builtins, and the verify family `do_runtime` registers beside them."""
    built = SkillRegistry()
    register_builtin_skills(built)
    verify_skills.register(built)
    return built


def test_the_phrase_table_can_ask_for_a_check() -> None:
    phrase = lookup(normalize(SPOKEN))
    assert phrase is not None
    assert phrase.kind is PhraseKind.gateway
    # The literal in the table must be the constant the skill is registered under. The table
    # holds a string because `core/listen/phrases.py` imports no skill module; this assertion
    # is what stops a rename from silently turning the phrase into an unknown skill.
    assert phrase.skill == CHECK_SKILL
    assert phrase.arguments == {}


def test_the_phrase_names_the_capability_the_skill_requires(registry: SkillRegistry) -> None:
    phrase = lookup(normalize(SPOKEN))
    assert phrase is not None
    spec = registry.get(CHECK_SKILL)
    assert phrase.capability is Capability.verify_record
    assert phrase.capability in spec.capabilities
    # Reversible, not consequential: a spoken phrase cannot carry a confirmation, so a
    # consequential skill reached this way would be refused every time it was asked for.
    assert spec.tier is RiskTier.reversible


def test_a_spoken_check_reaches_the_service_and_records_its_verdict(
    tmp_path: Path, desk: FakeDesk
) -> None:
    station = Station(tmp_path, desk)
    station.start(1.0)
    desk.show(STEM_STEP)
    desk.now_s = 2.0
    router = FastPathRouter(station.gateway, FakeStatus(), _NoControl())

    routed = router.route(_utterance(2.0), station.wire, 2.0)

    assert routed.outcome is RouteOutcome.fast_path
    assert routed.skill_result is not None
    assert routed.skill_result.ok is True
    entries = open_record(station).entries
    assert len(entries) == 1
    # The reply names the outcome the *service* reached, not a word this test chose: the
    # step really is done, so the verdict is a PASS and the desk says so.
    assert entries[0].verdict.outcome is Outcome.PASS
    assert routed.skill_result.data["outcome"] == Outcome.PASS.value
    assert routed.spoken_reply is not None
    assert Outcome.PASS.value in routed.spoken_reply or "pass" in routed.spoken_reply.casefold()


def test_the_spoken_path_cannot_mint_a_verdict(tmp_path: Path, desk: FakeDesk) -> None:
    """No token, no verdict. The phrase carries no authority of its own, and the record is
    where that is provable — a refusal that still appended an entry would be the whole
    Stage 5.5 → 6A gate broken by a table of strings."""
    station = Station(tmp_path, desk)
    station.start(1.0)
    desk.show(STEM_STEP)
    desk.now_s = 2.0
    router = FastPathRouter(station.gateway, FakeStatus(), _NoControl())

    routed = router.route(_utterance(2.0), None, 2.0)

    assert routed.outcome is RouteOutcome.unarmed
    assert routed.skill_result is None
    assert open_record(station).entries == ()
    # The control: the identical call with the token does record one, so the emptiness above
    # is the refusal and not a station that could never have checked anything.
    armed = router.route(_utterance(3.0), station.wire, 3.0)
    assert armed.outcome is RouteOutcome.fast_path
    assert len(open_record(station).entries) == 1
