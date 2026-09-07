"""What each of `GatedPointer`'s six keywords really does when it is omitted.

Three documents and one production comment used to say all six default to a value that
**refuses**. Only `mapping=` does. `commissioning=`, `observations=`, `lock=` and `stop=` are
`if … is not None:` guards, so an omitted one *skips* its gate, and `tolerance_px` is a plain
`2.0` that cannot refuse anything. That shape is deliberate — `None` is a desk with no station
gate, which is every development checkout — but the sentence about it was wrong in the dangerous
direction, and prose is not what should be holding it.

So every claim here is a **pair over the same gate**: the pointer built *without* the keyword does
not refuse for that reason and the sink really is reached, and the same pointer built *with* it
refuses with that reason and the sink is not reached. The with-half is what stops the without-half
passing on a pointer that refuses everything for some unrelated reason; the injection count is
what stops either half passing on a pointer that answers `None` and drives nothing.

The last test closes the loop: `pointer_group` is the single composition site on a running desk,
so what makes the chain complete is that *it* passes all six.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from core.computer.commissioning import NOT_COMMISSIONED, CommissioningRecord
from core.computer.mapping import (
    MAPPING_INACCURATE,
    MAPPING_UNKNOWN,
    MappingBasis,
    PointerMapping,
)
from core.computer.observation import STALE_OBSERVATION, ScreenVersioner, StaleObservation
from core.computer.pointer import (
    CLICK_SKILL,
    FakePointer,
    GatedPointer,
    PointerTarget,
    register,
)
from core.computer.revoke import REVOKED_MESSAGE, EmergencyStop, StopSource
from core.computer.serialize import ACTION_IN_FLIGHT, ActionLock
from core.do.audit import AuditLog
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry, SkillRequest
from core.do.session import Session, SessionStore
from core.do.tokens import Capability

REPO = Path(__file__).resolve().parent.parent

#: One fixed moment. Nothing here reads a clock it then asserts about.
NOW_S = 1_000.0

TARGET = PointerTarget(id="display-0", kind="display", width_px=1920, height_px=1080)
POINT = (100, 200)

SECRET = "correct horse battery staple"
CHEAP = 12

#: Good enough to drive with, so the only thing that can refuse in the tests below is the gate
#: under test. `accuracy_px=1.9` sits inside the default `tolerance_px` of 2.0 and outside a
#: 1.0 handed in explicitly, which is how the tolerance pair is bounded from both sides.
MEASURED = PointerMapping(basis=MappingBasis.identity_verified, scale=1.0, accuracy_px=1.9)


def _session() -> Session:
    salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
    store = SessionStore(
        HashedCredentialStore(
            {
                "who": CredentialRecord(
                    salt_hex=salt_hex,
                    hash_hex=hash_hex,
                    role=Role.admin,
                    display_name="Who",
                    iterations=CHEAP,
                )
            }
        )
    )
    return store.login("who", SECRET, 0.0)


class Bench:
    """One `GatedPointer`, built with exactly the gates a test names and no others.

    `sink`, `policy`, `session=` and `audit=` are the four arguments that are not optional, so
    they are the only things this fixture supplies on its own. Every gate below is passed
    through *only* when a test named it, so an unnamed one really is omitted rather than handed
    in as `None` — which is a different call, even though `GatedPointer` cannot tell them apart.
    """

    def __init__(
        self,
        tmp_path: Path,
        *,
        commissioning: CommissioningRecord | None = None,
        observations: ScreenVersioner | None = None,
        # A sentinel is not needed for `mapping`: `MEASURED` is the default here, and the two
        # tests that want the real default pass `mapping=None` explicitly, which is what
        # omitting it does.
        mapping: PointerMapping | None = MEASURED,
        tolerance_px: float | None = None,
        lock: ActionLock | None = None,
        stop: EmergencyStop | None = None,
    ) -> None:
        self.sink = FakePointer()
        skills = SkillRegistry()
        register(skills)
        self.policy = PolicyEngine(skills, licensed=frozenset({Capability.computer_control}))
        self.session = _session()
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        if tolerance_px is None:
            # `tolerance_px` genuinely omitted, so the 2.0 under test is the constructor's own.
            self.pointer = GatedPointer(
                self.sink,
                self.policy,
                session=self.session,
                audit=self.audit,
                commissioning=commissioning,
                observations=observations,
                mapping=mapping,
                lock=lock,
                stop=stop,
            )
        else:
            self.pointer = GatedPointer(
                self.sink,
                self.policy,
                session=self.session,
                audit=self.audit,
                commissioning=commissioning,
                observations=observations,
                mapping=mapping,
                tolerance_px=tolerance_px,
                lock=lock,
                stop=stop,
            )

    def request(self) -> SkillRequest:
        """A click request carrying a confirmation this policy really minted."""
        arguments: dict[str, str | int] = {
            "target": "handle-1",
            "x_px": POINT[0],
            "y_px": POINT[1],
        }
        unconfirmed = SkillRequest(skill=CLICK_SKILL, arguments=arguments)
        confirmation_id = self.policy.confirmations.issue(self.session.id, unconfirmed, NOW_S)
        return SkillRequest(
            skill=CLICK_SKILL, arguments=arguments, confirmation_id=confirmation_id
        )

    def click(self, *, screen_version: int | None = None) -> str | None:
        return self.pointer.drive(
            self.request(),
            NOW_S,
            target=TARGET,
            action="click",
            path_px=(POINT,),
            screen_version=screen_version,
        )


# --- stop= -------------------------------------------------------------------------------------


def test_omitting_stop_skips_the_emergency_stop_entirely(tmp_path: Path) -> None:
    """An engaged stop that was never handed in cannot refuse anything."""
    stop = EmergencyStop()
    stop.engage(NOW_S, StopSource.spoken)
    assert stop.engaged is True

    without = Bench(tmp_path)
    assert without.click() is None
    assert without.sink.injections == 1

    with_stop = Bench(tmp_path, stop=stop)
    assert with_stop.click() == REVOKED_MESSAGE
    assert with_stop.sink.injections == 0


def test_omitting_stop_makes_revoke_stop_nothing_and_say_so(tmp_path: Path) -> None:
    """The failure the review found: a revocation reporting a stop it did not engage."""
    without = Bench(tmp_path)
    assert without.pointer.revoke(without.request(), NOW_S) is False

    stop = EmergencyStop()
    with_stop = Bench(tmp_path, stop=stop)
    assert with_stop.pointer.revoke(with_stop.request(), NOW_S) is True
    assert stop.engaged is True
    assert stop.engaged_by is StopSource.skill


# --- commissioning= ----------------------------------------------------------------------------


def test_omitting_commissioning_skips_the_station_gate(tmp_path: Path) -> None:
    record = CommissioningRecord()
    assert len(record.missing) == 7

    without = Bench(tmp_path)
    assert without.click() is None
    assert without.sink.injections == 1

    with_record = Bench(tmp_path, commissioning=record)
    assert with_record.click() == NOT_COMMISSIONED
    assert with_record.sink.injections == 0


# --- observations= -----------------------------------------------------------------------------


def test_omitting_observations_accepts_a_coordinate_quoting_no_observation(
    tmp_path: Path,
) -> None:
    """`screen_version=None` is a coordinate read from nothing, and it drives."""
    without = Bench(tmp_path)
    assert without.click(screen_version=None) is None
    assert without.sink.injections == 1

    with_source = Bench(tmp_path, observations=ScreenVersioner())
    refusal = with_source.click(screen_version=None)
    assert refusal is not None
    assert STALE_OBSERVATION in refusal
    assert StaleObservation.never_observed.value in refusal
    assert with_source.sink.injections == 0


def test_omitting_observations_accepts_a_version_this_station_never_issued(
    tmp_path: Path,
) -> None:
    """The other half: a number ahead of the desk's own is refused only when there is a source."""
    without = Bench(tmp_path)
    assert without.click(screen_version=99) is None
    assert without.sink.injections == 1

    versioner = ScreenVersioner()
    versioner.next("a-screen")
    assert versioner.current == 1
    with_source = Bench(tmp_path, observations=versioner)
    refusal = with_source.click(screen_version=99)
    assert refusal is not None
    assert StaleObservation.superseded.value in refusal
    assert with_source.sink.injections == 0
    # And the same source accepts the version it really issued, so the refusal above is about
    # the number rather than about having a source at all.
    fresh = Bench(tmp_path, observations=versioner)
    assert fresh.click(screen_version=1) is None
    assert fresh.sink.injections == 1


# --- lock= -------------------------------------------------------------------------------------


def test_omitting_the_lock_lets_a_second_action_interleave(tmp_path: Path) -> None:
    lock = ActionLock(timeout_s=5.0)
    assert lock.begin("somebody-else", NOW_S) is None
    assert lock.holder == "somebody-else"

    without = Bench(tmp_path)
    assert without.click() is None
    assert without.sink.injections == 1

    with_lock = Bench(tmp_path, lock=lock)
    assert with_lock.click() == ACTION_IN_FLIGHT
    assert with_lock.sink.injections == 0


# --- tolerance_px ------------------------------------------------------------------------------


def test_the_default_tolerance_is_a_permissive_number_and_not_a_refusal(
    tmp_path: Path,
) -> None:
    """2.0 px, so a mapping measured at 1.9 px passes when nobody names a tolerance."""
    without = Bench(tmp_path)
    assert without.click() is None
    assert without.sink.injections == 1

    with_tolerance = Bench(tmp_path, tolerance_px=1.0)
    assert with_tolerance.click() == MAPPING_INACCURATE
    assert with_tolerance.sink.injections == 0


# --- mapping=, the one that really does refuse --------------------------------------------------


def test_mapping_is_the_one_keyword_whose_absence_refuses(tmp_path: Path) -> None:
    without = Bench(tmp_path, mapping=None)
    assert without.click() == MAPPING_UNKNOWN
    assert without.sink.injections == 0

    with_mapping = Bench(tmp_path, mapping=MEASURED)
    assert with_mapping.click() is None
    assert with_mapping.sink.injections == 1


def test_an_all_defaults_gated_pointer_is_inert_only_because_of_the_mapping(
    tmp_path: Path,
) -> None:
    """The sentence the documents now say, asserted rather than described.

    A `GatedPointer` built with nothing but its four required arguments refuses — and the reason
    it gives is `MAPPING_UNKNOWN` and no other. Hand it a measured mapping and the same pointer
    drives, with no station, no observation, no lock and no stop anywhere in the chain.
    """
    # Built with nothing but the four required arguments — not one gate keyword appears in this
    # call, so it is the real default and not a `None` handed in on its behalf.
    sink = FakePointer()
    skills = SkillRegistry()
    register(skills)
    policy = PolicyEngine(skills, licensed=frozenset({Capability.computer_control}))
    session = _session()
    pointer = GatedPointer(
        sink, policy, session=session, audit=AuditLog(tmp_path / "bare.jsonl")
    )
    arguments: dict[str, str | int] = {
        "target": "handle-1",
        "x_px": POINT[0],
        "y_px": POINT[1],
    }
    unconfirmed = SkillRequest(skill=CLICK_SKILL, arguments=arguments)
    request = SkillRequest(
        skill=CLICK_SKILL,
        arguments=arguments,
        confirmation_id=policy.confirmations.issue(session.id, unconfirmed, NOW_S),
    )
    refusal = pointer.drive(
        request, NOW_S, target=TARGET, action="click", path_px=(POINT,), screen_version=None
    )
    assert refusal == MAPPING_UNKNOWN
    for other in (NOT_COMMISSIONED, STALE_OBSERVATION, ACTION_IN_FLIGHT, REVOKED_MESSAGE):
        assert other not in refusal
    assert sink.injections == 0

    mapped = Bench(tmp_path, mapping=MEASURED)
    assert mapped.click(screen_version=None) is None
    assert mapped.sink.injections == 1


# --- the single composition site ----------------------------------------------------------------

#: The six gates, plus the outcome sink `pointer_group` also supplies. Named individually so a
#: renamed keyword fails here rather than quietly dropping out of the call.
BROKER_KEYWORDS = frozenset(
    {
        "commissioning",
        "observations",
        "mapping",
        "tolerance_px",
        "lock",
        "stop",
        "outcomes",
    }
)


def _broker_calls() -> list[ast.Call]:
    source = (REPO / "apps" / "spatial_server" / "pointer_runtime.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "PointerBroker"
    ]


def test_pointer_group_is_the_one_composition_site_and_passes_all_six_gates() -> None:
    """Since five of the six defaults skip their gate, this call is what makes the chain real."""
    calls = _broker_calls()
    assert len(calls) == 1, [ast.dump(call) for call in calls]
    call = calls[0]

    keywords = {keyword.arg for keyword in call.keywords if keyword.arg is not None}
    assert keywords == BROKER_KEYWORDS
    assert len(keywords) == 7
    # Sink, policy and target host are positional, so a keyword count of seven is the gates.
    assert len(call.args) == 3
    # No `**kwargs` splat: a mapping unpacked here would satisfy the set above while a runtime
    # `dict` decided which gates a station actually got.
    assert all(keyword.arg is not None for keyword in call.keywords)
    # And none of the seven is handed a literal `None`, which passes the keyword and skips the
    # gate — indistinguishable from omitting it.
    for keyword in call.keywords:
        assert not (
            isinstance(keyword.value, ast.Constant) and keyword.value.value is None
        ), keyword.arg


def test_the_documents_no_longer_claim_every_keyword_refuses() -> None:
    """The false sentence itself, kept out of the three places it was written.

    A claim in prose cannot be asserted, but its exact wording can be kept out — and the paired
    positive is that each file still discusses the keywords at all, so a renamed or deleted file
    fails here rather than reading as compliance.
    """
    for relative in (
        "CLAUDE.md",
        "docs/STATUS.md",
        "apps/spatial_server/pointer_runtime.py",
    ):
        text = (REPO / relative).read_text(encoding="utf-8")
        assert "defaults to a value that" not in text, relative
        assert "Every one defaults" not in text, relative
        # The paired positive: this file really is the one that talks about the gates.
        assert "tolerance_px" in text, relative
        assert "MAPPING_UNKNOWN" in text, relative


def test_the_revocation_message_offers_a_restart_and_not_a_confirmation() -> None:
    """Stage 13 made revocation restart-only, so the operator-facing string must say that."""
    from core.computer.pointer import REVOKED, REVOKED_WITHOUT_STOP

    assert "restart" in REVOKED.lower()
    assert "confirmed again" not in REVOKED.lower()
    # And the without-a-stop message says what it could not do rather than claiming a station stop.
    assert "restart" in REVOKED_WITHOUT_STOP.lower()
    assert REVOKED_WITHOUT_STOP != REVOKED


def test_stop_host_control_raises_rather_than_asserting_when_there_is_no_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`python -O` strips an `assert`, and the spoken emergency stop must survive it."""
    from unittest.mock import MagicMock

    from apps.spatial_server import computer_runtime
    from apps.spatial_server.computer_runtime import NO_STOP, ComputerRuntime

    runtime = ComputerRuntime()
    context = MagicMock()
    context.computer = runtime
    # `ensure` is what builds the stop, so the only way to reach the guard is to stop it
    # building one. That is a programming error by construction — which is the point: it must
    # be loud, and it must be loud in an optimised build too.
    monkeypatch.setattr(ComputerRuntime, "ensure", lambda self, ctx, now_s=None: None)
    assert runtime.stop is None
    with pytest.raises(RuntimeError, match="emergency stop"):
        computer_runtime.stop_host_control(context, source=StopSource.spoken, now_s=NOW_S)
    assert NO_STOP.startswith("this desk has no emergency stop")

    # The paired positive: with `ensure` intact the same call really does engage the stop.
    built = ComputerRuntime()
    context.computer = built
    monkeypatch.undo()
    monkeypatch.setattr(computer_runtime.settings, "computer_use_enabled", False)
    monkeypatch.setattr(computer_runtime.settings, "computer_display_width_px", None)
    monkeypatch.setattr(computer_runtime.settings, "computer_display_height_px", None)
    computer_runtime.stop_host_control(context, source=StopSource.spoken, now_s=NOW_S)
    assert built.stop is not None
    assert built.stop.engaged is True
    assert built.stop.engagements == 1
