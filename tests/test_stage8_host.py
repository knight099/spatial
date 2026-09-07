"""Stage 8 Task 4: supervising a third-party app, and what its output is allowed to become.

Every claim here is written so that the value you would see if the guard did nothing lies *outside*
the passing range, which for this module mostly means asserting geometry and counts rather than
"it was refused":

- **The grant is an intersection.** Each of the three narrowing terms is made the *smallest* in turn
  and the result asserted by value, so an implementation that unioned any pair fails on two of the
  three cases rather than on none.
- **Clipping is asserted as millimetres.** An element twice its panel's width comes back with the
  panel's own right edge, not merely "not rejected": a host that passed the bounds through
  unchanged would satisfy a truthiness assertion and fail this one.
- **A slow app is measured, not described.** `tick` is timed against a `call_timeout_s` of 50 ms
  with a process that takes a second, and the previous frame's elements are asserted to still be
  there by id — a host that awaited would blow the upper bound, and one that cleared the frame
  would blow the lower.
- **The flood is counted exactly.** 10,000 lines against a 60/s ceiling leaves 60 handled and 9,940
  dropped, both asserted as numbers, so a host that stopped reading early is as red as one that
  read everything.
- **The subprocess half runs a real child.** The environment test launches a Python that prints its
  own `os.environ`, so it asserts what a child actually got rather than what a dictionary said; the
  termination test launches one that ignores SIGTERM, so SIGKILL is the only thing that can end it.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.brokers.files import FileBroker
from core.do.gateway import DoGateway
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry, SkillRequest
from core.do.session import SessionStore
from core.do.skills import files as file_skills
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter
from core.do.undo import UndoJournal
from core.sdk.bundle import Bundle
from core.sdk.host import (
    KINDS,
    Z_BAND,
    AppHost,
    AppTimeout,
    FakeAppProcess,
    app_capabilities,
    clip_to_panel,
    element_z,
    scene_elements,
)
from core.sdk.limits import AppLimits, AppStatus, RateLimiter
from core.sdk.manifest import API_VERSION, FORBIDDEN_CAPABILITIES, AppId, AppManifest
from core.sdk.protocol import (
    MAX_ELEMENTS_PER_PANEL,
    MAX_MESSAGE_BYTES,
    AppElement,
    AppElementKind,
    AppInputEvent,
    AppInputKind,
    CallSkill,
    Input,
    Log,
    LogLevel,
    Ready,
    SetPanelElements,
    SkillResult,
    Started,
    Stopping,
    decode,
    encode,
)
from core.shell.models import Panel, PanelKind
from core.surface.scene import RectMM
from providers.apps.subprocess import DEFAULT_PATH, SubprocessApp, app_environment

SECRET = "correct horse battery staple"
CHEAP = 12
TOKEN_SECRET = b"sixteen bytes at least, honestly"

#: The panel the app under test is given: not at the desk origin, so an implementation that forgot
#: to offset produces bounds that are wrong by 100 mm rather than merely "different".
PANEL = Panel(
    id="panel-app",
    kind=PanelKind.status,
    title="Demo",
    bounds_mm=RectMM(x_mm=100.0, y_mm=50.0, w_mm=200.0, h_mm=150.0),
    z=3,
)

#: Every secret name a desk holds, from Stage 3's signing key to Stage 5.5's records. None of them
#: may reach a child, and the list is here so a new one added to the platform shows up as a gap.
SECRET_NAMES = (
    "SPATIAL_DO_TOKEN_SECRET",
    "SPATIAL_LICENCE_SECRET",
    "SPATIAL_PILOT_TELEMETRY_SALT",
    "SPATIAL_VERIFY_SEAL_SECRET",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "ANTHROPIC_API_KEY",
)


def manifest(
    *,
    app_id: str = "acme.demo",
    requested: frozenset[Capability] = frozenset({Capability.files_read}),
) -> AppManifest:
    return AppManifest(
        app_id=app_id,
        name="Demo",
        version="1.0.0",
        api_version=API_VERSION,
        requested=requested,
        author="Acme",
        description="A panel that does one thing.",
    )


def bundle(**kwargs: object) -> Bundle:
    """A bundle with no files: `AppHost` reads the manifest and nothing else off one."""
    return Bundle(
        manifest=manifest(**kwargs),  # type: ignore[arg-type]  # keyword pass-through
        content_hash="0" * 64,
        files={},
    )


def credentials(role: Role = Role.operator) -> HashedCredentialStore:
    salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
    return HashedCredentialStore(
        {
            "who": CredentialRecord(
                salt_hex=salt_hex,
                hash_hex=hash_hex,
                role=role,
                display_name="Who",
                iterations=CHEAP,
            )
        }
    )


class Desk:
    """A real gateway with the real file skills, so a refusal here is the platform's refusal."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        role: Role = Role.operator,
        licensed: frozenset[Capability] = EVERY_CAPABILITY,
    ) -> None:
        self.role = role
        self.licensed = licensed
        self.registry = SkillRegistry()
        file_skills.register(self.registry)
        self.policy = PolicyEngine(self.registry, licensed=licensed)
        self.root = tmp_path / "files"
        self.root.mkdir()
        brokers: dict[str, ResourceBroker] = {"files": FileBroker(self.root)}
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        self.gateway = DoGateway(
            SessionStore(credentials(role)),
            TokenMinter(TOKEN_SECRET),
            self.registry,
            self.policy,
            brokers,
            self.audit,
            UndoJournal(),
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)

    def host(
        self,
        process: FakeAppProcess,
        *,
        requested: frozenset[Capability] = frozenset({Capability.files_read}),
        granted: frozenset[Capability] = frozenset({Capability.files_read}),
        app_id: str = "acme.demo",
        limits: AppLimits | None = None,
        panel: Panel = PANEL,
    ) -> AppHost:
        return AppHost(
            bundle(app_id=app_id, requested=requested),
            process,
            self.gateway,
            self.registry,
            wire_token=self.wire,
            panel=panel,
            granted=granted,
            role=self.role,
            licensed=self.licensed,
            limits=limits,
        )

    def audit_text(self) -> str:
        return "".join(str(entry) for entry in self.audit.read_all())


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


async def started(desk: Desk, **kwargs: object) -> tuple[AppHost, FakeAppProcess]:
    """A host whose app has already said `ready`, so every test below starts from `running`."""
    process = FakeAppProcess()
    process.queue(Ready(api_version=API_VERSION))
    host = desk.host(process, **kwargs)  # type: ignore[arg-type]  # keyword pass-through
    await host.start()
    assert host.status is AppStatus.running, host.last_error
    return host, process


def replies(process: FakeAppProcess) -> list[SkillResult]:
    """Every skill answer the host has sent, narrowed by `isinstance` so mypy needs no cast."""
    answers: list[SkillResult] = []
    for line in process.sent:
        message = decode(line)
        if isinstance(message, SkillResult):
            answers.append(message)
    return answers


def last_reply(process: FakeAppProcess) -> SkillResult:
    answers = replies(process)
    assert answers, "the host sent no skill answer at all"
    return answers[-1]


def draw(*elements: AppElement) -> SetPanelElements:
    return SetPanelElements(panel_id=PANEL.id, elements=elements)


def box(
    element_id: str = "root",
    *,
    x: float = 10.0,
    y: float = 20.0,
    w: float = 30.0,
    h: float = 40.0,
    z: int = 0,
) -> AppElement:
    return AppElement(
        id=element_id,
        kind=AppElementKind.rect,
        bounds_mm=RectMM(x_mm=x, y_mm=y, w_mm=w, h_mm=h),
        z=z,
    )


# --- The grant -------------------------------------------------------------------------


def test_effective_capabilities_are_an_intersection() -> None:
    """Each term made smallest in turn. A union of any pair fails two of these three."""
    asked = manifest(requested=frozenset({Capability.files_read, Capability.files_list}))

    # The manifest is the smallest term.
    assert app_capabilities(
        asked, EVERY_CAPABILITY, Role.admin, EVERY_CAPABILITY
    ) == frozenset({Capability.files_read, Capability.files_list})

    # The person's grant is the smallest term: the manifest asked for two and got one.
    assert app_capabilities(
        asked, frozenset({Capability.files_read}), Role.admin, EVERY_CAPABILITY
    ) == frozenset({Capability.files_read})

    # The role is the smallest term: `files.delete` is an approver's, never an operator's.
    delete = manifest(requested=frozenset({Capability.files_read, Capability.files_delete}))
    assert app_capabilities(
        delete, EVERY_CAPABILITY, Role.operator, EVERY_CAPABILITY
    ) == frozenset({Capability.files_read})
    # And the paired positive: the same request to the role that does have it.
    assert app_capabilities(delete, EVERY_CAPABILITY, Role.approver, EVERY_CAPABILITY) == frozenset(
        {Capability.files_read, Capability.files_delete}
    )

    # The licence is the smallest term.
    assert app_capabilities(
        asked, EVERY_CAPABILITY, Role.admin, EVERY_CAPABILITY - {Capability.files_list}
    ) == frozenset({Capability.files_read})


def test_the_unaskable_set_is_subtracted_whatever_the_other_three_say() -> None:
    """An admin, a total licence and a total grant still cannot hand an app the forbidden set.

    The manifest is built with `model_construct`, deliberately: `AppManifest` refuses a forbidden
    request at validation, so a *validated* manifest can never exercise the fourth term and a test
    using one asserts an intersection with nothing. What this asserts is the second half of the
    belt-and-braces — that a request which reached the host by some other route than a load is
    still subtracted — and it can only be reached by constructing the manifest a loader would
    reject.
    """
    asked = AppManifest.model_construct(
        api_version=API_VERSION,
        app_id=AppId("com.example.demo"),
        name="Demo",
        version="1.0.0",
        entrypoint=("python3", "app.py"),
        requested=frozenset(
            {Capability.files_read, Capability.verify_record, Capability.input_inject}
        ),
        panel=None,
    )
    assert asked.requested & FORBIDDEN_CAPABILITIES, "the bypass produced a legal manifest"
    everything = app_capabilities(asked, EVERY_CAPABILITY, Role.admin, EVERY_CAPABILITY)
    # Exactly the grantable part survives, and the two unaskable ones do not.
    assert everything == frozenset({Capability.files_read})
    assert everything & FORBIDDEN_CAPABILITIES == frozenset()
    # The paired positive over the whole enum: the forbidden set is non-empty, so the assertion
    # above is subtracting something rather than intersecting with nothing.
    assert len(FORBIDDEN_CAPABILITIES) == 6


async def test_the_app_is_told_the_effective_grant_and_not_what_it_asked_for(desk: Desk) -> None:
    host, process = await started(
        desk,
        requested=frozenset({Capability.files_read, Capability.files_list}),
        granted=frozenset({Capability.files_read}),
    )
    assert host.granted == frozenset({Capability.files_read})
    first = decode(process.sent[0])
    assert isinstance(first, Started)
    assert first.capabilities == frozenset({Capability.files_read})
    assert first.size_mm == (200.0, 150.0)
    assert first.panel_id == PANEL.id


# --- Skill calls -----------------------------------------------------------------------


async def test_a_skill_call_outside_the_grant_is_refused_and_audited(tmp_path: Path) -> None:
    """Refused by the host, and independently by the gateway. One check is one bug from none."""
    # The licence itself withholds `files.write`, so the same call is outside the host's grant and
    # outside the token's — which is how both halves can be exercised with one skill name.
    desk = Desk(tmp_path, licensed=EVERY_CAPABILITY - {Capability.files_write})
    host, process = await started(
        desk,
        requested=frozenset({Capability.files_read, Capability.files_write}),
        granted=frozenset({Capability.files_read, Capability.files_write}),
    )
    assert host.granted == frozenset({Capability.files_read})

    process.queue(CallSkill(call_id="c1", skill="files.write", arguments={"name": "x", "text": "y"}))
    await host.tick(1.0)

    reply = last_reply(process)
    assert reply.ok is False
    assert "files.write" in str(reply.error)
    # Nothing was written: the host stopped before the gateway was asked.
    assert list(desk.root.iterdir()) == []

    # And now the gateway, asked the same thing directly with the same token.
    direct = desk.gateway.execute(
        desk.wire, SkillRequest(skill="files.write", arguments={"name": "x", "text": "y"}), 1.0
    )
    assert direct.ok is False
    assert list(desk.root.iterdir()) == []
    assert "files.write" in desk.audit_text()


async def test_a_granted_skill_call_reaches_the_gateway_and_comes_back(desk: Desk) -> None:
    """The paired positive for the refusal above, so that path is known to work at all."""
    (desk.root / "note.txt").write_text("hello", encoding="utf-8")
    host, process = await started(desk)
    process.queue(CallSkill(call_id="c1", skill="files.list", arguments={}))
    await host.tick(1.0)
    # `files.list` needs `files.list`, which this app was not granted: refused.
    assert last_reply(process).ok is False

    host, process = await started(
        desk,
        requested=frozenset({Capability.files_list}),
        granted=frozenset({Capability.files_list}),
    )
    process.queue(CallSkill(call_id="c2", skill="files.list", arguments={}))
    await host.tick(1.0)
    reply = last_reply(process)
    assert reply.ok is True
    assert reply.call_id == "c2"


async def test_an_unknown_skill_and_a_nested_argument_are_both_refused(desk: Desk) -> None:
    host, process = await started(desk)
    process.queue(
        CallSkill(call_id="c1", skill="files.invent", arguments={}),
        CallSkill(call_id="c2", skill="files.read", arguments={"handle_id": {"nested": 1}}),
        CallSkill(call_id="c3", skill="files.read", arguments={"handle_id": "still-not-a-handle"}),
    )
    await host.tick(1.0)
    answers = replies(process)
    assert [reply.call_id for reply in answers] == ["c1", "c2", "c3"]
    assert [reply.ok for reply in answers] == [False, False, False]
    assert "no skill" in str(answers[0].error)
    assert "nested" in str(answers[1].error)
    # c3 was a well-formed call the app was granted; the *broker* refused the handle.
    assert host.status is AppStatus.running


async def test_the_app_cannot_read_outside_its_data_directory(desk: Desk) -> None:
    """Unrepresentable first, and blocked by the broker as belt and braces."""
    # There is no path field anywhere an app can write: every route into the host is a message,
    # and no message annotation names a path.
    for message in (SetPanelElements, CallSkill, Log, Ready):
        for name, field in message.model_fields.items():
            assert "path" not in name and "file" not in name and "dir" not in name
            assert "Path" not in str(field.annotation)

    host, process = await started(
        desk,
        requested=frozenset({Capability.files_read}),
        granted=frozenset({Capability.files_read}),
    )
    outside = str(Path(__file__).resolve().parents[1] / "pyproject.toml")
    process.queue(
        CallSkill(call_id="c1", skill="files.read", arguments={"handle_id": outside}),
        CallSkill(call_id="c2", skill="files.read", arguments={"handle_id": "../other-app/x"}),
    )
    await host.tick(1.0)
    answers = replies(process)
    assert len(answers) == 2
    assert [reply.ok for reply in answers] == [False, False]
    # The refusal is the broker's — an unminted handle — and it carries none of the file. The
    # path itself comes back because the app is the one who sent it.
    contents = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert "[project]" in contents
    for reply in answers:
        error = str(reply.error)
        assert "files.read failed" in error
        assert "[project]" not in error


async def test_skill_calls_are_rate_limited_per_minute(desk: Desk) -> None:
    limits = AppLimits(max_skill_calls_per_minute=3)
    host, process = await started(
        desk,
        requested=frozenset({Capability.files_list}),
        granted=frozenset({Capability.files_list}),
        limits=limits,
    )
    process.queue(
        *(CallSkill(call_id=f"c{index}", skill="files.list") for index in range(5))
    )
    await host.tick(10.0)
    answers = replies(process)
    assert [reply.ok for reply in answers] == [True, True, True, False, False]
    assert "3 skills a minute" in str(answers[4].error)

    # A minute later the allowance is back, which is what makes the refusal a window and not a cap.
    process.queue(CallSkill(call_id="later", skill="files.list"))
    await host.tick(80.0)
    assert last_reply(process).ok is True


# --- Translation -----------------------------------------------------------------------


def test_elements_are_clipped_to_the_panel() -> None:
    """Clipped, not rejected, and the geometry is asserted rather than its existence."""
    wide = box("wide", x=0.0, y=0.0, w=400.0, h=300.0)
    (element,) = scene_elements("acme.demo", PANEL, [wide])
    # The panel is 200 x 150 at (100, 50); the app asked for twice that from its own origin.
    assert element.bounds == RectMM(x_mm=100.0, y_mm=50.0, w_mm=200.0, h_mm=150.0)

    # Half outside keeps the half inside.
    (half,) = scene_elements("acme.demo", PANEL, [box("half", x=150.0, y=0.0, w=100.0, h=10.0)])
    assert half.bounds == RectMM(x_mm=250.0, y_mm=50.0, w_mm=50.0, h_mm=10.0)

    # Negative panel-local coordinates are clipped at the near edge, not offset backwards.
    (behind,) = scene_elements("acme.demo", PANEL, [box("behind", x=-40.0, y=-30.0, w=60.0, h=50.0)])
    assert behind.bounds == RectMM(x_mm=100.0, y_mm=50.0, w_mm=20.0, h_mm=20.0)

    # And entirely outside is dropped rather than becoming a sliver at the edge.
    assert scene_elements("acme.demo", PANEL, [box("gone", x=500.0, y=500.0, w=10.0, h=10.0)]) == ()
    assert clip_to_panel(PANEL.bounds_mm, RectMM(x_mm=500.0, y_mm=0.0, w_mm=1.0, h_mm=1.0)) is None
    # The paired positive: the same rectangle one millimetre inside survives.
    assert clip_to_panel(PANEL.bounds_mm, RectMM(x_mm=199.0, y_mm=0.0, w_mm=1.0, h_mm=1.0)) == RectMM(
        x_mm=299.0, y_mm=50.0, w_mm=1.0, h_mm=1.0
    )


def test_element_ids_are_namespaced() -> None:
    """Two apps using `root` cannot collide, which is what `SceneStore` would refuse."""
    first = scene_elements("acme.demo", PANEL, [box("root")])
    second = scene_elements("other.app", PANEL, [box("root")])
    assert first[0].id == "app-acme.demo-root"
    assert second[0].id == "app-other.app-root"
    assert first[0].id != second[0].id


def test_an_app_cannot_raise_its_own_z() -> None:
    """A huge `z` lands inside the panel's band, so an app cannot draw over the desk's own UI."""
    # The protocol's grammar already bounds `z` at 99; the host reduces regardless, because the
    # band is what keeps two panels' stacks from interleaving.
    assert element_z(PANEL.z, 10_000) == PANEL.z * Z_BAND + Z_BAND - 1
    assert element_z(PANEL.z, -5) == PANEL.z * Z_BAND
    assert element_z(PANEL.z, 7) == PANEL.z * Z_BAND + 7
    # A panel one band higher is above every z the panel below can reach.
    assert element_z(PANEL.z + 1, 0) > element_z(PANEL.z, Z_BAND - 1)
    (element,) = scene_elements("acme.demo", PANEL, [box("top", z=99)])
    assert element.z == PANEL.z * Z_BAND + 99


def test_every_app_kind_maps_to_a_kind_the_desk_already_draws() -> None:
    assert set(KINDS) == set(AppElementKind)
    assert set(KINDS.values()) <= {"rect", "text", "image", "outline", "arrow", "ring", "group"}

    line = AppElement(
        id="edge",
        kind=AppElementKind.line,
        bounds_mm=RectMM(x_mm=0.0, y_mm=0.0, w_mm=400.0, h_mm=20.0),
    )
    (drawn,) = scene_elements("acme.demo", PANEL, [line])
    assert drawn.kind == "arrow"
    # The points describe the *clipped* box, so the line does not run past its own element.
    assert drawn.style["points"] == "0,0 200.000,20.000"

    picture = AppElement(
        id="photo",
        kind=AppElementKind.image_ref,
        bounds_mm=RectMM(x_mm=0.0, y_mm=0.0, w_mm=20.0, h_mm=20.0),
        image_hash="ab" * 32,
    )
    (shown,) = scene_elements("acme.demo", PANEL, [picture])
    assert shown.kind == "image"
    assert shown.style["content-hash"] == "ab" * 32
    # No URL and no path: serving an app's bytes is Task 5, which does not exist.
    assert "background-image" not in shown.style
    assert not any("/" in str(value) for value in shown.style.values())


def test_app_text_reaches_the_scene_as_display_text_and_nothing_else() -> None:
    text = AppElement(
        id="label",
        kind=AppElementKind.text,
        bounds_mm=RectMM(x_mm=0.0, y_mm=0.0, w_mm=50.0, h_mm=10.0),
        text="Torque 12 Nm",  # type: ignore[arg-type]  # the validator wraps a plain string at runtime
    )
    (drawn,) = scene_elements("acme.demo", PANEL, [text])
    assert drawn.content == "Torque 12 Nm"
    # No colour, no font, no stroke came from the app: the style holds nothing at all.
    assert dict(drawn.style) == {}


async def test_more_than_max_elements_is_truncated_with_a_log_not_a_crash(desk: Desk) -> None:
    host, process = await started(desk)
    many = [box(f"e{index}", y=float(index % 100)) for index in range(MAX_ELEMENTS_PER_PANEL + 7)]
    process.queue(draw(*many))
    elements = await host.tick(1.0)
    assert len(elements) == MAX_ELEMENTS_PER_PANEL
    assert host.truncated_elements == 7
    assert host.status is AppStatus.running
    assert any(level is LogLevel.warning for level, _ in host.logs)

    # The paired positive: exactly the ceiling is kept whole and logs nothing.
    host, process = await started(desk)
    process.queue(draw(*many[:MAX_ELEMENTS_PER_PANEL]))
    assert len(await host.tick(1.0)) == MAX_ELEMENTS_PER_PANEL
    assert host.truncated_elements == 0
    assert host.logs == ()


async def test_an_app_drawing_into_another_panel_is_refused(desk: Desk) -> None:
    host, process = await started(desk)
    process.queue(SetPanelElements(panel_id="panel-somebody-else", elements=(box(),)))
    assert await host.tick(1.0) == ()
    assert any("panel-somebody-else" in error for error in host.protocol_errors)
    # The paired positive: its own panel draws.
    process.queue(draw(box()))
    assert len(await host.tick(2.0)) == 1


# --- Supervision -----------------------------------------------------------------------


async def test_a_slow_app_is_dropped_for_the_frame_not_awaited(desk: Desk) -> None:
    """Timed. A host that awaited would blow the ceiling; one that cleared would blow the floor."""

    class Slow(FakeAppProcess):
        async def lines(self, *, timeout_s: float) -> tuple[bytes, ...]:
            if self.outbox:
                return await super().lines(timeout_s=timeout_s)
            await asyncio.sleep(timeout_s)
            raise AppTimeout("the app is thinking")

    process = Slow()
    process.queue(Ready(api_version=API_VERSION))
    host = desk.host(process, limits=AppLimits(call_timeout_s=0.05))
    await host.start()

    process.queue(draw(box("kept")))
    first = await host.tick(1.0)
    assert [element.id for element in first] == ["app-acme.demo-kept"]

    started_at = time.monotonic()
    second = await host.tick(2.0)
    elapsed = time.monotonic() - started_at
    # Bounded from both sides: it really waited the budget, and it really did not wait a second.
    assert 0.04 < elapsed < 0.5, elapsed
    # The previous frame persists rather than blanking.
    assert [element.id for element in second] == ["app-acme.demo-kept"]
    assert host.status is AppStatus.throttled
    assert host.last_error is not None and "did not answer" in host.last_error


async def test_repeated_timeouts_throttle_then_stop_the_app(desk: Desk) -> None:
    process = FakeAppProcess()
    process.queue(Ready(api_version=API_VERSION))
    host = desk.host(process, limits=AppLimits(max_consecutive_failures=3))
    await host.start()
    process.queue(draw(box("kept")))
    assert len(await host.tick(1.0)) == 1

    process.timeouts = 3
    assert len(await host.tick(2.0)) == 1
    assert host.status is AppStatus.throttled
    assert len(await host.tick(3.0)) == 1
    assert host.status is AppStatus.throttled
    assert await host.tick(4.0) == ()
    assert host.status is AppStatus.failed
    assert host.last_error is not None
    assert "3 frame(s) in a row" in host.last_error
    assert process.running is False
    # Terminal: a later tick does not resurrect it, even with something waiting to be read.
    process.queue(draw(box("late")))
    assert await host.tick(5.0) == ()
    assert host.status is AppStatus.failed


async def test_a_run_of_misses_short_of_the_ceiling_recovers(desk: Desk) -> None:
    """The paired positive: two misses out of three do not fail the app."""
    process = FakeAppProcess()
    process.queue(Ready(api_version=API_VERSION))
    host = desk.host(process, limits=AppLimits(max_consecutive_failures=3))
    await host.start()
    process.timeouts = 2
    await host.tick(1.0)
    await host.tick(2.0)
    assert host.status is AppStatus.throttled
    process.queue(draw(box("back")))
    elements = await host.tick(3.0)
    assert [element.id for element in elements] == ["app-acme.demo-back"]
    assert host.status is AppStatus.running


async def test_a_crashed_app_removes_its_elements_and_reports_why(desk: Desk) -> None:
    host, process = await started(desk)
    process.queue(draw(box("kept")))
    assert len(await host.tick(1.0)) == 1

    process.running_flag = False
    assert await host.tick(2.0) == ()
    assert host.elements == ()
    assert host.status is AppStatus.failed
    assert host.last_error == "the app exited on its own"


async def test_a_flooding_app_is_rate_limited(desk: Desk) -> None:
    host, process = await started(desk, limits=AppLimits(max_messages_per_s=60.0))
    process.queue(*(Log(level=LogLevel.info, message=f"line {index}") for index in range(10_000)))  # type: ignore[arg-type]  # same: `Log.message` wraps a str
    started_at = time.monotonic()
    await host.tick(1.0)
    elapsed = time.monotonic() - started_at
    assert elapsed < 2.0, elapsed
    # Exactly the allowance handled, exactly the rest dropped and counted.
    assert host.dropped_messages == 10_000 - 60
    assert len(host.logs) == 60
    assert host.status is AppStatus.throttled
    assert process.running is True

    # A second later the allowance is back — the paired positive that makes it a window.
    process.queue(draw(box("after")))
    assert len(await host.tick(3.0)) == 1
    assert host.status is AppStatus.running


async def test_a_malformed_line_is_a_protocol_error_and_not_a_crash(desk: Desk) -> None:
    host, process = await started(desk)
    process.queue_raw(b"{not json", encode(draw(box("fine"))))
    elements = await host.tick(1.0)
    assert [element.id for element in elements] == ["app-acme.demo-fine"]
    assert len(host.protocol_errors) == 1
    assert host.status is AppStatus.running


async def test_an_app_sending_a_host_message_back_is_refused(desk: Desk) -> None:
    host, process = await started(desk)
    process.queue_raw(encode(Started(panel_id=PANEL.id, size_mm=(10.0, 10.0))))
    await host.tick(1.0)
    assert any("Started" in error for error in host.protocol_errors)
    assert host.status is AppStatus.running


async def test_an_app_that_never_says_ready_is_never_running(desk: Desk) -> None:
    process = FakeAppProcess()
    process.timeouts = 1
    host = desk.host(process)
    await host.start()
    assert host.status is AppStatus.failed
    assert host.last_error is not None and "ready" in host.last_error
    assert process.running is False

    # A wrong protocol version is the other refusal, and it names both numbers.
    other = FakeAppProcess()
    other.queue_raw(encode(Ready(api_version=API_VERSION)).replace(b'"ready"', b'"ready"'))
    other.outbox.clear()
    other.queue_raw(b'{"type":"ready","api_version":99}\n')
    second = desk.host(other)
    await second.start()
    assert second.status is AppStatus.failed
    assert second.last_error is not None and "99" in second.last_error


async def test_input_reaches_a_running_app_and_stops_at_a_dead_one(desk: Desk) -> None:
    host, process = await started(desk)
    event = AppInputEvent(kind=AppInputKind.activate, point_mm=(12.0, 34.0))
    assert await host.deliver(event) is True
    delivered = decode(process.sent[-1])
    assert isinstance(delivered, Input)
    assert delivered.panel_id == PANEL.id
    assert delivered.event.point_mm == (12.0, 34.0)

    await host.stop("the operator closed the panel")
    assert host.status is AppStatus.stopped
    assert host.elements == ()
    assert await host.deliver(event) is False


async def test_stop_says_why_before_it_ends_the_app(desk: Desk) -> None:
    host, process = await started(desk)
    await host.stop("the shift ended")
    said = decode(process.sent[-1])
    assert isinstance(said, Stopping)
    assert said.reason == "the shift ended"
    assert process.running is False
    # The grace period is the frame budget, not an unbounded wait.
    assert process.graces == [AppLimits().call_timeout_s]


# --- The limits themselves -------------------------------------------------------------


def test_limits_are_bounded_from_both_sides() -> None:
    assert AppLimits().call_timeout_s == 0.5
    assert AppLimits().max_consecutive_failures == 3
    for field, bad in (
        ("call_timeout_s", 0.0),
        ("call_timeout_s", 60.0),
        ("start_timeout_s", 0.0),
        ("max_rss_mb", 0),
        ("max_messages_per_s", 0.0),
        ("max_skill_calls_per_minute", 0),
        ("max_consecutive_failures", 0),
    ):
        with pytest.raises(ValueError):
            AppLimits(**{field: bad})  # type: ignore[arg-type]  # asserting the field's bounds
    with pytest.raises(ValueError):
        AppLimits(unheard_of=1)  # type: ignore[call-arg]  # asserting extra="forbid"


def test_the_rate_limiter_is_a_window_and_counts_what_it_dropped() -> None:
    limiter = RateLimiter(2.0, 1.0)
    assert [limiter.allow(0.0), limiter.allow(0.1), limiter.allow(0.2)] == [True, True, False]
    assert limiter.dropped == 1
    # Still inside the window at 0.99, and outside it at 1.01.
    assert limiter.allow(0.99) is False
    assert limiter.dropped == 2
    assert limiter.allow(1.01) is True
    assert limiter.dropped == 2
    for bad in ((0.0, 1.0), (1.0, 0.0), (-1.0, 1.0)):
        with pytest.raises(ValueError):
            RateLimiter(*bad)


# --- The real child process ------------------------------------------------------------


def test_the_environment_is_built_and_not_inherited(tmp_path: Path) -> None:
    built = app_environment(tmp_path)
    assert built["PATH"] == DEFAULT_PATH
    assert built["HOME"] == str(tmp_path)
    assert not any(name.startswith("SPATIAL_") for name in built)
    assert not any(name in built for name in SECRET_NAMES)
    # Every name is one of a fixed few, so a copied environment could not satisfy this.
    assert set(built) == {
        "PATH",
        "HOME",
        "TMPDIR",
        "PYTHONUNBUFFERED",
        "PYTHONDONTWRITEBYTECODE",
        "LANG",
        "LC_ALL",
    }


async def test_the_subprocess_environment_carries_no_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asserted against what a real child actually received, not against a dictionary."""
    for name in (*SECRET_NAMES, "SPATIAL_CAMERA_NETWORK_URLS"):
        monkeypatch.setenv(name, "this-must-not-be-inherited")
    app = SubprocessApp(
        [sys.executable, "-c", "import json,os;print(json.dumps(dict(os.environ)))"],
        tmp_path,
    )
    await app.start(timeout_s=10.0)
    try:
        lines = await app.lines(timeout_s=10.0)
    finally:
        await app.stop(grace_s=1.0)
    assert len(lines) == 1
    child = decode_json_environment(lines[0])
    assert not any(name.startswith("SPATIAL_") for name in child), sorted(child)
    assert not any(name in child for name in SECRET_NAMES)
    assert "this-must-not-be-inherited" not in "".join(child.values())
    # The paired positive: the child did have an environment, so the assertions above are not
    # passing because the read failed.
    assert child["HOME"] == str(tmp_path)
    assert child["PATH"] == DEFAULT_PATH


def decode_json_environment(line: bytes) -> dict[str, str]:
    import json

    parsed = json.loads(line)
    assert isinstance(parsed, dict)
    return {str(key): str(value) for key, value in parsed.items()}


async def test_stop_terminates_the_subprocess_even_if_it_ignores_stopping(tmp_path: Path) -> None:
    """SIGTERM is trapped by this child, so only SIGKILL can end it. No orphan is left."""
    child = (
        "import signal,sys,time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "sys.stdout.write('{\"type\":\"ready\",\"api_version\":1}\\n')\n"
        "sys.stdout.flush()\n"
        "time.sleep(300)\n"
    )
    app = SubprocessApp([sys.executable, "-c", child], tmp_path)
    await app.start(timeout_s=10.0)
    assert (await app.lines(timeout_s=10.0)) == (b'{"type":"ready","api_version":1}',)
    pid = app.pid
    assert pid is not None and app.running is True

    started_at = time.monotonic()
    await app.stop(grace_s=0.2)
    elapsed = time.monotonic() - started_at
    # It really waited for the grace period, and it really did not wait 300 seconds.
    assert 0.2 <= elapsed < 10.0, elapsed
    assert app.running is False
    with pytest.raises(ProcessLookupError):
        # Reaped, so the pid is gone rather than a zombie the desk still holds.
        os.kill(pid, signal.SIGKILL)


async def test_a_child_writing_no_newline_is_bounded(tmp_path: Path) -> None:
    """A very long line with no newline is an app writing something that is not a message."""
    child = (
        "import sys\n"
        f"sys.stdout.write('x' * {MAX_MESSAGE_BYTES + 1024})\n"
        "sys.stdout.flush()\n"
        "import time;time.sleep(300)\n"
    )
    app = SubprocessApp([sys.executable, "-c", child], tmp_path)
    await app.start(timeout_s=10.0)
    try:
        with pytest.raises(AppTimeout) as raised:
            for _ in range(200):
                await app.lines(timeout_s=0.2)
        assert "no newline" in str(raised.value)
    finally:
        await app.stop(grace_s=0.2)


async def test_a_quiet_child_is_not_a_failed_one(tmp_path: Path) -> None:
    """The paired positive for the timeout: silence returns nothing, and raises nothing."""
    child = "import sys,time\nsys.stdout.flush()\ntime.sleep(300)\n"
    app = SubprocessApp([sys.executable, "-c", child], tmp_path)
    await app.start(timeout_s=10.0)
    try:
        assert await app.lines(timeout_s=0.1) == ()
        assert app.running is True
    finally:
        await app.stop(grace_s=0.2)


async def test_a_subprocess_app_round_trips_a_message(tmp_path: Path) -> None:
    """One real child, one real line each way, so the adapter is known to speak the protocol."""
    child = (
        "import sys\n"
        "line = sys.stdin.readline()\n"
        "sys.stdout.write('{\"type\":\"log\",\"level\":\"info\",\"message\":\"heard\"}\\n')\n"
        "sys.stdout.flush()\n"
    )
    app = SubprocessApp([sys.executable, "-c", child], tmp_path)
    await app.start(timeout_s=10.0)
    try:
        await app.send(encode(Started(panel_id=PANEL.id, size_mm=(200.0, 150.0))))
        heard = await app.lines(timeout_s=10.0)
        assert len(heard) == 1
        message = decode(heard[0])
        assert isinstance(message, Log)
        assert message.message.as_display_text() == "heard"
    finally:
        await app.stop(grace_s=1.0)


def test_an_app_with_no_argv_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="argv"):
        SubprocessApp([], tmp_path)
