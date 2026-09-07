"""Composing the capability gateway for this server.

This lives outside `context.py` for a plain reason: that file is 393 lines against a
400-line gate, and the gateway needs eight collaborators wired together. The context
keeps one field, `do`, which is the `DoRuntime` at the bottom of this module.

There is no default token secret. Without `SPATIAL_DO_TOKEN_SECRET` the gateway
refuses to be built, `context.do.error` says why, and every `/api/do/*` route answers
503. A shipped default would be a signing key shared by every install.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from ai.applications.workflow import SOPWorkflowController
from apps.spatial_server.pilot_runtime import pilot_sink
from apps.spatial_server.provision_runtime import read_token_secret
from apps.spatial_server.skill_groups import skill_groups
from apps.spatial_server.verify_runtime import verify_broker
from core.config import Settings, settings
from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.brokers.files import FileBroker
from core.do.brokers.history import UndoBroker
from core.do.brokers.procedure import ProcedureBroker, ProcedureView
from core.do.brokers.surface import PanelView, SurfaceBroker
from core.do.credentials import load_credentials
from core.do.gateway import DoGateway
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry
from core.do.session import SessionStore
from core.do.skills import register_builtin_skills
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter
from core.do.undo import UndoJournal
from core.editions import Edition, LicenceState, UnstampedBuild, current_edition
from core.editions.licence import SafeModeSink
from core.guidance import skills as guidance_skills
from core.guidance.skills import GuidanceBroker, ProcedureSink
from core.projection.planar import PlanarSurfaceController, PlanarUIElement
from core.verify import skills as verify_skills
from core.verify.skills import VerificationBroker

if TYPE_CHECKING:  # pragma: no cover - import cycle only at type-check time
    from apps.spatial_server.context import ServerContext

_MIN_SECRET_BYTES = 16


class SkillGroup(Protocol):
    """A broker and the skills that reach it, handed in rather than imported.

    The desk shell arrives this way. `core.shell` is excluded from the industrial manifest and
    `scripts/build_edition.py` does not copy it, while *this* module ships in every edition — so
    it must not name the package. `apps/spatial_server/shell_runtime.py` is where the import
    lives, inside the branch `shell_enabled` guards, and `ShellSkills` satisfies this
    structurally. A second feature package that is edition-specific gets the same seam rather
    than a second one.
    """

    @property
    def broker(self) -> ResourceBroker: ...

    def register(self, registry: SkillRegistry) -> None: ...


class GatewayNotConfigured(RuntimeError):
    """This desk has no `Do` gateway, and the reason is worth showing an operator."""


class PlanarPanelHost:
    """`PanelHost` over the controller that already owns what the projector draws.

    Hiding is the one thing the controller has no word for: its elements are either
    in the projected list or absent. So a hidden panel is *removed* from the
    controller and parked here until it is shown again. That is a stash, not a
    second source of truth — while a panel is visible, its position and label come
    from the controller and nowhere else.

    The controller's own `folder-home` element is neither draggable nor removable, so
    it surfaces as a panel that refuses to move or hide. Refusing is honest; drawing
    it somewhere else and pretending would not be.
    """

    def __init__(self, controller: PlanarSurfaceController) -> None:
        self._controller = controller
        self._hidden: dict[str, PlanarUIElement] = {}

    def panels(self) -> tuple[PanelView, ...]:
        visible = tuple(
            PanelView(id=element.id, label=element.label, visible=True, bounds_m=element.bounds_m)
            for element in self._controller.elements()
        )
        hidden = tuple(
            PanelView(id=element.id, label=element.label, visible=False, bounds_m=element.bounds_m)
            for element in self._hidden.values()
        )
        return tuple(sorted(visible + hidden, key=lambda panel: panel.id))

    def set_visible(self, panel_id: str, visible: bool) -> bool:
        agent_elements = self._controller.agent_elements()
        layout = self._controller.agent_layout_bounds()
        if visible:
            element = self._hidden.pop(panel_id, None)
            if element is None:
                # Already visible is a success; unknown is not.
                return any(panel.id == panel_id for panel in self.panels())
            self._controller.set_agent_elements([*agent_elements, element], layout)
            return True
        removed = [element for element in agent_elements if element.id == panel_id]
        if not removed:
            return False
        self._hidden[panel_id] = removed[0]
        self._controller.set_agent_elements(
            [element for element in agent_elements if element.id != panel_id], layout
        )
        return True

    def set_position(self, panel_id: str, x_m: float, y_m: float) -> bool:
        # Zero drag offset: the skill names an origin, not a grab point. The
        # controller still constrains the result to the layout it was given.
        return self._controller.move_agent_element(panel_id, (x_m, y_m), (0.0, 0.0))


class WorkflowProcedureHost:
    """`ProcedureHost` over the SOP runner the context already holds.

    Two decisions are visible here. `advance` on a *loaded but not started*
    procedure starts it, because "next step" is what an operator says to begin. And
    `advance` on the last step refuses: the runner's only way forward from there is
    `completed`, which it cannot roll back, and a `reversible` skill whose reversal
    would not reverse is worse than a refusal. Completing a procedure stays with the
    dashboard route that has a person looking at it.
    """

    def __init__(self, controller: SOPWorkflowController) -> None:
        self._controller = controller

    def view(self) -> ProcedureView | None:
        status = self._controller.status()
        if not status.steps:
            return None
        current = status.current_step
        step_count = len(status.steps)
        title = status.title or ""
        if current is None:
            # Loaded and not started sits on the first step; completed sits past the
            # last one. Neither has an instruction to read out.
            index = 0 if status.stage == "ready" else step_count
            return ProcedureView(
                stage=status.stage,
                title=title,
                step_index=index,
                step_count=step_count,
                instruction="",
            )
        return ProcedureView(
            stage=status.stage,
            title=title,
            step_index=current.index - 1,
            step_count=step_count,
            instruction=current.instruction,
        )

    def advance(self) -> bool:
        status = self._controller.status()
        if not status.steps:
            return False
        if status.stage == "ready":
            self._controller.start([])
            return True
        current = status.current_step
        if status.stage != "active" or current is None or current.index >= len(status.steps):
            return False
        self._controller.advance([])
        return True

    def go_back(self) -> bool:
        status = self._controller.status()
        current = status.current_step
        if status.stage not in {"active", "paused"} or current is None or current.index <= 1:
            return False
        self._controller.rollback([])
        return True

    def pause(self) -> bool:
        if self._controller.status().stage != "active":
            return False
        self._controller.pause()
        return True

    def resume(self) -> bool:
        if self._controller.status().stage != "paused":
            return False
        self._controller.resume([])
        return True


def build_edition() -> Edition:
    """What this artefact was built as, or `developer` in a source checkout.

    A tree with no stamp is a development tree, and `Edition.developer` excludes nothing —
    which is the honest answer, not a generous one. A shipped artefact always carries a stamp,
    so the fallback cannot make an industrial build claim to be a developer one.
    """
    try:
        return current_edition()
    except UnstampedBuild:
        return Edition.developer


def build_licence(
    audit: AuditLog,
    settings: Settings,
    now_s: float,
    *,
    sink: SafeModeSink | None = None,
) -> LicenceState | None:
    """Load this desk's signed licence, or `None` if it was never given one.

    `None` is not safe mode. A desk with no `licence_path` is a development desk, narrowed by
    `do_licensed_capabilities` and nothing else; that is the arrangement every test and every
    unprovisioned tree has today, and changing it silently would put an unlicensed bench into
    read-only without anybody asking for it. A desk *with* a licence path is a commissioned
    station, and from there `LicenceState` governs — including when the file is missing, which
    is a licence problem and therefore safe mode, not an absent licence.
    """
    if settings.licence_path is None:
        return None
    state = LicenceState(
        audit, station_id=settings.verify_station_id, edition=build_edition(), sink=sink
    )
    secret = settings.licence_secret
    if secret is None:
        state.revoke("SPATIAL_LICENCE_SECRET is not set, so no licence can be verified", now_s)
        return state
    try:
        wire = settings.licence_path.read_text(encoding="utf-8").strip()
    except OSError as error:
        state.revoke(f"the licence at {settings.licence_path} could not be read: {error}", now_s)
        return state
    # `load` never raises: every problem is a safe mode carrying its own reason.
    state.load(wire, secret.get_secret_value().encode("utf-8"), now_s)
    return state


def licensed_capabilities(raw: str) -> frozenset[Capability]:
    """Parse the licence. Empty means "every capability this build has".

    An unknown name is an error rather than an ignored line: a typo in a licence
    that silently widens nothing is survivable, but a typo that silently *drops* a
    capability a desk was licensed for looks like a bug in the gateway.
    """
    names = [item.strip() for item in raw.split(",") if item.strip()]
    if not names:
        return EVERY_CAPABILITY
    licensed: set[Capability] = set()
    for name in names:
        try:
            licensed.add(Capability(name))
        except ValueError as error:
            raise GatewayNotConfigured(f"{name!r} is not a capability this build knows") from error
    return frozenset(licensed)


def build_gateway(
    settings: Settings,
    controller: PlanarSurfaceController,
    procedure: SOPWorkflowController,
    guidance: ProcedureSink,
    verify: VerificationBroker,
    pilot: SafeModeSink | None = None,
    extra: Iterable[SkillGroup | None] = (),
) -> tuple[DoGateway, PlanarPanelHost, LicenceState | None]:
    # The environment, or the key first-run provisioning generated. Still no default: an
    # unprovisioned desk with no secret in its unit file has neither, and stays a 503.
    token_secret = read_token_secret(settings)
    if token_secret is None:
        raise GatewayNotConfigured(
            "Set SPATIAL_DO_TOKEN_SECRET to enable Do, or provision this desk. There is no "
            "default: a shipped signing key would be the same as no signature."
        )
    secret = token_secret.encode("utf-8")
    if len(secret) < _MIN_SECRET_BYTES:
        raise GatewayNotConfigured(
            f"SPATIAL_DO_TOKEN_SECRET must be at least {_MIN_SECRET_BYTES} bytes"
        )
    credentials = load_credentials(settings.do_credentials_path)
    registry = SkillRegistry()
    register_builtin_skills(registry)
    # The one skill Stage 5 adds. Stepping a procedure is already registered five times
    # over by Stage 4, and a sixth name for it would be a second answer.
    guidance_skills.register(registry)
    # Stage 5.5's five. Nothing acts on a record except through here: there is no
    # `POST /api/verify/*`, and `tests/test_server.py` asserts their absence.
    verify_skills.register(registry)
    host = PlanarPanelHost(controller)
    root = settings.do_file_root
    root.mkdir(parents=True, exist_ok=True)
    journal = UndoJournal()
    brokers: dict[str, ResourceBroker] = {
        "files": FileBroker(root),
        "surface": SurfaceBroker(host),
        "undo": UndoBroker(journal),
        "procedure": ProcedureBroker(WorkflowProcedureHost(procedure)),
        "guidance": GuidanceBroker(guidance),
        "verify": verify,
    }
    for group in extra:
        if group is None:
            # A desk without that feature. `None` rather than an empty group so the absence is
            # one value in one place, and every skill in the family is then refused by name.
            continue
        # Stage 6B's eleven and Stage 7's four, on a desk that has a shell or casts. Registered
        # here rather than in `register_builtin_skills` so that the one gateway still has one
        # registry: the skills are edition-specific, the authorisation path is not.
        group.register(registry)
        brokers[group.broker.name] = group.broker
    audit = AuditLog(settings.do_audit_path)
    # Wall clock, not `monotonic_s`: a licence expires at an absolute moment the vendor wrote
    # into it, and a process uptime cannot be compared with one.
    licence = build_licence(audit, settings, time.time(), sink=pilot)
    licensed = licensed_capabilities(settings.do_licensed_capabilities)
    if licence is not None:
        # Intersection, so the signed licence can only ever narrow what this build and this
        # configuration already allowed. Desk-wide: `issue_token` narrows again per role.
        licensed = licensed & licence.desk_capabilities()
    gateway = DoGateway(
        SessionStore(credentials, ttl_s=settings.do_session_ttl_s),
        TokenMinter(secret, ttl_s=settings.do_token_ttl_s),
        registry,
        PolicyEngine(registry, licensed=licensed, gate=licence),
        brokers,
        audit,
        journal,
    )
    return gateway, host, licence


@dataclass
class DoRuntime:
    """Where the server keeps its gateway, and why it has none if it has none.

    On `ServerContext` rather than a module global because two apps in one process
    (which the tests build) must not share a session store, an audit log, or a set of
    file handles. `ensure` builds once and remembers the refusal too, so a desk
    without a token secret does not re-derive the same error on every request.
    """

    gateway: DoGateway | None = None
    licence: LicenceState | None = None
    error: str = ""
    built: bool = False

    @property
    def registry(self) -> SkillRegistry | None:
        """The gateway's own registry, or `None` because there is no gateway.

        `None` rather than an empty registry: a caller reading a skill's declared tier off an empty
        one would be told every skill is unknown, which reads the same as a desk that refuses.
        """
        return None if self.gateway is None else self.gateway.registry

    def ensure(self, context: ServerContext) -> DoGateway | None:
        """Build once, and remember a refusal too.

        Takes the context rather than four collaborators, the way `ListenRuntime.ensure`
        already does: the fourth was the point at which three call sites were each repeating
        the same list, and a fifth would be repeated again.
        """
        if self.built:
            return self.gateway
        self.built = True
        try:
            self.gateway, _, self.licence = build_gateway(
                settings,
                context.planar_surface,
                context.sop_workflow,
                context.guidance,
                verify_broker(context),
                # A pilot counts entries into safe mode. `pilot_sink` is `None` on every desk
                # in this repository, and `LicenceState` is built without one.
                pilot_sink(context),
                # Every optional family, each `None` unless its own setting is on — none is by
                # default. `apps/spatial_server/skill_groups.py` is the list.
                skill_groups(context),
            )
        except GatewayNotConfigured as error:
            self.error = str(error)
        return self.gateway
