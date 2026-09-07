"""Stage 5.8 Task 4: an AI reaches the desk through the gateway, or not at all.

`SpatialToolRegistry.project()` is deleted. It awaited an injected projection callable, so an AI
could put light on the desk with no capability check, no audit line, no scene version and no diff —
the one documented hole in "nothing acts on the host except through `DoGateway`", open since before
Stage 3 built the gateway. It had no production caller: nothing under `apps/` ever passed the
`project` argument, so this deletion removes a capability nothing was using and a risk everything
was carrying.

The replacement path is asserted end to end here, against a `SceneStore`-backed panel host, so the
version and the audit line are real rather than stipulated. Every count is exact: "at least one
audit line" is satisfied by a gateway that logs twice, and a double-logged action is a broken audit.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

from ai.tools.base import SpatialToolRegistry
from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.brokers.history import UndoBroker
from core.do.brokers.surface import PanelView, SurfaceBroker
from core.do.gateway import DoGateway
from core.do.identity import Role
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry, SkillRequest
from core.do.session import SessionStore
from core.do.skills import register_builtin_skills
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter
from core.do.undo import UndoJournal
from core.surface.diff import AddOp, RemoveOp
from core.surface.scene import RectMM, Scene, SceneElement
from core.surface.store import SceneStore
from core.world.models import WorldObject
from core.world.world import SpatialWorld
from tests.test_stage3_gateway import SECRET, TOKEN_SECRET, credentials

REPO = Path(__file__).resolve().parent.parent
AI = REPO / "ai"
#: The reads the registry exists for. A gutted class must not pass the "cannot draw" test.
READS = ("find_object", "list_objects", "get_object", "measure_object")
#: What an AI must not be able to reach from `ai/`, by module name.
FORBIDDEN_IMPORTS = (
    "core.surface.store",
    "core.surface.scene",
    "core.surface.diff",
    "apps.spatial_server.surface_hub",
    "devices.projectors",
)


class ScenePanelHost:
    """A `PanelHost` over a real `SceneStore`, so showing a panel really moves a version."""

    def __init__(self, store: SceneStore) -> None:
        self._store = store
        self._bounds = RectMM(x_mm=100.0, y_mm=200.0, w_mm=300.0, h_mm=200.0)
        self._store.set_scene(Scene(elements=()))
        self._labels = {"sop": "SOP", "parts": "Parts"}
        self._visible = {"sop": True, "parts": False}
        self._store.mutate(AddOp(element=self._element("sop")))

    def _element(self, panel_id: str) -> SceneElement:
        return SceneElement(
            id=panel_id, kind="rect", bounds=self._bounds, content=self._labels[panel_id]
        )

    def panels(self) -> tuple[PanelView, ...]:
        return tuple(
            PanelView(
                id=panel_id,
                label=self._labels[panel_id],
                visible=self._visible[panel_id],
                bounds_m=(0.1, 0.2, 0.3, 0.2),
            )
            for panel_id in sorted(self._labels)
        )

    def set_visible(self, panel_id: str, visible: bool) -> bool:
        if panel_id not in self._labels:
            return False
        if self._visible[panel_id] == visible:
            return True
        self._visible[panel_id] = visible
        if visible:
            self._store.mutate(AddOp(element=self._element(panel_id)))
        else:
            self._store.mutate(RemoveOp(id=panel_id))
        return True

    def set_position(self, panel_id: str, x_m: float, y_m: float) -> bool:
        return panel_id in self._labels


class SceneDesk:
    """A gateway assembled the way the server assembles one, over a real `SceneStore`.

    Stage 3's `Desk` fixture uses a dict-backed panel host, which is the right fixture for
    testing the gateway. It is the wrong one here: the claim being asserted is that a scene
    *version* moves, and a fake with no version cannot fail that claim.
    """

    def __init__(self, tmp_path: Path) -> None:
        self.store = SceneStore()
        self.host = ScenePanelHost(self.store)
        self.surface = SurfaceBroker(self.host)
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        self.journal = UndoJournal()
        registry = SkillRegistry()
        register_builtin_skills(registry)
        self.minter = TokenMinter(TOKEN_SECRET)
        brokers: dict[str, ResourceBroker] = {
            "surface": self.surface,
            "undo": UndoBroker(self.journal),
        }
        self.gateway = DoGateway(
            SessionStore(credentials(Role.approver)),
            self.minter,
            registry,
            PolicyEngine(registry, licensed=EVERY_CAPABILITY),
            brokers,
            self.audit,
            self.journal,
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)

    def hidden_panel_handle(self) -> str:
        for handle_id, panel in self.surface.surface(self.session.id):
            if not panel.visible:
                return handle_id
        raise AssertionError("no hidden panel to show")


def test_the_tool_registry_cannot_draw() -> None:
    """No public method reaches a scene, a store, a hub or a projector."""
    forbidden_words = ("scene", "store", "hub", "projector", "project", "surface", "element")
    public = [name for name in dir(SpatialToolRegistry) if not name.startswith("_")]
    for name in public:
        assert not any(word in name.lower() for word in forbidden_words), name
        member = getattr(SpatialToolRegistry, name)
        if not callable(member):
            continue
        source = inspect.getsource(member)
        for word in ("SceneStore", "SceneElement", "SurfaceHub", "ProjectionCommand", "projector"):
            assert word not in source, (name, word)
    # Paired positive: the reads are all still here, so a class emptied of everything cannot
    # satisfy the assertions above.
    for read in READS:
        assert read in public, read
    # And nothing about projecting survives in the constructor either: `project` is not a
    # parameter, while `measure` still is.
    parameters = inspect.signature(SpatialToolRegistry).parameters
    assert "project" not in parameters
    assert "measure" in parameters
    assert "world" in parameters
    # The reads work, so this is a live class and not a husk.
    world = SpatialWorld()
    world.objects.upsert(WorldObject(id="cup-1", label="cup", confidence=0.9))
    registry = SpatialToolRegistry(world)
    assert len(registry.list_objects()) == 1
    assert registry.find_object("cup")[0]["id"] == "cup-1"
    assert not hasattr(registry, "project")


async def test_an_ai_reaches_the_desk_only_through_a_skill_request(tmp_path: Path) -> None:
    """The whole replacement path: a request, an authorisation, a version, one audit line."""
    built = SceneDesk(tmp_path)
    store = built.store
    handle_id = built.hidden_panel_handle()
    before = store.version
    assert [element.id for element in store.scene.elements] == ["sop"]

    result = built.gateway.execute(
        built.wire,
        SkillRequest(skill="surface.show_panel", arguments={"handle_id": handle_id}),
        1.0,
    )

    assert result.ok is True
    assert store.version == before + 1
    assert sorted(element.id for element in store.scene.elements) == ["parts", "sop"]
    executions = [line for line in built.audit.read_all() if line.get("event") == "execute"]
    assert len(executions) == 1
    assert executions[0]["allowed"] is True
    assert executions[0]["skill"] == "surface.show_panel"


async def test_a_refused_request_draws_nothing(tmp_path: Path) -> None:
    """With the capability withheld: no version, no element, exactly one deny line."""
    built = SceneDesk(tmp_path)
    store = built.store
    handle_id = built.hidden_panel_handle()
    before = store.version
    # A token that carries the read capability and not the write one. Minting narrowly is the
    # honest way to withhold it: the policy is the boundary, and this asks it the question.
    _, narrow = built.minter.mint(
        built.session, frozenset({Capability.surface_read}), 1.0
    )

    result = built.gateway.execute(
        narrow,
        SkillRequest(skill="surface.show_panel", arguments={"handle_id": handle_id}),
        2.0,
    )

    assert result.ok is False
    assert store.version == before
    assert [element.id for element in store.scene.elements] == ["sop"]
    executions = [line for line in built.audit.read_all() if line.get("event") == "execute"]
    assert len(executions) == 1
    assert executions[0]["allowed"] is False


def test_nothing_under_ai_imports_a_scene_store_or_a_surface_hub() -> None:
    """The structural assertion that stops the bypass returning under another name."""
    imported: set[str] = set()
    modules = 0
    for path in sorted(AI.rglob("*.py")):
        modules += 1
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported.add(node.module)
    assert modules > 5
    for forbidden in FORBIDDEN_IMPORTS:
        assert not [name for name in imported if name.startswith(forbidden)], forbidden
    # Paired positive over the same walk: `ai/` does reach the world model and the event model,
    # so an empty set — a walk that found nothing — would not satisfy this test.
    assert "core.world.world" in imported
    assert "core.events.models" in imported
    # And the gateway's vocabulary is *not* spoken here, which is the true state of the tree and
    # not an omission: `ai/` is now read-only over the world, and the module that emits a
    # `SkillRequest` is `core/listen/agent.py` — the one bounded agent, which is where a model's
    # intent is turned into something the gateway may refuse.
    assert not [name for name in imported if name.startswith("core.do")]
    assert "SkillRequest" in (REPO / "core" / "listen" / "agent.py").read_text()
