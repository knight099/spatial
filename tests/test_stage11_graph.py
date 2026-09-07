"""Stage 11 Task 6: one graph over one station's skills, and it grants nothing.

The trap is a graph that becomes a second source of truth. Two shapes of that:

- **A node that is not a skill.** A planner offered an action the registry never held would
  produce a plan that refuses at execution time, which reads to an operator as the desk breaking
  rather than as the desk not having the feature. So the nodes are compared against
  `SkillRegistry.names()` by set equality, both ways.
- **A tier the graph states.** A `consequential` action reached through a path must still need a
  confirmation. Asserted by *value* off the node and by driving the walk: an unconfirmed step is
  refused, and the audit log says so at the right tier.

The walk assertions are all exact counts, and each is paired with a run of the same plan that
does execute — a count of one refusal proves nothing if a working plan would also stop at one.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from core.computer import apps as computer_apps
from core.computer import browser as computer_browser
from core.computer import pointer as computer_pointer
from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.brokers.files import FileBroker
from core.do.gateway import DoGateway
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry, SkillRequest
from core.do.risk import RiskTier
from core.do.session import SessionStore
from core.do.skills import register_builtin_skills
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter
from core.do.undo import UndoJournal
from core.do.untrusted import UntrustedSource, UntrustedText
from core.fusion.graph import (
    PRODUCES,
    ActionGraph,
    HandleKind,
    UnknownAction,
    WalkResult,
    build,
    walk,
)
from core.fusion.models import Link, LinkBasis, link_description
from core.fusion.skills import CONFIRM_SKILL, LIST_SKILL, FusionBroker
from core.fusion.skills import register as register_fusion
from core.fusion.store import LinkStore

REPO = Path(__file__).resolve().parent.parent
GRAPH_SOURCE = REPO / "core" / "fusion" / "graph.py"

SECRET = "correct horse battery staple"
CHEAP = 12
TOKEN_SECRET = b"sixteen bytes at least, honestly"

#: A plan of two `info` steps that both succeed on the station below. Two, so "one audit line per
#: step" is a count a single-step plan could not satisfy by accident.
WORKING_PLAN = ("files.list", LIST_SKILL)


def a_link() -> Link:
    return Link(
        id="link-1",
        desk_object_id="object-1",
        screen_element="element-1",
        basis=LinkBasis.serial_match,
        confidence=0.9,
        observed_at_s=1.0,
        description=link_description(
            UntrustedText(value="bracket", source=UntrustedSource.vision_model),
            UntrustedText(value="Row 12", source=UntrustedSource.host_screen),
        ),
    )


def credentials() -> HashedCredentialStore:
    salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
    return HashedCredentialStore(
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


def a_registry() -> SkillRegistry:
    """One station's registry, built per call: the desk's skills and the screen's.

    Both families on purpose. A graph asserted against a registry holding only desk skills could
    not tell "one graph across both surfaces" from "the desk graph, as before".
    """
    registry = SkillRegistry()
    register_builtin_skills(registry)
    register_fusion(registry)
    computer_pointer.register(registry)
    computer_apps.register(registry)
    computer_browser.register(registry)
    return registry


class Station:
    """A gateway over one registry, and the graph derived from that same registry."""

    def __init__(
        self,
        tmp_path: Path,
        *,
        licensed: frozenset[Capability] = EVERY_CAPABILITY,
    ) -> None:
        self.registry = a_registry()
        self.graph = build(self.registry)
        self.store = LinkStore()
        self.store.add(a_link(), now_s=1.0)
        self.audit_path = tmp_path / "audit.jsonl"
        self.audit = AuditLog(self.audit_path)
        self.policy = PolicyEngine(self.registry, licensed=licensed)
        brokers: dict[str, ResourceBroker] = {
            "files": FileBroker(tmp_path),
            "fusion": FusionBroker(self.store),
        }
        self.gateway = DoGateway(
            SessionStore(credentials()),
            TokenMinter(TOKEN_SECRET),
            self.registry,
            self.policy,
            brokers,
            self.audit,
            UndoJournal(),
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)

    def executions(self, skill: str) -> int:
        """How many `execute` lines the audit log holds for this skill."""
        return sum(
            1
            for line in self.audit_path.read_text(encoding="utf-8").splitlines()
            if (entry := json.loads(line)).get("event") == "execute"
            and entry.get("skill") == skill
        )

    def run(
        self,
        plan: tuple[str, ...],
        at_s: float = 1.0,
        arguments: dict[str, dict[str, str | bool | int | float]] | None = None,
    ) -> WalkResult:
        return walk(
            plan,
            graph=self.graph,
            sink=self.gateway,
            wire_token=self.wire,
            arguments=arguments or {},
            now_s=at_s,
        )

    def a_link_handle(self, at_s: float = 1.0) -> str:
        """List the links through the gateway and keep the handle the desk offered."""
        listed = self.gateway.execute(self.wire, SkillRequest(skill=LIST_SKILL), at_s)
        assert listed.ok is True, listed.summary
        rows = listed.data["links"]
        assert isinstance(rows, list) and len(rows) == 1
        row = rows[0]
        assert isinstance(row, dict)
        handle = row["handle"]
        assert isinstance(handle, str)
        return handle


def test_every_node_is_a_registered_skill() -> None:
    """The graph is derived, so its nodes and the registry's names are the same set."""
    registry = a_registry()
    graph = build(registry)
    assert set(graph.skills()) == set(registry.names())
    # Both directions, by value: a graph that dropped nodes and a graph that invented one both
    # fail here, and the count keeps an empty registry from satisfying the equality.
    assert len(graph.nodes()) == len(registry.names())
    assert len(graph.nodes()) > 10, graph.skills()
    for node in graph.nodes():
        spec = registry.get(node.skill)
        assert node.tier is spec.tier
        assert node.capabilities == spec.capabilities

    # The paired positive: the graph spans both surfaces, which is the point of one graph rather
    # than two lists — a `surface.*` node and a `computer.*` node, in the same graph.
    groups = graph.groups()
    assert "surface" in groups, sorted(groups)
    assert "computer" in groups, sorted(groups)
    assert "fusion" in groups, sorted(groups)
    assert graph.node("surface.show_panel").group == "surface"
    assert graph.node("computer.click").group == "computer"

    # And the screen side's own plumbing is derived too: listing windows names the handle focusing
    # one takes, so an edge crosses inside the `computer.*` family as well.
    assert (
        "computer.focus_window",
        HandleKind.window,
    ) in [(edge.target, edge.kind) for edge in graph.successors("computer.list_windows")]

    # An input nothing registered can name is *reported*, not bridged: there is no `TargetHost`
    # adapter on any desk, so a pointer target has no producer and the graph says so.
    unmet = dict(graph.unmet_inputs())
    assert unmet.get("computer.click") is HandleKind.host, graph.unmet_inputs()
    assert "computer.list_windows" not in unmet

    # An edge really exists, and it is the link one: listing links names the handle confirming a
    # link takes. So the edge derivation is live rather than returning an empty tuple.
    crossing = graph.successors(LIST_SKILL)
    assert [(edge.target, edge.kind) for edge in crossing] == [
        (CONFIRM_SKILL, HandleKind.link)
    ], crossing
    assert graph.path(LIST_SKILL, CONFIRM_SKILL) == (LIST_SKILL, CONFIRM_SKILL)
    # And a pair with nothing in common has no path, so `path` is not answering yes to everything.
    assert graph.path("files.list", CONFIRM_SKILL) == ()

    # Every producer named in the table is a registered skill on some station, and the ones this
    # station holds really do produce: a typo in `PRODUCES` would otherwise be invisible.
    produced = {node.skill for node in graph.nodes() if node.produces}
    assert produced == {name for name in PRODUCES if name in set(registry.names())}
    assert "files.list" in produced
    assert LIST_SKILL in produced

    # A skill the registry does not hold has no node, rather than an empty one.
    with pytest.raises(UnknownAction):
        graph.node("computer.reformat_the_disk")


def test_the_graph_grants_nothing(tmp_path: Path) -> None:
    """Every step is a gateway request, and a refusal stops the rest of the plan."""
    station = Station(tmp_path)
    walked = station.run(WORKING_PLAN)
    assert isinstance(walked.steps, tuple)
    assert [step.skill for step in walked.steps] == list(WORKING_PLAN)
    assert all(step.ok for step in walked.steps), [step.summary for step in walked.steps]
    assert walked.refused_at is None
    assert walked.executed == 2
    # One audit line per step, exact. A graph that executed a step twice, or short-circuited one,
    # fails here.
    for skill in WORKING_PLAN:
        assert station.executions(skill) == 1, skill

    # The same plan on a desk whose licence lacks the first step's capability: refused at step
    # one, and the second step never reaches the gateway at all.
    elsewhere = tmp_path / "narrowed"
    elsewhere.mkdir()
    narrowed = Station(elsewhere, licensed=EVERY_CAPABILITY - {Capability.files_list})
    refused = narrowed.run(WORKING_PLAN)
    assert refused.refused_at == "files.list"
    assert refused.executed == 1
    assert refused.steps[0].ok is False
    assert "files.list" in refused.steps[0].summary
    assert narrowed.executions("files.list") == 1
    # Zero, against the working station's one above: the rest of the plan did not run.
    assert narrowed.executions(LIST_SKILL) == 0

    # And a plan naming a skill this station does not hold runs nothing at all, rather than
    # executing the prefix and discovering the problem halfway through.
    before = station.executions("files.list")
    with pytest.raises(UnknownAction):
        station.run(("files.list", "computer.reformat_the_disk"))
    assert station.executions("files.list") == before


def test_a_tier_comes_from_the_registry_and_not_from_the_graph(tmp_path: Path) -> None:
    """A `consequential` node reached through a path still needs a confirmation."""
    station = Station(tmp_path)
    node = station.graph.node(CONFIRM_SKILL)
    # By value, off the node, and equal to the registry's own answer.
    assert node.tier is RiskTier.consequential
    assert node.tier is station.registry.get(CONFIRM_SKILL).tier
    # And there is nowhere on a node to state a different one: a graph that could carry its own
    # tier would be a second source of truth about how dangerous an action is.
    assert "tier" in type(node).model_fields
    assert type(node).model_config["frozen"] is True

    # Reached through the graph — the path exists — and refused anyway, because `walk` mints no
    # confirmation. The refusal names the skill and the reason, and the audit line carries the
    # registry's tier rather than `info`.
    assert station.graph.path(LIST_SKILL, CONFIRM_SKILL) == (LIST_SKILL, CONFIRM_SKILL)
    handle = station.a_link_handle()
    walked = station.run(
        (LIST_SKILL, CONFIRM_SKILL), arguments={CONFIRM_SKILL: {"link": handle}}
    )
    assert walked.refused_at == CONFIRM_SKILL
    assert walked.executed == 2
    assert walked.steps[0].ok is True
    assert walked.steps[1].ok is False
    # The argument was there and the handle was one the desk itself offered, so what stopped this
    # is the tier and nothing else.
    assert "confirmed" in walked.steps[1].summary, walked.steps[1].summary

    tiers = [
        entry["tier"]
        for line in station.audit_path.read_text(encoding="utf-8").splitlines()
        if (entry := json.loads(line)).get("skill") == CONFIRM_SKILL
    ]
    assert tiers == [RiskTier.consequential.value], tiers

    # The paired positive on the same walk: the `info` step really did run, so the refusal above
    # is about the tier rather than about a walk that refuses everything. Two lines, because the
    # handle was learnt through the gateway before the walk and the walk listed again.
    assert station.executions(LIST_SKILL) == 2
    assert station.executions(CONFIRM_SKILL) == 1

    # And the same step with a confirmation does go through, which is what makes the refusal above
    # a statement about the missing confirmation rather than about this skill never working.
    confirmation = station.gateway.request_confirmation(
        station.session.id,
        SkillRequest(skill=CONFIRM_SKILL, arguments={"link": handle}),
        2.0,
    )
    allowed = station.gateway.execute(
        station.wire,
        SkillRequest(
            skill=CONFIRM_SKILL, arguments={"link": handle}, confirmation_id=confirmation
        ),
        2.0,
    )
    assert allowed.ok is True, allowed.summary
    assert station.executions(CONFIRM_SKILL) == 2


def test_the_graph_is_pure() -> None:
    """`ast`: derived from a registry passed in, and nothing built at import time."""
    tree = ast.parse(GRAPH_SOURCE.read_text(encoding="utf-8"))

    # Nothing at module level constructs a graph or builds one. Module level, not any level:
    # `build` itself constructs one, which is the whole point.
    constructors = {"ActionGraph", "build", "SkillRegistry"}
    for node in tree.body:
        for inner in ast.walk(node):
            if isinstance(inner, ast.FunctionDef | ast.ClassDef | ast.AsyncFunctionDef):
                break
        else:
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
                    assert inner.func.id not in constructors, ast.unparse(node)

    # `build` takes the registry: there is no path to a registry it did not receive, because
    # nothing here imports one's composition.
    functions = {
        node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    }
    assert "build" in functions
    assert [argument.arg for argument in functions["build"].args.args] == ["registry"]
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert "core.do.registry" in imported
    for forbidden in ("core.do.skills", "core.verify", "core.world", "core.agent"):
        assert not any(module.startswith(forbidden) for module in imported), forbidden

    # And it holds no clock and no I/O, like the rest of the package.
    called = {
        node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
    }
    for forbidden in ("monotonic", "monotonic_s", "open", "sleep", "time", "perf_counter"):
        assert forbidden not in called, forbidden

    # The paired positive over the same walk: it found the calls that are there.
    assert "ActionNode" in called
    assert "ActionEdge" in called
    # `walk` never authorises anything itself — its one outward call is the sink's `execute`.
    assert "execute" in called
    assert "ActionGraph" in {
        node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
    }
    assert isinstance(build(a_registry()), ActionGraph)
