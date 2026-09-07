"""One action graph across the bench and the screen — derived, never declared.

Spec §18.12: what the desk can do is *one* graph, not a list of desk skills beside a list of
computer skills. An operator asking "put that row on the desk" is asking for a path, and a
planner that holds two disconnected inventories cannot see one.

**A node is a skill the registry already holds.** `build(registry)` walks `SkillRegistry.specs()`
and makes one node per spec, taking the tier and the capabilities *off the spec*. Nothing here
states either. That is what makes the graph unable to lower a tier: there is no field to lower it
in, and a `consequential` node reached through a path is refused without a confirmation exactly as
it would be if somebody had named the skill directly.

**An edge is "this action's output can name that action's input".** The registry has no output
schema — a `SkillResult` is data, not a typed handle — so what an action *names* is stated once,
here, in `PRODUCES`, and a skill absent from that table produces nothing. Fail closed: a new skill
joins the graph as an isolated node, which is visible, rather than acquiring invented edges. The
input side needs no table of its own: an argument called `tab` takes a tab handle whichever skill
declares it, and only the deliberately generic `handle_id` needs its group to say what it means.

**The graph grants nothing.** It holds no gateway, no token and no broker; `walk` takes a
`RequestSink` and calls `execute` once per step, stopping at the first refusal with the rest of the
plan unrun. A path is a suggestion about order, and every step is still a `SkillRequest` the
gateway may refuse.

**Nothing is constructed at import.** There is no module-level graph, because a graph built at
import time would be a graph built before the skills a station actually registered — which is how
a planner ends up confidently offering an action this desk does not have.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from core.do.gateway import RequestSink
from core.do.registry import SkillRegistry, SkillRequest
from core.do.risk import RiskTier
from core.do.tokens import Capability


class HandleKind(StrEnum):
    """What kind of thing a per-session handle names.

    Handles, never ids: every one of these is minted by a broker for one session, which is why an
    edge between two nodes is a claim about *plumbing* and not permission to act.
    """

    file = "file"
    panel = "panel"
    window = "window"
    tab = "tab"
    element = "element"
    link = "link"
    application = "application"
    #: A machine that synthesised input may be sent to. Produced by nothing registered today —
    #: there is no `TargetHost` adapter on any desk — so `unmet_inputs` reports it, which is the
    #: honest answer rather than an edge from somewhere.
    host = "host"


#: An argument name that says its own kind, whichever skill declares it.
ARGUMENT_KIND: Mapping[str, HandleKind] = {
    "tab": HandleKind.tab,
    "element": HandleKind.element,
    # A form field is an element handle; the argument is named for what it is on the page.
    "field": HandleKind.element,
    "window": HandleKind.window,
    "link": HandleKind.link,
    "app": HandleKind.application,
    "target": HandleKind.host,
}

#: What the deliberately generic `handle_id` means, by the group that declared it. A group absent
#: from here declaring `handle_id` consumes nothing, rather than being guessed at.
GROUP_HANDLE: Mapping[str, HandleKind] = {
    "files": HandleKind.file,
    "surface": HandleKind.panel,
}

#: The skills whose result names things another skill can take. Stated once, because a
#: `SkillResult` carries data and not typed handles — and stated *narrowly*: a skill missing from
#: here has no outgoing edges, which is visible, where a heuristic would invent them.
PRODUCES: Mapping[str, HandleKind] = {
    "files.list": HandleKind.file,
    "surface.list_panels": HandleKind.panel,
    "computer.list_windows": HandleKind.window,
    "fusion.list_links": HandleKind.link,
    "browser.read": HandleKind.element,
}


class UnknownAction(KeyError):
    """A skill this graph holds no node for — because the registry held no spec for it."""


class ActionNode(BaseModel):
    """One skill, as the graph needs it. Every field is copied off the registry's spec."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    skill: str = Field(min_length=1)
    #: Off the spec. There is deliberately nowhere here to state a *different* tier.
    tier: RiskTier
    capabilities: frozenset[Capability]
    consumes: frozenset[HandleKind]
    produces: frozenset[HandleKind]

    @property
    def group(self) -> str:
        return self.skill.split(".")[0]


class ActionEdge(BaseModel):
    """"What `source` names, `target` can take" — and the kind of handle that connects them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    kind: HandleKind


class StepResult(BaseModel):
    """One step of a walk, and what the gateway said about it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    skill: str = Field(min_length=1)
    ok: bool
    summary: str


class WalkResult(BaseModel):
    """What happened when somebody ran a path. Never a `bool`.

    `refused_at` names the step that stopped the walk, and the steps after it are simply absent —
    a caller cannot read "the rest ran anyway" out of this, because there is no field for it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    steps: tuple[StepResult, ...] = ()
    refused_at: str | None = None

    @property
    def executed(self) -> int:
        """How many steps reached the gateway. The refused one did, and stopped there."""
        return len(self.steps)


def _consumed(skill: str, schema: Mapping[str, type]) -> frozenset[HandleKind]:
    group = skill.split(".")[0]
    kinds: set[HandleKind] = set()
    for name, kind in schema.items():
        if kind is not str:
            # A number is not something another action can name. Neither is a chord.
            continue
        named = ARGUMENT_KIND.get(name)
        if named is not None:
            kinds.add(named)
        elif name == "handle_id":
            generic = GROUP_HANDLE.get(group)
            if generic is not None:
                kinds.add(generic)
    return frozenset(kinds)


def _produced(skill: str) -> frozenset[HandleKind]:
    """What this skill's result names, if `PRODUCES` says. Empty for anything it does not."""
    kind = PRODUCES.get(skill)
    return frozenset() if kind is None else frozenset({kind})


class ActionGraph:
    """One graph over one station's registered skills. Built by `build`, never at import."""

    def __init__(self, nodes: Sequence[ActionNode], edges: Sequence[ActionEdge]) -> None:
        self._nodes = {node.skill: node for node in nodes}
        self._edges = tuple(edges)

    def nodes(self) -> tuple[ActionNode, ...]:
        return tuple(self._nodes.values())

    def edges(self) -> tuple[ActionEdge, ...]:
        return self._edges

    def skills(self) -> tuple[str, ...]:
        return tuple(self._nodes)

    def node(self, skill: str) -> ActionNode:
        try:
            return self._nodes[skill]
        except KeyError as error:
            raise UnknownAction(skill) from error

    def successors(self, skill: str) -> tuple[ActionEdge, ...]:
        self.node(skill)
        return tuple(edge for edge in self._edges if edge.source == skill)

    def producers_of(self, kind: HandleKind) -> tuple[str, ...]:
        return tuple(node.skill for node in self._nodes.values() if kind in node.produces)

    def consumers_of(self, kind: HandleKind) -> tuple[str, ...]:
        return tuple(node.skill for node in self._nodes.values() if kind in node.consumes)

    def groups(self) -> frozenset[str]:
        """Which skill families this station holds. Two of them is the point of the stage."""
        return frozenset(node.group for node in self._nodes.values())

    def unmet_inputs(self) -> tuple[tuple[str, HandleKind], ...]:
        """Inputs nothing registered can name — a missing adapter, reported rather than bridged."""
        return tuple(
            sorted(
                (node.skill, kind)
                for node in self._nodes.values()
                for kind in node.consumes
                if not self.producers_of(kind)
            )
        )

    def path(self, source: str, target: str) -> tuple[str, ...]:
        """The shortest path of skills from one to the other, or `()` when there is none.

        Breadth-first over the edges, so the answer is a real path through this station's own
        graph. `()` for "no path" rather than an exception: a planner asking whether two actions
        connect is asking a question, and "they do not" is an answer.
        """
        self.node(source)
        self.node(target)
        if source == target:
            return (source,)
        seen = {source}
        queue: deque[tuple[str, ...]] = deque([(source,)])
        while queue:
            route = queue.popleft()
            for edge in self.successors(route[-1]):
                if edge.target in seen:
                    continue
                extended = (*route, edge.target)
                if edge.target == target:
                    return extended
                seen.add(edge.target)
                queue.append(extended)
        return ()


def build(registry: SkillRegistry) -> ActionGraph:
    """One node per registered skill, and one edge per output that can name an input."""
    nodes = [
        ActionNode(
            skill=spec.name,
            tier=spec.tier,
            capabilities=spec.capabilities,
            consumes=_consumed(spec.name, spec.argument_schema),
            produces=_produced(spec.name),
        )
        for spec in registry.specs()
    ]
    edges = [
        ActionEdge(source=source.skill, target=target.skill, kind=kind)
        for source in nodes
        for target in nodes
        if source.skill != target.skill
        for kind in sorted(source.produces & target.consumes)
    ]
    return ActionGraph(nodes, edges)


def walk(
    plan: Sequence[str],
    *,
    graph: ActionGraph,
    sink: RequestSink,
    wire_token: str,
    arguments: Mapping[str, Mapping[str, str | bool | int | float]],
    now_s: float,
) -> WalkResult:
    """Run a path, one `SkillRequest` at a time, stopping at the first refusal.

    Every step goes through the sink — there is no other way for anything here to happen, and
    this function holds no token of its own beyond the one it was handed. A step the gateway
    refuses ends the walk: the remaining steps are not attempted, because a plan whose second
    action was denied is a plan whose third action is about a desk that never changed.

    An unknown step raises before *anything* runs, so a plan naming a skill this station does not
    hold cannot half-execute.
    """
    for skill in plan:
        graph.node(skill)
    steps: list[StepResult] = []
    for skill in plan:
        result = sink.execute(
            wire_token,
            SkillRequest(skill=skill, arguments=dict(arguments.get(skill, {}))),
            now_s,
        )
        steps.append(StepResult(skill=skill, ok=result.ok, summary=result.summary))
        if not result.ok:
            return WalkResult(steps=tuple(steps), refused_at=skill)
    return WalkResult(steps=tuple(steps))


__all__ = [
    "ARGUMENT_KIND",
    "GROUP_HANDLE",
    "PRODUCES",
    "ActionEdge",
    "ActionGraph",
    "ActionNode",
    "HandleKind",
    "StepResult",
    "UnknownAction",
    "WalkResult",
    "build",
    "walk",
]
