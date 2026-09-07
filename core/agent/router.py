"""Which model answers which question, and what happens when none is configured.

Spec §18.7 asks for a router rather than a model: a desk that asks a small local model to
resolve "that one" and a large remote one to reason about a photograph of a wiring harness, on
the same bench, under one configuration. That is what this module holds — and what it very
carefully does not.

**There is no route to a safety decision.** `ModelTask` has five members and none of them is a
verdict, a tolerance, a capability, a seal or a licence. That is not an omission to be filled in
later: a routable task is a question a model may be *asked*, and whether a step passed, whether
this desk may act and whether a unit may ship are all answered by deterministic code that has
never seen a model's output. `router.py` imports nothing from `core/verify/` or `core/editions/`,
and `tests/test_stage9_router.py` asserts that by reading the source.

**An unconfigured route refuses.** It does not fall back to a weaker model, and it does not
return an empty answer. Falling back would mean a station that thought it had bought
long-visual-reasoning quietly getting a local detector's opinion instead, and an empty answer is
indistinguishable from "the desk looked and there was nothing there". `RouteUnavailable` names
the task and the setting that would configure it.

**Every route states its bound.** A `timeout_s`, greater than zero and at most
`ROUTE_TIMEOUT_CEILING_S`. None of these bounds joins `STAGE0_BUDGETS` — a slow model does not
make a slower desk acceptable, and nothing here runs in the fast loop.

**No vendor is named.** A `Port` is the *Protocol* an adapter must satisfy, spelled as a string
because `core/` may not import `providers/`; the adapter is whatever name the station gave the
thing it configured, and the object behind that name is built at the edge. A customer's own HTTP
endpoint is configured exactly as a hosted API is, which is what makes bring-your-own-key and an
air-gapped station the same mechanism rather than two code paths.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: The longest any single model call may be waited for. A model slower than this is not a slow
#: model, it is an unavailable one, and the desk should say so while the operator is still here.
ROUTE_TIMEOUT_CEILING_S = 30.0

#: The settings field a station configures routes in, named in every refusal so an operator is
#: told what to change rather than that something was unavailable.
ROUTE_SETTING = "SPATIAL_AGENT_MODEL_ROUTES"


class ModelTask(StrEnum):
    """The questions a model may be asked. Deliberately five, and deliberately these five.

    There is no member for a verdict, an outcome, a tolerance, a capability, a seal or a
    licence. Adding one would be the Stage 5.5 → 6A gate reopened, not a feature.
    """

    #: "What did they just say?" — turning an utterance into a `SkillRequest` the gateway may
    #: refuse.
    language_understanding = "language_understanding"
    #: "In what order should I do this?" — the plan, still one request at a time.
    planning = "planning"
    #: "Which of these three did they mean?" — numbered candidates, answered by a person if the
    #: model cannot.
    disambiguation = "disambiguation"
    #: "What is on the bench?" — advisory, and it can never cause a step to pass.
    scene_understanding = "scene_understanding"
    #: "What is happening in this photograph of a harness?" — the expensive one, which is why
    #: it is event-driven (`core.agent.triggers`) rather than periodic.
    long_visual_reasoning = "long_visual_reasoning"


class Port(StrEnum):
    """The Protocol an adapter has to satisfy, named as a string rather than imported.

    `core/` may not import `providers/`, so these are names and not types — and each one is a
    Protocol that already exists in this tree, checked by the suite rather than asserted here:
    `LanguageModel` (`providers/language/base.py`), `SceneUnderstandingProvider`
    (`providers/vision/understanding.py`), `VisionProvider` (`providers/vision/base.py`) and
    `InferenceRuntime` (`core/inference/runtime.py`). A route naming anything else is refused
    at construction, because a name nobody implements would resolve happily and fail later.
    """

    language_model = "LanguageModel"
    scene_understanding = "SceneUnderstandingProvider"
    vision = "VisionProvider"
    inference = "InferenceRuntime"


class CostTier(StrEnum):
    """Where the money and the data go. Stated by the station, never guessed from a name."""

    #: On this machine. No network, no per-call cost, and nothing leaves the bench.
    local = "local"
    #: The customer's own endpoint, on their own network.
    self_hosted = "self_hosted"
    #: A hosted API, billed per call, reached over the internet.
    hosted = "hosted"


#: Which ports may serve which task. A station may put a local model behind planning and a
#: detector behind scene understanding; it may not put a detector behind planning, and saying so
#: here is cheaper than finding out when the first plan comes back as bounding boxes.
ACCEPTABLE_PORTS: Mapping[ModelTask, frozenset[Port]] = {
    ModelTask.language_understanding: frozenset({Port.language_model}),
    ModelTask.planning: frozenset({Port.language_model, Port.inference}),
    ModelTask.disambiguation: frozenset({Port.language_model, Port.inference}),
    ModelTask.scene_understanding: frozenset({Port.scene_understanding, Port.vision}),
    ModelTask.long_visual_reasoning: frozenset({Port.scene_understanding}),
}


class RouteSpecInvalid(ValueError):
    """A configured route this desk cannot make sense of. Raised at start-up, once, loudly."""


class RouteUnavailable(LookupError):
    """No model is configured for this task. Not a fallback, and not an empty answer."""

    def __init__(self, task: ModelTask, reason: str) -> None:
        super().__init__(reason)
        self.task = task
        self.reason = reason


class Route(BaseModel):
    """One task, the adapter that answers it, the port it satisfies and what it costs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    task: ModelTask
    #: Whatever the station called the thing it configured. The object behind the name is built
    #: at the edge — nothing in `core/` constructs a client.
    adapter: str = Field(min_length=1)
    port: Port
    cost: CostTier
    timeout_s: float = Field(gt=0.0, le=ROUTE_TIMEOUT_CEILING_S)

    @model_validator(mode="after")
    def _port_can_serve_the_task(self) -> Route:
        allowed = ACCEPTABLE_PORTS[self.task]
        if self.port not in allowed:
            names = ", ".join(sorted(port.value for port in allowed))
            raise ValueError(
                f"{self.port.value} cannot serve {self.task.value}; {self.task.value} "
                f"needs one of: {names}"
            )
        return self


def parse_routes(spec: str, *, timeout_s: float) -> tuple[Route, ...]:
    """Read `task=adapter:port:cost` pairs, comma-separated. Empty means no routes.

    The port and the cost are stated by the station rather than inferred from the adapter's
    name: only the station knows whether the thing it pointed at is on its own network, and a
    router that guessed would be guessing about where a photograph of somebody's bench went.
    """
    routes: list[Route] = []
    for entry in (part.strip() for part in spec.split(",")):
        if not entry:
            continue
        task_name, separator, rest = entry.partition("=")
        fields = rest.split(":")
        if not separator or len(fields) != 3:
            raise RouteSpecInvalid(
                f"{ROUTE_SETTING} entry {entry!r} is not task=adapter:port:cost"
            )
        adapter, port_name, cost_name = (field.strip() for field in fields)
        try:
            task = ModelTask(task_name.strip())
            port = Port(port_name)
            cost = CostTier(cost_name)
        except ValueError as error:
            raise RouteSpecInvalid(f"{ROUTE_SETTING} entry {entry!r}: {error}") from error
        try:
            routes.append(
                Route(task=task, adapter=adapter, port=port, cost=cost, timeout_s=timeout_s)
            )
        except ValueError as error:
            raise RouteSpecInvalid(f"{ROUTE_SETTING} entry {entry!r}: {error}") from error
    return tuple(routes)


class ModelRouter:
    """Holds the configured routes and refuses the ones nobody configured."""

    def __init__(self, routes: Iterable[Route] = ()) -> None:
        table: dict[ModelTask, Route] = {}
        for route in routes:
            if route.task in table:
                # Two routes for one task is a fallback wearing a configuration's clothes: the
                # desk would silently use the second when the first failed, and nobody would be
                # told which model answered.
                raise RouteSpecInvalid(
                    f"{route.task.value} is configured twice "
                    f"({table[route.task].adapter} and {route.adapter}); one task, one model"
                )
            table[route.task] = route
        self._routes = table

    @property
    def routes(self) -> tuple[Route, ...]:
        return tuple(self._routes[task] for task in ModelTask if task in self._routes)

    @property
    def tasks(self) -> tuple[ModelTask, ...]:
        """The tasks this desk can actually ask about. Every other one refuses."""
        return tuple(task for task in ModelTask if task in self._routes)

    def route_for(self, task: ModelTask) -> Route:
        """The whole route, bound included."""
        route = self._routes.get(task)
        if route is None:
            raise RouteUnavailable(
                task,
                f"no model is configured for {task.value} on this desk; "
                f"set {ROUTE_SETTING} to route it",
            )
        return route

    def adapter_for(self, task: ModelTask) -> str:
        """The configured adapter's name, or a refusal that says what to configure.

        A name rather than an object, for the reason `Port` is a string: `core/` does not build
        clients. `apps/spatial_server/agent_runtime.py` is what turns this into a thing that
        can be called, and it is the only place that may.
        """
        return self.route_for(task).adapter


def routes_from_settings(spec: str, timeout_s: float) -> tuple[Route, ...]:
    """The one adapter between `core.config.Settings` and this module."""
    return parse_routes(spec, timeout_s=timeout_s)


def describe(routes: Sequence[Route]) -> tuple[tuple[str, str, str, str, float], ...]:
    """What a state route publishes: task, adapter, port, cost and the bound. No secrets."""
    return tuple(
        (route.task.value, route.adapter, route.port.value, route.cost.value, route.timeout_s)
        for route in routes
    )


__all__ = [
    "ACCEPTABLE_PORTS",
    "ROUTE_SETTING",
    "ROUTE_TIMEOUT_CEILING_S",
    "CostTier",
    "ModelRouter",
    "ModelTask",
    "Port",
    "Route",
    "RouteSpecInvalid",
    "RouteUnavailable",
    "describe",
    "parse_routes",
    "routes_from_settings",
]
