"""The AI-facing applications a running server may hold, and nothing else.

Four lazy members over the world APIs: the tool registry every one of them reads through,
and the three applications above it. They live here rather than on `ServerContext` for the
reason `providers_runtime.py` exists — that file is at its 400-line ceiling, and Stage 6A
needs a line for the edition it is built as.

A mixin, not a runtime object, and for the same reason: `DoRuntime` and `VerifyRuntime` are
fields because they own state a route asks about, whereas these own nothing but a cache.
Keeping them as attributes means `context.spatial_tools` is what it was at every call site,
and `monkeypatch.setitem(context.__dict__, ...)` still works — a `cached_property` on a base
class caches into the instance's `__dict__`, the same place it did before.

The measure tool closes over the whole context, so `spatial_tools` asserts what its host is
rather than re-declaring the fields it reads or narrowing `self` in an annotation — mypy
rejects a self type narrower than the class, and it is right to: a mixin cannot promise it is
only ever mixed into one thing. The check runs once, because the member is cached.

None of these can draw on the desk. `SpatialToolRegistry` reads the world and measures;
Stage 5.8 deleted the `project()` that reached the scene directly, so an AI application's
only route to the projector is a `SkillRequest` the gateway may refuse.
"""

from __future__ import annotations

from functools import cached_property

from ai.applications.agent import SceneAutomationAgent
from ai.applications.local import LocalSpatialAssistant
from ai.applications.scene import LocalScenePlanner
from ai.tools.base import SpatialToolRegistry


class AssistantsMixin:
    """Tool registry and assistants, constructed on first use and never at import."""

    @cached_property
    def spatial_tools(self) -> SpatialToolRegistry:
        # Both imports are deferred because `context` imports this module and
        # `services.measurement` imports `context`.
        from apps.spatial_server.context import ServerContext
        from apps.spatial_server.services.measurement import measure_object

        assert isinstance(self, ServerContext)
        context = self
        return SpatialToolRegistry(
            context.world,
            measure=lambda object_id: measure_object(context, object_id),
        )

    @cached_property
    def spatial_assistant(self) -> LocalSpatialAssistant:
        return LocalSpatialAssistant(self.spatial_tools)

    @cached_property
    def scene_planner(self) -> LocalScenePlanner:
        return LocalScenePlanner(self.spatial_tools)

    @cached_property
    def scene_agent(self) -> SceneAutomationAgent:
        return SceneAutomationAgent(self.spatial_tools)
