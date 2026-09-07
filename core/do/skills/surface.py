"""Panel skills. Everything here is `info` or `reversible`, and every reversible
one declares how to reverse itself — the registry would refuse it otherwise.

`surface.move_panel`'s reverser is the interesting one: it captures the bounds the
panel had *before* the move, as scalars, in the reversal's arguments. It does not
capture the panel — a captured object would still be movable after the session
ended, and undo would have become a second way to act on the desk.
"""

from __future__ import annotations

from core.do.brokers.surface import SurfaceBroker
from core.do.registry import (
    SkillContext,
    SkillRegistry,
    SkillRequest,
    SkillResult,
    SkillSpec,
)
from core.do.risk import RiskTier
from core.do.tokens import Capability
from core.do.undo import Reversal


def _broker(context: SkillContext) -> SurfaceBroker:
    broker = context.brokers.get("surface")
    if not isinstance(broker, SurfaceBroker):
        # A LookupError, not a TypeError: the gateway turns this into a refusal an
        # operator can read, and a TypeError would surface as a crash.
        raise LookupError("This desk has no surface broker")  # noqa: TRY004
    return broker


def list_panels(context: SkillContext, request: SkillRequest) -> SkillResult:
    surfaced = _broker(context).surface(context.session.id)
    return SkillResult(
        ok=True,
        summary=f"{len(surfaced)} panel(s) on the desk",
        data={
            "panels": [
                {
                    "handle_id": handle_id,
                    "label": panel.label,
                    "visible": panel.visible,
                    "bounds_m": list(panel.bounds_m),
                }
                for handle_id, panel in surfaced
            ]
        },
    )


def show_panel(context: SkillContext, request: SkillRequest) -> SkillResult:
    handle_id = str(request.arguments["handle_id"])
    panel = _broker(context).set_visible(context.session.id, handle_id, True)
    return SkillResult(ok=True, summary=f"Showed {panel.label}", data={"handle_id": handle_id})


def hide_panel(context: SkillContext, request: SkillRequest) -> SkillResult:
    handle_id = str(request.arguments["handle_id"])
    panel = _broker(context).set_visible(context.session.id, handle_id, False)
    return SkillResult(ok=True, summary=f"Hid {panel.label}", data={"handle_id": handle_id})


def move_panel(context: SkillContext, request: SkillRequest) -> SkillResult:
    handle_id = str(request.arguments["handle_id"])
    broker = _broker(context)
    before = broker.view(context.session.id, handle_id)
    panel = broker.set_position(
        context.session.id,
        handle_id,
        float(request.arguments["x_m"]),
        float(request.arguments["y_m"]),
    )
    return SkillResult(
        ok=True,
        summary=f"Moved {panel.label}",
        data={
            "handle_id": handle_id,
            # The prior origin travels in the result so the reverser needs no state
            # of its own: a reverser that remembered things would be a second history.
            "previous_x_m": before.bounds_m[0],
            "previous_y_m": before.bounds_m[1],
        },
    )


def _reverse_show(request: SkillRequest, result: SkillResult) -> Reversal | None:
    return Reversal(
        skill="surface.hide_panel",
        arguments={"handle_id": str(request.arguments["handle_id"])},
        label="hide that panel again",
    )


def _reverse_hide(request: SkillRequest, result: SkillResult) -> Reversal | None:
    return Reversal(
        skill="surface.show_panel",
        arguments={"handle_id": str(request.arguments["handle_id"])},
        label="show that panel again",
    )


def _reverse_move(request: SkillRequest, result: SkillResult) -> Reversal | None:
    previous_x = result.data.get("previous_x_m")
    previous_y = result.data.get("previous_y_m")
    if not isinstance(previous_x, float) or not isinstance(previous_y, float):
        # No prior position means no honest reversal. Returning `None` records
        # nothing, which is better than recording a move to a guessed place.
        return None
    return Reversal(
        skill="surface.move_panel",
        arguments={
            "handle_id": str(request.arguments["handle_id"]),
            "x_m": previous_x,
            "y_m": previous_y,
        },
        label="put that panel back",
    )


def register(registry: SkillRegistry) -> None:
    registry.register(
        SkillSpec(
            name="surface.list_panels",
            tier=RiskTier.info,
            capabilities=frozenset({Capability.surface_read}),
            argument_schema={},
            handler=list_panels,
            description="List the panels the desk is drawing.",
        )
    )
    registry.register(
        SkillSpec(
            name="surface.show_panel",
            tier=RiskTier.reversible,
            capabilities=frozenset({Capability.surface_write}),
            argument_schema={"handle_id": str},
            handler=show_panel,
            description="Show a panel.",
            reverser=_reverse_show,
        )
    )
    registry.register(
        SkillSpec(
            name="surface.hide_panel",
            tier=RiskTier.reversible,
            capabilities=frozenset({Capability.surface_write}),
            argument_schema={"handle_id": str},
            handler=hide_panel,
            description="Hide a panel.",
            reverser=_reverse_hide,
        )
    )
    registry.register(
        SkillSpec(
            name="surface.move_panel",
            tier=RiskTier.reversible,
            capabilities=frozenset({Capability.surface_write}),
            argument_schema={"handle_id": str, "x_m": float, "y_m": float},
            handler=move_panel,
            description="Move a panel to a place on the desk.",
            reverser=_reverse_move,
        )
    )
