"""Planar UI element layout for agent, workflow, and application projections."""

from __future__ import annotations

from ai.models import (
    SceneAgentPlan,
    SceneApplication,
    SceneApplicationWidget,
    SceneProjectionAction,
    SOPWorkflowStatus,
)
from apps.spatial_server.context import ServerContext
from apps.spatial_server.desk_runtime import placed_bounds
from core.calibration.models import PlanarCalibration
from core.projection.planar import PlanarUIElement


def agent_projection_elements(context: ServerContext, plan: SceneAgentPlan, calibration: PlanarCalibration) -> list[PlanarUIElement]:
    elements: list[PlanarUIElement] = []
    for action_index, action in enumerate(plan.actions):
        if action.kind == "highlight":
            elements.extend(highlight_elements(context, action, calibration, action_index))
        elif action.kind == "message" and action.message is not None:
            elements.append(
                PlanarUIElement(
                    id=f"agent-message-{action_index}",
                    label="Spatial agent",
                    description=action.message,
                    action="agent_guidance",
                    bounds_m=agent_message_bounds(calibration),
                    fill="#173955",
                    stroke="#83d5ff",
                    draggable=True,
                )
            )
        elif action.kind == "application" and action.application is not None:
            elements.extend(application_elements(action.application, calibration, action_index))
    if not elements:
        raise ValueError("The approved plan has no projectable actions")
    return elements


def workflow_projection_elements(context: ServerContext, status: SOPWorkflowStatus, calibration: PlanarCalibration) -> list[PlanarUIElement]:
    step = status.current_step
    if status.stage != "active" or step is None:
        return []
    # The SOP panel is the one projection a person reads while their hands are busy,
    # so it is the one that asks Desk Sense first. `placed_bounds` returns the preferred
    # rectangle unchanged when the desk has no opinion, so an uncalibrated desk still
    # projects exactly what it projected before.
    x, y, width, height = placed_bounds(context, "workflow-step", agent_application_bounds(calibration))
    button_height = min(0.10, height * 0.22)
    elements: list[PlanarUIElement] = []
    matched_ids = [
        str(item["id"])
        for item in context.spatial_tools.list_objects()
        if str(item["label"]).casefold() in step.instruction.casefold()
    ]
    if matched_ids:
        elements.extend(
            highlight_elements(
                context,
                SceneProjectionAction(kind="highlight", label="SOP parts", object_ids=matched_ids),
                calibration,
                0,
            )
        )
    elements.extend(
        [
            PlanarUIElement(
                id="workflow-step",
                label=f"Step {step.index} of {len(status.steps)}",
                description=step.instruction,
                action="workflow_info",
                bounds_m=(x, y, width, height - button_height - 0.015),
                fill="#26344f",
                stroke="#9bbcff",
                draggable=True,
            ),
            PlanarUIElement(
                id="workflow-next",
                label="Confirm and continue",
                description="Advance only after completing and checking this SOP step.",
                action="workflow_next",
                bounds_m=(x, y + height - button_height, width, button_height),
                fill="#25472e",
                stroke="#a9edbe",
            ),
        ]
    )
    return elements


def highlight_elements(context: ServerContext, action: SceneProjectionAction, calibration: PlanarCalibration, action_index: int) -> list[PlanarUIElement]:
    elements: list[PlanarUIElement] = []
    for object_index, object_id in enumerate(action.object_ids):
        item = context.world.objects.get(object_id)
        if item is None:
            continue
        try:
            x, y, width, height = context.planar_measurement.desk_bounds(item, calibration, context.camera.get_resolution())
        except ValueError:
            continue
        padding = max(0.01, min(width, height) * 0.15)
        elements.append(
            PlanarUIElement(
                id=f"agent-highlight-{action_index}-{object_index}",
                label=f"AI: {item.label}",
                description="Tracked object selected for your request",
                action="agent_focus",
                bounds_m=(x - padding, y - padding, width + 2 * padding, height + 2 * padding),
                fill="#3d2b0e",
                stroke="#ffcf66",
                draggable=True,
            )
        )
    return elements


def application_elements(application: SceneApplication, calibration: PlanarCalibration, action_index: int) -> list[PlanarUIElement]:
    x, y, width, height = agent_application_bounds(calibration)
    gap = min(0.015, height * 0.04)
    widget_height = (height - gap * (len(application.widgets) - 1)) / len(application.widgets)
    return [
        PlanarUIElement(
            id=f"agent-app-{application.id}-{widget.id}-{action_index}",
            label=widget.label,
            description=widget.description or application.summary,
            action="agent_toggle" if widget.kind == "task" else "agent_application",
            bounds_m=(x, y + index * (widget_height + gap), width, widget_height),
            fill="#173955" if widget.kind == "note" else "#2b3d1c",
            stroke="#83d5ff" if widget.kind == "note" else "#b5e879",
            draggable=True,
            toggleable=widget.kind == "task",
        )
        for index, widget in enumerate(application.widgets)
    ]


def local_scene_application(request: str) -> SceneApplication:
    fragments = [fragment.strip(" .") for fragment in request.replace("\n", ";").split(";") if fragment.strip(" .")]
    widgets = [
        SceneApplicationWidget(
            id=f"item-{index + 1}",
            label=fragment[:80],
            description="Pinch to move this projected widget.",
            kind="task" if len(fragments) > 1 else "note",
        )
        for index, fragment in enumerate(fragments[:6])
    ]
    if not widgets:
        widgets = [SceneApplicationWidget(id="item-1", label=request[:80], kind="note")]
    title = request[:80].rstrip(" .")
    return SceneApplication(
        id="generated-app",
        title=title or "Generated application",
        summary=f"Projection workspace generated for: {request[:140]}",
        widgets=widgets,
    )


def agent_message_bounds(calibration: PlanarCalibration) -> tuple[float, float, float, float]:
    raw_bounds = calibration.metadata.get("desk_bounds_m")
    if isinstance(raw_bounds, dict):
        try:
            min_x = float(raw_bounds["min_x"])
            min_y = float(raw_bounds["min_y"])
            max_x = float(raw_bounds["max_x"])
            max_y = float(raw_bounds["max_y"])
            width, height = max_x - min_x, max_y - min_y
            if width > 0 and height > 0:
                return min_x + width * 0.52, min_y + height * 0.08, width * 0.40, height * 0.18
        except (KeyError, TypeError, ValueError):
            pass
    return 0.42, 0.10, 0.34, 0.16


def agent_application_bounds(calibration: PlanarCalibration) -> tuple[float, float, float, float]:
    raw_bounds = calibration.metadata.get("desk_bounds_m")
    if isinstance(raw_bounds, dict):
        try:
            min_x = float(raw_bounds["min_x"])
            min_y = float(raw_bounds["min_y"])
            max_x = float(raw_bounds["max_x"])
            max_y = float(raw_bounds["max_y"])
            width, height = max_x - min_x, max_y - min_y
            if width > 0 and height > 0:
                return min_x + width * 0.52, min_y + height * 0.08, width * 0.40, height * 0.76
        except (KeyError, TypeError, ValueError):
            pass
    return 0.42, 0.10, 0.34, 0.52


def agent_layout_bounds(calibration: PlanarCalibration) -> tuple[float, float, float, float] | None:
    raw_bounds = calibration.metadata.get("desk_bounds_m")
    if not isinstance(raw_bounds, dict):
        return None
    try:
        min_x = float(raw_bounds["min_x"])
        min_y = float(raw_bounds["min_y"])
        max_x = float(raw_bounds["max_x"])
        max_y = float(raw_bounds["max_y"])
    except (KeyError, TypeError, ValueError):
        return None
    width, height = max_x - min_x, max_y - min_y
    if width <= 0 or height <= 0:
        return None
    return min_x, min_y, width, height
