from html import escape
from math import isfinite

from pydantic import BaseModel, model_validator

from core.calibration.models import PlanarCalibration
from core.events.models import Event, EventType


class PlanarUIElement(BaseModel):
    """Interactive UI element expressed in physical desk coordinates."""

    id: str
    label: str
    action: str
    bounds_m: tuple[float, float, float, float]
    description: str | None = None
    fill: str = "#1f5236"
    stroke: str = "#8ef0bc"
    draggable: bool = False
    toggleable: bool = False
    toggled: bool = False

    @model_validator(mode="after")
    def bounds_must_have_positive_size(self) -> "PlanarUIElement":
        _, _, width, height = self.bounds_m
        if width <= 0 or height <= 0:
            raise ValueError("Planar UI bounds must have positive width and height")
        return self

    def contains(self, point_m: tuple[float, float]) -> bool:
        x, y, width, height = self.bounds_m
        point_x, point_y = point_m
        return x <= point_x <= x + width and y <= point_y <= y + height

    def corners_m(self) -> list[tuple[float, float]]:
        x, y, width, height = self.bounds_m
        return [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]


class PlanarProjectionRenderer:
    """Renders desk-coordinate UI elements into calibrated projector SVG."""

    def __init__(self, calibration: PlanarCalibration, resolution: tuple[int, int]) -> None:
        self.calibration = calibration
        self.width, self.height = resolution
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Projector resolution must be positive")

    def project_corners(self, element: PlanarUIElement) -> list[tuple[float, float]]:
        homography = self.calibration.desk_to_projector()
        return [homography.apply(point) for point in element.corners_m()]

    def render_svg(self, elements: list[PlanarUIElement], hovered_element_ids: set[str] | None = None) -> str:
        hovered = hovered_element_ids or set()
        rendered_elements = "".join(self._render_element(element, element.id in hovered) for element in elements)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}">'
            f'<rect width="{self.width}" height="{self.height}" fill="#101313"/>'
            f"{rendered_elements}"
            "</svg>"
        )

    def _render_element(self, element: PlanarUIElement, hovered: bool) -> str:
        corners = self.project_corners(element)
        points = " ".join(f"{x:.2f},{y:.2f}" for x, y in corners)
        first_x, first_y = corners[0]
        label = escape(f"✓ {element.label}" if element.toggled else element.label)
        action = escape(element.action)
        fill = "#347d55" if hovered else "#2f5d39" if element.toggled else element.fill
        stroke = "#fff0a6" if hovered else element.stroke
        hovered_value = str(hovered).lower()
        return (
            f'<g id="{escape(element.id)}" data-action="{action}" data-hovered="{hovered_value}">'
            f'<polygon points="{points}" fill="{escape(fill)}" fill-opacity="0.92" '
            f'stroke="{escape(stroke)}" stroke-width="{6 if hovered else 4}"/>'
            f'<text x="{first_x + 18:.2f}" y="{first_y + 42:.2f}" fill="#edf6f1" '
            'font-family="system-ui, sans-serif" font-size="28" font-weight="700">'
            f"{label}</text>{self._render_description(element, first_x, first_y)}</g>"
        )

    @staticmethod
    def _render_description(element: PlanarUIElement, origin_x: float, origin_y: float) -> str:
        if element.description is None:
            return ""
        return (
            f'<text x="{origin_x + 18:.2f}" y="{origin_y + 72:.2f}" fill="#b8d4c3" '
            'font-family="system-ui, sans-serif" font-size="18">'
            f"{escape(element.description)}</text>"
        )


class PlanarSurfaceController:
    """Local state consumer for the first projected application action."""

    def __init__(self) -> None:
        self._folder_open = False
        self._agent_elements: list[PlanarUIElement] = []
        self._agent_layout_bounds: tuple[float, float, float, float] | None = None

    def reset(self) -> None:
        self._folder_open = False
        self._agent_elements = []
        self._agent_layout_bounds = None

    def set_agent_elements(
        self,
        elements: list[PlanarUIElement],
        layout_bounds_m: tuple[float, float, float, float] | None = None,
    ) -> None:
        self._agent_elements = list(elements)
        self._agent_layout_bounds = layout_bounds_m

    def agent_elements(self) -> list[PlanarUIElement]:
        """The agent-owned elements, copied. The base element is not one of them."""
        return list(self._agent_elements)

    def agent_layout_bounds(self) -> tuple[float, float, float, float] | None:
        """The layout a moved element is constrained to, or None if unconstrained."""
        return self._agent_layout_bounds

    def clear_agent_elements(self) -> None:
        self._agent_elements = []
        self._agent_layout_bounds = None

    def elements(self, calibration: PlanarCalibration | None = None) -> list[PlanarUIElement]:
        bounds_m = self._element_bounds(calibration)
        if self._folder_open:
            base_elements = [
                PlanarUIElement(
                    id="folder-home",
                    label="Folder opened",
                    description="Spatial workspace ready",
                    action="folder_opened",
                    bounds_m=bounds_m,
                )
            ]
        else:
            base_elements = [
                PlanarUIElement(
                    id="folder-home",
                    label="Open folder",
                    description="Pinch to open",
                    action="open_folder",
                    bounds_m=bounds_m,
                )
            ]
        return [*base_elements, *self._agent_elements]

    def consume(self, event: Event) -> bool:
        if event.type == EventType.pointer_click and event.payload.get("action") == "open_folder":
            self._folder_open = True
            return True
        if event.type == EventType.pointer_click and event.payload.get("action") == "agent_toggle":
            target_id = event.payload.get("target_id")
            return isinstance(target_id, str) and self.toggle_agent_element(target_id)
        if event.type != EventType.pointer_drag or not str(event.payload.get("action", "")).startswith("agent_"):
            return False
        target_id = event.payload.get("target_id")
        position = event.payload.get("desk_position_m")
        offset = event.payload.get("drag_offset_m")
        if not isinstance(target_id, str) or not isinstance(position, dict) or not isinstance(offset, dict):
            return False
        try:
            position_x = float(position["x"])
            position_y = float(position["y"])
            offset_x = float(offset["x"])
            offset_y = float(offset["y"])
        except (KeyError, TypeError, ValueError):
            return False
        return self.move_agent_element(target_id, (position_x, position_y), (offset_x, offset_y))

    def toggle_agent_element(self, element_id: str) -> bool:
        for index, element in enumerate(self._agent_elements):
            if element.id != element_id or not element.toggleable:
                continue
            self._agent_elements[index] = element.model_copy(update={"toggled": not element.toggled})
            return True
        return False

    def move_agent_element(
        self,
        element_id: str,
        desk_position_m: tuple[float, float],
        drag_offset_m: tuple[float, float],
    ) -> bool:
        for index, element in enumerate(self._agent_elements):
            if element.id != element_id or not element.draggable:
                continue
            _, _, width, height = element.bounds_m
            next_x = desk_position_m[0] - drag_offset_m[0]
            next_y = desk_position_m[1] - drag_offset_m[1]
            next_x, next_y = self._constrain_agent_position(next_x, next_y, width, height)
            self._agent_elements[index] = element.model_copy(update={"bounds_m": (next_x, next_y, width, height)})
            return True
        return False

    def snapshot(self) -> dict[str, bool]:
        return {"folder_open": self._folder_open}

    def _constrain_agent_position(self, x: float, y: float, width: float, height: float) -> tuple[float, float]:
        if self._agent_layout_bounds is None:
            return x, y
        min_x, min_y, layout_width, layout_height = self._agent_layout_bounds
        max_x = min_x + max(0.0, layout_width - width)
        max_y = min_y + max(0.0, layout_height - height)
        return min(max(x, min_x), max_x), min(max(y, min_y), max_y)

    def _element_bounds(self, calibration: PlanarCalibration | None) -> tuple[float, float, float, float]:
        if calibration is None:
            return 0.10, 0.10, 0.24, 0.15
        raw_bounds = calibration.metadata.get("desk_bounds_m")
        if not isinstance(raw_bounds, dict):
            return 0.10, 0.10, 0.24, 0.15
        try:
            min_x = float(raw_bounds["min_x"])
            min_y = float(raw_bounds["min_y"])
            max_x = float(raw_bounds["max_x"])
            max_y = float(raw_bounds["max_y"])
        except (KeyError, TypeError, ValueError):
            return 0.10, 0.10, 0.24, 0.15
        width = max_x - min_x
        height = max_y - min_y
        if not all(isfinite(value) for value in (min_x, min_y, max_x, max_y)) or width <= 0 or height <= 0:
            return 0.10, 0.10, 0.24, 0.15
        return min_x + width * 0.10, min_y + height * 0.10, width * 0.24, height * 0.30
