import re

from ai.models import SpatialAIRequest, SpatialAIResponse, SpatialToolCall
from ai.tools.base import SpatialToolRegistry


class LocalSpatialAssistant:
    """Deterministic Phase 4 fallback that uses only semantic world tools."""

    name = "local-semantic-assistant"

    def __init__(self, tools: SpatialToolRegistry) -> None:
        self.tools = tools

    async def respond(self, request: SpatialAIRequest) -> SpatialAIResponse:
        query = request.query.casefold()
        if self._requests_object_list(query):
            objects = self.tools.list_objects()
            if not objects:
                return SpatialAIResponse(
                    answer="I cannot see any active tracked objects right now.",
                    tool_calls=[SpatialToolCall(name="list_objects")],
                    data={"objects": []},
                )
            labels = ", ".join(f"{item['label']} ({item['id']})" for item in objects)
            return SpatialAIResponse(
                answer=f"I can currently see: {labels}.",
                tool_calls=[SpatialToolCall(name="list_objects")],
                data={"objects": objects},
            )
        label = self._requested_label(query)
        if label is not None:
            if self._requests_measurement(query):
                return self._measure(label)
            objects = self.tools.find_object(label)
            if not objects:
                return SpatialAIResponse(
                    answer=f"I cannot find a visible {label}.",
                    tool_calls=[SpatialToolCall(name="find_object", arguments={"label": label})],
                    data={"objects": []},
                )
            labels = ", ".join(item["id"] for item in objects)
            return SpatialAIResponse(
                answer=f"I found {len(objects)} visible {label}: {labels}.",
                tool_calls=[SpatialToolCall(name="find_object", arguments={"label": label})],
                data={"objects": objects},
            )
        return SpatialAIResponse(
            answer="Try “list objects” or “find cup”. This local Phase 4 assistant only queries the semantic SpatialWorld.",
        )

    @staticmethod
    def _requests_object_list(query: str) -> bool:
        return any(phrase in query for phrase in ("list objects", "what can you see", "what do you see", "show objects"))

    @staticmethod
    def _requested_label(query: str) -> str | None:
        match = re.search(
            r"(?:find|locate|where is|where's|measure|how big is)\s+(?:the\s+|a\s+|an\s+)?(.+)",
            query,
        )
        if match is None:
            return None
        label = re.sub(r"[?.!]+$", "", match.group(1)).strip()
        return label or None

    def _measure(self, label: str) -> SpatialAIResponse:
        objects = self.tools.find_object(label)
        if not objects:
            return SpatialAIResponse(
                answer=f"I cannot find a visible {label} to measure.",
                tool_calls=[SpatialToolCall(name="find_object", arguments={"label": label})],
            )
        object_id = str(objects[0]["id"])
        try:
            measurement = self.tools.measure_object(object_id)
        except (RuntimeError, ValueError) as error:
            return SpatialAIResponse(
                answer=f"I cannot measure {label}: {error}.",
                tool_calls=[SpatialToolCall(name="measure_object", arguments={"object_id": object_id})],
            )
        return SpatialAIResponse(
            answer=(
                f"{measurement['label']} is approximately {measurement['width_m']:.3f} m wide "
                f"by {measurement['height_m']:.3f} m tall."
            ),
            tool_calls=[SpatialToolCall(name="measure_object", arguments={"object_id": object_id})],
            data={"measurement": measurement},
        )

    @staticmethod
    def _requests_measurement(query: str) -> bool:
        return query.startswith(("measure ", "how big is "))
