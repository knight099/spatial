from typing import Protocol

from ai.models import SpatialAIRequest, SpatialAIResponse
from ai.tools.base import SpatialToolRegistry


class SpatialAIProvider(Protocol):
    """Optional LLM/VLM adapter constrained to semantic Spatial tools."""

    name: str

    async def respond(self, request: SpatialAIRequest, tools: SpatialToolRegistry) -> SpatialAIResponse: ...
