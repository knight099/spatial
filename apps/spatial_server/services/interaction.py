"""Planar interaction status reporting."""

from __future__ import annotations

from apps.spatial_server.context import ServerContext


def interaction_status_payload(context: ServerContext) -> dict[str, object]:
    return {
        **context.planar_interaction.snapshot(),
        "surface": context.planar_surface.snapshot(),
        "validation": context.interaction_validation.snapshot(),
    }
