"""Parsers for the settings values that arrive as strings.

`Settings` fields carrying a list or a resolution are single strings because they come
from the environment. Turning them into structured values is validation, not composition,
so it lives here rather than in `context.py` — which stays a description of what the
server holds.

Each parser raises `ValueError` naming the environment variable, so a typo in `.env`
fails at startup with something an operator can act on.
"""

from __future__ import annotations

from math import isfinite

from core.config import settings
from devices.cameras.network import stream_transport


def parse_camera_time_offsets(value: str) -> dict[str, float]:
    offsets: dict[str, float] = {}
    for item in value.split(","):
        entry = item.strip()
        if not entry:
            continue
        camera_id, separator, offset = entry.partition("=")
        if not separator or not camera_id.strip():
            raise ValueError("SPATIAL_CAMERA_TIME_OFFSETS_MS entries must use camera_id=offset_ms")
        offset_ms = float(offset)
        if not isfinite(offset_ms):
            raise ValueError("SPATIAL_CAMERA_TIME_OFFSETS_MS offsets must be finite")
        offsets[camera_id.strip()] = offset_ms
    return offsets


def parse_display_resolution(value: str) -> tuple[int, int]:
    width_text, separator, height_text = value.lower().partition("x")
    if not separator:
        raise ValueError("Projector resolution must use WIDTHxHEIGHT")
    width, height = int(width_text), int(height_text)
    if not 320 <= width <= 7680 or not 240 <= height <= 4320:
        raise ValueError("Projector resolution must be between 320x240 and 7680x4320")
    return width, height


def parse_additional_camera_indices() -> list[int]:
    return [
        int(value)
        for value in settings.camera_additional_device_indices.split(",")
        if value.strip()
    ]


def parse_camera_network_urls() -> list[str]:
    """The configured stream URLs, each validated as one OpenCV can open.

    A typo fails here, at startup, naming the variable — rather than at the first frame,
    where a desk with no camera looks like a desk with a broken camera.
    """
    urls = [value.strip() for value in settings.camera_network_urls.split(",") if value.strip()]
    for url in urls:
        try:
            stream_transport(url)
        except ValueError as error:
            raise ValueError(f"SPATIAL_CAMERA_NETWORK_URLS: {error}") from error
    return urls


def gemini_api_key() -> str | None:
    return None if settings.gemini_api_key is None else settings.gemini_api_key.get_secret_value()
