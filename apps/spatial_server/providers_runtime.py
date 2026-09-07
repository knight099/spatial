"""The external-service providers a running server may hold, and nothing else.

Three lazy members, all reading only `settings`: OCR, scene description and the tool
agent, each a Gemini client that is `None` when its flag is off. They live here rather
than on `ServerContext` because that file is at its 400-line ceiling and these three
were the only members that never touch `self`.

A mixin, not a runtime object, deliberately. `DoRuntime` and `ListenRuntime` are fields
because they own state a route asks about; these own nothing. Keeping them as attributes
of the context means `context.gemini_ocr` stays what it was at every call site, and the
`monkeypatch.setitem(context.__dict__, "gemini_ocr", None)` idiom the suite uses to say
"no Gemini here" keeps working — a `cached_property` on a base class caches into the
instance's `__dict__`, the same place it did before.

The client is imported inside the property rather than at module scope, and an
`ImportError` is `None` with a logged reason rather than a raised one. That is what makes
an edition that ships no cloud client startable: `core/editions/manifest.py` forbids a
*module-scope* import of an excluded module, because the artefact would not import at all,
and permits a deferred one, because the feature then fails closed. `build_language_model`
in `listen_runtime.py` has read this way since Stage 4; this matches it.
"""

from __future__ import annotations

import logging
from functools import cached_property
from typing import TYPE_CHECKING

from apps.spatial_server import LOGGER_NAME
from apps.spatial_server.settings_parsing import gemini_api_key
from core.config import settings

if TYPE_CHECKING:  # pragma: no cover - the client is imported lazily at run time
    from providers.vision.gemini import GeminiOCRProvider, GeminiToolAgentProvider

logger = logging.getLogger(LOGGER_NAME)


def _ocr_provider() -> GeminiOCRProvider | None:
    """A configured Gemini OCR client, or `None` because this edition ships none."""
    try:
        from providers.vision.gemini import GeminiOCRProvider
    except ImportError as error:  # pragma: no cover - only on an edition without the client
        logger.warning("no cloud vision client in this edition: %s", error)
        return None
    return GeminiOCRProvider(
        use_api_key=settings.gemini_use_api_key,
        api_key=gemini_api_key(),
        project=settings.gemini_project,
        location=settings.gemini_location,
        model=settings.gemini_model,
    )


class ProvidersMixin:
    """Gemini-backed providers, constructed on first use and never at import."""

    @cached_property
    def gemini_ocr(self) -> GeminiOCRProvider | None:
        if not settings.gemini_ocr_enabled:
            return None
        return _ocr_provider()

    @cached_property
    def gemini_scene(self) -> GeminiOCRProvider | None:
        if not settings.gemini_scene_enabled:
            return None
        return _ocr_provider()

    @cached_property
    def gemini_agent(self) -> GeminiToolAgentProvider | None:
        if not settings.gemini_agent_enabled:
            return None
        try:
            from providers.vision.gemini import GeminiToolAgentProvider
        except ImportError as error:  # pragma: no cover - only on an edition without it
            logger.warning("no cloud tool-agent client in this edition: %s", error)
            return None
        return GeminiToolAgentProvider(
            use_api_key=settings.gemini_use_api_key,
            api_key=gemini_api_key(),
            project=settings.gemini_project,
            location=settings.gemini_location,
            model=settings.gemini_model,
        )
