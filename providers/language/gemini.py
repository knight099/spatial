"""A `LanguageModel` over Gemini, constructed only where one is wanted.

`google.genai` is imported inside `__init__`, never at module scope, so importing
this module on a desk with no `gemini` extra installed succeeds and the failure
arrives where somebody asked for the adapter — naming the extra rather than raising
`ModuleNotFoundError` out of a server start-up.

`respond` returns `object` because that is what the port promises. Parsing is the
caller's job (`core.listen.agent.parse_request`), and doing it there means one place
validates model output rather than one place per adapter.
"""

from __future__ import annotations

import json
from typing import Any

DEFAULT_MODEL = "gemini-3.8-flash"


class LanguageModelUnavailable(RuntimeError):
    """No language provider on this machine, and the message says which extra."""


class GeminiLanguageModel:
    """Text in, one JSON object out."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_MODEL,
        max_output_tokens: int = 1024,
    ) -> None:
        if not api_key.strip():
            raise LanguageModelUnavailable("A Gemini API key is required for this provider.")
        self.name = f"gemini:{model}"
        self._model = model
        self._max_output_tokens = max_output_tokens
        try:
            from google import genai  # deliberately not at module scope
        except ImportError as error:  # pragma: no cover - depends on the extra
            raise LanguageModelUnavailable(
                "No language provider is installed. Install the 'gemini' extra "
                "(pip install '.[gemini]')."
            ) from error
        # `Any` here is the vendor client, which has no stubs. It is confined to this
        # attribute and never leaves the module.
        self._client: Any = genai.Client(api_key=api_key)  # pragma: no cover - needs the extra

    async def respond(  # pragma: no cover - depends on the extra
        self, messages: list[dict[str, str]], tools: list[dict[str, object]]
    ) -> object:
        prompt = "\n\n".join(
            f"[{message.get('role', 'user')}] {message.get('content', '')}"
            for message in messages
        )
        prompt += "\n\n[tools] " + json.dumps(tools)
        response = await self._client.aio.models.generate_content(
            model=self._model,
            contents=prompt,
            config={
                "max_output_tokens": self._max_output_tokens,
                "response_mime_type": "application/json",
            },
        )
        text = (getattr(response, "text", "") or "").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # An unparseable reply is data, not an exception: the agent refuses it.
            return text
