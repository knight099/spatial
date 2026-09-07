from typing import Protocol


class LanguageModel(Protocol):
    name: str

    async def respond(self, messages: list[dict[str, str]], tools: list[dict[str, object]]) -> object: ...

