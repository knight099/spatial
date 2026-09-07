from typing import Any


class ProviderRegistry:
    """Provider selection by capability/name, never by vendor conditionals in apps."""

    def __init__(self) -> None:
        self._providers: dict[str, dict[str, Any]] = {}

    def register(self, category: str, name: str, provider: Any) -> None:
        self._providers.setdefault(category, {})[name] = provider

    def get(self, category: str, name: str) -> Any:
        return self._providers[category][name]

    def names(self, category: str) -> list[str]:
        return sorted(self._providers.get(category, {}))
