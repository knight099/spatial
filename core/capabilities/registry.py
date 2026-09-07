class CapabilityRegistry:
    def __init__(self) -> None:
        self._capabilities: dict[str, set[str]] = {}

    def register(self, owner_id: str, capabilities: set[str]) -> None:
        self._capabilities[owner_id] = set(capabilities)

    def supports(self, capability: str, owner_id: str | None = None) -> bool:
        if owner_id is not None:
            return capability in self._capabilities.get(owner_id, set())
        return any(capability in values for values in self._capabilities.values())

    def for_owner(self, owner_id: str) -> set[str]:
        return set(self._capabilities.get(owner_id, set()))

