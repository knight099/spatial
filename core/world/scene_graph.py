from collections import defaultdict


class SceneGraph:
    """Explicit hierarchy for containment and parent-child spatial queries."""

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}
        self._children: defaultdict[str, set[str]] = defaultdict(set)

    def attach(self, child_id: str, parent_id: str) -> None:
        self.detach(child_id)
        self._parent[child_id] = parent_id
        self._children[parent_id].add(child_id)

    def detach(self, child_id: str) -> None:
        parent = self._parent.pop(child_id, None)
        if parent is not None:
            self._children[parent].discard(child_id)

    def parent_of(self, entity_id: str) -> str | None:
        return self._parent.get(entity_id)

    def children_of(self, entity_id: str) -> list[str]:
        return sorted(self._children[entity_id])

