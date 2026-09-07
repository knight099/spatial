"""Scene diffing.

The transport carries operations, not frames. Order matters: removals are emitted
before additions so a client applying operations sequentially never holds an
element whose parent has been deleted.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, ConfigDict

from core.surface.scene import Scene, SceneElement


class AddOp(BaseModel):
    model_config = ConfigDict(frozen=True)
    op: Literal["add"] = "add"
    element: SceneElement


class UpdateOp(BaseModel):
    model_config = ConfigDict(frozen=True)
    op: Literal["update"] = "update"
    element: SceneElement


class RemoveOp(BaseModel):
    model_config = ConfigDict(frozen=True)
    op: Literal["remove"] = "remove"
    id: str


SceneOp = AddOp | UpdateOp | RemoveOp


def _topo_sort_additions(elements: dict[str, SceneElement]) -> list[str]:
    """Sort element IDs so parents come before children."""
    result: list[str] = []
    emitted: set[str] = set()

    def can_emit(elem_id: str) -> bool:
        parent = elements[elem_id].parent
        # Parent constraint is satisfied if: no parent, parent already emitted,
        # or parent not being added (already exists in previous scene)
        return parent is None or parent in emitted or parent not in elements

    pending = set(elements.keys())
    while pending:
        ready = [eid for eid in pending if can_emit(eid)]
        if not ready:
            raise ValueError(f"Cycle or unsatisfiable parent constraint in additions: {pending}")
        ready.sort()  # Deterministic order among peers
        for eid in ready:
            result.append(eid)
            emitted.add(eid)
            pending.remove(eid)

    return result


def _topo_sort_removals(elements: dict[str, SceneElement]) -> list[str]:
    """Sort element IDs so children come before parents."""
    # Build child map: only track children that are themselves being removed
    children: dict[str, list[str]] = {eid: [] for eid in elements}
    for eid, elem in elements.items():
        if elem.parent is not None and elem.parent in elements:
            children[elem.parent].append(eid)

    result: list[str] = []
    emitted: set[str] = set()

    def can_emit(elem_id: str) -> bool:
        # All children being removed must be emitted first
        return all(child in emitted for child in children.get(elem_id, []))

    pending = set(elements.keys())
    while pending:
        ready = [eid for eid in pending if can_emit(eid)]
        if not ready:
            raise ValueError(f"Cycle in parent graph for removals: {pending}")
        ready.sort()  # Deterministic order among peers
        for eid in ready:
            result.append(eid)
            emitted.add(eid)
            pending.remove(eid)

    return result


def diff_scenes(previous: Scene, current: Scene) -> tuple[SceneOp, ...]:
    before = previous.by_id
    after = current.by_id

    to_remove = {key: before[key] for key in before if key not in after}
    to_add = {key: after[key] for key in after if key not in before}

    removals: list[SceneOp] = [RemoveOp(id=eid) for eid in _topo_sort_removals(to_remove)]
    additions: list[SceneOp] = [AddOp(element=after[eid]) for eid in _topo_sort_additions(to_add)]
    updates: list[SceneOp] = [
        UpdateOp(element=after[key])
        for key in after
        if key in before and after[key] != before[key]
    ]
    return (*removals, *additions, *updates)


def apply_ops(scene: Scene, ops: Iterable[SceneOp]) -> Scene:
    result = scene
    for operation in ops:
        if isinstance(operation, RemoveOp):
            result = result.without_element(operation.id)
        else:
            result = result.with_element(operation.element)
    return result
