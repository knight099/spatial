"""Server-authoritative scene state.

The store is the single writer of scene truth. Clients hold a mirror identified by
version number; when a client's version is unknown or has aged out of history it
must resync from a snapshot rather than guess.
"""

from __future__ import annotations

from collections import deque

from pydantic import BaseModel, ConfigDict

from core.surface.diff import AddOp, RemoveOp, SceneOp, UpdateOp, diff_scenes
from core.surface.scene import Scene, SceneElement
from core.telemetry import LatencyRecorder, StageTimer

HISTORY_LIMIT = 256


class SceneUpdate(BaseModel):
    model_config = ConfigDict(frozen=True)
    version: int
    ops: tuple[SceneOp, ...]


class SceneSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)
    version: int
    scene: Scene


class SceneStore:
    def __init__(self, recorder: LatencyRecorder | None = None) -> None:
        self._scene = Scene()
        self._version = 0
        self._history: deque[SceneUpdate] = deque(maxlen=HISTORY_LIMIT)
        self._recorder = recorder

    @property
    def scene(self) -> Scene:
        return self._scene

    @property
    def version(self) -> int:
        return self._version

    def mutate(self, *ops: SceneOp) -> SceneUpdate:
        if not ops:
            return SceneUpdate(version=self._version, ops=())
        # Build candidate by accumulating element changes in a dict, then construct
        # Scene once at the end. This validates the DESTINATION, not each waypoint,
        # so callers need not topologically order their batches.
        elements: dict[str, SceneElement] = {e.id: e for e in self._scene.elements}
        for operation in ops:
            if isinstance(operation, RemoveOp):
                elements.pop(operation.id, None)
            elif isinstance(operation, (AddOp, UpdateOp)):
                elements[operation.element.id] = operation.element
        # Validate by construction before committing: a rejected batch must leave
        # the store untouched.
        candidate = Scene(elements=tuple(elements.values()))
        # Detect no-op: nothing changed, don't bump version or emit ops.
        if candidate == self._scene:
            return SceneUpdate(version=self._version, ops=())
        # Normalise ops to exactly the effective change. This inherits Task 4's
        # ordering and eliminates no-op operations within the batch.
        with StageTimer("scene_diff", self._recorder):
            normalised_ops = diff_scenes(self._scene, candidate)
        return self._commit(candidate, normalised_ops)

    def set_scene(self, scene: Scene) -> SceneUpdate:
        with StageTimer("scene_diff", self._recorder):
            ops = diff_scenes(self._scene, scene)
        if not ops:
            return SceneUpdate(version=self._version, ops=())
        return self._commit(scene, ops)

    def snapshot(self) -> SceneSnapshot:
        return SceneSnapshot(version=self._version, scene=self._scene)

    def ops_since(self, version: int) -> tuple[SceneUpdate, ...] | None:
        if version == self._version:
            return ()
        if version > self._version or version < 0:
            return None
        oldest = self._history[0].version if self._history else self._version + 1
        if version + 1 < oldest:
            return None
        return tuple(update for update in self._history if update.version > version)

    def _commit(self, scene: Scene, ops: tuple[SceneOp, ...]) -> SceneUpdate:
        self._scene = scene
        self._version += 1
        update = SceneUpdate(version=self._version, ops=ops)
        self._history.append(update)
        return update
