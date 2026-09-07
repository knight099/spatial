import pytest

from core.surface import RectMM, Scene, SceneElement
from core.surface.store import HISTORY_LIMIT, SceneStore
from core.telemetry import LatencyRecorder


def element(element_id: str, x: float = 0.0) -> SceneElement:
    return SceneElement(
        id=element_id,
        kind="rect",
        bounds=RectMM(x_mm=x, y_mm=0.0, w_mm=100.0, h_mm=50.0),
    )


def test_store_starts_empty_at_version_zero() -> None:
    store = SceneStore()
    assert store.version == 0
    assert store.scene == Scene()


def test_set_scene_bumps_version_once_and_returns_ops() -> None:
    store = SceneStore()
    update = store.set_scene(Scene(elements=(element("a"), element("b"))))
    assert store.version == 1
    assert update.version == 1
    assert {op.op for op in update.ops} == {"add"}
    assert len(update.ops) == 2


def test_no_op_mutation_does_not_bump_version() -> None:
    store = SceneStore()
    store.set_scene(Scene(elements=(element("a"),)))
    update = store.set_scene(Scene(elements=(element("a"),)))
    assert store.version == 1
    assert update.ops == ()


def test_ops_since_returns_updates_after_given_version() -> None:
    store = SceneStore()
    store.set_scene(Scene(elements=(element("a"),)))
    store.set_scene(Scene(elements=(element("a", x=5.0),)))
    updates = store.ops_since(1)
    assert updates is not None
    assert [u.version for u in updates] == [2]


def test_ops_since_current_version_is_empty_not_none() -> None:
    store = SceneStore()
    store.set_scene(Scene(elements=(element("a"),)))
    assert store.ops_since(1) == ()


def test_ops_since_future_version_signals_resync() -> None:
    store = SceneStore()
    assert store.ops_since(99) is None


def test_ops_since_evicted_version_signals_resync() -> None:
    store = SceneStore()
    for index in range(HISTORY_LIMIT + 5):
        store.set_scene(Scene(elements=(element("a", x=float(index)),)))
    assert store.ops_since(1) is None
    assert store.ops_since(store.version - 1) is not None


def test_snapshot_carries_matching_version() -> None:
    store = SceneStore()
    store.set_scene(Scene(elements=(element("a"),)))
    snapshot = store.snapshot()
    assert snapshot.version == store.version
    assert snapshot.scene.element_ids() == {"a"}


def test_store_records_diff_latency() -> None:
    recorder = LatencyRecorder()
    store = SceneStore(recorder=recorder)
    store.set_scene(Scene(elements=(element("a"),)))
    assert len(recorder.samples("scene_diff")) == 1


def test_mutate_records_the_scene_diff_it_performs() -> None:
    """Task 13 asserts a scene_diff budget; only set_scene was feeding it."""
    from core.surface import AddOp

    recorder = LatencyRecorder()
    store = SceneStore(recorder=recorder)
    store.mutate(AddOp(element=element("a")))
    assert len(recorder.samples("scene_diff")) == 1


def test_mutate_records_no_diff_when_there_is_nothing_to_diff() -> None:
    """An early return performed no diff, so it must not claim to have timed one."""
    from core.surface import AddOp

    recorder = LatencyRecorder()
    store = SceneStore(recorder=recorder)
    store.mutate()
    assert recorder.samples("scene_diff") == []
    store.mutate(AddOp(element=element("a")))
    store.mutate(AddOp(element=element("a")))
    assert len(recorder.samples("scene_diff")) == 1


def test_store_rejects_ops_producing_invalid_scene() -> None:
    from core.surface import AddOp

    store = SceneStore()
    orphan = SceneElement(
        id="child",
        kind="text",
        bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=10.0, h_mm=10.0),
        parent="ghost",
    )
    with pytest.raises(ValueError, match="unknown parent"):
        store.mutate(AddOp(element=orphan))
    assert store.version == 0


def test_mutate_with_no_op_does_not_bump_version() -> None:
    from core.surface import UpdateOp

    store = SceneStore()
    store.set_scene(Scene(elements=(element("a"),)))
    # Update with identical element: no-op.
    update = store.mutate(UpdateOp(element=element("a")))
    assert store.version == 1
    assert update.ops == ()


def test_mutate_removing_absent_element_does_not_bump_version() -> None:
    from core.surface import RemoveOp

    store = SceneStore()
    store.set_scene(Scene(elements=(element("a"),)))
    # Remove non-existent element: no-op.
    update = store.mutate(RemoveOp(id="ghost"))
    assert store.version == 1
    assert update.ops == ()
    assert store.scene.element_ids() == {"a"}


def test_mutate_normalizes_ops_to_satisfy_parent_constraints() -> None:
    from core.surface import AddOp, apply_ops

    store = SceneStore()
    parent = SceneElement(
        id="parent",
        kind="group",
        bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=200.0, h_mm=100.0),
    )
    child = SceneElement(
        id="child",
        kind="rect",
        bounds=RectMM(x_mm=10.0, y_mm=10.0, w_mm=50.0, h_mm=50.0),
        parent="parent",
    )
    before = store.scene
    # Submit child-first (reverse order): mutate validates destination, not waypoints.
    update = store.mutate(AddOp(element=child), AddOp(element=parent))
    # Emitted ops must be parent-first so client can apply sequentially.
    assert len(update.ops) == 2
    assert isinstance(update.ops[0], AddOp)
    assert isinstance(update.ops[1], AddOp)
    assert update.ops[0].element.id == "parent"
    assert update.ops[1].element.id == "child"
    # Round-trip: applying emitted ops to pre-mutation scene equals new scene.
    assert apply_ops(before, update.ops) == store.scene


def test_mutate_handles_three_level_nesting_in_reverse_order() -> None:
    from core.surface import AddOp, apply_ops

    store = SceneStore()
    grandparent = SceneElement(
        id="grandparent",
        kind="group",
        bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=300.0, h_mm=200.0),
    )
    parent = SceneElement(
        id="parent",
        kind="group",
        bounds=RectMM(x_mm=10.0, y_mm=10.0, w_mm=280.0, h_mm=180.0),
        parent="grandparent",
    )
    child = SceneElement(
        id="child",
        kind="rect",
        bounds=RectMM(x_mm=20.0, y_mm=20.0, w_mm=50.0, h_mm=50.0),
        parent="parent",
    )
    before = store.scene
    # Submit in fully reversed order: child, parent, grandparent.
    update = store.mutate(
        AddOp(element=child),
        AddOp(element=parent),
        AddOp(element=grandparent),
    )
    assert len(update.ops) == 3
    assert isinstance(update.ops[0], AddOp)
    assert isinstance(update.ops[1], AddOp)
    assert isinstance(update.ops[2], AddOp)
    # Emitted order must be grandparent, parent, child.
    assert update.ops[0].element.id == "grandparent"
    assert update.ops[1].element.id == "parent"
    assert update.ops[2].element.id == "child"
    # Round-trip verification.
    assert apply_ops(before, update.ops) == store.scene


def test_mutate_emitted_ops_round_trip() -> None:
    from core.surface import AddOp, UpdateOp, apply_ops

    store = SceneStore()
    store.set_scene(Scene(elements=(element("a"), element("b"))))
    before = store.scene
    # Mutate: update "a", add "c".
    update = store.mutate(
        UpdateOp(element=element("a", x=99.0)),
        AddOp(element=element("c")),
    )
    # Applying emitted ops to the previous scene must equal the new scene.
    reconstructed = apply_ops(before, update.ops)
    assert reconstructed == store.scene
