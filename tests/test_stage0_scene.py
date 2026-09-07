import pytest
from pydantic import ValidationError

from core.surface import RectMM, Scene, SceneElement


def element(element_id: str, x: float = 0.0, z: int = 0) -> SceneElement:
    return SceneElement(
        id=element_id,
        kind="rect",
        bounds=RectMM(x_mm=x, y_mm=0.0, w_mm=100.0, h_mm=50.0),
        z=z,
    )


def test_rect_requires_positive_extent() -> None:
    with pytest.raises(ValidationError):
        RectMM(x_mm=0.0, y_mm=0.0, w_mm=0.0, h_mm=50.0)


def test_scene_indexes_elements_by_id() -> None:
    scene = Scene(elements=(element("a"), element("b")))
    assert set(scene.by_id) == {"a", "b"}
    assert scene.by_id["a"].kind == "rect"


def test_scene_rejects_duplicate_ids() -> None:
    with pytest.raises(ValidationError, match="duplicate element id"):
        Scene(elements=(element("a"), element("a")))


def test_with_element_replaces_by_id_and_leaves_original_untouched() -> None:
    scene = Scene(elements=(element("a", x=0.0),))
    updated = scene.with_element(element("a", x=250.0))
    assert updated.by_id["a"].bounds.x_mm == 250.0
    assert scene.by_id["a"].bounds.x_mm == 0.0
    assert len(updated.elements) == 1


def test_without_element_removes_and_is_idempotent() -> None:
    scene = Scene(elements=(element("a"), element("b")))
    assert scene.without_element("a").element_ids() == frozenset({"b"})
    assert scene.without_element("zzz").element_ids() == frozenset({"a", "b"})


def test_scene_elements_are_immutable() -> None:
    scene = Scene(elements=(element("a"),))
    # Runtime type guard: the ignore is the point of the test, not a silenced defect.
    # mypy knows the model is frozen and rejects the assignment statically; the
    # assertion is that pydantic also refuses it at runtime, where untyped callers live.
    with pytest.raises(ValidationError):
        scene.by_id["a"].z = 5  # type: ignore[misc]


def test_parent_reference_must_exist() -> None:
    child = SceneElement(
        id="child",
        kind="text",
        bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=10.0, h_mm=10.0),
        parent="ghost",
    )
    with pytest.raises(ValidationError, match="unknown parent"):
        Scene(elements=(child,))


def test_element_style_is_immutable_guarding_against_aliasing() -> None:
    """Guard against in-place mutation of SceneElement.style."""
    elem = SceneElement(
        id="styled",
        kind="rect",
        bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=100.0, h_mm=50.0),
        style={"color": "red"},
    )
    # Runtime type guard: mypy already knows a Mapping has no __setitem__, so the ignore
    # keeps the statement compiling in order to prove the runtime object refuses it too.
    with pytest.raises(TypeError):
        elem.style["injected"] = "blue"  # type: ignore[index]


def test_scene_by_id_is_immutable_guarding_against_poisoning() -> None:
    """Guard against poisoning Scene.by_id with phantom elements."""
    scene = Scene(elements=(element("a"),))
    ghost = element("ghost")
    # Runtime type guard: as above, the static error is expected; the runtime TypeError
    # is what stops a phantom element from being poked into by_id.
    with pytest.raises(TypeError):
        scene.by_id["ghost"] = ghost  # type: ignore[index]


def test_scene_json_round_trip_preserves_style_immutability() -> None:
    """Verify style immutability survives JSON serialization for WebSocket transport."""
    original = Scene(
        elements=(
            SceneElement(
                id="styled",
                kind="text",
                bounds=RectMM(x_mm=10.0, y_mm=20.0, w_mm=100.0, h_mm=50.0),
                z=5,
                content="hello",
                style={"color": "blue", "opacity": 0.8, "border": 2, "bold": True},
            ),
        )
    )
    json_str = original.model_dump_json()
    reloaded = Scene.model_validate_json(json_str)
    assert reloaded == original
    assert reloaded.by_id["styled"].style == {
        "color": "blue",
        "opacity": 0.8,
        "border": 2,
        "bold": True,
    }
    # Runtime type guard: the ignore lets the test attempt a mutation the type system
    # forbids, proving immutability survived the JSON round trip on the wire path.
    with pytest.raises(TypeError):
        reloaded.by_id["styled"].style["injected"] = "red"  # type: ignore[index]


def test_diff_emits_add_for_new_element() -> None:
    from core.surface import diff_scenes

    ops = diff_scenes(Scene(), Scene(elements=(element("a"),)))
    assert [op.op for op in ops] == ["add"]


def test_diff_emits_remove_for_deleted_element() -> None:
    from core.surface import RemoveOp, diff_scenes

    ops = diff_scenes(Scene(elements=(element("a"),)), Scene())
    assert [op.op for op in ops] == ["remove"]
    assert isinstance(ops[0], RemoveOp)
    assert ops[0].id == "a"


def test_diff_emits_update_only_when_element_changed() -> None:
    from core.surface import UpdateOp, diff_scenes

    before = Scene(elements=(element("a", x=0.0), element("b")))
    after = Scene(elements=(element("a", x=10.0), element("b")))
    ops = diff_scenes(before, after)
    assert len(ops) == 1
    assert ops[0].op == "update"
    assert isinstance(ops[0], UpdateOp)
    assert ops[0].element.id == "a"


def test_diff_of_identical_scenes_is_empty() -> None:
    from core.surface import diff_scenes

    scene = Scene(elements=(element("a"), element("b")))
    assert diff_scenes(scene, scene) == ()


def test_apply_ops_reconstructs_target_scene() -> None:
    from core.surface import apply_ops, diff_scenes

    before = Scene(elements=(element("a", x=0.0), element("b")))
    after = Scene(elements=(element("a", x=10.0), element("c")))
    reconstructed = apply_ops(before, diff_scenes(before, after))
    assert reconstructed == after


def test_removes_are_ordered_before_adds() -> None:
    """A client applying ops in order must never hold a child whose parent is gone."""
    from core.surface import diff_scenes

    before = Scene(elements=(element("a"),))
    after = Scene(elements=(element("b"),))
    ops = diff_scenes(before, after)
    assert [op.op for op in ops] == ["remove", "add"]


def test_added_parents_precede_added_children() -> None:
    """Adding a parent and child together must emit parent first."""
    from core.surface import apply_ops, diff_scenes

    before = Scene()
    grp = SceneElement(
        id="grp", kind="group", bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=200.0, h_mm=200.0)
    )
    child = SceneElement(
        id="child",
        kind="rect",
        bounds=RectMM(x_mm=10.0, y_mm=10.0, w_mm=50.0, h_mm=50.0),
        parent="grp",
    )
    after = Scene(elements=(child, grp))
    ops = diff_scenes(before, after)
    assert [op.op for op in ops] == ["add", "add"]
    # Applying ops must not raise
    reconstructed = apply_ops(before, ops)
    assert reconstructed == after


def test_removed_children_precede_removed_parents() -> None:
    """Removing a parent and child together must emit child removal first."""
    from core.surface import apply_ops, diff_scenes

    grp = SceneElement(
        id="grp", kind="group", bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=200.0, h_mm=200.0)
    )
    child = SceneElement(
        id="child",
        kind="rect",
        bounds=RectMM(x_mm=10.0, y_mm=10.0, w_mm=50.0, h_mm=50.0),
        parent="grp",
    )
    before = Scene(elements=(grp, child))
    after = Scene()
    ops = diff_scenes(before, after)
    assert [op.op for op in ops] == ["remove", "remove"]
    # Applying ops must not raise
    reconstructed = apply_ops(before, ops)
    assert reconstructed == after


def test_round_trip_with_complex_scene() -> None:
    """Full equality round trip over adds, removes, updates, and parent/child groups."""
    from core.surface import apply_ops, diff_scenes

    grp1 = SceneElement(
        id="grp1", kind="group", bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=300.0, h_mm=300.0), z=1
    )
    child1 = SceneElement(
        id="child1",
        kind="rect",
        bounds=RectMM(x_mm=10.0, y_mm=10.0, w_mm=50.0, h_mm=50.0),
        parent="grp1",
        z=2,
    )
    before = Scene(elements=(element("a", x=0.0), grp1, child1, element("b")))

    grp2 = SceneElement(
        id="grp2", kind="group", bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=400.0, h_mm=400.0), z=3
    )
    child2 = SceneElement(
        id="child2",
        kind="text",
        bounds=RectMM(x_mm=20.0, y_mm=20.0, w_mm=60.0, h_mm=60.0),
        parent="grp2",
        content="hello",
        z=4,
    )
    after = Scene(elements=(element("a", x=100.0), element("c"), grp2, child2))

    reconstructed = apply_ops(before, diff_scenes(before, after))
    assert reconstructed == after


def test_add_child_to_existing_parent() -> None:
    """Adding a child to a parent that already exists must emit the add operation."""
    from core.surface import apply_ops, diff_scenes

    grp = SceneElement(
        id="grp", kind="group", bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=200.0, h_mm=200.0)
    )
    before = Scene(elements=(grp,))

    child = SceneElement(
        id="child",
        kind="rect",
        bounds=RectMM(x_mm=10.0, y_mm=10.0, w_mm=50.0, h_mm=50.0),
        parent="grp",
    )
    after = Scene(elements=(grp, child))

    ops = diff_scenes(before, after)
    assert len(ops) == 1
    assert ops[0].op == "add"
    reconstructed = apply_ops(before, ops)
    assert reconstructed == after


def test_remove_child_while_parent_stays() -> None:
    """Removing a child while its parent stays must emit the remove operation."""
    from core.surface import apply_ops, diff_scenes

    grp = SceneElement(
        id="grp", kind="group", bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=200.0, h_mm=200.0)
    )
    child = SceneElement(
        id="child",
        kind="rect",
        bounds=RectMM(x_mm=10.0, y_mm=10.0, w_mm=50.0, h_mm=50.0),
        parent="grp",
    )
    before = Scene(elements=(grp, child))
    after = Scene(elements=(grp,))

    ops = diff_scenes(before, after)
    assert len(ops) == 1
    assert ops[0].op == "remove"
    reconstructed = apply_ops(before, ops)
    assert reconstructed == after
