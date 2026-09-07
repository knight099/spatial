"""Stage 5.95 Task 3: what a model said, drawn as what a model said.

The point of every assertion below is that the desk cannot draw a guess the way it
draws a measurement. A dashed outline, a stated source, and a thing the camera could
not really see is not drawn at all.
"""

from __future__ import annotations

from apps.spatial_server.advisor_runtime import draw_understanding
from apps.spatial_server.context import ServerContext
from core.do.untrusted import UntrustedSource, UntrustedText
from core.surface import AddOp, RectMM, SceneElement
from core.world.advisory import ADVISORY_ID_PREFIX, advisory_elements
from core.world.understanding import PerceivedThing, SceneUnderstanding


def _thing(
    label: str, x: float, reliable: float = 0.9, confidence: float = 0.8
) -> PerceivedThing:
    return PerceivedThing(
        label=UntrustedText(value=label, source=UntrustedSource.vision_model),
        bounds_mm=RectMM(x_mm=x, y_mm=100.0, w_mm=80.0, h_mm=40.0),
        confidence=confidence,
        provider="fake",
        observed_at_s=12.0,
        reliable_fraction=reliable,
    )


def test_a_thing_is_drawn_dashed_and_says_where_it_came_from() -> None:
    understanding = SceneUnderstanding(
        things=(_thing("screwdriver", 200.0),),
        provider="fake",
        observed_at_s=12.0,
        latency_ms=180.0,
    )
    elements = advisory_elements(understanding, min_reliable_fraction=0.5, max_things=8)
    outlines = [element for element in elements if element.kind == "outline"]
    labels = [element for element in elements if element.kind == "text"]
    assert len(outlines) == 1
    assert len(labels) == 1
    assert all(element.id.startswith(ADVISORY_ID_PREFIX) for element in elements)
    # Dashed, so it cannot be mistaken for a measured outline, and the source is on it.
    assert outlines[0].style["stroke-dasharray"]
    assert outlines[0].style["source"] == "vision_model"
    assert labels[0].content == "screwdriver"
    assert labels[0].style["source"] == "vision_model"
    assert not any(element.interactive for element in elements)


def test_a_thing_the_camera_could_not_see_is_not_drawn() -> None:
    understanding = SceneUnderstanding(
        things=(_thing("glare", 200.0, reliable=0.2),),
        provider="fake",
        observed_at_s=12.0,
        latency_ms=180.0,
    )
    assert advisory_elements(understanding, min_reliable_fraction=0.5, max_things=8) == ()


def test_a_refusal_draws_nothing_at_all() -> None:
    understanding = SceneUnderstanding(
        provider="fake", observed_at_s=12.0, latency_ms=0.0, refusal="no calibration"
    )
    assert advisory_elements(understanding, min_reliable_fraction=0.5, max_things=8) == ()


def test_ids_are_stable_across_two_identical_answers() -> None:
    things = (_thing("a", 300.0), _thing("b", 100.0))
    first = SceneUnderstanding(things=things, provider="f", observed_at_s=1.0, latency_ms=1.0)
    second = SceneUnderstanding(things=things, provider="f", observed_at_s=2.0, latency_ms=1.0)
    ids_first = [
        element.id for element in advisory_elements(first, min_reliable_fraction=0.5, max_things=8)
    ]
    ids_second = [
        element.id for element in advisory_elements(second, min_reliable_fraction=0.5, max_things=8)
    ]
    assert ids_first == ids_second
    assert len(set(ids_first)) == len(ids_first)
    # The paired positive: two things really were drawn, so the equality above is not the
    # equality of two empty lists.
    assert len(ids_first) == 4


def test_more_things_than_the_cap_keeps_the_most_confident() -> None:
    things = tuple(
        _thing(f"t{index}", x=index * 90.0, confidence=0.1 * (index + 1)) for index in range(5)
    )
    understanding = SceneUnderstanding(
        things=things, provider="f", observed_at_s=1.0, latency_ms=1.0
    )
    elements = advisory_elements(understanding, min_reliable_fraction=0.5, max_things=2)
    labels = sorted(
        element.content
        for element in elements
        if element.kind == "text" and element.content is not None
    )
    assert labels == ["t3", "t4"]


async def test_the_writer_owns_its_namespace_and_nothing_else() -> None:
    """The fast loop's pointer lives in the same scene, so this is the assertion that
    matters: a writer that called `set_scene` would pass every test above and blank the
    pointer on the first model answer. The second half is the no-op — an unchanged answer
    must not bump the version, because the projector would redraw the desk at the
    advisor's cadence for no reason."""
    context = ServerContext.create()
    pointer = SceneElement(
        id="pointer", kind="ring", bounds=RectMM(x_mm=5.0, y_mm=5.0, w_mm=10.0, h_mm=10.0)
    )
    context.scene_store.mutate(AddOp(element=pointer))
    context.world.understanding = SceneUnderstanding(
        things=(_thing("spanner", 100.0), _thing("bolt", 300.0)),
        provider="fake",
        observed_at_s=12.0,
        latency_ms=180.0,
    )
    assert await draw_understanding(context) == 4
    scene = context.scene_store.scene
    advisory = [
        element for element in scene.elements if element.id.startswith(ADVISORY_ID_PREFIX)
    ]
    assert len(advisory) == 4
    assert pointer in scene.elements
    written = context.scene_store.version
    assert written > 0

    assert await draw_understanding(context) == 4
    assert context.scene_store.version == written

    # And it clears up after itself: no answer means no advisory elements, pointer intact.
    context.world.understanding = None
    assert await draw_understanding(context) == 0
    cleared = context.scene_store.scene
    assert [
        element for element in cleared.elements if element.id.startswith(ADVISORY_ID_PREFIX)
    ] == []
    assert pointer in cleared.elements
    assert context.scene_store.version > written
