"""Stage 12 Task 4b — a presentation points, and touches only its own namespace.

Two assertions carry this file. The first is that the element's rectangle is the *observed thing's*
rectangle, asserted by value against the source — an element at a plausible-looking place is the
failure this whole platform is arranged to prevent. The second is the namespace: the fast loop's
`pointer` element and the guidance elements live in the same scene, and a suggestion that blanked
either would take an operator's cursor away to mention a bolt.

The presenter here is the existing `SceneStorePresenter` over a real `SceneStore` — the one the
transcript already goes through — so the version numbers asserted below are the store's own and a
test that asserts a version has asserted a mutation.
"""

from __future__ import annotations

from core.listen.notice import CANDIDATE_Z, TRANSCRIPT_Z, SceneStorePresenter
from core.proactive.models import (
    Suggestion,
    SuggestionBasis,
    SuggestionBuilder,
    phrased,
    suggestion_id,
)
from core.proactive.notice import ObservedCell, bounds_of, notice_occupied_cells
from core.proactive.present import (
    LINE_AREA,
    MAX_SPOKEN_CHARS,
    MIN_MARKER_MM,
    NAMESPACE,
    PROACTIVE_Z,
    SPOKEN_BY_BASIS,
    Presentation,
    UnpointableReason,
    hide,
    present,
    show,
    spoken_line,
)
from core.surface.scene import RectMM, Scene, SceneElement
from core.surface.store import SceneStore

DESK = RectMM(x_mm=0.0, y_mm=0.0, w_mm=600.0, h_mm=400.0)
A_RECT = RectMM(x_mm=100.0, y_mm=120.0, w_mm=40.0, h_mm=30.0)


def a_suggestion(
    basis: SuggestionBasis = SuggestionBasis.occupancy_change, detail: str = "cell-3-4"
) -> Suggestion:
    return Suggestion(
        id=suggestion_id(basis, detail), basis=basis, basis_detail=detail, made_at_s=1.0
    )


def test_a_presentation_points_rather_than_describes() -> None:
    """The marker's rectangle is the observed cell's rectangle, asserted by value."""
    builder = SuggestionBuilder()
    cell = ObservedCell(id="cell-3-4", bounds=A_RECT, occupied=True, unknown=False)
    (suggestion,) = notice_occupied_cells([cell], builder=builder, now_s=1.0)
    presentation = present(suggestion, bounds=bounds_of(suggestion, cells=[cell]), desk=DESK)

    assert presentation.unpointable is None
    assert len(presentation.elements) == 2
    marker, line = presentation.elements
    # The ring is the observed cell's own rectangle, by value. 40 x 30 is above `MIN_MARKER_MM` in
    # both axes, so nothing here was grown and nothing was invented.
    assert marker.kind == "ring"
    assert marker.bounds == A_RECT

    # A thing smaller than the minimum is grown to it and stays *centred* on the thing, so the
    # equality above is a rectangle that came from the observation rather than a fixed size that
    # happened to match. The centre by value, not "near enough".
    tiny = RectMM(x_mm=200.0, y_mm=300.0, w_mm=6.0, h_mm=4.0)
    (grown,) = present(a_suggestion(), bounds=tiny, desk=DESK).elements[:1]
    assert grown.bounds.w_mm == MIN_MARKER_MM
    assert grown.bounds.h_mm == MIN_MARKER_MM
    assert grown.bounds.x_mm + grown.bounds.w_mm / 2.0 == tiny.x_mm + tiny.w_mm / 2.0
    assert grown.bounds.y_mm + grown.bounds.h_mm / 2.0 == tiny.y_mm + tiny.h_mm / 2.0

    # And the line exists, is short, and is bounded above by a stated count.
    assert line.kind == "text"
    assert line.bounds == LINE_AREA
    assert line.content == SPOKEN_BY_BASIS[SuggestionBasis.occupancy_change]
    assert line.content is not None
    assert 0 < len(line.content) <= MAX_SPOKEN_CHARS
    assert presentation.spoken == line.content


def test_every_basis_has_a_line_and_none_of_them_is_long() -> None:
    """Six bases, six lines, each bounded both sides. A missing line would be a `KeyError`."""
    assert len(SPOKEN_BY_BASIS) == 6
    assert set(SPOKEN_BY_BASIS) == set(SuggestionBasis)
    for basis, line in SPOKEN_BY_BASIS.items():
        assert 10 < len(line) <= MAX_SPOKEN_CHARS, basis


def test_a_models_phrasing_is_used_and_still_bounded() -> None:
    """`as_display_text()` is how it gets out, and length is not the model's decision."""
    short = Suggestion(
        id=suggestion_id(SuggestionBasis.timeline_event, "bolt-1"),
        basis=SuggestionBasis.timeline_event,
        basis_detail="bolt-1",
        text=phrased("The M6 bolt is no longer on the bench."),
        made_at_s=1.0,
    )
    assert spoken_line(short) == "The M6 bolt is no longer on the bench."
    assert spoken_line(short) != SPOKEN_BY_BASIS[SuggestionBasis.timeline_event]

    verbose = Suggestion(
        id=suggestion_id(SuggestionBasis.timeline_event, "bolt-2"),
        basis=SuggestionBasis.timeline_event,
        basis_detail="bolt-2",
        text=phrased("word " * 60),
        made_at_s=1.0,
    )
    said = spoken_line(verbose)
    assert len(said) == MAX_SPOKEN_CHARS
    assert said.endswith("…")
    # Bounded below too: truncation must not empty the line.
    assert len(said) > 10


def test_a_suggestion_the_desk_cannot_point_at_is_still_sayable_but_marked() -> None:
    """Zero elements would make the desk quietest about exactly what matters most."""
    lost = a_suggestion(SuggestionBasis.timeline_event, "bolt-1")
    nowhere = present(lost, bounds=None, desk=DESK)
    assert nowhere.unpointable is UnpointableReason.no_rectangle
    assert len(nowhere.elements) == 1
    assert nowhere.elements[0].kind == "text"
    assert nowhere.spoken == SPOKEN_BY_BASIS[SuggestionBasis.timeline_event]

    # A rectangle off the desk is marked and **not clamped to the edge**.
    off = present(
        a_suggestion(), bounds=RectMM(x_mm=590.0, y_mm=395.0, w_mm=40.0, h_mm=30.0), desk=DESK
    )
    assert off.unpointable is UnpointableReason.off_desk
    assert len(off.elements) == 1
    assert all(element.kind != "ring" for element in off.elements)

    # The control: the same call with a rectangle on the desk produces exactly two elements, so
    # the ones above are an absence of a marker rather than an absence of a presentation.
    pointed = present(a_suggestion(), bounds=A_RECT, desk=DESK)
    assert pointed.unpointable is None
    assert len(pointed.elements) == 2


def test_the_proactive_namespace_never_touches_another() -> None:
    """Only `proactive-` ids move. The `pointer` and a guidance element are untouched."""
    pointer = SceneElement(
        id="pointer", kind="ring", bounds=RectMM(x_mm=5.0, y_mm=5.0, w_mm=10.0, h_mm=10.0), z=990
    )
    guidance = SceneElement(
        id="guidance-step-1",
        kind="text",
        bounds=RectMM(x_mm=20.0, y_mm=300.0, w_mm=200.0, h_mm=30.0),
        content="Fit the shim",
    )
    store = SceneStore()
    before = store.set_scene(Scene(elements=(pointer, guidance))).version
    presenter = SceneStorePresenter(store)

    presentation = present(a_suggestion(), bounds=A_RECT, desk=DESK)
    after = show([presentation], presenter=presenter)
    assert after > before

    by_id = {element.id: element for element in store.scene.elements}
    # Every id this stage wrote is in its own namespace, and there are exactly two of them.
    written = {name for name in by_id if name.startswith(NAMESPACE)}
    assert len(written) == 2
    assert all(name.startswith(NAMESPACE) for name in written)
    # The two pre-existing elements are byte-for-byte what they were.
    assert by_id["pointer"] == pointer
    assert by_id["guidance-step-1"] == guidance
    assert len(store.scene.elements) == 4

    # And hiding takes away only what this stage wrote.
    hidden = hide([presentation], presenter=presenter)
    assert hidden > after
    remaining = {element.id for element in store.scene.elements}
    assert remaining == {"pointer", "guidance-step-1"}
    assert by_id["pointer"] == pointer

    # The z-order sits between the transcript and the candidate markers, by value: a suggestion is
    # less urgent than a disambiguation somebody is mid-way through answering.
    assert TRANSCRIPT_Z < PROACTIVE_Z < CANDIDATE_Z


def test_showing_nothing_mutates_nothing() -> None:
    """An empty cycle must not move the scene version — otherwise every read looks like news."""
    store = SceneStore()
    presenter = SceneStorePresenter(store)
    before = store.version
    assert show([], presenter=presenter) == before
    assert store.version == before
    # The control: one presentation does move it, so the equality above is about emptiness.
    assert show([present(a_suggestion(), bounds=A_RECT, desk=DESK)], presenter=presenter) > before


def test_a_presentation_holds_nothing_it_could_act_with() -> None:
    """The field set by value: an id, a line, elements, and why there is no marker."""
    assert set(Presentation.model_fields) == {
        "suggestion_id",
        "spoken",
        "elements",
        "unpointable",
    }
