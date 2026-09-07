from core.interaction.hittest import hit_test
from core.projection.planar import PlanarUIElement


def make(element_id: str, x: float, y: float, w: float = 0.10, h: float = 0.06) -> PlanarUIElement:
    return PlanarUIElement(id=element_id, label=element_id, action=element_id, bounds_m=(x, y, w, h))


def test_point_inside_selects_element() -> None:
    elements = [make("a", 0.0, 0.0)]
    assert hit_test((0.05, 0.03), elements, None) == "a"


def test_point_outside_selects_nothing() -> None:
    elements = [make("a", 0.0, 0.0)]
    assert hit_test((0.5, 0.5), elements, None) is None


def test_entering_requires_exact_bounds() -> None:
    """The margin must not make elements easier to enter, only harder to leave."""
    elements = [make("a", 0.0, 0.0)]
    just_outside = (0.10 + 0.002, 0.03)
    assert hit_test(just_outside, elements, None) is None


def test_holding_tolerates_the_margin() -> None:
    elements = [make("a", 0.0, 0.0)]
    just_outside = (0.10 + 0.002, 0.03)
    assert hit_test(just_outside, elements, "a") == "a"


def test_leaving_beyond_the_margin_releases() -> None:
    elements = [make("a", 0.0, 0.0)]
    well_outside = (0.10 + 0.02, 0.03)
    assert hit_test(well_outside, elements, "a") is None


def test_no_flicker_when_hovering_exactly_on_an_edge() -> None:
    """A finger parked on a boundary must not oscillate enter/leave frame to frame."""
    elements = [make("a", 0.0, 0.0)]
    current: str | None = None
    results: list[str | None] = []
    for index in range(40):
        wobble = 0.0005 if index % 2 else -0.0005
        current = hit_test((0.10 + wobble, 0.03), elements, current)
        results.append(current)
    transitions = sum(1 for i in range(1, len(results)) if results[i] != results[i - 1])
    assert transitions <= 1
    # And the hover was actually acquired: zero transitions with every result `None`
    # would satisfy the line above while proving the opposite.
    assert results[-1] == "a"


def test_topmost_element_wins_on_overlap() -> None:
    elements = [make("under", 0.0, 0.0), make("over", 0.02, 0.01)]
    assert hit_test((0.05, 0.03), elements, None) == "over"


def test_held_target_wins_over_newly_overlapping_element() -> None:
    elements = [make("under", 0.0, 0.0), make("over", 0.02, 0.01)]
    assert hit_test((0.05, 0.03), elements, "under") == "under"


def test_a_held_target_that_has_left_the_scene_is_released() -> None:
    """Elements come and go; a stale hover id must not survive its element."""
    elements = [make("a", 0.0, 0.0)]
    assert hit_test((0.05, 0.03), elements, "gone") == "a"
    assert hit_test((0.5, 0.5), elements, "gone") is None


def test_empty_element_list_selects_nothing() -> None:
    assert hit_test((0.0, 0.0), [], None) is None
