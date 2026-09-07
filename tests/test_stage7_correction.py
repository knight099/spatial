"""Stage 7 Task 3: repairing a mistype by asking, and never by acting.

The claim under test is not "the suggestions are good" — it is that they come from *this* keyboard's
geometry and that nothing rewrites the operator's text on its own. A projected keyboard gives no
tactile confirmation, so an operator who sees a word change has no way to tell whether they mistyped
it or whether the desk decided for them.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

from core.desk_sense.models import CalibrationAccuracy
from core.input.correction import (
    MAX_SUGGESTIONS,
    NEIGHBOUR_PITCHES,
    CorrectionCandidate,
    Corrector,
    apply_correction,
)
from core.input.layout import build_layout
from core.surface.scene import RectMM

GOOD = CalibrationAccuracy(rms_mm=0.9, p95_mm=1.5, inlier_count=40, sample_count=42)
COARSE = CalibrationAccuracy(rms_mm=4.1, p95_mm=6.0, inlier_count=30, sample_count=42)
AREA = RectMM(x_mm=0.0, y_mm=0.0, w_mm=400.0, h_mm=200.0)

WORDS = frozenset(
    {"hello", "hell", "hells", "held", "help", "torque", "bolt", "bracket", "washer", "serial"}
)


def corrector(accuracy: CalibrationAccuracy = GOOD, *, max_edits: int = 1) -> Corrector:
    return Corrector(WORDS, build_layout(AREA, accuracy), max_edits=max_edits)


def test_adjacent_key_substitution_is_ranked_first() -> None:
    suggestions = corrector().suggest("helli")
    words = [candidate.word for candidate in suggestions]
    # `i` is next to `o`, so "hello" is the cheapest explanation; "hell" needs a deletion, which
    # this model deliberately prices above an adjacent-key slip.
    assert words[0] == "hello"
    assert "hell" in words
    assert words.index("hello") < words.index("hell")
    assert suggestions[0].edits == 1


def test_distant_key_substitution_is_ranked_lower() -> None:
    suggestions = corrector().suggest("hellz")
    words = [candidate.word for candidate in suggestions]
    # `z` is next to `s` and nowhere near `o`, so the desk offers "hells" before "hello".
    assert words[0] == "hells"
    assert "hello" in words
    assert words.index("hells") < words.index("hello")


def test_neighbours_are_derived_from_geometry() -> None:
    layout = build_layout(AREA, GOOD)
    board = corrector()
    reach = NEIGHBOUR_PITCHES * layout.key_pitch_mm

    # Recomputed independently from the layout's own bounds: a hard-coded QWERTY table would have to
    # agree with the millimetres, on every key, at every pitch.
    for key in layout.keys:
        origin = key.centre_mm()
        expected = {
            other.id
            for other in layout.keys
            if other.id != key.id
            and ((origin[0] - other.centre_mm()[0]) ** 2 + (origin[1] - other.centre_mm()[1]) ** 2)
            ** 0.5
            <= reach
        }
        assert board.neighbours(key.id) == expected, key.id

    # And the answers are the ones a hand would give: `h` touches its row and the rows either side,
    # and does not touch the far end of the board.
    assert {"g", "j", "y", "u", "t"} <= board.neighbours("h")
    assert "p" not in board.neighbours("q")
    assert "a" not in board.neighbours("l")
    # Bounded the other way: the ring beyond the diagonal is *not* a neighbour. `r` and `i` are two
    # columns from `h`, and a reach that admitted them would make half the board a near miss.
    assert {"r", "i"} & board.neighbours("h") == set()
    # Which pins the constant from both sides: wide enough for a diagonal on a square grid,
    # narrower than the next ring out.
    assert 2.0**0.5 < NEIGHBOUR_PITCHES < 2.0

    # Scale invariance is a *consequence* of measuring rather than tabulating: the reach is in
    # pitches, so a coarse desk's bigger keys have the same neighbours in the same places.
    coarse = corrector(COARSE)
    assert coarse.layout.key_pitch_mm > layout.key_pitch_mm
    assert coarse.neighbours("h") == board.neighbours("h")


def test_the_module_holds_no_adjacency_table() -> None:
    """The rule is that adjacency is measured. A literal table is how that stops being true."""
    path = pathlib.Path(__file__).resolve().parents[1] / "core/input/correction.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    exports = next(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets)
    )
    containers = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict | ast.Set | ast.List | ast.Tuple) and node is not exports
    ]
    # A table of key ids is a collection of strings, in whichever shape it is written. There is not
    # one in this module: every container it builds is built from the layout at runtime.
    assert containers != [], "the walk found nothing, so it would pass an empty file"
    for node in containers:
        elements = node.values if isinstance(node, ast.Dict) else node.elts
        strings = [
            element.value
            for element in elements
            if isinstance(element, ast.Constant) and isinstance(element.value, str)
        ]
        assert strings == [], ast.dump(node)
    assert [node for node in containers if isinstance(node, ast.Dict) and node.keys] == []

    # Paired positive: `neighbours` gets its answer from millimetres and the layout's own pitch.
    body = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "neighbours"
    )
    attributes = {node.attr for node in ast.walk(body) if isinstance(node, ast.Attribute)}
    assert {"centre_mm", "key_pitch_mm"} <= attributes


def test_no_automatic_replacement() -> None:
    board = corrector()
    public = {name for name in dir(board) if not name.startswith("_")}
    # Nothing on the corrector applies anything, and nothing on it holds text to apply it to.
    assert public == {"vocabulary", "layout", "max_edits", "neighbours", "suggest"}
    assert not hasattr(board, "text")

    # `apply_correction` is a free function and needs the candidate the operator chose.
    with pytest.raises(TypeError):
        apply_correction("tighten the bolp")  # type: ignore[call-arg]  # asserts the signature
    chosen = board.suggest("bolp")[0]
    assert apply_correction("tighten the bolp", chosen) == "tighten the bolt"
    # A trailing space survives, so selecting a suggestion mid-sentence does not glue two words.
    assert apply_correction("bolp ", chosen) == "bolt "
    assert apply_correction("bolp", chosen) == "bolt"


def test_correct_word_yields_no_suggestions() -> None:
    board = corrector()
    assert board.suggest("hello") == ()
    assert board.suggest("torque") == ()
    # Paired positive: the same corrector does suggest for a near miss, so the empties mean
    # something.
    assert board.suggest("torqus") != ()


def test_unknown_proper_noun_is_left_alone() -> None:
    board = corrector()
    assert board.suggest("kowalski") == ()
    assert board.suggest("zx9") == ()


def test_suggestions_are_capped_at_three() -> None:
    crowded = frozenset({"hell", "hells", "held", "help", "hello", "helm", "heli"})
    board = Corrector(crowded, build_layout(AREA, GOOD), max_edits=1)
    suggestions = board.suggest("hel")
    assert MAX_SUGGESTIONS == 3
    assert len(suggestions) == 3
    # Bounded the other way too: there really were more than three candidates to choose among.
    assert len([word for word in crowded if len(word) == 4]) > 3


def test_suggest_is_deterministic() -> None:
    board = corrector()
    first = board.suggest("helli")
    for _ in range(5):
        assert board.suggest("helli") == first
    # And a second corrector over the same vocabulary agrees, so the order does not depend on the
    # iteration order of a set.
    assert corrector().suggest("helli") == first
    assert isinstance(first[0], CorrectionCandidate)


def test_max_edits_bounds_how_far_a_suggestion_may_reach() -> None:
    # "wesler" is two substitutions from "washer": `e` for `a` and `l` for `h`.
    near = corrector()
    assert near.suggest("wesler") == ()
    far = corrector(max_edits=2)
    assert [candidate.word for candidate in far.suggest("wesler")] == ["washer"]
    assert far.suggest("wesler")[0].edits == 2
    # And the bound really is the edit count rather than the cost: a single *distant* substitution
    # is still one edit, so a max_edits of one admits it.
    assert [candidate.word for candidate in near.suggest("wesher")] == ["washer"]
