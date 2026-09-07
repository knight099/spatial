"""Repairing a mistype on a surface that gives no tactile confirmation — by asking, never by acting.

Two decisions this module exists to hold:

**Adjacency comes from the layout, not from a table.** A QWERTY adjacency map hard-coded here would
be wrong the moment `core.input.layout` chose a different pitch for a coarser desk, and wrong in a
way nothing would notice: the suggestions would simply get slightly worse. So `neighbours` measures
centre-to-centre distance in millimetres against the layout's own pitch, and a key is a neighbour
when a finger aimed at one could plausibly have landed on the other.

**Correction is suggestion only.** There is no method here that touches a buffer:
`apply_correction` is a free function taking a candidate the operator chose. On a projected keyboard
the operator is already unsure which of their keystrokes registered — silently rewriting a word they
did type is indistinguishable, from where they are sitting, from the keyboard having misread them
twice. A visible mistake they can fix beats an invisible repair they cannot audit.

The plan asked for "edit distance then vocabulary frequency". A `frozenset[str]` carries no
frequency, and inventing one here would be a number with nothing behind it, so ties break
alphabetically instead: deterministic, and honest about knowing nothing about which word is commoner.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from core.input.layout import KeyboardLayout, KeyId

#: What one edit costs, in arbitrary units, and the whole ranking model. A substitution between two
#: keys a finger could confuse is the cheapest explanation of a mistype; one between keys at opposite
#: ends of the board is a poor explanation, so it costs more than dropping or adding a character.
SUBSTITUTION_ADJACENT_COST = 1.0
SUBSTITUTION_DISTANT_COST = 2.0
INSERTION_COST = 1.5
DELETION_COST = 1.5

#: How far apart two key centres may be, in pitches, and still be neighbours. Diagonal neighbours on
#: a square grid are 1.414 pitches apart, so 1.5 admits them and excludes the next ring out.
NEIGHBOUR_PITCHES = 1.5

#: How many suggestions a projected strip has room for.
MAX_SUGGESTIONS = 3


class CorrectionCandidate(BaseModel):
    """One word the operator may have meant, and how many edits away from what they typed it is."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    word: str = Field(min_length=1)
    edits: int = Field(ge=1)


class Corrector:
    """Near-miss suggestions over a vocabulary, using one layout's geometry.

    Holds no buffer and no text. Deliberately: an object that both suggested a word and held the
    text would be one refactor away from applying its own suggestion.
    """

    def __init__(
        self,
        vocabulary: frozenset[str],
        layout: KeyboardLayout,
        *,
        max_edits: int = 1,
    ) -> None:
        if max_edits < 1:
            raise ValueError("max_edits must be at least 1")
        self.vocabulary = frozenset(word.lower() for word in vocabulary)
        self.layout = layout
        self.max_edits = max_edits
        self._neighbours: dict[KeyId, frozenset[KeyId]] = {}

    def neighbours(self, key_id: KeyId) -> frozenset[KeyId]:
        """The keys a finger aimed at `key_id` could plausibly have hit, from the geometry."""
        cached = self._neighbours.get(key_id)
        if cached is not None:
            return cached
        key = self.layout.key(key_id)
        origin = key.centre_mm()
        reach = NEIGHBOUR_PITCHES * self.layout.key_pitch_mm
        near = frozenset(
            other.id
            for other in self.layout.keys
            if other.id != key_id and _distance(origin, other.centre_mm()) <= reach
        )
        self._neighbours[key_id] = near
        return near

    def suggest(self, typed: str) -> tuple[CorrectionCandidate, ...]:
        """Up to `MAX_SUGGESTIONS` words the operator may have meant, cheapest explanation first.

        Empty when `typed` is already in the vocabulary — a suggestion strip that offers
        alternatives to a correct word trains the operator to ignore it.
        """
        word = typed.strip().lower()
        if not word or word in self.vocabulary:
            return ()
        scored: list[tuple[float, str, int]] = []
        for entry in self.vocabulary:
            if abs(len(entry) - len(word)) > self.max_edits:
                continue
            cost, edits = self._distance(word, entry)
            if 1 <= edits <= self.max_edits:
                scored.append((cost, entry, edits))
        scored.sort(key=lambda item: (item[0], item[1]))
        return tuple(
            CorrectionCandidate(word=entry, edits=edits)
            for _, entry, edits in scored[:MAX_SUGGESTIONS]
        )

    # --- internals -------------------------------------------------------------

    def _substitution_cost(self, typed_character: str, intended: str) -> float:
        """What swapping one character for another costs, given where those keys are."""
        if typed_character == intended:
            return 0.0
        if not _is_key(typed_character) or not _is_key(intended):
            # A character with no key on this board — a digit typed on the symbols layer, say — has
            # no geometry to argue from, so it gets the expensive explanation rather than a guess.
            return SUBSTITUTION_DISTANT_COST
        if intended in self.neighbours(typed_character):
            return SUBSTITUTION_ADJACENT_COST
        return SUBSTITUTION_DISTANT_COST

    def _distance(self, typed: str, intended: str) -> tuple[float, int]:
        """Weighted edit distance, and the number of edits the cheapest path used."""
        rows = len(typed) + 1
        columns = len(intended) + 1
        # (cost, edits) per cell; the path is chosen by cost, and its edit count carried along so a
        # `max_edits` of one cannot be satisfied by three cheap edits.
        table: list[list[tuple[float, int]]] = [[(0.0, 0)] * columns for _ in range(rows)]
        for row in range(1, rows):
            cost, edits = table[row - 1][0]
            table[row][0] = (cost + DELETION_COST, edits + 1)
        for column in range(1, columns):
            cost, edits = table[0][column - 1]
            table[0][column] = (cost + INSERTION_COST, edits + 1)
        for row in range(1, rows):
            for column in range(1, columns):
                swap = self._substitution_cost(typed[row - 1], intended[column - 1])
                diagonal = table[row - 1][column - 1]
                options = [
                    (diagonal[0] + swap, diagonal[1] + (0 if swap == 0.0 else 1)),
                    (table[row - 1][column][0] + DELETION_COST, table[row - 1][column][1] + 1),
                    (table[row][column - 1][0] + INSERTION_COST, table[row][column - 1][1] + 1),
                ]
                table[row][column] = min(options)
        return table[-1][-1]


def apply_correction(text: str, candidate: CorrectionCandidate) -> str:
    """Replace the last word of `text` with `candidate`, preserving the trailing separator.

    A free function, taking a candidate the operator selected by dwell. Nothing in this module
    calls it.
    """
    stripped = text.rstrip()
    trailing = text[len(stripped) :]
    if not stripped:
        return candidate.word + trailing
    head, separator, _ = stripped.rpartition(" ")
    return f"{head}{separator}{candidate.word}{trailing}"


def _distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return ((first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2) ** 0.5


def _is_key(character: str) -> bool:
    return character.isalpha() and len(character) == 1


__all__ = [
    "DELETION_COST",
    "INSERTION_COST",
    "MAX_SUGGESTIONS",
    "NEIGHBOUR_PITCHES",
    "SUBSTITUTION_ADJACENT_COST",
    "SUBSTITUTION_DISTANT_COST",
    "CorrectionCandidate",
    "Corrector",
    "apply_correction",
]
