"""What the desk puts on the bench when it is explaining itself.

Three kinds of notice, and the shared rule that a notice is *drawn*, never merely
described: a transcript so the operator can read what was heard before it takes
effect, a numbered marker on each physical object when a referent is ambiguous, and
one sentence about what the desk cannot do right now.

`core.listen.repair` decides *when* each of these appears. This module owns what they
look like and where they go, so the policy holds no geometry and the elements can be
built — and asserted on — without a gateway, a router or a model.

The scene is reached through the `ScenePresenter` port rather than a `SceneStore`,
because the version a notice landed at is the thing that makes "shown before acting"
provable, and because nothing here should be able to write the scene twice.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from core.desk_sense.models import DeskSenseState, Occupancy
from core.do.untrusted import UntrustedText
from core.surface.scene import RectMM, Scene, SceneElement
from core.surface.store import SceneStore

TRANSCRIPT_HOLD_S = 4.0
MAX_CANDIDATES = 6

TRANSCRIPT_ID = "listen-transcript"
DEGRADED_ID = "listen-degraded"
CANDIDATE_PREFIX = "listen-candidate-"

# A dwell target is placed for a fingertip, so five millimetres is the coarsest
# calibration that can honestly claim to know where the target is. Below that the
# desk withdraws interactive elements rather than projecting them somewhere plausible.
INTERACTION_TOLERANCE_MM = 5.0

# Where a notice goes when nobody said otherwise: along the near edge, out of the way
# of the work. `core.desk_sense.placement.place` owns choosing a *panel's* position;
# this is a fixed strip for text about the desk itself, which must not move about.
NOTICE_AREA = RectMM(x_mm=20.0, y_mm=20.0, w_mm=360.0, h_mm=44.0)

CANDIDATE_MARKER_MM = 26.0
TRANSCRIPT_Z = 900
CANDIDATE_Z = 950
DEGRADED_Z = 960

NARROW_IT_DOWN = (
    "There are more things on the bench than I can number. Move some aside or tell me "
    "which area you mean."
)
NOTHING_NUMBERED = "I cannot see anything on the bench to number."


@runtime_checkable
class ScenePresenter(Protocol):
    """Somewhere to put an element, and the version that resulted.

    A port rather than a `SceneStore` parameter because the version is the whole
    point: `test_recognized_text_is_shown_before_the_action_takes_effect` compares the
    version the transcript landed at with the version the skill call landed at, and a
    presenter that returned nothing could not be asked that question.
    """

    def show(self, *elements: SceneElement) -> int: ...

    def hide(self, *element_ids: str) -> int: ...

    def withdraw_interactive(self) -> int:
        """Remove every interactive element. On the port because only the thing that
        holds the scene can enumerate them, and the caller must not need to."""
        ...


class SceneStorePresenter:
    """`ScenePresenter` over the store that already owns the authoritative scene."""

    def __init__(self, store: SceneStore) -> None:
        self._store = store

    def show(self, *elements: SceneElement) -> int:
        scene = self._store.scene
        for element in elements:
            scene = scene.with_element(element)
        return self._store.set_scene(scene).version

    def hide(self, *element_ids: str) -> int:
        scene = self._store.scene
        for element_id in element_ids:
            scene = scene.without_element(element_id)
        return self._store.set_scene(scene).version

    def withdraw_interactive(self) -> int:
        """Take every interactive element away, keeping everything else."""
        kept = withdraw_interactive(self._store.scene.elements)
        return self._store.set_scene(Scene(elements=kept)).version


class NoSuchCandidate(LookupError):
    """A spoken number that names none of the numbered objects."""



class Transcript(BaseModel):
    """What the desk heard, when, and whether it has been acted on yet."""

    model_config = ConfigDict(frozen=True)

    text: UntrustedText
    at_s: float
    accepted: bool = False

    def within_hold(self, now_s: float, *, hold_s: float = TRANSCRIPT_HOLD_S) -> bool:
        return now_s - self.at_s < hold_s


def transcript_elements(
    transcript: Transcript, *, area: RectMM
) -> tuple[SceneElement, ...]:
    """The recognized text, on the desk, with a stable id so it updates in place."""
    return (
        SceneElement(
            id=TRANSCRIPT_ID,
            kind="text",
            bounds=area,
            z=TRANSCRIPT_Z,
            # `as_display_text` and not `for_prompt`: a projector draws, it does not
            # interpret, and the operator has to be able to read what was heard.
            content=transcript.text.as_display_text(),
            style={"accepted": transcript.accepted},
        ),
    )

class Candidate(BaseModel):
    """One numbered physical object, and where it is in desk millimetres."""

    model_config = ConfigDict(frozen=True)

    index: int = Field(ge=1)
    label: UntrustedText
    centroid_mm: tuple[float, float]
    region_id: str


def candidate_elements(candidates: Sequence[Candidate]) -> tuple[SceneElement, ...]:
    """A numbered marker over each object, because pointing beats describing."""
    return tuple(
        SceneElement(
            id=f"{CANDIDATE_PREFIX}{candidate.index}",
            kind="ring",
            bounds=RectMM(
                x_mm=candidate.centroid_mm[0] - CANDIDATE_MARKER_MM / 2.0,
                y_mm=candidate.centroid_mm[1] - CANDIDATE_MARKER_MM / 2.0,
                w_mm=CANDIDATE_MARKER_MM,
                h_mm=CANDIDATE_MARKER_MM,
            ),
            z=CANDIDATE_Z,
            content=str(candidate.index),
        )
        for candidate in candidates
    )


class Disambiguator:
    """Numbers what is physically on the bench. Never what the desk itself drew."""

    def __init__(self, desk_state_provider: Callable[[], DeskSenseState | None]) -> None:
        self._provider = desk_state_provider
        self._candidates: tuple[Candidate, ...] = ()
        self._truncated = False

    @property
    def truncated(self) -> bool:
        """Whether the last `candidates` call had to drop objects to fit the cap."""
        return self._truncated

    def candidates(self, referent: UntrustedText) -> tuple[Candidate, ...]:
        """The occupied regions, numbered from one. Projected panels are not objects.

        A panel the desk drew lives in the scene, not in the occupancy grid, so
        "that one" can never resolve to the desk's own UI: the only thing read here
        is `Occupancy.occupied`. `unknown` is not a candidate either — offering a
        number for a region we cannot see is the confident-wrong answer Stage 2 was
        built to avoid.
        """
        state = self._provider()
        occupied = (
            ()
            if state is None
            else tuple(
                region for region in state.regions if region.occupancy is Occupancy.occupied
            )
        )
        self._truncated = len(occupied) > MAX_CANDIDATES
        self._candidates = tuple(
            Candidate(
                index=number,
                # The referent came from speech and the region id from perception;
                # neither is something to act on, so the label stays wrapped.
                label=UntrustedText(
                    value=f"{referent.as_display_text()} ({region.id})",
                    source=referent.source,
                ),
                centroid_mm=_centroid_mm(region.bounds_m),
                region_id=region.id,
            )
            for number, region in enumerate(occupied[:MAX_CANDIDATES], start=1)
        )
        return self._candidates

    def spoken_prompt(self) -> str:
        """What to say about the numbers just projected.

        The cap is spoken rather than silently applied: numbering six of eleven things
        and saying "say a number" would let an operator pick the wrong one and never
        learn that five were left out.
        """
        if not self._candidates:
            return NOTHING_NUMBERED
        if self._truncated:
            return NARROW_IT_DOWN
        return f"I have numbered {len(self._candidates)}. Say a number."

    def resolve(self, spoken_number: int) -> Candidate:
        for candidate in self._candidates:
            if candidate.index == spoken_number:
                return candidate
        raise NoSuchCandidate(
            f"There is no number {spoken_number}. I numbered "
            f"{len(self._candidates)} thing(s) on the bench."
        )


def _centroid_mm(bounds_m: tuple[float, float, float, float]) -> tuple[float, float]:
    x, y, w, h = bounds_m
    return ((x + w / 2.0) * 1000.0, (y + h / 2.0) * 1000.0)


class DegradedReason(StrEnum):
    cloud_unreachable = "cloud_unreachable"
    cloud_slow = "cloud_slow"
    stt_unavailable = "stt_unavailable"
    calibration_lost = "calibration_lost"
    licence_safe_mode = "licence_safe_mode"


_DEGRADED_MESSAGES: Mapping[DegradedReason, str] = {
    DegradedReason.cloud_unreachable: (
        "I cannot reach the assistant. Short commands still work."
    ),
    DegradedReason.cloud_slow: (
        "The assistant is too slow to be useful right now. Short commands still work."
    ),
    DegradedReason.stt_unavailable: (
        "I cannot hear you reliably. Type what you need on the dashboard."
    ),
    DegradedReason.calibration_lost: (
        "I have lost track of where the desk is, so I have taken the targets away. "
        "The procedure is holding where it was."
    ),
    DegradedReason.licence_safe_mode: (
        "This desk is in safe mode, so I can only read and guide."
    ),
}


class DegradedMode(BaseModel):
    """One sentence, said and projected, about what the desk cannot do right now."""

    model_config = ConfigDict(frozen=True)

    reason: DegradedReason
    message: str
    at_s: float
    announced: bool = True

    @property
    def spoken_reply(self) -> str:
        """The same attribute name `RouteResult` and `TurnResult` use."""
        return self.message if self.announced else ""


def degraded(reason: DegradedReason, at_s: float, *, announced: bool = True) -> DegradedMode:
    return DegradedMode(
        reason=reason, message=_DEGRADED_MESSAGES[reason], at_s=at_s, announced=announced
    )


def degraded_elements(mode: DegradedMode, *, area: RectMM) -> tuple[SceneElement, ...]:
    return (
        SceneElement(
            id=DEGRADED_ID,
            kind="text",
            bounds=area,
            z=DEGRADED_Z,
            content=mode.message,
            style={"reason": mode.reason.value},
        ),
    )


def interaction_is_trustworthy(
    state: DeskSenseState | None, *, tolerance_mm: float = INTERACTION_TOLERANCE_MM
) -> bool:
    """Whether a target may be projected at all. `None` state is not a yes."""
    if state is None or state.needs_recalibration:
        return False
    return state.accuracy.is_sufficient_for(tolerance_mm)



def withdraw_interactive(elements: Sequence[SceneElement]) -> tuple[SceneElement, ...]:
    """Everything except the interactive elements.

    An interactive element whose position is unknown is worse than no element: the
    operator reaches for a target that is not where it is drawn.
    """
    return tuple(item for item in elements if not item.interactive)



__all__ = [
    "CANDIDATE_MARKER_MM",
    "CANDIDATE_PREFIX",
    "CANDIDATE_Z",
    "DEGRADED_ID",
    "DEGRADED_Z",
    "INTERACTION_TOLERANCE_MM",
    "MAX_CANDIDATES",
    "NARROW_IT_DOWN",
    "NOTHING_NUMBERED",
    "NOTICE_AREA",
    "TRANSCRIPT_HOLD_S",
    "TRANSCRIPT_ID",
    "TRANSCRIPT_Z",
    "Candidate",
    "DegradedMode",
    "DegradedReason",
    "Disambiguator",
    "NoSuchCandidate",
    "ScenePresenter",
    "SceneStorePresenter",
    "Transcript",
    "candidate_elements",
    "degraded",
    "degraded_elements",
    "interaction_is_trustworthy",
    "transcript_elements",
    "withdraw_interactive",
]
