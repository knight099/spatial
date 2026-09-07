"""Saying it — by pointing at the thing, not by describing it.

`core/listen/notice.py` settled how this desk talks and this module reuses it rather than
answering the question a second time: a ring over the object, a short line of text, and the
`ScenePresenter` the transcript already goes through. There is no second presenter here, and a
suggestion is presented the way a transcript is because it is the same act — the desk telling a
person something while they are looking at their own hands.

Three rules of its own:

* **The `proactive-` namespace, and nothing else.** `GuidanceController` established that a writer
  owns an id prefix and touches no other, and it matters more here than there: the fast loop's
  `pointer` element lives in the same scene, and a suggestion that blanked it would take the
  operator's cursor away to tell them about a bolt.
* **The line is short**, bounded by `MAX_SPOKEN_CHARS`. A projected paragraph is a paragraph
  nobody reads standing up, and a bound that is asserted is a bound that stays true.
* **A suggestion the desk cannot point at is still said, and marked.** `UnpointableReason` is
  carried rather than the element being silently dropped, because the things the desk most needs
  to mention — a part that went missing, a step nobody has confirmed — are exactly the ones with
  no rectangle. Dropping them would make the desk quietest about what matters most.

A model's phrasing, when there is one, arrives through `UntrustedText.as_display_text()`. That is
safe for the reason it has always been safe: a projector is not an interpreter.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from core.listen.notice import ScenePresenter
from core.proactive.models import Suggestion, SuggestionBasis
from core.surface.scene import RectMM, SceneElement

#: Every id this module writes starts with this, and it writes nothing that does not.
NAMESPACE = "proactive-"

#: Above the transcript (900) and below the candidate markers (950) in `core/listen/notice.py`: a
#: suggestion is less urgent than a disambiguation somebody is mid-way through answering.
PROACTIVE_Z = 930

#: The ring drawn over the thing being pointed at, when the rectangle is smaller than this.
MIN_MARKER_MM = 26.0

#: How long a projected line may be. Ninety characters is about one line at legible size on this
#: desk; the number is bounded and asserted rather than trusted to judgement.
MAX_SPOKEN_CHARS = 90

#: Where a suggestion's line goes. Below `core.listen.notice.NOTICE_AREA`, which holds the
#: transcript, so the two do not overlap on a desk doing both at once.
LINE_AREA = RectMM(x_mm=20.0, y_mm=70.0, w_mm=360.0, h_mm=40.0)

#: The deterministic line for each basis. A model may improve the phrasing and is never required
#: for the desk to be able to say something — an observer whose only sentence came from a model
#: would be an observer that goes quiet when the network does.
SPOKEN_BY_BASIS: Mapping[SuggestionBasis, str] = {
    SuggestionBasis.timeline_event: "Something left the desk and has not come back.",
    SuggestionBasis.occupancy_change: "That panel's space is covered — shall I move it?",
    SuggestionBasis.recorded_verdict: "A step is waiting on you.",
    SuggestionBasis.confirmed_link: "This is linked to what is on the screen.",
    SuggestionBasis.procedure_position: "Ready when you are.",
    SuggestionBasis.unlocalised_part: "I cannot find one of this step's parts.",
}


class UnpointableReason(StrEnum):
    """Why there is no element, when there is none."""

    #: Nothing on the desk has a rectangle for this — a lost object, a procedure ordinal.
    no_rectangle = "no_rectangle"
    #: There is a rectangle and it is not on the desk. Never clamped to the edge: an element at
    #: the desk boundary points confidently at the wrong place.
    off_desk = "off_desk"


class Presentation(BaseModel):
    """One suggestion, ready to appear. Holds no handle and does nothing."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    suggestion_id: str
    #: What the desk says. A plain `str` because it is the desk's own words by the time it gets
    #: here: a model's phrasing has already been through `as_display_text()`.
    spoken: str
    elements: tuple[SceneElement, ...]
    unpointable: UnpointableReason | None = None


def _marker(suggestion_id: str, bounds: RectMM) -> SceneElement:
    """A ring over the thing, grown to `MIN_MARKER_MM` if the thing is small."""
    width = max(bounds.w_mm, MIN_MARKER_MM)
    height = max(bounds.h_mm, MIN_MARKER_MM)
    centre_x = bounds.x_mm + bounds.w_mm / 2.0
    centre_y = bounds.y_mm + bounds.h_mm / 2.0
    return SceneElement(
        id=f"{NAMESPACE}{suggestion_id}-marker",
        kind="ring",
        bounds=RectMM(
            x_mm=centre_x - width / 2.0,
            y_mm=centre_y - height / 2.0,
            w_mm=width,
            h_mm=height,
        ),
        z=PROACTIVE_Z,
    )


def spoken_line(suggestion: Suggestion) -> str:
    """The line for this suggestion, model-phrased if a model phrased it.

    Truncated at `MAX_SPOKEN_CHARS` rather than refused: a phrasing that came back too long is a
    model being verbose, and going silent over it would let a model's verbosity decide whether the
    desk mentions a missing part.
    """
    line = SPOKEN_BY_BASIS[suggestion.basis]
    if suggestion.text is not None:
        line = suggestion.text.as_display_text()
    collapsed = " ".join(line.split())
    if len(collapsed) <= MAX_SPOKEN_CHARS:
        return collapsed
    return collapsed[: MAX_SPOKEN_CHARS - 1].rstrip() + "…"


def present(
    suggestion: Suggestion,
    *,
    bounds: RectMM | None,
    desk: RectMM | None = None,
) -> Presentation:
    """A ring over the thing and a line under it — or just the line, marked.

    `desk` is the usable desk rectangle, when the caller knows it. A rectangle outside it produces
    `off_desk` and **no element**, rather than an element pushed to the nearest edge.
    """
    line = spoken_line(suggestion)
    text = SceneElement(
        id=f"{NAMESPACE}{suggestion.id}-line",
        kind="text",
        bounds=LINE_AREA,
        z=PROACTIVE_Z,
        content=line,
    )
    if bounds is None:
        return Presentation(
            suggestion_id=suggestion.id,
            spoken=line,
            elements=(text,),
            unpointable=UnpointableReason.no_rectangle,
        )
    if desk is not None and not _inside(bounds, desk):
        return Presentation(
            suggestion_id=suggestion.id,
            spoken=line,
            elements=(text,),
            unpointable=UnpointableReason.off_desk,
        )
    return Presentation(
        suggestion_id=suggestion.id,
        spoken=line,
        elements=(_marker(suggestion.id, bounds), text),
    )


def _inside(bounds: RectMM, desk: RectMM) -> bool:
    """Whether `bounds` lies wholly within `desk`. A lexical geometry question, not a decision."""
    return (
        bounds.x_mm >= desk.x_mm
        and bounds.y_mm >= desk.y_mm
        and bounds.x_mm + bounds.w_mm <= desk.x_mm + desk.w_mm
        and bounds.y_mm + bounds.h_mm <= desk.y_mm + desk.h_mm
    )


def show(presentations: Sequence[Presentation], *, presenter: ScenePresenter) -> int:
    """Put them on the desk through the presenter the transcript already uses.

    Returns the version the presenter reports, so a caller can assert that the scene moved — and,
    more usefully, that nothing outside the `proactive-` namespace moved with it.
    """
    elements = tuple(
        element for presentation in presentations for element in presentation.elements
    )
    if not elements:
        return presenter.show()
    return presenter.show(*elements)


def hide(presentations: Sequence[Presentation], *, presenter: ScenePresenter) -> int:
    """Take them off again. Only ids this module wrote."""
    ids = tuple(
        element.id for presentation in presentations for element in presentation.elements
    )
    return presenter.hide(*ids)


__all__ = [
    "LINE_AREA",
    "MAX_SPOKEN_CHARS",
    "MIN_MARKER_MM",
    "NAMESPACE",
    "PROACTIVE_Z",
    "SPOKEN_BY_BASIS",
    "Presentation",
    "UnpointableReason",
    "hide",
    "present",
    "show",
    "spoken_line",
]
