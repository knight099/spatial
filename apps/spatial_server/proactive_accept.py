"""Acting on something the desk offered — the edge that turns "go ahead" into an argument.

`core.proactive.accept` has held the whole acceptance path since Stage 12 and had no caller. This
module is the caller, and it is at the edge rather than in `core/` for the reason every handle in
this codebase is minted at the edge: an argument names a *panel on this desk in this session*, and
`core/proactive/` may not know that either exists.

Five decisions, each of which is the reason a line here looks the way it does.

**Separate from `proactive_runtime.py`.** Noticing and acting are the two halves this stage keeps
apart, so the module that decides what to say holds no `execute` and this one holds no observer.

**A handle is asked for through the gateway, not taken from a broker.** `DeskArgumentMinter` composes
`surface.move_panel`'s arguments by *executing* `surface.list_panels` — an `info` read, with the
operator's own token, audited like everything else. Reaching into the `SurfaceBroker` directly would
be a second way to touch a panel, and the one with no audit line.

**Ambiguity is refused, not resolved.** Two panels over the covered cell is `CannotCompose`. A desk
that picks one would be right half the time and would move somebody's work the other half.

**A destination comes from the existing decider.** `core.desk_sense.placement.place`, with the other
panels as `occupied_by_others` and the panel's current origin as the preference — so the answer, and
the refusal when the desk is too cluttered, are the ones the rest of the platform already gives.

**The three nos are three answers.** A decline goes to `InterruptionBudget.decline`, which knows that
"not now" is a cool-off and "never again" is the session; and if an acceptance of that same suggestion
is still inside its hold window, the decline **releases** it — without which an operator who said "go
ahead" and changed their mind would have nothing to say.

`core.proactive` is imported inside the functions that need it, the way `proactive_runtime.py` does
it: the industrial artefact does not contain the package and does contain this file, so the seam
fails closed rather than half-working.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from apps.spatial_server.pilot_runtime import pilot_sink
from core.config import settings
from core.do.registry import SkillRequest
from core.do.session import SessionExpired
from core.do.tokens import InvalidToken
from core.listen.offers import OfferOutcome

if TYPE_CHECKING:  # pragma: no cover - import cycle, and no industrial build has this package
    from apps.spatial_server.context import ServerContext

    # Read, never constructed here: the row belongs to the runtime that made the suggestion.
    from apps.spatial_server.proactive_runtime import Outstanding
    from core.desk_sense.models import DeskSenseState
    from core.do.gateway import DoGateway
    from core.proactive.accept import Arguments
    from core.proactive.models import Offer

#: The skill that lists panels, and the two a basis maps to. Named here as constants so the one
#: place that composes arguments and `proactive_runtime.SKILL_BY_BASIS` can be compared by a test
#: rather than by a reader.
LIST_SKILL = "surface.list_panels"
MOVE_SKILL = "surface.move_panel"
ADVANCE_SKILL = "sop.advance"

CANNOT_COMPOSE = "I offered that, but I cannot work out how to do it on this desk"

#: What the desk says for each of the three nos. Keyed by `DeclineReason`'s value, which is
#: `core.listen.offers.OfferReply`'s value for the same no — a test asserts the two sets are equal,
#: because a drift would make one of these unreachable and the desk silent about a decline it took.
DECLINE_REPLIES: dict[str, str] = {
    "not_now": "Alright — not now.",
    "not_relevant": "Alright — I will leave that one alone.",
    "never_again": "Alright — I will stop suggesting that.",
}

#: Reading a session can fail because it went away, which is not an error worth a traceback inside
#: a spoken turn. The same set `ListenRuntime.token` treats as "the armed session is gone".
_SESSION_FAILURES = (InvalidToken, SessionExpired, LookupError, ValueError)


class CannotCompose(ValueError):
    """This desk cannot work out what the offered skill's arguments would be.

    Raised out of `mint`, which means it surfaces *before* anything is confirmed or executed, and
    the acceptance is not spent: nothing happened, so the person's "yes" is still theirs.
    """


@dataclass(frozen=True)
class PanelHandle:
    """One panel as `surface.list_panels` reported it: a per-session handle and a rectangle.

    A local shape rather than `PanelView`, because `execute` returns `Mapping[str, object]` and has
    to be narrowed field by field anyway. No label: nothing here decides anything from a panel's
    name, and a name is the field most likely to carry a document's.
    """

    handle_id: str
    bounds_m: tuple[float, float, float, float]


def panels_from(data: object) -> tuple[PanelHandle, ...]:
    """Narrow `surface.list_panels`' payload. A row that is not the expected shape is dropped.

    Dropped rather than defaulted: inventing a rectangle for a panel whose bounds did not arrive as
    four numbers would put it under the cell the desk is trying to clear.
    """
    if not isinstance(data, dict):
        return ()
    rows = data.get("panels")
    if not isinstance(rows, list):
        return ()
    handles: list[PanelHandle] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        handle_id = row.get("handle_id")
        bounds = row.get("bounds_m")
        if not isinstance(handle_id, str) or not isinstance(bounds, list) or len(bounds) != 4:
            continue
        if not all(isinstance(value, int | float) and not isinstance(value, bool)
                   for value in bounds):
            continue
        x, y, w, h = (float(value) for value in bounds)
        handles.append(PanelHandle(handle_id=handle_id, bounds_m=(x, y, w, h)))
    return tuple(handles)


def _desk_state(context: ServerContext) -> DeskSenseState | None:
    """The last desk observation, if something else already built the service.

    `context.__dict__.get` for the reason `proactive_runtime._desk_state` uses it: the property
    opens the camera, and answering a question must not be what turns one on.
    """
    service = context.__dict__.get("desk_sense")
    if service is None:
        return None
    state: DeskSenseState | None = service.state
    return state


@dataclass(frozen=True)
class DeskArgumentMinter:
    """`core.proactive.accept.ArgumentMinter` over this desk's own gateway.

    Holds the wire token because minting a panel handle means asking the desk what panels it has,
    and asking is an `execute` with the operator's own authority. The `ArgumentMinter` Protocol
    deliberately passes none — one that took any token could compose an argument for anybody.
    """

    context: ServerContext
    gateway: DoGateway
    wire_token: str

    def mint(self, offer: Offer, *, session_id: str, now_s: float) -> Arguments:
        if offer.skill == ADVANCE_SKILL:
            # A zero-argument skill, so there is nothing to mint and nothing to get wrong.
            return {}
        if offer.skill == MOVE_SKILL:
            return self._move_panel(offer, now_s=now_s)
        raise CannotCompose(f"nothing composes arguments for {offer.skill}")

    def _move_panel(self, offer: Offer, *, now_s: float) -> Arguments:
        from core.desk_sense.placement import PlacementRequest, place

        state = _desk_state(self.context)
        if state is None:
            raise CannotCompose("I have not looked at the desk yet")
        cell_id = offer.suggestion.basis_detail
        region = next((item for item in state.regions if item.id == cell_id), None)
        if region is None:
            raise CannotCompose(f"the desk no longer has a region called {cell_id}")
        result = self.gateway.execute(
            self.wire_token, SkillRequest(skill=LIST_SKILL), now_s
        )
        if not result.ok:
            raise CannotCompose(result.summary)
        panels = panels_from(result.data)
        # `SurfaceRegion.overlaps`, not a second rectangle test: one answer, in the owning package.
        covering = [panel for panel in panels if region.overlaps(panel.bounds_m)]
        if len(covering) != 1:
            raise CannotCompose(
                f"{len(covering)} panels are over that patch of desk, so I cannot tell which to move"
            )
        panel = covering[0]
        x_m, y_m, width_m, height_m = panel.bounds_m
        decision = place(
            # The handle rather than the panel id, because a handle is all this session has — the
            # id is what the broker refuses to hand out. `place` uses it only to label its answer.
            PlacementRequest(
                panel_id=panel.handle_id,
                size_m=(width_m, height_m),
                preferred_origin_m=(x_m, y_m),
            ),
            state,
            occupied_by_others=tuple(
                other.bounds_m for other in panels if other.handle_id != panel.handle_id
            ),
        )
        if decision.bounds_m is None:
            raise CannotCompose(decision.reason)
        new_x_m, new_y_m, _width, _height = decision.bounds_m
        if (new_x_m, new_y_m) == (x_m, y_m):
            raise CannotCompose("that panel is already where I would put it")
        return {"handle_id": panel.handle_id, "x_m": new_x_m, "y_m": new_y_m}


@dataclass
class OfferAnswers:
    """`core.listen.offers.OfferSink` over the outstanding suggestions this server holds.

    Satisfied structurally, so `core/listen/` never names `Offer`, `Decline` or `DeclineReason` —
    which it may not, because it ships in an artefact that does not contain any of the three.
    """

    context: ServerContext

    def accept_outstanding(self, *, wire_token: str, now_s: float) -> OfferOutcome | None:
        """"Go ahead." Hold it, or — said a second time after the window — settle it.

        The *held* acceptance is reused rather than a fresh one minted, and that is load-bearing:
        `Acceptance.key` covers the moment, so a second "go ahead" with a new timestamp would be a
        different acceptance and `accept` would refuse it as `another_is_held`. Reusing it is what
        makes the second word settle the first.
        """
        from core.proactive.accept import Acceptance, accept

        runtime = self.context.proactive
        ledger = runtime.ledger
        gateway = self.context.do.ensure(self.context)
        session_id = self.context.listen.armed_session_id
        if ledger is None or gateway is None or session_id is None:
            # No runtime, no gateway, or nobody armed the desk: from where the operator is standing
            # all three are "nothing was offered", and which it is belongs to the two state routes.
            return None
        held = ledger.held
        if held is not None:
            offer, acceptance = held.offer, held.acceptance
        else:
            row = self._newest(offered=True)
            if row is None or row.offer is None:
                return None
            offer = row.offer
            try:
                principal_id = gateway.session(session_id, now_s).principal.id
            except _SESSION_FAILURES:
                return None
            acceptance = Acceptance(
                offer_id=offer.suggestion.id, principal_id=principal_id, at_s=now_s
            )
        try:
            result = accept(
                offer,
                acceptance=acceptance,
                gateway=gateway,
                session_id=session_id,
                wire_token=wire_token,
                minter=DeskArgumentMinter(self.context, gateway, wire_token),
                ledger=ledger,
                now_s=now_s,
                hold_s=settings.listen_hold_s,
            )
        except CannotCompose as error:
            return OfferOutcome(spoken_reply=f"{CANNOT_COMPOSE}: {error}.")
        spent = ledger.is_spent(acceptance)
        if spent:
            self._finish(offer, now_s=now_s)
        # `acted` only when the acceptance was spent *and* the gateway said yes: a hold has changed
        # nothing yet, and a refusal on a capability changed nothing either.
        return OfferOutcome(spoken_reply=result.summary, acted=spent and result.ok)

    def settle_outstanding(self, *, wire_token: str, now_s: float) -> OfferOutcome | None:
        """Run a held acceptance whose window has passed, the way a held phrase runs.

        Without this, accepting a consequential offer would need the word said twice — safe, and a
        different desk from the one every other spoken instruction teaches. The take-back inside the
        window is a decline, which releases the hold.
        """
        from core.proactive.accept import settle

        runtime = self.context.proactive
        ledger = runtime.ledger
        if ledger is None:
            return None
        held = ledger.held
        if held is None or not held.ready(now_s):
            return None
        gateway = self.context.do.ensure(self.context)
        if gateway is None:  # pragma: no cover - nothing is held on a desk with no gateway
            return None
        result = settle(
            held,
            acceptance=held.acceptance,
            gateway=gateway,
            wire_token=wire_token,
            ledger=ledger,
            now_s=now_s,
        )
        if ledger.is_spent(held.acceptance):
            self._finish(held.offer, now_s=now_s)
        return OfferOutcome(spoken_reply=result.summary, acted=result.ok)

    def decline_outstanding(self, reply: str, *, now_s: float) -> OfferOutcome | None:
        """One of the three nos. Tells the budget, releases any hold, takes the ring down."""
        from core.proactive.models import Decline, DeclineReason

        runtime = self.context.proactive
        row = self._newest(offered=False)
        if row is None:
            return None
        # `DeclineReason(reply)` rather than a lookup with a default: if the two enums ever drift,
        # the answer is a loud `ValueError` at the seam and not a decline quietly becoming "not now".
        reason = DeclineReason(reply)
        suggestion_id = row.presentation.suggestion_id
        if runtime.budget is not None:
            runtime.budget.decline(
                Decline(suggestion_id=suggestion_id, reason=reason, at_s=now_s)
            )
        ledger = runtime.ledger
        if (
            ledger is not None
            and ledger.held is not None
            and ledger.held.offer.suggestion.id == suggestion_id
        ):
            # The offer path's "no, not that": an acceptance still inside its hold window is
            # dropped, so `settle_outstanding` finds nothing to run.
            ledger.release()
        self._take_down(suggestion_id)
        pilot = pilot_sink(self.context)
        if pilot is not None:
            pilot.note_suggestion_declined(row.basis, reason.value, now_s)
        return OfferOutcome(spoken_reply=DECLINE_REPLIES[reason.value])

    # --- The pieces. ---------------------------------------------------------

    def _newest(self, *, offered: bool) -> Outstanding | None:
        """The most recent outstanding suggestion, optionally one that carries an offer.

        The most recent, because that is the one the operator just heard. A decline answers any
        suggestion; an acceptance needs an offer, and a basis the desk cannot act on has none.
        """
        rows = self.context.proactive.outstanding
        for row in reversed(rows):
            if not offered or row.offer is not None:
                return row
        return None

    def _finish(self, offer: Offer, *, now_s: float) -> None:
        """An acceptance was spent: take the ring off the desk and count it once."""
        self._take_down(offer.suggestion.id)
        pilot = pilot_sink(self.context)
        if pilot is not None:
            pilot.note_suggestion_accepted(
                offer.suggestion.basis.value, offer.suggestion.basis_detail, now_s
            )

    def _take_down(self, suggestion_id: str) -> None:
        """Hide the presentation and drop the row. Nothing if it already expired."""
        from core.listen.notice import SceneStorePresenter
        from core.proactive.present import hide

        runtime = self.context.proactive
        rows = runtime.outstanding
        row = next(
            (item for item in rows if item.presentation.suggestion_id == suggestion_id), None
        )
        if row is None:
            return
        hide([row.presentation], presenter=SceneStorePresenter(self.context.scene_store))
        runtime.outstanding = tuple(item for item in rows if item is not row)


def offer_answers(context: ServerContext) -> OfferAnswers | None:
    """The sink the listener answers offers through, or `None` because there are no offers.

    `None` unless `proactive_enabled`, so a desk without the feature does not recognise "go ahead"
    as anything — the phrase falls through to the table and then to the model, which is what an
    unrelated "go ahead" said to a colleague should do.
    """
    if not settings.proactive_enabled:
        return None
    return OfferAnswers(context)


__all__ = [
    "ADVANCE_SKILL",
    "CANNOT_COMPOSE",
    "DECLINE_REPLIES",
    "LIST_SKILL",
    "MOVE_SKILL",
    "CannotCompose",
    "DeskArgumentMinter",
    "OfferAnswers",
    "PanelHandle",
    "offer_answers",
    "panels_from",
]
