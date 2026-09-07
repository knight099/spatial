"""What happens when voice fails, which in a workshop is constantly.

Four behaviours, and each one exists because the obvious alternative is worse.

**Show before acting.** A recognized phrase is projected and *held* for
`TRANSCRIPT_HOLD_S` before the skill runs, so the operator reads what the desk heard
while they can still stop it. Only mutating phrases are held: a read or a "stop" that
waited four seconds would be a worse desk, not a safer one.

**Two mechanisms for one intent.** "No, again" inside the hold window cancels the
held action; outside it the action has happened, so the same words route to
`DoGateway.undo`. The operator is not asked which one they meant — the timing already
said.

**Fall back rather than wait.** The agent races `cloud_deadline_s`, and when it loses
the desk says in one sentence what it can still do — every fast phrase, which is what
an operator needs from a desk whose network has gone. A degradation is announced once
per `ANNOUNCE_WINDOW_S` rather than once per utterance: repeating "I cannot reach the
assistant" every three seconds is how an operator learns to ignore the desk.

**Point, do not describe.** An ambiguous referent numbers the *physical* objects on
the bench and projects the numbers onto them — `core.listen.notice.Disambiguator`, over
Stage 2's occupancy. A number that names no candidate is refused; guessing the nearest
is how the wrong part gets picked.

**Answer what the desk offered here, too.** "Go ahead" and the three ways of saying no are matched
before the phrase table, through `core.listen.offers`, and handed to an `OfferSink` — because the
platform already decided that accepting a suggestion is a spoken turn held for the same window a
spoken mutating phrase is held for, rather than a route. It is matched *after* the transcript is
projected for the same reason everything else is.

Every repair, refusal and degradation is audited through the gateway's own log, so
"what happened at this desk" still has one answer. What each notice looks like and
where it goes belongs to `core.listen.notice`; this module decides only when one
appears.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Callable, Mapping
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from core.desk_sense.models import DeskSenseState
from core.do.gateway import DoGateway
from core.do.registry import SkillRequest, SkillResult
from core.do.risk import RiskTier
from core.do.session import SessionExpired
from core.do.tokens import InvalidToken
from core.do.undo import NothingToUndo
from core.do.untrusted import UntrustedSource, UntrustedText
from core.listen.agent import AgentOutcome, BoundedAgent, TurnResult
from core.listen.models import Utterance
from core.listen.notice import (
    NOTICE_AREA,
    TRANSCRIPT_HOLD_S,
    DegradedMode,
    DegradedReason,
    ScenePresenter,
    Transcript,
    degraded,
    degraded_elements,
    interaction_is_trustworthy,
    transcript_elements,
)
from core.listen.offers import (
    NOT_ARMED,
    NOTHING_OFFERED,
    OFFER_PATTERNS,
    OfferOutcome,
    OfferReply,
    OfferSink,
    lookup_reply,
)
from core.listen.phrases import ControlAction, FastPhrase, PhraseKind, lookup, normalize
from core.listen.router import FastPathRouter, RouteOutcome, RouteResult
from core.surface.scene import RectMM

CLOUD_DEADLINE_S = 2.0
ANNOUNCE_WINDOW_S = 60.0

DISCARDED = "Dropped that."
UNDONE = "Undone."
NOTHING_HELD = "There was nothing to drop."
NOTHING_TO_UNDO = "There is nothing to undo."
NOTHING_SAID = "I have not said anything yet."
STOPPED = "Stopped."
NO_MATCH_OFFLINE = (
    "I cannot reach the assistant, and that is not one of my set phrases. "
    "Try a short command like 'next step'."
)


class RepairPhrase(StrEnum):
    """The repair utterances, every one of which works with the network unplugged."""

    discard = "discard"
    undo = "undo"
    repeat = "repeat"
    stop = "stop"


# Patterns this module owns. "Say that again" and "stop" are already in the fast-phrase
# table as control phrases, so they are mapped through `_FROM_CONTROL` rather than
# duplicated — a pattern under two tables is the ambiguity `phrases.py` refuses.
_REPAIR_PATTERNS: Mapping[str, RepairPhrase] = {
    "no again": RepairPhrase.discard,
    "no not that": RepairPhrase.discard,
    "not that": RepairPhrase.discard,
    "scratch that": RepairPhrase.discard,
    "undo": RepairPhrase.undo,
    "undo that": RepairPhrase.undo,
    "undo the last thing": RepairPhrase.undo,
}

_FROM_CONTROL: Mapping[ControlAction, RepairPhrase] = {
    ControlAction.stop: RepairPhrase.stop,
    ControlAction.repeat: RepairPhrase.repeat,
}


def _check_patterns() -> None:
    """Refuse an overlapping table at import time, as `phrases.py` does.

    Both directions are checked here rather than half in each module: this one imports
    `core.listen.offers` and `core.listen.offers` cannot import this one, so this is the
    only place that can see all three tables at once.
    """
    for pattern in _REPAIR_PATTERNS:
        if pattern != normalize(pattern):
            raise ValueError(f"Repair pattern {pattern!r} is not in normalized form")
        if lookup(pattern) is not None:
            raise ValueError(f"Repair pattern {pattern!r} is already a fast phrase")
        if pattern in OFFER_PATTERNS:
            raise ValueError(f"Repair pattern {pattern!r} is already an offer reply")


_check_patterns()


def local_repair(text: str | UntrustedText) -> RepairPhrase | None:
    """The repair phrase this text is, matched before the router and before any call."""
    raw = text.as_display_text() if isinstance(text, UntrustedText) else text
    normalized = normalize(raw)
    owned = _REPAIR_PATTERNS.get(normalized)
    if owned is not None:
        return owned
    phrase = lookup(normalized)
    if phrase is None or phrase.control is None:
        return None
    return _FROM_CONTROL.get(phrase.control)

class RepairResult(BaseModel):
    """What a repair phrase did. Not a model turn, so not a `TurnResult`."""

    model_config = ConfigDict(frozen=True)

    phrase: RepairPhrase
    spoken_reply: str
    acted: bool = False


class OfferResult(BaseModel):
    """What answering something the desk offered did. Not a phrase, so not a `RouteResult`.

    Deliberately its own type beside `RepairResult`: a repair is about what the *desk* got wrong,
    and this is an answer to a question the desk asked. A caller counting one as the other would
    read "go ahead" as a correction.
    """

    model_config = ConfigDict(frozen=True)

    reply: OfferReply
    spoken_reply: str
    acted: bool = False


class HeldAction(BaseModel):
    """A mutating phrase, shown and not yet run. `settle` is what runs it."""

    model_config = ConfigDict(frozen=True)

    request: SkillRequest
    transcript: Transcript
    spoken_reply: str


_GATEWAY_FAILURES = (InvalidToken, SessionExpired, NothingToUndo, LookupError, ValueError)


class RepairPolicy:
    """The one place that decides what a failure looks like from outside the desk.

    It holds the gateway rather than a journal and an audit log: both come off the
    gateway (`.journal`, `.audit`), and taking them separately would let a caller pass
    a journal belonging to a different gateway.
    """

    def __init__(
        self,
        gateway: DoGateway | None,
        router: FastPathRouter,
        agent: BoundedAgent | None,
        *,
        desk_state: Callable[[], DeskSenseState | None] | None = None,
        offers: OfferSink | None = None,
        presenter: ScenePresenter | None = None,
        notice_area: RectMM = NOTICE_AREA,
        cloud_deadline_s: float = CLOUD_DEADLINE_S,
        hold_s: float = TRANSCRIPT_HOLD_S,
        announce_window_s: float = ANNOUNCE_WINDOW_S,
    ) -> None:
        if cloud_deadline_s <= 0.0 or hold_s <= 0.0:
            raise ValueError("A deadline and a hold window are positive numbers of seconds")
        self._gateway = gateway
        self._router = router
        self._agent = agent
        self._desk_state = desk_state
        self._offers = offers
        self._presenter = presenter
        self._notice_area = notice_area
        self._cloud_deadline_s = cloud_deadline_s
        self._hold_s = hold_s
        self._announce_window_s = announce_window_s
        self._held: HeldAction | None = None
        self._transcript: Transcript | None = None
        self._last_said: str | None = None
        self._announced: dict[DegradedReason, float] = {}

    @property
    def held(self) -> HeldAction | None:
        return self._held

    @property
    def transcript(self) -> Transcript | None:
        return self._transcript

    @property
    def hold_s(self) -> float:
        return self._hold_s

    @staticmethod
    def local_repair(text: str | UntrustedText) -> RepairPhrase | None:
        """Matched before the router and before anything that could touch a network."""
        return local_repair(text)

    async def run_turn(
        self,
        text: str | UntrustedText,
        wire_token: str | None,
        now_s: float,
        *,
        session_id: str | None = None,
    ) -> RepairResult | RouteResult | TurnResult | DegradedMode | HeldAction | OfferResult:
        """One utterance, and every way it can fail.

        The six-way union is deliberate: a repair, a routed phrase, a model turn, a
        degradation, a held action and an answer to an offer are six different things
        that happened, and collapsing them into one type would mean a caller could not
        tell a refusal from a success without reading a string.
        """
        repair = local_repair(text)
        if repair is not None:
            return self._repair(repair, wire_token, now_s)
        transcript = Transcript(
            text=(
                text
                if isinstance(text, UntrustedText)
                else UntrustedText(value=text, source=UntrustedSource.user_speech)
            ),
            at_s=now_s,
        )
        self._transcript = transcript
        # Shown before anything is decided, so the version the operator could have read
        # it at is strictly lower than the version any action lands at.
        self._present(transcript)
        reply = lookup_reply(transcript.text)
        if reply is not None:
            # After the transcript is on the desk and before the phrase table is consulted. An
            # answer to an offer is neither a phrase hit nor a phrase miss, so nothing is counted
            # through the router's sink: the desk did not need the table to understand it, and
            # counting it as a hit would inflate the one number the fast path is judged by.
            return self._answer_offer(reply, wire_token, now_s)
        utterance = Utterance(
            text=transcript.text,
            confidence=1.0,
            started_at_s=now_s,
            ended_at_s=now_s,
            engine="repair",
        )
        phrase = lookup(utterance.text)
        held_skill = None if phrase is None else self._mutating(phrase, session_id, now_s)
        if phrase is None or held_skill is not None:
            # The two kinds of turn this policy decides without ever reaching `route`: an
            # utterance the table did not recognise, which costs a model call, and a mutating
            # phrase it did, which is held for its window. Counted through the router's one sink
            # so that a non-mutating phrase — which does reach `route` below — is not counted
            # twice, and so `core/listen/` still names no telemetry file.
            self._router.note_phrase(phrase is not None, now_s)
        if phrase is not None and held_skill is not None:
            blocked = self._calibration_hold(now_s)
            if blocked is not None:
                return blocked
            return self._hold(held_skill, phrase, transcript, now_s)
        if phrase is not None:
            return self._route(utterance, wire_token, now_s)
        return await self._model_turn(utterance, wire_token, now_s, session_id)

    def settle(self, wire_token: str | None, now_s: float) -> SkillResult | None:
        """Run the held action once its hold window has passed. Idempotent."""
        held = self._held
        if held is None or held.transcript.within_hold(now_s, hold_s=self._hold_s):
            return None
        self._held = None
        self._transcript = held.transcript.model_copy(update={"accepted": True})
        if self._gateway is None or wire_token is None:
            self._audit(now_s, "listen_held_action_unarmed", held.request.skill, allowed=False)
            return None
        try:
            result = self._gateway.execute(wire_token, held.request, now_s)
        except _GATEWAY_FAILURES as error:
            self._audit(now_s, "listen_held_action_failed", str(error), allowed=False)
            return None
        self._last_said = result.summary
        return result

    def settle_offer(self, wire_token: str | None, now_s: float) -> OfferOutcome | None:
        """Let an accepted offer's hold window land, the way `settle` lets a held phrase land.

        Separate from `settle` rather than folded into it: that one returns a `SkillResult` about a
        `SkillRequest` this policy built, and this one returns an offer's own outcome. A caller
        drains both on every frame, and `None` from either means nothing was waiting.
        """
        if self._offers is None or wire_token is None:
            return None
        return self._offers.settle_outstanding(wire_token=wire_token, now_s=now_s)

    # --- The pieces. ---------------------------------------------------------

    def _repair(
        self, repair: RepairPhrase, wire_token: str | None, now_s: float
    ) -> RepairResult:
        if repair is RepairPhrase.repeat:
            return RepairResult(phrase=repair, spoken_reply=self._last_said or NOTHING_SAID)
        if repair is RepairPhrase.stop:
            self._held = None
            self._audit(now_s, "listen_stopped", "stop", allowed=True)
            return RepairResult(phrase=repair, spoken_reply=STOPPED, acted=True)
        if repair is RepairPhrase.discard and self._held is not None:
            dropped = self._held
            self._held = None
            self._transcript = dropped.transcript.model_copy(update={"accepted": False})
            self._audit(now_s, "listen_discarded", dropped.request.skill, allowed=True)
            return RepairResult(phrase=repair, spoken_reply=DISCARDED, acted=True)
        # Nothing held: either "undo", or a discard that arrived after the window, and
        # those are the same intent. The timing already chose the mechanism.
        return self._undo(repair, wire_token, now_s)

    def _undo(
        self, repair: RepairPhrase, wire_token: str | None, now_s: float
    ) -> RepairResult:
        if self._gateway is None or wire_token is None:
            self._audit(now_s, "listen_undo_unarmed", repair.value, allowed=False)
            return RepairResult(phrase=repair, spoken_reply=NOTHING_TO_UNDO)
        try:
            result = self._gateway.undo(wire_token, now_s)
        except _GATEWAY_FAILURES as error:
            self._audit(now_s, "listen_undo_failed", str(error), allowed=False)
            return RepairResult(
                phrase=repair,
                spoken_reply=NOTHING_HELD if repair is RepairPhrase.discard else NOTHING_TO_UNDO,
            )
        self._last_said = result.summary or UNDONE
        return RepairResult(phrase=repair, spoken_reply=self._last_said, acted=result.ok)

    def _answer_offer(
        self, reply: OfferReply, wire_token: str | None, now_s: float
    ) -> OfferResult:
        """Hand a recognised answer to whatever holds the offers, and say what it said.

        A desk with no sink at all answers the same way a desk with nothing outstanding does, and
        that is not a collapse of two states: from where the operator is standing, the desk did not
        offer to do anything either way. Which of the two it is belongs to
        `GET /api/proactive/state`, which says whether the feature is on.
        """
        if self._offers is None:
            return OfferResult(reply=reply, spoken_reply=NOTHING_OFFERED)
        if reply.accepts:
            if wire_token is None:
                # An acceptance is an action, so an unarmed desk refuses it rather than remembering
                # it for later — a queued acceptance would act on the authority of whoever signs in
                # next. A decline needs no token, because it acts on nothing.
                self._audit(now_s, "listen_offer_unarmed", reply.value, allowed=False)
                return OfferResult(reply=reply, spoken_reply=NOT_ARMED)
            outcome = self._offers.accept_outstanding(wire_token=wire_token, now_s=now_s)
        else:
            outcome = self._offers.decline_outstanding(reply.value, now_s=now_s)
        if outcome is None:
            self._audit(now_s, "listen_offer_absent", reply.value, allowed=False)
            return OfferResult(reply=reply, spoken_reply=NOTHING_OFFERED)
        self._audit(now_s, "listen_offer_answered", reply.value, allowed=True)
        self._last_said = outcome.spoken_reply
        return OfferResult(
            reply=reply, spoken_reply=outcome.spoken_reply, acted=outcome.acted
        )

    def _mutating(
        self, phrase: FastPhrase, session_id: str | None, now_s: float
    ) -> str | None:
        """The skill this phrase would change something with, or `None`.

        The tier comes from the registry rather than a flag on the phrase, so a skill
        cannot be mutating in one place and un-held in another. Returning the name
        rather than a boolean is what lets `_hold` take a `str` and not re-narrow it.
        """
        if phrase.kind is not PhraseKind.gateway or phrase.skill is None:
            return None
        if self._gateway is None or session_id is None:
            return None
        with contextlib.suppress(*_GATEWAY_FAILURES):
            for spec in self._gateway.describe(session_id, now_s):
                if spec.name == phrase.skill:
                    return phrase.skill if spec.tier is not RiskTier.info else None
        return None

    def _hold(
        self, skill: str, phrase: FastPhrase, transcript: Transcript, now_s: float
    ) -> HeldAction:
        held = HeldAction(
            request=SkillRequest(skill=skill, arguments=dict(phrase.arguments)),
            transcript=transcript,
            spoken_reply=phrase.description,
        )
        self._held = held
        self._audit(now_s, "listen_action_held", skill, allowed=True)
        return held

    def _calibration_hold(self, now_s: float) -> DegradedMode | None:
        """A procedure does not advance while the desk does not know where it is.

        A desk with *no* Desk Sense state at all is not a desk that lost calibration —
        it is a desk where the perception loop has not observed anything, which is
        every desk without a projector raster. Holding every procedure there would
        make simulation useless and would say "calibration lost" about a calibration
        that was never claimed. `calibration_summary` is where "I have not looked yet"
        is reported.
        """
        if self._desk_state is None:
            return None
        state = self._desk_state()
        if state is None or interaction_is_trustworthy(state):
            return None
        return self._announce(DegradedReason.calibration_lost, now_s)

    def _route(self, utterance: Utterance, wire_token: str | None, now_s: float) -> RouteResult:
        result = self._router.route(utterance, wire_token, now_s)
        if result.spoken_reply:
            self._last_said = result.spoken_reply
        return result

    async def _model_turn(
        self,
        utterance: Utterance,
        wire_token: str | None,
        now_s: float,
        session_id: str | None,
    ) -> RouteResult | TurnResult | DegradedMode:
        if self._agent is None or wire_token is None or session_id is None:
            return self._fallback(now_s, DegradedReason.cloud_unreachable)
        cancel = asyncio.Event()
        turn = asyncio.ensure_future(
            self._agent.run(utterance, wire_token, session_id, now_s, cancel)
        )
        done, _pending = await asyncio.wait({turn}, timeout=self._cloud_deadline_s)
        if turn not in done:
            # Cancel rather than orphan: a turn nobody is waiting for would still
            # reach the gateway later, and the operator has already moved on.
            cancel.set()
            turn.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await turn
            return self._fallback(now_s, DegradedReason.cloud_slow)
        try:
            result = turn.result()
        except (OSError, RuntimeError, ValueError, ConnectionError, TimeoutError):
            return self._fallback(now_s, DegradedReason.cloud_unreachable)
        if result.outcome is AgentOutcome.provider_unavailable:
            # The agent catches its own provider failures and says so in a turn, so a
            # dead cloud arrives here as an outcome and not as an exception. It is the
            # same degradation either way, and it is announced the same way.
            return self._fallback(now_s, DegradedReason.cloud_unreachable)
        self._last_said = result.spoken_reply
        return result

    def _fallback(self, now_s: float, reason: DegradedReason) -> RouteResult | DegradedMode:
        """The model is out, so the desk is a fast-phrase desk again.

        There is deliberately no second attempt at the table here: the table already
        did not match this utterance — that is the only reason the model saw it — so
        re-routing would be a call whose answer is known. What is left is one sentence
        about what the desk can still do, and after the first one this window, only
        the useful half of it.
        """
        mode = self._announce(reason, now_s)
        if mode.announced:
            self._last_said = mode.message
            return mode
        # Already announced this minute: say the actionable half, not the complaint.
        self._last_said = NO_MATCH_OFFLINE
        return RouteResult(
            outcome=RouteOutcome.needs_model, spoken_reply=NO_MATCH_OFFLINE, latency_ms=0.0
        )

    def _present(self, transcript: Transcript) -> int | None:
        """Project the transcript, returning the version it landed at."""
        if self._presenter is None:
            return None
        return self._presenter.show(
            *transcript_elements(transcript, area=self._notice_area)
        )

    def _announce(self, reason: DegradedReason, now_s: float) -> DegradedMode:
        last = self._announced.get(reason)
        fresh = last is None or now_s - last >= self._announce_window_s
        if fresh:
            self._announced[reason] = now_s
            self._audit(now_s, "listen_degraded", reason.value, allowed=False)
        mode = degraded(reason, now_s, announced=fresh)
        if self._presenter is not None:
            # Projected every time, announced aloud only once: the operator who walked
            # up a minute later still needs to see why the desk is refusing.
            self._presenter.show(*degraded_elements(mode, area=self._notice_area))
            if reason is DegradedReason.calibration_lost:
                self._presenter.withdraw_interactive()
        return mode

    def _audit(self, now_s: float, event: str, reason: str, *, allowed: bool) -> None:
        if self._gateway is None:
            return
        self._gateway.audit.append(
            {"at_s": now_s, "event": event, "reason": reason, "allowed": allowed}
        )


# Everything one utterance can turn into. Six types rather than one with a mode
# field, because a caller that wants only the spoken sentence asks `spoken_of` and a
# caller that needs to know whether the desk acted asks `acted_of` — neither has to
# read a string to find out.
TurnLike = RouteResult | TurnResult | RepairResult | DegradedMode | HeldAction | OfferResult

HELD = "held"
DEGRADED = "degraded"


def spoken_of(result: TurnLike) -> str:
    """The sentence to say. Empty means say nothing, which a re-announcement is."""
    if isinstance(result, RouteResult):
        return result.spoken_reply or ""
    return result.spoken_reply


def outcome_of(result: TurnLike) -> str:
    """A short label for the wire. One name per kind of thing that happened."""
    if isinstance(result, RouteResult | TurnResult):
        return result.outcome.value
    if isinstance(result, RepairResult):
        return f"repair_{result.phrase.value}"
    if isinstance(result, OfferResult):
        return f"offer_{result.reply.value}"
    if isinstance(result, DegradedMode):
        return DEGRADED
    return HELD


def acted_of(result: TurnLike) -> bool:
    """Whether anything happened on the host. A held action has not happened yet."""
    if isinstance(result, RouteResult):
        return result.outcome is RouteOutcome.fast_path and result.skill_result is not None
    if isinstance(result, TurnResult):
        return bool(result.requests_made)
    if isinstance(result, RepairResult | OfferResult):
        return result.acted
    return False



__all__ = [
    "ANNOUNCE_WINDOW_S",
    "CLOUD_DEADLINE_S",
    "DEGRADED",
    "DISCARDED",
    "HELD",
    "NOTHING_HELD",
    "NOTHING_SAID",
    "NOTHING_TO_UNDO",
    "NO_MATCH_OFFLINE",
    "STOPPED",
    "UNDONE",
    "HeldAction",
    "OfferResult",
    "RepairPhrase",
    "RepairPolicy",
    "RepairResult",
    "TurnLike",
    "acted_of",
    "local_repair",
    "outcome_of",
    "spoken_of",
]
