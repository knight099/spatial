"""The phrases a desk answers without asking anybody.

Three kinds of entry, and the distinction is the point. A `gateway` phrase names a
registered skill and the capability that skill requires, so it is authorised exactly
like a request typed into the dashboard. A `control` phrase carries no skill and no
capability at all: "stop" that needs an authorisation is not a stop, and it has to
work with the network unplugged, with no session, and with no gateway on the desk. A
`status` phrase reads the desk's own state, which is not acting on the host.

Two properties are enforced rather than documented. An entry cannot be two kinds at
once — the validator refuses it — and no pattern may appear under two phrases, which
is checked when this module is imported, so an ambiguous table cannot ship.

A fast phrase carries only *literal* scalar arguments. That rules out every skill
whose argument is a per-session handle (`surface.show_panel`, `files.open`): a static
table cannot hold a handle that is minted per session, and inventing one here would
be a second way to name a resource. "Show the instructions" therefore falls through
to the model path, which can ask the gateway what handles exist. What is here is what
can be answered from the table alone.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, model_validator

from core.do.tokens import Capability
from core.do.untrusted import UntrustedText


class PhraseKind(StrEnum):
    gateway = "gateway"
    control = "control"
    status = "status"


class ControlAction(StrEnum):
    stop = "stop"
    cancel = "cancel"
    mute = "mute"
    unmute = "unmute"
    repeat = "repeat"


class StatusQuery(StrEnum):
    calibration = "calibration"
    problems = "problems"
    accuracy = "accuracy"


_CONTRACTIONS: Mapping[str, str] = {
    "what's": "what is",
    "it's": "it is",
    "i'm": "i am",
    "don't": "do not",
    "that's": "that is",
    "where's": "where is",
    "can't": "cannot",
}
_PUNCTUATION = re.compile(r"[^a-z0-9 ]+")
_WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, expand contractions, drop punctuation, collapse whitespace.

    Contractions are expanded *before* punctuation goes, because the apostrophe is
    the only thing that distinguishes "what's" from "whats".
    """
    lowered = text.casefold().replace("’", "'")
    for contraction, expansion in _CONTRACTIONS.items():
        lowered = lowered.replace(contraction, expansion)
    return _WHITESPACE.sub(" ", _PUNCTUATION.sub(" ", lowered)).strip()


class FastPhrase(BaseModel):
    """One thing the desk understands locally, and what it resolves to."""

    model_config = ConfigDict(frozen=True)

    patterns: tuple[str, ...]
    kind: PhraseKind
    description: str
    skill: str | None = None
    arguments: Mapping[str, str | int | float | bool] = {}
    capability: Capability | None = None
    control: ControlAction | None = None
    status: StatusQuery | None = None

    @model_validator(mode="after")
    def _one_kind_only(self) -> FastPhrase:
        if not self.patterns:
            raise ValueError("A phrase with no pattern can never match")
        for pattern in self.patterns:
            if pattern != normalize(pattern):
                raise ValueError(f"Pattern {pattern!r} is not in normalized form")
        if self.kind is PhraseKind.gateway:
            if self.skill is None or self.capability is None:
                raise ValueError("A gateway phrase names a skill and the capability it needs")
            if self.control is not None or self.status is not None:
                raise ValueError("A gateway phrase is not also a control or a status phrase")
        elif self.kind is PhraseKind.control:
            if self.control is None:
                raise ValueError("A control phrase names a control action")
            if self.skill is not None or self.capability is not None or self.status is not None:
                raise ValueError(
                    "A control phrase carries no skill and no capability: a stop that "
                    "needs authorising is not a stop"
                )
        else:
            if self.status is None:
                raise ValueError("A status phrase names a status query")
            if self.skill is not None or self.capability is not None or self.control is not None:
                raise ValueError("A status phrase only reads the desk's own state")
        return self


FAST_PHRASES: tuple[FastPhrase, ...] = (
    # --- Procedure navigation. The reason this stage exists. -------------------
    FastPhrase(
        patterns=("next step", "next", "advance the step", "carry on to the next step"),
        kind=PhraseKind.gateway,
        description="Move the procedure on one step.",
        skill="sop.advance",
        capability=Capability.sop_advance,
    ),
    FastPhrase(
        patterns=("go back", "previous step", "back a step", "step back"),
        kind=PhraseKind.gateway,
        description="Move the procedure back one step.",
        skill="sop.go_back",
        capability=Capability.sop_advance,
    ),
    FastPhrase(
        patterns=("repeat the step", "say that step again", "read the step"),
        kind=PhraseKind.gateway,
        description="Read the current step out again.",
        skill="sop.describe",
        capability=Capability.sop_advance,
    ),
    FastPhrase(
        patterns=("which step am i on", "where are we", "what step is this"),
        kind=PhraseKind.gateway,
        description="Say which step the procedure is on.",
        skill="sop.describe",
        capability=Capability.sop_advance,
    ),
    FastPhrase(
        patterns=("how many steps are there", "how long is this procedure"),
        kind=PhraseKind.gateway,
        description="Say how many steps the procedure has.",
        skill="sop.describe",
        capability=Capability.sop_advance,
    ),
    FastPhrase(
        patterns=("pause", "hold on", "pause the procedure"),
        kind=PhraseKind.gateway,
        description="Pause the procedure where it is.",
        skill="sop.pause",
        capability=Capability.sop_advance,
    ),
    FastPhrase(
        patterns=("carry on", "resume", "continue the procedure"),
        kind=PhraseKind.gateway,
        description="Carry on with a paused procedure.",
        skill="sop.resume",
        capability=Capability.sop_advance,
    ),
    # --- Reads. No handle needed, so the table can answer them. ----------------
    FastPhrase(
        patterns=("what panels are open", "what is on the desk", "list the panels"),
        kind=PhraseKind.gateway,
        description="List the panels the desk is drawing.",
        skill="surface.list_panels",
        capability=Capability.surface_read,
    ),
    FastPhrase(
        patterns=("what files are here", "list the files", "which files are there"),
        kind=PhraseKind.gateway,
        description="List the files this desk can reach.",
        skill="files.list",
        capability=Capability.files_list,
    ),
    FastPhrase(
        patterns=("what will undo do", "what happens if i undo"),
        kind=PhraseKind.gateway,
        description="Say what undoing would reverse.",
        skill="do.undo_describe",
        capability=Capability.surface_read,
    ),
    # --- Attention. These work with no session, no token and no network. -------
    FastPhrase(
        patterns=("stop", "stop that", "halt"),
        kind=PhraseKind.control,
        description="Stop whatever is happening.",
        control=ControlAction.stop,
    ),
    FastPhrase(
        patterns=("cancel", "never mind", "forget it"),
        kind=PhraseKind.control,
        description="Abandon the turn in progress.",
        control=ControlAction.cancel,
    ),
    FastPhrase(
        patterns=("mute", "stop listening", "go to sleep"),
        kind=PhraseKind.control,
        description="Stop listening until told otherwise.",
        control=ControlAction.mute,
    ),
    FastPhrase(
        patterns=("wake up", "unmute", "start listening"),
        kind=PhraseKind.control,
        description="Start listening again.",
        control=ControlAction.unmute,
    ),
    FastPhrase(
        patterns=("say that again", "repeat that", "what did you say"),
        kind=PhraseKind.control,
        description="Repeat the last spoken reply.",
        control=ControlAction.repeat,
    ),
    # --- The desk's own state. Reading it is not acting on the host. -----------
    FastPhrase(
        patterns=("is it calibrated", "are you calibrated", "is the calibration good"),
        kind=PhraseKind.status,
        description="Say whether the desk is still calibrated.",
        status=StatusQuery.calibration,
    ),
    FastPhrase(
        patterns=("what is wrong", "what is the problem", "anything wrong"),
        kind=PhraseKind.status,
        description="Say what is currently wrong with the desk.",
        status=StatusQuery.problems,
    ),
    FastPhrase(
        patterns=("how accurate is it", "how accurate are you", "what is the accuracy"),
        kind=PhraseKind.status,
        description="Say how accurate the desk's measurements are.",
        status=StatusQuery.accuracy,
    ),
    # --- Verification. Stage 5.5 built the verifier, so this one has somewhere to go. ---
    FastPhrase(
        # The skill is named as a literal, like every other phrase here: this module
        # imports no skill module, and `tests/test_stage5_95_closed_loop.py` asserts the
        # literal equals `core.verify.skills.CHECK_SKILL` so a rename cannot go quiet.
        patterns=("check this step", "check it", "verify this step", "did i do that right"),
        kind=PhraseKind.gateway,
        description="Judge the step the desk is showing, and say what the verdict was.",
        skill="verify.check",
        capability=Capability.verify_record,
    ),
)


def index_phrases(*tables: tuple[FastPhrase, ...]) -> Mapping[str, FastPhrase]:
    """Pattern to phrase over one or more tables, refusing ambiguity where it is built.

    More than one table because a desk may hold phrases this package must not import: the shell
    is excluded from the industrial edition, so `core.shell.phrases.SHELL_PHRASES` is joined in
    at the edge rather than listed here. Ambiguity is still impossible — a pattern appearing in
    two tables raises, exactly as one appearing twice in a single table does.
    """
    table: dict[str, FastPhrase] = {}
    for phrases in tables:
        for phrase in phrases:
            for pattern in phrase.patterns:
                if pattern in table:
                    raise ValueError(
                        f"Pattern {pattern!r} appears under two phrases: "
                        f"{table[pattern].description!r} and {phrase.description!r}"
                    )
                table[pattern] = phrase
    return table


PHRASE_INDEX: Mapping[str, FastPhrase] = index_phrases(FAST_PHRASES)


def lookup(
    text: str | UntrustedText, index: Mapping[str, FastPhrase] | None = None
) -> FastPhrase | None:
    """The phrase this utterance is, or `None` — which means "ask the model".

    `index` defaults to this module's own table, so a desk with no shell behaves exactly as it
    did before there was one.

    `UntrustedText` is unwrapped here with `as_display_text()`, and that is safe for
    the same reason a lookup table is safe: matching *selects* from a fixed set of
    authorities. Speech chooses among them; it cannot extend the set.
    """
    raw = text.as_display_text() if isinstance(text, UntrustedText) else text
    return (PHRASE_INDEX if index is None else index).get(normalize(raw))


__all__ = [
    "FAST_PHRASES",
    "PHRASE_INDEX",
    "ControlAction",
    "FastPhrase",
    "PhraseKind",
    "StatusQuery",
    "index_phrases",
    "lookup",
    "normalize",
]
