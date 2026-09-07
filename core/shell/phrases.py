"""What the desk answers about its own panels, with no model and no network.

Same table shape as Stage 4's `FAST_PHRASES`, same validator, same normalised patterns — and
deliberately a *separate* table, because `core/listen/` must not import `core/shell/`: the shell
is absent from the industrial build and a listener that imported it would drag it back in.
`core.listen.phrases.index_phrases` is what joins the two, at the edge, on a desk that has both.

Three rules this table keeps, and each one costs a phrase somebody would have liked:

- **No phrase names a `consequential` skill.** Stage 4's invariant, and the reason "save this
  setup" is not here: saving overwrites a layout somebody arranged, and a spoken phrase that
  overwrote one silently would be the quiet data loss the tier exists to prevent. It falls
  through to the model path, which asks the gateway for a confirmation. So does recall — see
  `resolve_setup_phrase`, which resolves the *name* and nothing else.

- **Only literal scalar arguments.** Every argument in a skill's schema is required, so "close
  that" carries `panel_id="focused"` rather than nothing at all. That is why `resolve_panel`
  accepts a kind as well as an id: "focus the notes" is expressible as a literal, where
  "note-1" would be a guess about a particular desk's history.

- **Nothing desk-relative.** "Put it on the left" and "make it bigger" are absent: a static
  table cannot express "the left" in millimetres without knowing how big this desk is, and one
  that guessed would put a panel off the edge of a small one. Both belong on the model path,
  which can read the workspace before it asks.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from core.do.tokens import Capability
from core.listen.phrases import FastPhrase, PhraseKind, normalize
from core.shell.skills import (
    CLOSE_SKILL,
    FOCUS_SKILL,
    FOCUSED,
    LIST_PANELS_SKILL,
    LIST_SETUPS_SKILL,
    OPEN_SKILL,
    PIN_SKILL,
)


def _open(kind: str, title: str, patterns: tuple[str, ...]) -> FastPhrase:
    return FastPhrase(
        patterns=patterns,
        kind=PhraseKind.gateway,
        description=f"Open a {kind} panel.",
        skill=OPEN_SKILL,
        arguments={"kind": kind, "title": title},
        capability=Capability.shell_layout,
    )


SHELL_PHRASES: tuple[FastPhrase, ...] = (
    # --- Opening. One phrase per kind, because the kind is the literal argument. ----
    _open("note", "Note", ("open a note", "new note", "start a note")),
    _open("clock", "Clock", ("open a clock", "show me the time", "put a clock up")),
    _open("timer", "Timer", ("open a timer", "start a timer", "put a timer up")),
    _open("list", "List", ("open a list", "new list", "start a list")),
    _open("status", "Status", ("open the status panel", "show me the desk status")),
    # --- The focused panel. "That" is a literal argument, not an absent one. --------
    FastPhrase(
        patterns=("close that", "close this panel", "get rid of that"),
        kind=PhraseKind.gateway,
        description="Close the panel that has focus.",
        skill=CLOSE_SKILL,
        arguments={"panel_id": FOCUSED},
        capability=Capability.shell_layout,
    ),
    FastPhrase(
        patterns=("pin that", "pin this panel", "leave that where it is"),
        kind=PhraseKind.gateway,
        description="Pin the focused panel where it is.",
        skill=PIN_SKILL,
        arguments={"panel_id": FOCUSED, "pinned": True},
        capability=Capability.shell_layout,
    ),
    FastPhrase(
        patterns=("unpin that", "unpin this panel", "you can move that"),
        kind=PhraseKind.gateway,
        description="Let the desk move the focused panel again.",
        skill=PIN_SKILL,
        arguments={"panel_id": FOCUSED, "pinned": False},
        capability=Capability.shell_layout,
    ),
    # --- By kind, which is what "the notes" means to somebody standing at the desk. -
    FastPhrase(
        patterns=("focus the notes", "show my notes", "bring up my notes"),
        kind=PhraseKind.gateway,
        description="Bring the topmost note to the front.",
        skill=FOCUS_SKILL,
        arguments={"panel_id": "note"},
        capability=Capability.shell_layout,
    ),
    FastPhrase(
        patterns=("focus the list", "show my list", "bring up my list"),
        kind=PhraseKind.gateway,
        description="Bring the topmost list to the front.",
        skill=FOCUS_SKILL,
        arguments={"panel_id": "list"},
        capability=Capability.shell_layout,
    ),
    # --- Reads. -------------------------------------------------------------------
    FastPhrase(
        patterns=("what is open", "what have i got open", "which panels are open"),
        kind=PhraseKind.gateway,
        description="Say what is open on the desk.",
        skill=LIST_PANELS_SKILL,
        capability=Capability.shell_layout,
    ),
    FastPhrase(
        patterns=("my setups", "what setups are saved", "list my setups"),
        kind=PhraseKind.gateway,
        description="Say which setups are saved.",
        skill=LIST_SETUPS_SKILL,
        capability=Capability.shell_setup,
    ),
)


def resolve_setup_phrase(text: str, known_names: Sequence[str]) -> str | None:
    """The saved setup this utterance names, or `None` — which means "ask the model".

    Exact match after normalisation, and deliberately no fuzzy matching. "Morning setups" with
    only "morning setup" saved returns `None`: recalling the wrong layout closes every unpinned
    panel on the desk, so a near-miss has to reach something that can ask which one was meant.

    Not a `FastPhrase`, because saved names are per-desk data and the phrase table is static —
    and because `shell.recall_setup` is `consequential`, so this resolves the *name* and the
    gateway still asks for a confirmation before anything closes.
    """
    spoken = normalize(text)
    if not spoken:
        return None
    by_id: Mapping[str, str] = {normalize(name): name for name in known_names}
    return by_id.get(spoken)


__all__ = ["SHELL_PHRASES", "resolve_setup_phrase"]
