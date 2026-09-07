"""What the shell is made of: panels, a workspace holding them, and a saved setup.

Everything here is frozen, in desk millimetres, and knows nothing about a projector, a
camera or a scene. That is deliberate: layout, mutation, persistence and rendering are four
separate questions, and only this module answers "what is a panel".

Three decisions that the obvious version gets wrong:

- **A panel has a minimum size, and it is a refusal rather than a clamp.** `MIN_PANEL_MM` is
  60 x 40 mm, because a panel smaller than that is not legible at arm's length on a lit desk
  and so is not a panel. `WorkspaceManager.resize` clamps a *drag* toward zero — a drag that
  raised would make the panel jump out from under the finger — but a `Panel` constructed below
  the minimum is an error, so nothing can persist one.

- **z-values are unique.** Two panels at one z make hit-testing depend on tuple order, and
  Stage 1's hit test is topmost-wins. `Scene` already sorts canonically by `(z, id)`, so equal
  z would silently resolve by id — a stacking order nobody chose.

- **A `Setup` stores preferred origins, never last positions.** Recalling a setup asks Desk
  Sense afresh (spec §4.7): the desk it is recalled onto is not the desk it was saved from, and
  a saved absolute position is a command where the whole system deals in preferences.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic.functional_validators import ModelWrapValidatorHandler

from core.surface.scene import RectMM

#: Panel ids are opaque strings, minted by `WorkspaceManager.open`. An alias rather than a
#: `NewType` because they travel through skill arguments, which are scalars by construction.
PanelId = str

#: The smallest a panel may be, in millimetres. Below this the title is unreadable and the
#: chrome cannot hold a 24 mm dwell target.
MIN_PANEL_MM = (60.0, 40.0)

#: How many panels one desk may hold. A desk is 1.2 x 0.7 m and a panel is at least
#: 60 x 40 mm, so the ceiling is legibility and attention, not arithmetic.
MAX_PANELS = 12


class PanelKind(StrEnum):
    """What a panel shows.

    `keyboard` and `cast` arrived with Stage 7, each with a package behind it — `core.input` and
    `core.cast` — rather than as a name waiting for one. Neither has a `ContentProvider` yet:
    `core.shell.providers.PENDING_KINDS` says what is missing for each, and until it is there a
    panel of either kind draws the controller's "this desk cannot draw a … panel" notice, which is
    the honest answer and not an empty rectangle. There is still no `terminal` or `browser`, for
    the reason these two were absent until Stage 7: a member with nothing behind it invites half
    an implementation.
    """

    note = "note"
    clock = "clock"
    timer = "timer"
    list = "list"
    image = "image"
    reference = "reference"
    status = "status"
    #: Text entry on the desk. Its geometry comes from `core.input.layout`, which sizes keys from
    #: the desk's own calibration accuracy, so a keyboard panel cannot be resized below what the
    #: surface can resolve — see `core.shell.providers`.
    keyboard = "keyboard"
    #: A window from the host computer, drawn as a hashed still the browser fetches once per
    #: change. Desktop editions only: `core.cast` is absent from the industrial artefact.
    cast = "cast"


class Panel(BaseModel):
    """One container on the desk. Content-agnostic: a clock and a note differ only by `kind`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: PanelId = Field(min_length=1)
    kind: PanelKind
    title: str = Field(min_length=1)
    bounds_mm: RectMM
    z: int
    visible: bool = True
    #: A pinned panel is never relocated by clutter. It is hidden with a reason instead —
    #: moving something the operator deliberately put somewhere is worse than not showing it.
    pinned: bool = False
    #: Where the operator would like it, if the desk allows. `None` means "anywhere".
    preferred_origin_mm: tuple[float, float] | None = None
    #: Scalars only, for the reason `SkillRequest` arguments are scalars: this round-trips
    #: through JSON, through a skill and through a saved setup, and a nested structure is how
    #: something that is not data ends up in one.
    config: Mapping[str, str | int | float | bool] = Field(default_factory=dict)

    @field_validator("config", mode="wrap")
    @classmethod
    def _freeze_config(
        cls,
        v: dict[str, str | int | float | bool],
        handler: ModelWrapValidatorHandler[dict[str, str | int | float | bool]],
    ) -> Mapping[str, str | int | float | bool]:
        validated = handler(v)
        return MappingProxyType(validated) if isinstance(validated, dict) else validated

    @field_serializer("config")
    def _serialize_config(
        self, v: Mapping[str, str | int | float | bool]
    ) -> dict[str, str | int | float | bool]:
        return dict(v)

    @model_validator(mode="after")
    def _at_least_legible(self) -> Panel:
        minimum_w, minimum_h = MIN_PANEL_MM
        if self.bounds_mm.w_mm < minimum_w or self.bounds_mm.h_mm < minimum_h:
            raise ValueError(
                f"panel {self.id!r} is {self.bounds_mm.w_mm:.0f} x {self.bounds_mm.h_mm:.0f} mm, "
                f"below the legible minimum of {minimum_w:.0f} x {minimum_h:.0f} mm"
            )
        return self

    @property
    def size_mm(self) -> tuple[float, float]:
        return (self.bounds_mm.w_mm, self.bounds_mm.h_mm)

    @property
    def origin_mm(self) -> tuple[float, float]:
        return (self.bounds_mm.x_mm, self.bounds_mm.y_mm)


class Workspace(BaseModel):
    """The panels one desk is holding, and which of them has focus."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    panels: tuple[Panel, ...] = ()
    focused: PanelId | None = None

    @model_validator(mode="after")
    def _coherent(self) -> Workspace:
        ids = [panel.id for panel in self.panels]
        if len(set(ids)) != len(ids):
            raise ValueError("panel ids must be unique within a workspace")
        zs = [panel.z for panel in self.panels]
        if len(set(zs)) != len(zs):
            raise ValueError("panel z-values must be unique: stacking order decides hit-testing")
        if self.focused is not None:
            focused = next((panel for panel in self.panels if panel.id == self.focused), None)
            if focused is None:
                raise ValueError(f"focused panel {self.focused!r} is not in this workspace")
            if not focused.visible:
                raise ValueError(f"focused panel {self.focused!r} is hidden")
        return self

    def panel(self, panel_id: PanelId) -> Panel | None:
        return next((panel for panel in self.panels if panel.id == panel_id), None)

    def visible_panels(self) -> tuple[Panel, ...]:
        """Visible panels, bottom first, so an iteration order *is* the stacking order."""
        return tuple(sorted((panel for panel in self.panels if panel.visible), key=lambda p: p.z))

    def top_panel(self) -> Panel | None:
        visible = self.visible_panels()
        return visible[-1] if visible else None

    def with_panels(self, panels: tuple[Panel, ...], *, focused: PanelId | None) -> Workspace:
        """A new workspace over these panels, **revalidated**.

        Constructed rather than `model_copy`-ed on purpose: `model_copy` skips validators, so a
        copy is exactly how a duplicate z or a focused hidden panel would get past the
        invariants that make hit-testing deterministic. Every mutation in `workspace.py` comes
        through here for that reason.
        """
        return Workspace(id=self.id, name=self.name, panels=panels, focused=focused)

    def with_panel(self, panel: Panel) -> Workspace:
        """The same workspace with `panel` added or replaced by id."""
        others = tuple(item for item in self.panels if item.id != panel.id)
        return self.with_panels((*others, panel), focused=self.focused)

    def without_panel(self, panel_id: PanelId) -> Workspace:
        remaining = tuple(item for item in self.panels if item.id != panel_id)
        focused = self.focused if self.focused != panel_id else None
        return self.with_panels(remaining, focused=focused)


class Setup(BaseModel):
    """A named layout: what to open and where the operator would prefer it.

    Deliberately not a snapshot of `bounds_mm`. Every panel here carries the size it was saved
    at and its `preferred_origin_mm`; where it actually lands is Desk Sense's answer at recall
    time, on the desk as it is then.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    panels: tuple[Panel, ...] = ()
    created_at_s: float

    @model_validator(mode="after")
    def _unique_panel_ids(self) -> Setup:
        ids = [panel.id for panel in self.panels]
        if len(set(ids)) != len(ids):
            raise ValueError("panel ids must be unique within a setup")
        return self


__all__ = [
    "MAX_PANELS",
    "MIN_PANEL_MM",
    "Panel",
    "PanelId",
    "PanelKind",
    "Setup",
    "Workspace",
]
