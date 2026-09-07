"""What goes *inside* a panel: elements in panel-local millimetres, and nothing else.

A provider is handed a `Panel` and a time, and returns `PanelContent`. That is the whole
surface. No provider opens a file, reaches a camera, touches the projector or holds a socket —
the two that need anything from outside are given a port for exactly that one thing
(`FileReader` for a reference, `StatusSource` for the desk's own state), and both ports return
data. `tests/test_stage6b_providers.py` reads the annotations of every built-in and asserts it,
because "providers return data" is the property that keeps the shell a layout manager rather
than a second way to read the host.

Three decisions worth stating:

- **Panel-local millimetres.** A provider that reports the time puts it at `(0, 0)` of its own
  panel; `translate_content` adds the panel's placed origin. A provider cannot know where the
  panel is — Desk Sense decides that at layout time, and it may move between renders — so a
  provider that worked in desk coordinates would draw yesterday's position with confidence.
  `content_area_mm` is where content belongs: below the chrome, so a title bar is never covered.

- **`now_s` is Unix epoch seconds, and no provider reads a clock.** A clock panel and a countdown
  are both about the time a person at the desk compares against their own watch, so the shell's
  monotonic clock is the wrong number here. It is passed in rather than read so that `render`
  stays pure and replayable, and it never times anything — latency is still `StageTimer`.

- **An unknown kind raises.** `UnknownPanelKind`, not an empty panel: a blank rectangle looks
  like a bug to the operator and hides one from us.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from core.shell.layout import CHROME_MM
from core.shell.models import Panel, PanelKind
from core.shell.paint import image_style, text_style
from core.surface.scene import RectMM, SceneElement

#: How often a panel showing seconds has to be redrawn. Declared rather than assumed: the
#: controller re-renders on this schedule instead of once per camera frame.
TICK_REFRESH_S = 1.0

#: Text height for one line of panel content, in millimetres. Legibility at arm's length on a
#: lit desk, the same floor `MIN_PANEL_MM` is derived from.
LINE_MM = 12.0

#: How many lines of a note or a list are drawn. Beyond this the panel is too small to hold
#: them, and a truncated last line says so rather than scrolling something nobody can scroll.
MAX_LINES = 12


class UnknownPanelKind(LookupError):
    """No provider is registered for this kind of panel."""


class PanelContent(BaseModel):
    """One render of one panel: elements in panel-local millimetres, and when to come back."""

    model_config = ConfigDict(frozen=True)

    elements: tuple[SceneElement, ...] = ()
    updated_at_s: float
    #: Seconds until this content is stale, or `None` for "only when the panel changes". A clock
    #: says 1.0; a note says `None`, because nothing but a mutation can change it.
    refresh_after_s: float | None = Field(default=None, gt=0.0)


@runtime_checkable
class ContentProvider(Protocol):
    """A panel's content, from its own configuration and the time. No resources."""

    @property
    def kind(self) -> PanelKind: ...

    def render(self, panel: Panel, now_s: float) -> PanelContent: ...


@runtime_checkable
class FileReader(Protocol):
    """Reading one file the gateway already handed this session a handle for.

    Satisfied structurally by `core.do.brokers.files.FileBroker`, so the shell reaches a file
    the one way anything reaches a file: through a per-session handle, never a path.
    """

    def read(self, session_id: str, handle_id: str) -> bytes: ...


class DeskStatus(BaseModel):
    """What a status panel is allowed to know about the desk. Data, not a service."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    calibration: str
    accuracy_mm: float | None = None
    safe_mode_reason: str | None = None


@runtime_checkable
class StatusSource(Protocol):
    """Whoever already knows the desk's state. The provider does not go and look."""

    def desk_status(self) -> DeskStatus: ...


def content_area_mm(panel: Panel) -> RectMM:
    """The panel-local rectangle content may use: everything below the chrome.

    Chrome height is `min(CHROME_MM, h/2)` in `layout`, matched here so a provider writing to
    the top of this rectangle cannot cover the title of even the smallest legal panel.
    """
    chrome = min(CHROME_MM, panel.bounds_mm.h_mm / 2.0)
    return RectMM(
        x_mm=0.0,
        y_mm=chrome,
        w_mm=panel.bounds_mm.w_mm,
        h_mm=max(panel.bounds_mm.h_mm - chrome, 1.0),
    )


def translate_content(content: PanelContent, bounds: RectMM) -> tuple[SceneElement, ...]:
    """Panel-local elements into desk millimetres, given where the panel actually landed.

    The one place the shell adds a placed origin to a provider's coordinates. Clipping is not
    done here — `layout._within` clips against the panel body it drew, so there is one clipper.
    """
    return tuple(
        element.model_copy(
            update={
                "bounds": RectMM(
                    x_mm=element.bounds.x_mm + bounds.x_mm,
                    y_mm=element.bounds.y_mm + bounds.y_mm,
                    w_mm=element.bounds.w_mm,
                    h_mm=element.bounds.h_mm,
                )
            }
        )
        for element in content.elements
    )


def _lines(panel: Panel, texts: tuple[str, ...], *, role: str) -> tuple[SceneElement, ...]:
    """One text element per line, top-aligned inside the content area, bounded by the panel."""
    area = content_area_mm(panel)
    room = max(int(area.h_mm // LINE_MM), 1)
    shown = texts[: min(room, MAX_LINES)]
    return tuple(
        SceneElement(
            id=f"line-{index}",
            kind="text",
            bounds=RectMM(
                x_mm=area.x_mm,
                y_mm=area.y_mm + index * LINE_MM,
                w_mm=area.w_mm,
                h_mm=LINE_MM,
            ),
            z=0,
            content=text,
            style=text_style(role),
        )
        for index, text in enumerate(shown)
    )


def _text(value: str | float | bool | None) -> str:
    return "" if value is None else str(value)


class ClockProvider:
    """The time of day, formatted from `now_s` and the panel's own UTC offset.

    `time.gmtime` rather than `localtime`: the offset is a scalar in the panel's config, so the
    same panel reads the same on every machine and the test does not depend on a `TZ`.
    """

    @property
    def kind(self) -> PanelKind:
        return PanelKind.clock

    def render(self, panel: Panel, now_s: float) -> PanelContent:
        offset = float(panel.config.get("utc_offset_s", 0.0) or 0.0)
        shown = time.strftime("%H:%M:%S", time.gmtime(now_s + offset))
        return PanelContent(
            elements=_lines(panel, (shown,), role="shell-clock"),
            updated_at_s=now_s,
            refresh_after_s=TICK_REFRESH_S,
        )


class TimerProvider:
    """A countdown from the panel's `started_at_s` and `duration_s`.

    Past zero it says so and keeps counting up, because "the timer finished four minutes ago" is
    what an operator who walked away needs, and a panel showing `00:00` cannot say it.
    """

    @property
    def kind(self) -> PanelKind:
        return PanelKind.timer

    def render(self, panel: Panel, now_s: float) -> PanelContent:
        started = float(panel.config.get("started_at_s", now_s) or 0.0)
        duration = float(panel.config.get("duration_s", 0.0) or 0.0)
        remaining = started + duration - now_s
        elapsed = abs(remaining)
        clock = f"{int(elapsed) // 60:02d}:{int(elapsed) % 60:02d}"
        text = clock if remaining >= 0.0 else f"{clock} over"
        return PanelContent(
            elements=_lines(panel, (text,), role="shell-timer"),
            updated_at_s=now_s,
            refresh_after_s=TICK_REFRESH_S,
        )


class NoteProvider:
    """Dictated text, held as a scalar in the panel's config. No keyboard until Stage 7."""

    @property
    def kind(self) -> PanelKind:
        return PanelKind.note

    def render(self, panel: Panel, now_s: float) -> PanelContent:
        body = _text(panel.config.get("text"))
        lines = tuple(body.splitlines()) if body else ()
        return PanelContent(
            elements=_lines(panel, lines, role="shell-note"),
            updated_at_s=now_s,
        )


class ListProvider:
    """A checklist of dictated items, newline-separated in one scalar, with a done count."""

    @property
    def kind(self) -> PanelKind:
        return PanelKind.list

    def render(self, panel: Panel, now_s: float) -> PanelContent:
        raw = _text(panel.config.get("items"))
        items = tuple(line.strip() for line in raw.splitlines() if line.strip())
        done = int(panel.config.get("done", 0) or 0)
        lines = tuple(
            f"{'x' if index < done else 'o'} {item}" for index, item in enumerate(items)
        )
        return PanelContent(
            elements=_lines(panel, lines, role="shell-list"),
            updated_at_s=now_s,
        )


class ImageProvider:
    """An image the browser already has bytes for, addressed by whatever the config names.

    The provider states the reference and nothing more: it does not fetch, decode or measure the
    image, so a panel that names something unfetchable is a caption in the renderer rather than
    a stall in the perception loop.
    """

    @property
    def kind(self) -> PanelKind:
        return PanelKind.image

    def render(self, panel: Panel, now_s: float) -> PanelContent:
        area = content_area_mm(panel)
        source = _text(panel.config.get("source"))
        element = SceneElement(
            id="image",
            kind="image",
            bounds=area,
            z=0,
            content=source or None,
            # The source is *not* copied into the style: a panel's config is operator text and a
            # custom property is a place it would reach the browser as a declaration. It travels as
            # the element's `content`, which the renderer draws as text and nothing else.
            style=image_style("shell-image"),
        )
        return PanelContent(elements=(element,), updated_at_s=now_s)


class ReferenceProvider:
    """A document the operator opened through the gateway, drawn as its own reference.

    Constructed per session because a handle is per session, and given a `FileReader` rather than
    a root or a path: this provider cannot name a file the gateway did not already hand this
    session. The bytes are read to learn whether the reference still resolves and to address it —
    a digest, not the bytes, reaches the scene, because an 8 MB data URI in a diff would blow
    both the transport budget and the point of a diff.
    """

    def __init__(self, reader: FileReader, *, session_id: str) -> None:
        self._reader = reader
        self._session_id = session_id

    @property
    def kind(self) -> PanelKind:
        return PanelKind.reference

    def render(self, panel: Panel, now_s: float) -> PanelContent:
        area = content_area_mm(panel)
        handle = _text(panel.config.get("handle"))
        if not handle:
            return PanelContent(
                elements=_lines(panel, ("No document is open here.",), role="shell-reference"),
                updated_at_s=now_s,
            )
        try:
            raw = self._reader.read(self._session_id, handle)
        except (LookupError, OSError, ValueError) as error:
            # Named rather than swallowed: "the desk cannot reach that any more" is what an
            # operator needs, and an empty panel would read as a document with nothing in it.
            return PanelContent(
                elements=_lines(panel, (f"Cannot read that: {error}",), role="shell-reference"),
                updated_at_s=now_s,
            )
        digest = hashlib.sha256(raw).hexdigest()
        element = SceneElement(
            id="reference",
            kind="image",
            bounds=area,
            z=0,
            content=panel.title,
            style=image_style("shell-reference")
            | {"--shell-content-hash": digest, "--shell-size-bytes": str(len(raw))},
        )
        return PanelContent(elements=(element,), updated_at_s=now_s)


class StatusProvider:
    """Calibration, accuracy and safe mode, in that order, from a source that already knows.

    Safe mode is first when there is one: an operator looking at a read-only desk is asking why,
    and a line about calibration accuracy above it answers a question nobody asked.
    """

    def __init__(self, source: StatusSource) -> None:
        self._source = source

    @property
    def kind(self) -> PanelKind:
        return PanelKind.status

    def render(self, panel: Panel, now_s: float) -> PanelContent:
        status = self._source.desk_status()
        lines: list[str] = []
        if status.safe_mode_reason is not None:
            lines.append(f"Read-only: {status.safe_mode_reason}")
        lines.append(f"Calibration: {status.calibration}")
        lines.append(
            "Accuracy: unmeasured"
            if status.accuracy_mm is None
            else f"Accuracy: {status.accuracy_mm:.1f} mm"
        )
        return PanelContent(
            elements=_lines(panel, tuple(lines), role="shell-status-line"),
            updated_at_s=now_s,
        )


class ProviderRegistry:
    """One provider per kind. A second registration for a kind replaces the first."""

    def __init__(self, providers: tuple[ContentProvider, ...] = ()) -> None:
        self._providers: dict[PanelKind, ContentProvider] = {}
        for provider in providers:
            self.register(provider)

    def register(self, provider: ContentProvider) -> None:
        self._providers[provider.kind] = provider

    def for_kind(self, kind: PanelKind) -> ContentProvider:
        provider = self._providers.get(kind)
        if provider is None:
            raise UnknownPanelKind(
                f"No provider is registered for a {kind} panel, so nothing can be drawn in one"
            )
        return provider

    def kinds(self) -> frozenset[PanelKind]:
        return frozenset(self._providers)

    def render(self, panel: Panel, now_s: float) -> PanelContent:
        return self.for_kind(panel.kind).render(panel, now_s)


def default_providers(
    *, status: StatusSource | None = None, reference: ReferenceProvider | None = None
) -> ProviderRegistry:
    """Every provider a desk can build without a session or a desk-state source.

    `status` and `reference` are optional because one needs the running desk and the other needs
    a session's file handles. Left out, their kinds raise `UnknownPanelKind` rather than drawing
    an empty panel — a shell that has not been given a status source cannot report status, and
    saying so is the honest answer.
    """
    built: list[ContentProvider] = [
        ClockProvider(),
        TimerProvider(),
        NoteProvider(),
        ListProvider(),
        ImageProvider(),
    ]
    if status is not None:
        built.append(StatusProvider(status))
    if reference is not None:
        built.append(reference)
    return ProviderRegistry(tuple(built))


#: Which kinds `default_providers` covers with no arguments. A `Mapping` rather than a set so a
#: reader can see *why* the other two are absent.
NEEDS_MORE_THAN_CONFIG: Mapping[PanelKind, str] = {
    PanelKind.status: "needs a StatusSource: the desk's own state",
    PanelKind.reference: "needs a FileReader and a session: a handle is per session",
}

#: The kinds no provider exists for at all, and what is missing. Distinct from
#: `NEEDS_MORE_THAN_CONFIG`, which names providers that exist and want an argument: a panel of a
#: kind in *this* mapping cannot be drawn on any desk, so `ShellController._render_one` draws its
#: "this desk cannot draw a … panel" notice. Named here for the reason `core.verify.registry` names
#: its own — a kind nobody can see is pending reads exactly like a kind somebody forgot.
PENDING_KINDS: Mapping[PanelKind, str] = {
    PanelKind.keyboard: (
        "core.input renders its own keys and its own dwell feedback; what does not exist yet is "
        "the binding that gives a panel the live KeyboardModel and the desk's calibration accuracy"
    ),
    PanelKind.cast: (
        "core.cast draws its own panes, in its own `cast-` element namespace and on its own grab "
        "schedule; a panel would be a second owner of the same rectangle, so what is missing is a "
        "decision about which of the two holds a cast window, not a provider"
    ),
}


__all__ = [
    "LINE_MM",
    "MAX_LINES",
    "NEEDS_MORE_THAN_CONFIG",
    "PENDING_KINDS",
    "TICK_REFRESH_S",
    "ClockProvider",
    "ContentProvider",
    "DeskStatus",
    "FileReader",
    "ImageProvider",
    "ListProvider",
    "NoteProvider",
    "PanelContent",
    "ProviderRegistry",
    "ReferenceProvider",
    "StatusProvider",
    "StatusSource",
    "TimerProvider",
    "UnknownPanelKind",
    "content_area_mm",
    "default_providers",
    "translate_content",
]
