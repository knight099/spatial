"""Stage 6B Task 6: content providers, which return data and reach nothing.

The load-bearing test here is `test_provider_signatures_reach_no_resource`: it reads the
annotations of every built-in provider and refuses a `Path`, an ndarray, a broker, a store or a
socket. Everything else in this module is about the two properties a panel's content has to
have — it is positioned relative to its own panel, and it is the same content twice for the same
inputs — because both are what let the shell render on mutation rather than per frame.
"""

from __future__ import annotations

import inspect
import typing
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.desk_sense.models import (
    CalibrationAccuracy,
    DeskSenseState,
    Occupancy,
    ScaleSource,
    SurfaceRegion,
)
from core.do.brokers.files import UnknownHandle
from core.shell.layout import CHROME_MM, SHELL_ID_PREFIX, layout
from core.shell.models import Panel, PanelKind, Workspace
from core.shell.providers import (
    LINE_MM,
    NEEDS_MORE_THAN_CONFIG,
    PENDING_KINDS,
    TICK_REFRESH_S,
    ClockProvider,
    ContentProvider,
    DeskStatus,
    ImageProvider,
    ListProvider,
    NoteProvider,
    PanelContent,
    ProviderRegistry,
    ReferenceProvider,
    StatusProvider,
    StatusSource,
    TimerProvider,
    UnknownPanelKind,
    content_area_mm,
    default_providers,
    translate_content,
)
from core.shell.workspace import WorkspaceManager
from core.surface.scene import RectMM, SceneElement

#: 2026-09-04T09:00:00Z, as Unix epoch seconds. A fixed instant so every clock assertion is an
#: equality rather than a range, and so nothing here reads the machine's clock.
NOW = 1772614800.0

#: The panel every test starts from: 160 x 110 mm, the shell's own default size.
DEFAULT_BOUNDS = RectMM(x_mm=100.0, y_mm=80.0, w_mm=160.0, h_mm=110.0)


class Desk:
    """A `StatusSource` that already knows, which is the whole point of the port."""

    def __init__(self, status: DeskStatus) -> None:
        self.status = status
        self.reads = 0

    def desk_status(self) -> DeskStatus:
        self.reads += 1
        return self.status


class Files:
    """A `FileReader` over bytes in memory. Structurally what `FileBroker` is."""

    def __init__(self, contents: dict[tuple[str, str], bytes]) -> None:
        self._contents = contents
        self.reads: list[tuple[str, str]] = []

    def read(self, session_id: str, handle_id: str) -> bytes:
        self.reads.append((session_id, handle_id))
        try:
            return self._contents[(session_id, handle_id)]
        except KeyError as error:
            raise UnknownHandle(handle_id) from error


def panel(
    kind: PanelKind = PanelKind.note,
    *,
    title: str = "Notes",
    bounds: RectMM = DEFAULT_BOUNDS,
    config: dict[str, str | int | float | bool] | None = None,
) -> Panel:
    return Panel(id="p1", kind=kind, title=title, bounds_mm=bounds, z=1, config=config or {})


def clear_desk() -> DeskSenseState:
    """A 1.2 x 0.7 m desk in 0.1 m cells, all free — the geometry `place`'s own suite uses."""
    regions = tuple(
        SurfaceRegion(
            id=f"r{col}-{row}",
            bounds_m=(col * 0.1, row * 0.1, 0.1, 0.1),
            occupancy=Occupancy.free,
            legibility=1.0,
        )
        for col in range(12)
        for row in range(7)
    )
    return DeskSenseState(
        desk_id="desk",
        calibration_id="cal",
        accuracy=CalibrationAccuracy(rms_mm=0.4, p95_mm=0.8, inlier_count=40, sample_count=42),
        scale_source=ScaleSource.charuco,
        regions=regions,
    )


def every_provider() -> tuple[ContentProvider, ...]:
    return (
        ClockProvider(),
        TimerProvider(),
        NoteProvider(),
        ListProvider(),
        ImageProvider(),
        StatusProvider(Desk(DeskStatus(calibration="good"))),
        ReferenceProvider(Files({}), session_id="s1"),
    )


# --- The property that keeps a provider a provider. ----------------------------

#: Anything a provider must not be able to name. A path is the whole point; the rest are the
#: shapes a "just this once" resource would arrive as.
FORBIDDEN_ANNOTATIONS = (
    "Path",
    "ndarray",
    "NDArray",
    "FileBroker",
    "ProcessBroker",
    "SurfaceBroker",
    "DoGateway",
    "SceneStore",
    "SurfaceHub",
    "DeskSenseService",
    "Camera",
    "Projector",
    "Session",
    "Socket",
)


def test_provider_signatures_reach_no_resource() -> None:
    """Read the annotations, not the docstring: a provider takes data and a port, or nothing."""
    checked = 0
    for provider in every_provider():
        for method in (type(provider).__init__, type(provider).render):
            for name, annotation in typing.get_type_hints(method).items():
                rendered = str(annotation)
                for forbidden in FORBIDDEN_ANNOTATIONS:
                    assert forbidden not in rendered, f"{type(provider).__name__}.{name}"
                checked += 1
    # Both sides: an annotation-walk that found nothing to walk would pass the loop above.
    assert checked >= 14, checked


def test_the_two_ports_a_provider_may_be_given_return_data() -> None:
    """`FileReader` and `StatusSource` are the only ways out, and both hand back values."""
    reader_hints = typing.get_type_hints(Files.read)
    assert reader_hints["return"] is bytes
    assert reader_hints["session_id"] is str and reader_hints["handle_id"] is str
    status_hints = typing.get_type_hints(Desk.desk_status)
    assert status_hints["return"] is DeskStatus
    # Frozen and closed, so a provider cannot hand a renderer a mutable view of the desk, and a
    # caller cannot smuggle a service in beside the three fields.
    with pytest.raises(ValidationError):
        # Asserting the runtime guard: a frozen model refuses assignment.
        DeskStatus(calibration="good").calibration = "bad"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        DeskStatus(calibration="good", service=Desk(DeskStatus(calibration="good")))  # type: ignore[call-arg]


def test_reference_provider_cannot_be_given_a_path() -> None:
    """A signature test, because a root would be a second way to name a file."""
    parameters = inspect.signature(ReferenceProvider.__init__).parameters
    assert list(parameters) == ["self", "reader", "session_id"]
    hints = typing.get_type_hints(ReferenceProvider.__init__)
    assert hints["session_id"] is str
    assert "FileReader" in str(hints["reader"])
    with pytest.raises(TypeError):
        # Asserting the runtime guard: there is no parameter a root could arrive through, so a
        # caller who wanted to hand this provider a directory has nowhere to put it.
        ReferenceProvider(Files({}), session_id="s1", root=Path("/etc"))  # type: ignore[call-arg]


# --- Panel-local coordinates. --------------------------------------------------


def test_provider_elements_are_panel_local() -> None:
    """A provider's `(0, 0)` is its own panel's corner, and only translation makes it a desk."""
    subject = panel(bounds=RectMM(x_mm=300.0, y_mm=200.0, w_mm=160.0, h_mm=110.0))
    content = NoteProvider().render(
        subject.model_copy(update={"config": {"text": "torque 38 Nm"}}), NOW
    )

    assert len(content.elements) == 1
    local = content.elements[0].bounds
    # Local: the x is zero and the y is the chrome height, never the desk position.
    assert local.x_mm == 0.0
    assert local.y_mm == CHROME_MM
    translated = translate_content(content, subject.bounds_mm)
    assert translated[0].bounds.x_mm == 300.0
    assert translated[0].bounds.y_mm == 200.0 + CHROME_MM
    assert translated[0].bounds.w_mm == local.w_mm
    assert translated[0].content == "torque 38 Nm"


def test_content_starts_below_the_chrome_so_a_title_is_never_covered() -> None:
    small = panel(bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=60.0, h_mm=40.0))
    area = content_area_mm(small)
    # The smallest legal panel: chrome is half its height, so content starts at 20 mm, not 24.
    assert area.y_mm == 20.0
    assert area.h_mm == 20.0
    tall = panel()
    assert content_area_mm(tall).y_mm == CHROME_MM
    assert content_area_mm(tall).h_mm == 110.0 - CHROME_MM


def test_provider_content_is_clipped_to_the_panel() -> None:
    """A provider that asks for more room than the panel has gets a shorter element, not more."""
    manager = WorkspaceManager(Workspace(id="w1", name="Desk"))
    _, panel_id = manager.open(PanelKind.note, "Notes", preferred_origin_mm=(300.0, 200.0))
    overshoot = SceneElement(
        id="wide",
        kind="text",
        bounds=RectMM(x_mm=300.0, y_mm=200.0, w_mm=900.0, h_mm=900.0),
        z=0,
        content="a very long dictated note",
    )
    outside = SceneElement(
        id="elsewhere",
        kind="text",
        bounds=RectMM(x_mm=900.0, y_mm=600.0, w_mm=50.0, h_mm=20.0),
        z=0,
        content="not in this panel",
    )

    scene, placements = layout(
        manager.workspace, clear_desk(), content={panel_id: (overshoot, outside)}
    )

    body = next(item for item in scene.elements if item.id == f"{SHELL_ID_PREFIX}panel-{panel_id}")
    kept = [item for item in scene.elements if "content-" in item.id]
    assert [item.id for item in kept] == [f"{SHELL_ID_PREFIX}content-{panel_id}-wide"]
    assert kept[0].bounds.w_mm == body.bounds.w_mm
    assert kept[0].bounds.h_mm == body.bounds.h_mm
    right = kept[0].bounds.x_mm + kept[0].bounds.w_mm
    bottom = kept[0].bounds.y_mm + kept[0].bounds.h_mm
    assert right == body.bounds.x_mm + body.bounds.w_mm
    assert bottom == body.bounds.y_mm + body.bounds.h_mm
    assert placements[0].bounds_mm == body.bounds


def test_a_full_panel_of_lines_stays_inside_the_content_area() -> None:
    """The one that would fail if `_lines` counted rows against the whole panel."""
    subject = panel(
        bounds=RectMM(x_mm=0.0, y_mm=0.0, w_mm=160.0, h_mm=110.0),
        config={"text": "\n".join(f"line {index}" for index in range(40))},
    )

    content = NoteProvider().render(subject, NOW)

    area = content_area_mm(subject)
    assert len(content.elements) == int(area.h_mm // LINE_MM)
    assert 1 < len(content.elements) < 40
    last = content.elements[-1].bounds
    assert last.y_mm + last.h_mm <= area.y_mm + area.h_mm


# --- Each built-in. ------------------------------------------------------------


def test_clock_and_timer_declare_a_refresh_interval() -> None:
    """So the controller re-renders on a schedule instead of once per camera frame."""
    assert ClockProvider().render(panel(PanelKind.clock), NOW).refresh_after_s == TICK_REFRESH_S
    assert TimerProvider().render(panel(PanelKind.timer), NOW).refresh_after_s == TICK_REFRESH_S
    assert 0.0 < TICK_REFRESH_S <= 1.0
    # And the ones that only change on a mutation say so, rather than asking to be redrawn.
    for provider in (NoteProvider(), ListProvider(), ImageProvider()):
        rendered = provider.render(panel(provider.kind), NOW)
        assert rendered.refresh_after_s is None
        assert rendered.updated_at_s == NOW


def test_the_clock_formats_the_time_it_was_given_in_the_panels_own_offset() -> None:
    utc = ClockProvider().render(panel(PanelKind.clock), NOW)
    assert utc.elements[0].content == "09:00:00"
    plus_two = ClockProvider().render(
        panel(PanelKind.clock, config={"utc_offset_s": 7200}), NOW
    )
    assert plus_two.elements[0].content == "11:00:00"


def test_the_timer_counts_down_and_then_says_it_is_over() -> None:
    """A finished timer that showed `00:00` could not tell an operator who walked away."""
    running = panel(PanelKind.timer, config={"started_at_s": NOW, "duration_s": 90.0})

    assert TimerProvider().render(running, NOW).elements[0].content == "01:30"
    assert TimerProvider().render(running, NOW + 60.0).elements[0].content == "00:30"
    assert TimerProvider().render(running, NOW + 90.0).elements[0].content == "00:00"
    assert TimerProvider().render(running, NOW + 154.0).elements[0].content == "01:04 over"


def test_the_list_marks_the_items_that_are_done() -> None:
    subject = panel(PanelKind.list, config={"items": "bolt\nseal\ncover", "done": 2})

    content = ListProvider().render(subject, NOW)

    assert [element.content for element in content.elements] == ["x bolt", "x seal", "o cover"]


def test_note_provider_accepts_only_scalar_config() -> None:
    """The refusal is the model's, and it is what keeps config round-trippable through a skill."""
    assert NoteProvider().render(panel(config={"text": "38 Nm"}), NOW).elements[0].content == "38 Nm"
    with pytest.raises(ValidationError):
        panel(config={"text": ["a", "list"]})  # type: ignore[dict-item]
    with pytest.raises(ValidationError):
        panel(config={"text": {"nested": "mapping"}})  # type: ignore[dict-item]
    # An absent note is an empty panel body, not an element with `None` in it.
    assert NoteProvider().render(panel(), NOW).elements == ()


def test_status_provider_reports_safe_mode() -> None:
    """An operator looking at a read-only desk is asking why, so it goes first."""
    source = Desk(
        DeskStatus(
            calibration="stale",
            accuracy_mm=1.4,
            safe_mode_reason="licence 'lic-1' expired at 100.0",
        )
    )

    content = StatusProvider(source).render(panel(PanelKind.status), NOW)

    lines = [element.content for element in content.elements]
    assert lines == [
        "Read-only: licence 'lic-1' expired at 100.0",
        "Calibration: stale",
        "Accuracy: 1.4 mm",
    ]
    assert source.reads == 1
    # The paired positive: a healthy desk says nothing about safe mode, and an unmeasured
    # accuracy is reported as unmeasured rather than as 0.0 mm.
    healthy = StatusProvider(Desk(DeskStatus(calibration="good"))).render(
        panel(PanelKind.status), NOW
    )
    assert [element.content for element in healthy.elements] == [
        "Calibration: good",
        "Accuracy: unmeasured",
    ]


def test_the_reference_provider_names_the_bytes_it_read_and_never_carries_them() -> None:
    files = Files({("s1", "h1"): b"a scanned drawing"})

    content = ReferenceProvider(files, session_id="s1").render(
        panel(PanelKind.reference, title="Drawing", config={"handle": "h1"}), NOW
    )

    assert files.reads == [("s1", "h1")]
    element = content.elements[0]
    assert element.kind == "image"
    # Both travel as CSS custom properties, because the wire speaks CSS: a key that is not a
    # CSS property is dropped by `Renderer.tsx` without a word. See `core/shell/paint.py`.
    assert element.style["--shell-size-bytes"] == "17"
    digest = element.style["--shell-content-hash"]
    assert isinstance(digest, str) and len(digest) == 64
    # The bytes themselves are nowhere in the element: a diff carries a digest, not a document.
    rendered = element.model_dump_json()
    assert "scanned drawing" not in rendered
    assert element.content == "Drawing"


def test_an_unreachable_reference_says_so_rather_than_drawing_an_empty_panel() -> None:
    provider = ReferenceProvider(Files({}), session_id="s1")

    gone = provider.render(panel(PanelKind.reference, config={"handle": "h9"}), NOW)
    unset = provider.render(panel(PanelKind.reference), NOW)

    assert len(gone.elements) == 1
    assert gone.elements[0].content is not None
    assert gone.elements[0].content.startswith("Cannot read that:")
    assert unset.elements[0].content == "No document is open here."


# --- The registry. -------------------------------------------------------------


def test_unknown_kind_raises_rather_than_rendering_blank() -> None:
    """A blank panel looks like a bug to the operator and hides one from us."""
    registry = ProviderRegistry((NoteProvider(),))

    assert registry.render(panel(), NOW).elements == ()
    with pytest.raises(UnknownPanelKind, match="clock"):
        registry.render(panel(PanelKind.clock), NOW)
    with pytest.raises(UnknownPanelKind):
        registry.for_kind(PanelKind.status)


def test_the_default_registry_covers_every_kind_that_needs_nothing_but_config() -> None:
    registry = default_providers()

    covered = frozenset(PanelKind) - frozenset(NEEDS_MORE_THAN_CONFIG) - frozenset(PENDING_KINDS)
    assert registry.kinds() == covered
    assert len(registry.kinds()) == 5
    for kind in NEEDS_MORE_THAN_CONFIG:
        with pytest.raises(UnknownPanelKind):
            registry.for_kind(kind)
    # The two mappings are about different things and must not blur into each other: one names a
    # provider that wants an argument, the other names a kind with no provider anywhere.
    assert frozenset(NEEDS_MORE_THAN_CONFIG).isdisjoint(PENDING_KINDS)
    assert frozenset(PENDING_KINDS) == {PanelKind.keyboard, PanelKind.cast}

    # Given both arguments, every kind a provider exists for has somewhere to come from — and the
    # Stage 7 kinds still do not, which is why they are pinned by name above rather than counted.
    whole = default_providers(
        status=Desk(DeskStatus(calibration="good")),
        reference=ReferenceProvider(Files({}), session_id="s1"),
    )
    assert whole.kinds() == frozenset(PanelKind) - frozenset(PENDING_KINDS)
    assert len(whole.kinds()) == 7
    for pending in PENDING_KINDS:
        with pytest.raises(UnknownPanelKind):
            whole.for_kind(pending)
        # And the reason is stated, so a kind nobody can draw cannot sit here silently.
        assert PENDING_KINDS[pending].strip() == PENDING_KINDS[pending]
        assert len(PENDING_KINDS[pending]) > 20


def test_a_later_registration_replaces_the_earlier_one_for_that_kind() -> None:
    class Loud:
        @property
        def kind(self) -> PanelKind:
            return PanelKind.note

        def render(self, subject: Panel, now_s: float) -> PanelContent:
            return PanelContent(elements=(), updated_at_s=now_s, refresh_after_s=2.0)

    registry = ProviderRegistry((NoteProvider(),))
    assert registry.render(panel(), NOW).refresh_after_s is None
    registry.register(Loud())
    assert registry.render(panel(), NOW).refresh_after_s == 2.0
    assert len(registry.kinds()) == 1


def test_every_builtin_satisfies_the_protocol_structurally() -> None:
    for provider in every_provider():
        assert isinstance(provider, ContentProvider)
        assert isinstance(provider.kind, PanelKind)
    kinds = {type(provider).__name__: provider.kind for provider in every_provider()}
    # One provider per kind, over every kind a provider exists for. Stated as the whole enum minus
    # the pending two rather than as a bare 7, so a kind added with no provider fails here.
    assert set(kinds.values()) == frozenset(PanelKind) - frozenset(PENDING_KINDS)
    assert len(set(kinds.values())) == 7
    assert len(PanelKind) == 9
    assert isinstance(Desk(DeskStatus(calibration="good")), StatusSource)


# --- Purity. -------------------------------------------------------------------


def test_provider_render_is_pure() -> None:
    """Same panel, same `now_s`, same content — twenty times, for every built-in."""
    subjects = {
        PanelKind.clock: panel(PanelKind.clock, config={"utc_offset_s": 3600}),
        PanelKind.timer: panel(PanelKind.timer, config={"started_at_s": NOW, "duration_s": 12.0}),
        PanelKind.note: panel(config={"text": "one\ntwo"}),
        PanelKind.list: panel(PanelKind.list, config={"items": "a\nb", "done": 1}),
        PanelKind.image: panel(PanelKind.image, config={"source": "sha256:abc"}),
        PanelKind.status: panel(PanelKind.status),
        PanelKind.reference: panel(PanelKind.reference, config={"handle": "h1"}),
    }
    registry = default_providers(
        status=Desk(DeskStatus(calibration="good", accuracy_mm=0.8)),
        reference=ReferenceProvider(Files({("s1", "h1"): b"bytes"}), session_id="s1"),
    )

    for kind, subject in subjects.items():
        first = registry.render(subject, NOW)
        for _ in range(20):
            assert registry.render(subject, NOW) == first, kind
        # And it is not pure by returning nothing: every one of them drew something.
        assert len(first.elements) >= 1, kind


def test_no_provider_reads_a_clock_of_its_own() -> None:
    """`now_s` is passed in so that a replay renders what the desk rendered."""
    source = (Path(__file__).resolve().parent.parent / "core" / "shell" / "providers.py").read_text()
    for forbidden in ("time.time(", "time.monotonic", "datetime.now", "utcnow"):
        assert forbidden not in source, forbidden
    # The paired positive: it does format a time, from the argument it was handed.
    assert "time.gmtime(now_s" in source
