"""The station's one display, as a target a click can name.

One display, and the plan says why: windows, applications and browsers are not in
this phase, so a target host that could return a window would be an authority
nobody asked for.
"""

from __future__ import annotations

import ast
from pathlib import Path

from core.computer.displays import (
    NO_DISPLAY,
    PRIMARY_DISPLAY_ID,
    ConfiguredDisplays,
    DisplayTargetHost,
)
from core.computer.models import DisplayInfo
from core.computer.pointer import OUTSIDE_TARGET, TargetHost, path_within


class _Source:
    def __init__(self, displays: tuple[DisplayInfo, ...]) -> None:
        self._displays = displays

    def displays(self) -> tuple[DisplayInfo, ...]:
        return self._displays


def _display(width: int = 1920, height: int = 1080) -> DisplayInfo:
    # DisplayInfo requires handle, width_px, height_px, and scale
    return DisplayInfo(
        handle=PRIMARY_DISPLAY_ID, width_px=width, height_px=height, scale=1.0
    )


def test_a_configured_display_becomes_exactly_one_target() -> None:
    host = DisplayTargetHost(_Source((_display(),)))
    targets = host.targets()
    assert len(targets) == 1
    target = targets[0]
    assert target.id == PRIMARY_DISPLAY_ID
    assert target.kind == "display"
    assert target.width_px == 1920
    assert target.height_px == 1080


def test_a_station_with_no_display_has_no_target_and_a_reason() -> None:
    host = DisplayTargetHost(_Source(()))
    assert host.targets() == ()
    assert host.unavailable == NO_DISPLAY


def test_a_station_with_a_display_has_no_reason() -> None:
    host = DisplayTargetHost(_Source((_display(),)))
    assert host.unavailable is None


def test_only_the_first_display_is_offered_in_this_phase() -> None:
    # A second monitor is a coordinate space this phase cannot map, so it is
    # dropped and counted rather than offered and mis-clicked.
    host = DisplayTargetHost(_Source((_display(), _display(2560, 1440))))
    assert len(host.targets()) == 1
    assert host.targets()[0].width_px == 1920
    assert host.dropped == 1


def test_dropped_is_zero_when_no_displays_are_dropped() -> None:
    """NB7: pin dropped baseline for one-display and no-display paths."""
    # One display - nothing dropped
    host_one = DisplayTargetHost(_Source((_display(),)))
    assert host_one.dropped == 0
    # No display - nothing dropped
    host_none = DisplayTargetHost(_Source(()))
    assert host_none.dropped == 0


def test_a_display_with_a_nonsense_size_is_not_a_target() -> None:
    # DisplayInfo validates on construction, so we verify that ConfiguredDisplays
    # refuses to create one in the first place rather than filtering afterwards.
    assert ConfiguredDisplays(0, 1080).displays() == ()
    assert ConfiguredDisplays(-100, 1080).displays() == ()
    assert ConfiguredDisplays(1920, 0).displays() == ()
    assert ConfiguredDisplays(1920, -100).displays() == ()


def test_unset_dimensions_produce_no_display_rather_than_a_zero_sized_one() -> None:
    assert ConfiguredDisplays(None, None).displays() == ()
    assert ConfiguredDisplays(1920, None).displays() == ()
    assert ConfiguredDisplays(None, 1080).displays() == ()
    assert ConfiguredDisplays(0, 1080).displays() == ()
    both = ConfiguredDisplays(1920, 1080).displays()
    assert len(both) == 1
    assert both[0].width_px == 1920


def test_the_existing_geometry_check_is_what_validates_a_point() -> None:
    # Not a second bounds check: `path_within` already answers this, and two
    # answers that agree with each other can both be wrong about the same desk.
    target = DisplayTargetHost(_Source((_display(),))).targets()[0]
    assert path_within(((0, 0),), target) is None
    assert path_within(((1919, 1079),), target) is None
    assert path_within(((1920, 0),), target) == OUTSIDE_TARGET
    assert path_within(((-1, 0),), target) == OUTSIDE_TARGET


def test_display_target_host_conforms_to_target_host_protocol() -> None:
    """NB3: mypy checks conformance when the annotation uses the Protocol."""
    host: TargetHost = DisplayTargetHost(_Source((_display(),)))
    assert len(host.targets()) == 1


def test_the_module_offers_no_window_and_no_application_target() -> None:
    source = Path("core/computer/displays.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    text = ast.unparse(tree)
    for absent in ("window", "Window", "app_name", "browser", "AccessibilityTree"):
        assert absent not in text


def test_runtime_builds_display_host_and_records_check_even_when_computer_use_is_off() -> None:
    """B1 test 1: display host built and commissioning check recorded with computer use off."""
    from unittest.mock import MagicMock, patch

    from apps.spatial_server.computer_runtime import ComputerRuntime
    from core.computer.commissioning import CommissioningCheck

    runtime = ComputerRuntime()
    mock_context = MagicMock()

    with patch("apps.spatial_server.computer_runtime.settings") as mock_settings:
        mock_settings.computer_use_enabled = False
        mock_settings.computer_display_width_px = 1920
        mock_settings.computer_display_height_px = 1080
        runtime.ensure(mock_context)

    assert runtime.display_host is not None
    assert runtime.display_host.targets() != ()
    assert runtime.commissioning is not None
    assert runtime.commissioning.recorded_at(CommissioningCheck.display_configured) is not None
    assert len(runtime.commissioning.missing) == 6


def test_display_host_built_even_when_runtime_already_built() -> None:
    """B1 test 2: pins placement before the early return by setting built=True first."""
    from unittest.mock import MagicMock, patch

    from apps.spatial_server.computer_runtime import ComputerRuntime
    from core.computer.commissioning import CommissioningCheck

    runtime = ComputerRuntime()
    runtime.built = True  # Set before the call
    mock_context = MagicMock()

    with patch("apps.spatial_server.computer_runtime.settings") as mock_settings:
        mock_settings.computer_use_enabled = False
        mock_settings.computer_display_width_px = 1920
        mock_settings.computer_display_height_px = 1080
        runtime.ensure(mock_context)

    # Display host still built and check still recorded despite built=True
    assert runtime.display_host is not None
    assert runtime.display_host.targets() != ()
    assert runtime.commissioning is not None
    assert runtime.commissioning.recorded_at(CommissioningCheck.display_configured) is not None
    assert len(runtime.commissioning.missing) == 6


def test_display_host_built_but_no_check_recorded_when_no_display_configured() -> None:
    """B1 test 3: host exists but check not recorded when dimensions are None."""
    from unittest.mock import MagicMock, patch

    from apps.spatial_server.computer_runtime import ComputerRuntime
    from core.computer.commissioning import CommissioningCheck

    runtime = ComputerRuntime()
    mock_context = MagicMock()

    with patch("apps.spatial_server.computer_runtime.settings") as mock_settings:
        mock_settings.computer_use_enabled = False
        mock_settings.computer_display_width_px = None
        mock_settings.computer_display_height_px = None
        runtime.ensure(mock_context)

    assert runtime.display_host is not None
    assert runtime.display_host.targets() == ()
    assert runtime.commissioning is not None
    assert runtime.commissioning.recorded_at(CommissioningCheck.display_configured) is None
    assert len(runtime.commissioning.missing) == 7


def test_computer_state_route_publishes_display_payload() -> None:
    """B1 test 4: route serves display info when configured, NO_DISPLAY when not."""
    from unittest.mock import MagicMock, patch

    from apps.spatial_server.routes.computer import computer_state
    from core.computer.displays import NO_DISPLAY

    mock_session = MagicMock()
    mock_session.principal.role.value = "operator"

    # Test with display configured
    with (
        patch("apps.spatial_server.routes.computer.get_context") as mock_get_context,
        patch("apps.spatial_server.routes.computer.screen_view", return_value=None),
        patch("apps.spatial_server.routes.computer.settings") as mock_route_settings,
        patch("apps.spatial_server.computer_runtime.settings") as mock_runtime_settings,
    ):
        # Route settings
        mock_route_settings.computer_use_enabled = False
        mock_route_settings.computer_screen_interval_s = 1.0
        # Runtime settings (needed for display host construction)
        mock_runtime_settings.computer_use_enabled = False
        mock_runtime_settings.computer_display_width_px = 1920
        mock_runtime_settings.computer_display_height_px = 1080

        from apps.spatial_server.computer_runtime import ComputerRuntime

        runtime = ComputerRuntime()
        mock_context = MagicMock()
        mock_context.computer = runtime
        runtime.ensure(mock_context)

        mock_get_context.return_value = mock_context

        import asyncio

        result = asyncio.run(computer_state(mock_context, mock_session))

        assert result["display"] == {
            "id": PRIMARY_DISPLAY_ID,
            "width_px": 1920,
            "height_px": 1080,
        }
        assert result["display_unavailable"] is None

    # Test without display configured
    with (
        patch("apps.spatial_server.routes.computer.get_context") as mock_get_context,
        patch("apps.spatial_server.routes.computer.screen_view", return_value=None),
        patch("apps.spatial_server.routes.computer.settings") as mock_route_settings,
        patch("apps.spatial_server.computer_runtime.settings") as mock_runtime_settings,
    ):
        # Route settings
        mock_route_settings.computer_use_enabled = False
        mock_route_settings.computer_screen_interval_s = 1.0
        # Runtime settings
        mock_runtime_settings.computer_use_enabled = False
        mock_runtime_settings.computer_display_width_px = None
        mock_runtime_settings.computer_display_height_px = None

        runtime = ComputerRuntime()
        mock_context = MagicMock()
        mock_context.computer = runtime
        runtime.ensure(mock_context)

        mock_get_context.return_value = mock_context

        result = asyncio.run(computer_state(mock_context, mock_session))

        assert result["display"] is None
        assert result["display_unavailable"] == NO_DISPLAY
