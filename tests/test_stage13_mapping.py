"""A scale nobody measured is not 1.0.

The whole module exists for one assertion: constructing a `PointerMapping` without
a scale must be a `TypeError`/`ValidationError`, not a mapping that happens to be
the identity. A default of 1.0 is right on most machines, and being right on most
machines is what makes it dangerous.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.computer.mapping import (
    MAPPING_INACCURATE,
    MAPPING_UNKNOWN,
    MappingBasis,
    PointerMapping,
    mapping_permits,
    unknown_mapping,
)


def test_a_mapping_cannot_be_built_without_a_scale() -> None:
    with pytest.raises(ValidationError):
        PointerMapping(basis=MappingBasis.configured_scale)  # type: ignore[call-arg]


def test_a_verified_identity_mapping_maps_a_point_unchanged() -> None:
    mapping = PointerMapping(
        basis=MappingBasis.identity_verified, scale=1.0, accuracy_px=0.0
    )
    assert mapping.to_device((100, 200)) == (100, 200)


def test_a_scaled_mapping_scales_and_rounds() -> None:
    mapping = PointerMapping(
        basis=MappingBasis.configured_scale, scale=2.0, accuracy_px=1.0
    )
    assert mapping.to_device((100, 200)) == (200, 400)
    assert mapping.to_device((3, 3)) == (6, 6)


def test_an_unknown_mapping_carries_no_accuracy_and_refuses() -> None:
    mapping = unknown_mapping()
    assert mapping.basis is MappingBasis.unknown
    assert mapping.accuracy_px is None
    assert mapping.is_sufficient_for(1000.0) is False
    refusal = mapping_permits(mapping, tolerance_px=2.0)
    assert refusal == MAPPING_UNKNOWN


def test_a_mapping_with_no_measured_accuracy_is_not_sufficient() -> None:
    # `accuracy_px=None` on a known basis is "nobody measured it", which cannot
    # satisfy a tolerance no matter how loose the tolerance is.
    mapping = PointerMapping(
        basis=MappingBasis.configured_scale, scale=1.0, accuracy_px=None
    )
    assert mapping.is_sufficient_for(10_000.0) is False
    assert mapping_permits(mapping, tolerance_px=2.0) == MAPPING_INACCURATE


def test_sufficiency_is_bounded_from_both_sides() -> None:
    mapping = PointerMapping(
        basis=MappingBasis.configured_scale, scale=1.0, accuracy_px=2.0
    )
    assert mapping.is_sufficient_for(2.0) is True
    assert mapping.is_sufficient_for(2.1) is True
    assert mapping.is_sufficient_for(1.9) is False


def test_an_absent_mapping_is_the_unknown_refusal() -> None:
    assert mapping_permits(None, tolerance_px=2.0) == MAPPING_UNKNOWN


def test_a_sufficient_mapping_permits() -> None:
    mapping = PointerMapping(
        basis=MappingBasis.identity_verified, scale=1.0, accuracy_px=0.5
    )
    assert mapping_permits(mapping, tolerance_px=2.0) is None


def test_the_three_bases_do_not_collapse() -> None:
    assert len(list(MappingBasis)) == 3
    assert MAPPING_UNKNOWN != MAPPING_INACCURATE


def test_a_negative_or_zero_scale_is_refused() -> None:
    for bad in (0.0, -1.0):
        with pytest.raises(ValidationError):
            PointerMapping(
                basis=MappingBasis.configured_scale, scale=bad, accuracy_px=1.0
            )


def test_mapping_built_even_when_runtime_already_built() -> None:
    """B1: mapping is built at the top of ensure, before the built check.

    This pins the placement: if mapping construction is moved below `if self.built:`,
    a runtime that was already built would never initialize its mapping.
    """
    from unittest.mock import MagicMock, patch

    from apps.spatial_server.computer_runtime import ComputerRuntime

    runtime = ComputerRuntime()
    runtime.built = True  # Mark as already built BEFORE calling ensure
    mock_context = MagicMock()

    with patch("apps.spatial_server.computer_runtime.settings") as mock_settings:
        mock_settings.computer_use_enabled = False
        mock_settings.computer_display_width_px = None
        mock_settings.computer_display_height_px = None
        runtime.ensure(mock_context, now_s=1.0)

    # Mapping must be built despite runtime.built being True
    assert runtime.mapping is not None
    assert runtime.mapping.basis is MappingBasis.unknown


def test_an_unknown_mapping_does_not_record_coordinate_mapping_verified() -> None:
    """B4a: a station with an unknown mapping does not record coordinate_mapping_verified.

    This pins the behaviour: unknown_mapping() produces a mapping, but its basis is
    unknown, so the check is not recorded.
    """
    from unittest.mock import MagicMock, patch

    from apps.spatial_server.computer_runtime import ComputerRuntime
    from core.computer.commissioning import CommissioningCheck

    runtime = ComputerRuntime()
    mock_context = MagicMock()

    with patch("apps.spatial_server.computer_runtime.settings") as mock_settings:
        mock_settings.computer_use_enabled = False
        mock_settings.computer_display_width_px = None
        mock_settings.computer_display_height_px = None
        runtime.ensure(mock_context, now_s=1.0)

    # The mapping exists but is unknown
    assert runtime.mapping is not None
    assert runtime.mapping.basis is MappingBasis.unknown
    # So the check is not recorded
    assert runtime.commissioning is not None
    assert runtime.commissioning.recorded_at(CommissioningCheck.coordinate_mapping_verified) is None
    # Exact count: 7 checks total, none recorded
    assert len(runtime.commissioning.missing) == 7


def test_a_verified_mapping_records_coordinate_mapping_verified() -> None:
    """B4b: a station whose mapping has a known basis records the check.

    On this repository, pre-setting runtime.mapping before ensure() is the only way to
    reach this branch. Task 9 is where a real station will measure a mapping and enter
    this state.
    """
    from unittest.mock import MagicMock, patch

    from apps.spatial_server.computer_runtime import ComputerRuntime
    from core.computer.commissioning import CommissioningCheck

    runtime = ComputerRuntime()
    # Pre-set a verified mapping before ensure
    runtime.mapping = PointerMapping(
        basis=MappingBasis.identity_verified, scale=1.0, accuracy_px=0.0
    )
    mock_context = MagicMock()

    with patch("apps.spatial_server.computer_runtime.settings") as mock_settings:
        mock_settings.computer_use_enabled = False
        mock_settings.computer_display_width_px = None
        mock_settings.computer_display_height_px = None
        runtime.ensure(mock_context, now_s=1.0)

    # The check was recorded
    assert runtime.commissioning is not None
    assert runtime.commissioning.recorded_at(CommissioningCheck.coordinate_mapping_verified) is not None
    # Exact count: 7 checks total, 1 recorded (coordinate_mapping_verified)
    assert len(runtime.commissioning.missing) == 6


def test_computer_state_route_publishes_mapping_but_not_scale() -> None:
    """B5: the route publishes mapping_basis and mapping_accuracy_px, not scale.

    A scale is not a capability claim, so it is deliberately not published.
    """
    from unittest.mock import Mock

    from apps.spatial_server.routes.computer import computer_state
    from core.computer.commissioning import CommissioningRecord

    # Minimal stubs
    context = Mock()
    context.computer.ensure = Mock(return_value=None)
    context.computer.model = None
    context.computer.tree = None
    context.computer.mapping = unknown_mapping()
    context.computer.commissioning = CommissioningRecord()
    context.computer.display_host = None
    context.computer.tree_unavailable = None
    context.computer.unavailable = None
    context.computer.last_observed_at_s = None
    context.computer.observations = 0
    context.computer.unknowns = 0
    context.computer.throttled = 0
    context.computer.tree_reads = 0
    context.computer.last_snapshot = None

    session = Mock()
    session.principal.role.value = "admin"

    # Call the route
    import asyncio

    payload = asyncio.run(computer_state(context, session))

    # The mapping's basis and accuracy are published
    assert payload["mapping_basis"] == "unknown"
    assert payload["mapping_accuracy_px"] is None
    # The scale is not
    assert "scale" not in payload
    assert "mapping_scale" not in payload
