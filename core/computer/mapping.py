"""From a coordinate in an observation to a coordinate on the device.

`scale` has no default, deliberately. On most machines the mapping *is* the
identity, and that is what makes a default of 1.0 the wrong shape: it is right
often enough that nobody notices the one station where it is not, and there the
error is a click on whatever is next to the thing the operator asked for.

`is_sufficient_for` mirrors `core.verify.models.CalibrationAccuracy.is_sufficient_for`
for the reason that method exists: an unmeasured accuracy cannot satisfy a
tolerance, however loose. A mapping nobody measured is not a mapping that is fine.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

MAPPING_UNKNOWN = (
    "REFUSE: MAPPING_UNKNOWN — this station has no verified mapping from an "
    "observed coordinate to a device coordinate, so it cannot aim."
)
MAPPING_INACCURATE = (
    "REFUSE: MAPPING_INACCURATE — the mapping's measured accuracy is worse than "
    "this station's pointer tolerance."
)


class MappingBasis(StrEnum):
    """How this station came to believe its mapping."""

    #: Measured: a point was sent and observed to land where it was aimed.
    identity_verified = "identity_verified"
    #: Somebody's number, from a setting or an OS report. Usable, and said so.
    configured_scale = "configured_scale"
    #: Nobody knows. Never a click.
    unknown = "unknown"


class PointerMapping(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    basis: MappingBasis
    #: No default. See the module docstring.
    scale: float = Field(gt=0.0)
    #: Measured pixels of error, or `None` when nobody measured it.
    accuracy_px: float | None = Field(default=None, ge=0.0)

    def is_sufficient_for(self, tolerance_px: float) -> bool:
        if self.basis is MappingBasis.unknown:
            return False
        if self.accuracy_px is None:
            return False
        return self.accuracy_px <= tolerance_px

    def to_device(self, point_px: tuple[int, int]) -> tuple[int, int]:
        x_px, y_px = point_px
        return (round(x_px * self.scale), round(y_px * self.scale))


def unknown_mapping() -> PointerMapping:
    """The mapping a station has before anything measured one.

    `scale=1.0` is present only because the field is required; nothing may use it,
    which `is_sufficient_for` guarantees by refusing on the basis first.
    """
    return PointerMapping(basis=MappingBasis.unknown, scale=1.0, accuracy_px=None)


def mapping_permits(mapping: PointerMapping | None, tolerance_px: float) -> str | None:
    """`None` when a coordinate may be mapped and sent, else why not."""
    if mapping is None or mapping.basis is MappingBasis.unknown:
        return MAPPING_UNKNOWN
    if not mapping.is_sufficient_for(tolerance_px):
        return MAPPING_INACCURATE
    return None


def device_path(mapping: PointerMapping, path_px: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Map a path from observed coordinates to device coordinates."""
    return tuple(mapping.to_device(point) for point in path_px)


__all__ = [
    "MAPPING_INACCURATE",
    "MAPPING_UNKNOWN",
    "MappingBasis",
    "PointerMapping",
    "device_path",
    "mapping_permits",
    "unknown_mapping",
]
