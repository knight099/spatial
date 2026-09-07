"""What a third-party app is allowed to ask for, and every reason a request is refused.

A manifest is a **request**, never a grant. Nothing here widens anything: the effective set an
app runs with is the intersection of what it asked for, what the installing person granted, and
what the licence and the role already permit — three narrowings, and this module is only the first
of them. It exists so that a request the platform would never honour is refused at load, in one
place, with a reason, rather than by a gateway denial per call for the lifetime of the app.

The decisions worth stating, because each is a place the obvious version is wrong:

**An unknown capability name is an error, not a name to skip.** A manifest written for a newer host
naming a capability this one has never heard of is asking for *more* than this host can express, and
silently dropping the name would run it as though it had asked for less. Pydantic refuses the
unknown member and `load_manifest` says which one.

**Some capabilities are not narrowable — they are unaskable.** `FORBIDDEN_CAPABILITIES` is refused
at load however small the grant would have been, because there is no grant of them that is safe for
third-party code: signing a step (`sop_approve`), writing a production record (`verify_record`),
launching a process, typing into somebody's computer, reading a window that belongs to another
program, or reconfiguring the station. An app that could ask for these and be denied would still
have a consent dialog offering them to a person who may say yes.

**`keyboard` and `cast` panels are unaskable for the same reason**, one layer up: a panel is
geometry plus a kind, and those two kinds are backed by `core.input.host` and `core.cast`. An app
that could request either would be requesting a capability through the shape of a rectangle.

**A ceiling on the number of capabilities is a design refusal, not a security control.** Eight is
plenty for an app that does one thing; a manifest asking for everything is a smell the platform
should refuse itself rather than delegate to a person reading a list of twelve checkboxes.

`AppId` is ASCII by construction. `^[a-z0-9]+(\\.[a-z0-9-]+){1,4}$` refuses a Cyrillic `а`, a
zero-width joiner and a capital letter with the same rule, because `[a-z]` in `re` is a literal
range and not a Unicode category — so the homoglyph defence is the grammar rather than a blocklist
of confusable characters that would need extending forever.
"""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from core.do.tokens import Capability
from core.shell.models import MIN_PANEL_MM, PanelKind

#: A reverse-DNS app id: at least two labels, at most five.
AppId = str

APP_ID_PATTERN = re.compile(r"^[a-z0-9]+(\.[a-z0-9-]+){1,4}$")

#: The wire version of the whole app boundary — the manifest, the protocol and the host together.
#: One number, because an app that speaks a different protocol cannot be run by negotiating a
#: subset: it would draw into a panel using a message this host does not have.
API_VERSION = 1

#: How many capabilities one app may request. See the module docstring.
MAX_REQUESTED_CAPABILITIES = 8

#: Requests refused at load, whatever a person would have granted.
FORBIDDEN_CAPABILITIES: frozenset[Capability] = frozenset(
    {
        # Verification: an app may cause something to be drawn and may never cause a step to pass.
        # This is the Stage 5.5 gate, expressed as the absence of a request rather than as a check
        # somewhere downstream.
        Capability.verify_record,
        # Signing a person's approval of a step. An app is not a person.
        Capability.sop_approve,
        # Computer control, both halves: running a program, typing into one, and reading a window
        # that belongs to another. All three are the desktop editions' own feature, sold to the
        # operator of the machine — not to code the operator installed.
        Capability.process_launch,
        Capability.input_inject,
        Capability.cast_panes,
        # Reconfiguring the station. A role, never a purchase and never a request.
        Capability.admin_configure,
    }
)

#: What is left: the set a manifest may name, and therefore the set a consent dialog may offer.
GRANTABLE_CAPABILITIES: frozenset[Capability] = frozenset(Capability) - FORBIDDEN_CAPABILITIES

#: Panel kinds an app may not request. Both are backed by a module the industrial edition excludes.
FORBIDDEN_PANEL_KINDS: frozenset[PanelKind] = frozenset({PanelKind.keyboard, PanelKind.cast})


class ManifestInvalid(ValueError):
    """A manifest was refused. The message names the rule and the offending value."""


class PanelRequest(BaseModel):
    """A rectangle an app would like, in millimetres, and what it needs at a minimum."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: PanelKind
    min_size_mm: tuple[float, float]
    preferred_size_mm: tuple[float, float]

    @field_validator("kind")
    @classmethod
    def _kind_is_askable(cls, kind: PanelKind) -> PanelKind:
        if kind in FORBIDDEN_PANEL_KINDS:
            raise ValueError(
                f"an app cannot request a {kind.value!r} panel: a keyboard that types into the "
                "host and a pane of another program's window are computer control, which is the "
                "machine owner's feature and not a request an installed app may make"
            )
        return kind

    @field_validator("min_size_mm", "preferred_size_mm")
    @classmethod
    def _at_least_legible(cls, size: tuple[float, float]) -> tuple[float, float]:
        minimum_w, minimum_h = MIN_PANEL_MM
        if size[0] < minimum_w or size[1] < minimum_h:
            raise ValueError(
                f"{size[0]:.0f} x {size[1]:.0f} mm is below the {minimum_w:.0f} x {minimum_h:.0f} "
                "mm a panel needs to be legible at arm's length on a lit desk"
            )
        return size


class AppManifest(BaseModel):
    """Everything the platform knows about an app before it has run once."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    app_id: AppId = Field(min_length=3)
    name: str = Field(min_length=1, max_length=60)
    version: str = Field(min_length=1, max_length=32)
    api_version: int
    requested: frozenset[Capability] = frozenset()
    panels: tuple[PanelRequest, ...] = ()
    author: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=400)

    @field_validator("app_id")
    @classmethod
    def _app_id_is_ascii_reverse_dns(cls, app_id: str) -> str:
        if APP_ID_PATTERN.fullmatch(app_id) is None:
            raise ValueError(
                f"{app_id!r} is not an app id: two to five dot-separated labels of lower-case "
                "ASCII letters, digits and hyphens. A mixed-script or zero-width character "
                "cannot appear in one, so no app id can be confused for another's"
            )
        return app_id

    @field_validator("api_version")
    @classmethod
    def _api_version_matches(cls, api_version: int) -> int:
        if api_version != API_VERSION:
            raise ValueError(
                f"this manifest declares api_version {api_version} and this host speaks "
                f"{API_VERSION}"
            )
        return api_version

    @field_validator("requested")
    @classmethod
    def _requests_are_askable(cls, requested: frozenset[Capability]) -> frozenset[Capability]:
        if len(requested) > MAX_REQUESTED_CAPABILITIES:
            raise ValueError(
                f"{len(requested)} capabilities requested and the ceiling is "
                f"{MAX_REQUESTED_CAPABILITIES}: an app that needs more than that is not one app"
            )
        refused = sorted(capability.value for capability in requested & FORBIDDEN_CAPABILITIES)
        if refused:
            raise ValueError(
                f"an app cannot request {', '.join(refused)}: verification, approval, computer "
                "control and station configuration are not narrowable to a safe grant, so they "
                "are refused here rather than offered to somebody in a consent dialogue"
            )
        return requested


def load_manifest(data: bytes) -> AppManifest:
    """Parse and validate a manifest's bytes, or raise `ManifestInvalid` saying why.

    Every refusal arrives as one exception type on purpose: the caller is an installer, and a
    JSON syntax error, an unknown capability name and a panel two millimetres too small are the
    same event to it — this bundle cannot be installed, and here is the sentence to show.
    """
    try:
        parsed = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManifestInvalid(f"a manifest must be UTF-8 JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise ManifestInvalid(f"a manifest must be a JSON object, not {type(parsed).__name__}")
    try:
        return AppManifest.model_validate(parsed)
    except ValidationError as error:
        reasons = "; ".join(
            f"{'.'.join(str(part) for part in item['loc']) or 'manifest'}: {item['msg']}"
            for item in error.errors()
        )
        raise ManifestInvalid(reasons) from error


__all__ = [
    "API_VERSION",
    "APP_ID_PATTERN",
    "FORBIDDEN_CAPABILITIES",
    "FORBIDDEN_PANEL_KINDS",
    "GRANTABLE_CAPABILITIES",
    "MAX_REQUESTED_CAPABILITIES",
    "AppId",
    "AppManifest",
    "ManifestInvalid",
    "PanelRequest",
    "load_manifest",
]
