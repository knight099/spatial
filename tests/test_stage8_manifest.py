"""Stage 8 Task 1: every reason an app manifest is refused, one test per rule.

The rules are in `core/sdk/manifest.py`'s docstring; these are the teeth. Two shapes recur:

- A refusal test asserts the *message* as well as the exception, because `ManifestInvalid` is what
  an installer shows a person and a refusal nobody can read is a crash with better manners.
- Every "X is refused" test is paired with the nearest thing that is accepted — one millimetre
  larger, one capability fewer, one label longer. A rule that refused everything would satisfy the
  negative half perfectly.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from core.cast import skills as cast_skills
from core.do.registry import SkillRegistry
from core.do.risk import REQUIREMENTS, ConfirmationRequirement, RiskTier
from core.do.skills import register_builtin_skills
from core.do.tokens import Capability
from core.editions.manifest import DEVELOPER, INDUSTRIAL, WORKSHOP
from core.guidance import skills as guidance_skills
from core.input import host as host_input
from core.sdk.manifest import (
    API_VERSION,
    FORBIDDEN_CAPABILITIES,
    GRANTABLE_CAPABILITIES,
    MAX_REQUESTED_CAPABILITIES,
    AppManifest,
    ManifestInvalid,
    PanelRequest,
    load_manifest,
)
from core.shell import skills as shell_skills
from core.shell.models import MIN_PANEL_MM, PanelKind
from core.verify import skills as verify_skills

VALID: dict[str, object] = {
    "app_id": "com.example.torque-log",
    "name": "Torque log",
    "version": "1.2.0",
    "api_version": API_VERSION,
    "requested": ["files.read", "surface.write"],
    "panels": [{"kind": "note", "min_size_mm": [80.0, 60.0], "preferred_size_mm": [160.0, 120.0]}],
    "author": "Example Works Ltd",
    "description": "Shows the last torque reading beside the unit being built.",
}


def manifest_bytes(**overrides: object) -> bytes:
    payload = dict(VALID) | overrides
    return json.dumps(payload).encode("utf-8")


def full_registry() -> SkillRegistry:
    """Every skill this tree can register, in one registry, as `do_runtime` builds it.

    Including the two desktop editions' families: an app boundary that only refused what an
    industrial build contains would be refusing the smaller half.
    """
    registry = SkillRegistry()
    register_builtin_skills(registry)
    guidance_skills.register(registry)
    verify_skills.register(registry)
    shell_skills.register(registry)
    cast_skills.register(registry)
    host_input.register(registry)
    return registry


# --- The manifest that works. ---------------------------------------------------


def test_valid_manifest_round_trips() -> None:
    manifest = load_manifest(manifest_bytes())
    assert manifest.app_id == "com.example.torque-log"
    assert manifest.api_version == API_VERSION
    assert manifest.requested == frozenset({Capability.files_read, Capability.surface_write})
    assert len(manifest.panels) == 1
    assert manifest.panels[0].kind is PanelKind.note
    assert manifest.panels[0].preferred_size_mm == (160.0, 120.0)
    # And back out again, byte-identically parseable: an installer stores what it read.
    again = load_manifest(manifest.model_dump_json().encode("utf-8"))
    assert again == manifest


def test_manifest_is_frozen() -> None:
    manifest = load_manifest(manifest_bytes())
    with pytest.raises(ValidationError):
        manifest.app_id = "com.example.other"  # type: ignore[misc]  # asserts frozen at runtime
    with pytest.raises(ValidationError):
        manifest.panels[0].min_size_mm = (10.0, 10.0)  # type: ignore[misc]  # same, on the panel
    # `extra="forbid"`, so a field nobody validates cannot ride along beside the ones that are.
    with pytest.raises(ManifestInvalid) as refusal:
        load_manifest(manifest_bytes(grants=["admin.configure"]))
    assert "grants" in str(refusal.value)


# --- Capabilities. --------------------------------------------------------------


def test_unknown_capability_name_is_rejected_never_ignored() -> None:
    """A manifest written for a newer host asks for *more*, not less."""
    with pytest.raises(ManifestInvalid) as refusal:
        load_manifest(manifest_bytes(requested=["files.read", "desk.levitate"]))
    assert "requested" in str(refusal.value)
    # The paired positive, and the point of the test: the known name in the same list is a name
    # this host does accept, so the refusal is about the unknown one.
    assert load_manifest(manifest_bytes(requested=["files.read"])).requested == frozenset(
        {Capability.files_read}
    )


@pytest.mark.parametrize("capability", sorted(FORBIDDEN_CAPABILITIES))
def test_every_forbidden_capability_is_rejected(capability: Capability) -> None:
    with pytest.raises(ManifestInvalid) as refusal:
        load_manifest(manifest_bytes(requested=[capability.value]))
    assert capability.value in str(refusal.value)


def test_verification_capabilities_are_rejected_with_a_reason() -> None:
    """The Stage 5.5 gate, expressed as an unaskable request."""
    assert Capability.verify_record in FORBIDDEN_CAPABILITIES
    assert Capability.sop_approve in FORBIDDEN_CAPABILITIES
    with pytest.raises(ManifestInvalid) as refusal:
        load_manifest(manifest_bytes(requested=["verify.record"]))
    assert "verification" in str(refusal.value)
    # Not even alongside something legitimate, and not by asking for the whole set at once.
    with pytest.raises(ManifestInvalid):
        load_manifest(manifest_bytes(requested=["files.read", "verify.record"]))


def test_the_two_capability_sets_partition_every_capability() -> None:
    """No member is in both sets, and none is in neither — so a new one has to be classified."""
    assert GRANTABLE_CAPABILITIES & FORBIDDEN_CAPABILITIES == frozenset()
    assert GRANTABLE_CAPABILITIES | FORBIDDEN_CAPABILITIES == frozenset(Capability)
    assert len(FORBIDDEN_CAPABILITIES) == 6
    assert len(GRANTABLE_CAPABILITIES) == len(tuple(Capability)) - 6


def test_no_grantable_capability_reaches_a_skill_that_touches_a_record() -> None:
    """Walk the registry rather than restating a list: an app holding every capability a
    manifest may name still satisfies no `verify.*` skill.

    This is the assertion the plan asked for as "capabilities in the prohibited tier are rejected
    at manifest load". There is no such capability to reject: `SkillRegistry.register` refuses a
    `RiskTier.prohibited` spec outright, so a prohibited action is one nobody wrote rather than one
    the gateway declines. What can be asserted, and matters more, is the reachability question.
    """
    registry = full_registry()
    assert REQUIREMENTS[RiskTier.prohibited] is ConfirmationRequirement.approver_role
    assert all(spec.tier is not RiskTier.prohibited for spec in registry.specs())

    verify_specs = [spec for spec in registry.specs() if spec.name.startswith("verify.")]
    assert len(verify_specs) == 8, [spec.name for spec in verify_specs]
    for spec in verify_specs:
        assert spec.capabilities & GRANTABLE_CAPABILITIES == frozenset(), spec.name
        assert spec.capabilities <= FORBIDDEN_CAPABILITIES, spec.name

    # The paired positive over the same walk: a grantable capability does reach *something*, so
    # the emptiness above is about the verification family rather than about an empty grant.
    reachable = {
        spec.name
        for spec in registry.specs()
        if spec.capabilities <= GRANTABLE_CAPABILITIES and spec.capabilities
    }
    assert "files.read" in reachable
    assert not any(name.startswith("verify.") for name in reachable), sorted(reachable)
    # And Stage 7's two families are out of reach for the same reason the verify family is.
    for spec in registry.specs():
        if spec.name.startswith(("cast.", "input.")):
            assert spec.capabilities & GRANTABLE_CAPABILITIES == frozenset(), spec.name


def test_more_than_the_ceiling_is_rejected() -> None:
    grantable = sorted(capability.value for capability in GRANTABLE_CAPABILITIES)
    assert len(grantable) > MAX_REQUESTED_CAPABILITIES
    at_the_ceiling = grantable[:MAX_REQUESTED_CAPABILITIES]
    over = grantable[: MAX_REQUESTED_CAPABILITIES + 1]

    accepted = load_manifest(manifest_bytes(requested=at_the_ceiling))
    assert len(accepted.requested) == MAX_REQUESTED_CAPABILITIES
    with pytest.raises(ManifestInvalid) as refusal:
        load_manifest(manifest_bytes(requested=over))
    assert str(MAX_REQUESTED_CAPABILITIES) in str(refusal.value)


# --- The api version. -----------------------------------------------------------


@pytest.mark.parametrize("declared", [0, 2, 99])
def test_api_version_mismatch_names_both_numbers(declared: int) -> None:
    with pytest.raises(ManifestInvalid) as refusal:
        load_manifest(manifest_bytes(api_version=declared))
    message = str(refusal.value)
    assert str(declared) in message
    assert str(API_VERSION) in message


# --- Panels. --------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["keyboard", "cast"])
def test_keyboard_and_cast_panel_kinds_are_rejected(kind: str) -> None:
    panels = [{"kind": kind, "min_size_mm": [120.0, 90.0], "preferred_size_mm": [200.0, 150.0]}]
    with pytest.raises(ManifestInvalid) as refusal:
        load_manifest(manifest_bytes(panels=panels))
    assert kind in str(refusal.value)
    # Every other kind of the nine is askable, which is what makes those two a rule.
    askable = [k.value for k in PanelKind if k.value not in {"keyboard", "cast"}]
    assert len(askable) == 7
    for value in askable:
        manifest = load_manifest(
            manifest_bytes(
                panels=[
                    {
                        "kind": value,
                        "min_size_mm": [120.0, 90.0],
                        "preferred_size_mm": [200.0, 150.0],
                    }
                ]
            )
        )
        assert manifest.panels[0].kind.value == value


def test_a_panel_below_the_minimum_size_is_rejected() -> None:
    minimum_w, minimum_h = MIN_PANEL_MM
    for size in ([minimum_w - 1.0, minimum_h], [minimum_w, minimum_h - 1.0], [0.0, 0.0]):
        panels = [{"kind": "note", "min_size_mm": size, "preferred_size_mm": [200.0, 150.0]}]
        with pytest.raises(ManifestInvalid) as refusal:
            load_manifest(manifest_bytes(panels=panels))
        assert "legible" in str(refusal.value)
    # Exactly the minimum is accepted: the rule is a floor, not a margin above one.
    exact = load_manifest(
        manifest_bytes(
            panels=[
                {
                    "kind": "note",
                    "min_size_mm": [minimum_w, minimum_h],
                    "preferred_size_mm": [minimum_w, minimum_h],
                }
            ]
        )
    )
    assert exact.panels[0].min_size_mm == MIN_PANEL_MM
    # And the preferred size is held to the same floor: both numbers describe a rectangle that has
    # to be legible, so a floor applied to only one of them would let an app ask to be drawn at a
    # size no panel may have.
    with pytest.raises(ManifestInvalid):
        load_manifest(
            manifest_bytes(
                panels=[
                    {
                        "kind": "note",
                        "min_size_mm": [minimum_w, minimum_h],
                        "preferred_size_mm": [minimum_w - 5.0, minimum_h],
                    }
                ]
            )
        )


# --- App ids. -------------------------------------------------------------------


@pytest.mark.parametrize(
    "app_id",
    [
        "com.examplе.torque",  # a Cyrillic small letter IE, which looks exactly like `e`
        "com.exаmple.torque",  # a Cyrillic small letter A
        "com.example\u200b.torque",  # a zero-width space
        "com.Example.torque",  # upper case
        "torque",  # one label
        "com..torque",  # an empty label
        "com.example.a.b.c.d",  # six labels
        "com.example.torque_log",  # an underscore
        ".com.example",  # a leading dot
        "com.example.",  # a trailing dot
    ],
)
def test_a_spoofable_or_malformed_app_id_is_rejected(app_id: str) -> None:
    with pytest.raises(ManifestInvalid) as refusal:
        load_manifest(manifest_bytes(app_id=app_id))
    assert "app_id" in str(refusal.value)


@pytest.mark.parametrize(
    "app_id",
    ["com.example", "com.example.torque-log", "io.a.b.c.d", "org.example9.thing2"],
)
def test_the_ids_a_developer_would_actually_choose_are_accepted(app_id: str) -> None:
    """The paired positive: the grammar refuses homoglyphs because it is ASCII, not because it
    refuses everything."""
    assert load_manifest(manifest_bytes(app_id=app_id)).app_id == app_id


# --- Bytes in, one exception out. -----------------------------------------------


@pytest.mark.parametrize(
    "data",
    [b"", b"not json", b"[1, 2]", b'"a string"', b"\xff\xfe not utf-8", b"null"],
)
def test_bytes_that_are_not_a_manifest_raise_manifest_invalid(data: bytes) -> None:
    with pytest.raises(ManifestInvalid):
        load_manifest(data)


def test_a_manifest_missing_a_required_field_names_it() -> None:
    payload = dict(VALID)
    del payload["author"]
    with pytest.raises(ManifestInvalid) as refusal:
        load_manifest(json.dumps(payload).encode("utf-8"))
    assert "author" in str(refusal.value)


# --- The edition boundary. ------------------------------------------------------


def test_industrial_manifest_forbids_the_sdk() -> None:
    """Third-party code has no place on a certified production station."""
    assert INDUSTRIAL.excludes("core.sdk")
    assert INDUSTRIAL.excludes("core.sdk.manifest")
    # A top-level `spatial_sdk` needs no entry in `forbidden_modules`: it is outside
    # `allowed_top_level`, and `excludes` refuses that first. Asserted rather than assumed,
    # because the two mechanisms look the same from a caller's side.
    assert "spatial_sdk" not in INDUSTRIAL.allowed_top_level
    assert INDUSTRIAL.excludes("spatial_sdk")
    assert "spatial_sdk" not in INDUSTRIAL.forbidden_modules
    # And the two desktop editions do ship it, which is what makes the industrial entry a boundary
    # rather than a package nobody finished.
    for edition in (WORKSHOP, DEVELOPER):
        assert not edition.excludes("core.sdk"), edition.edition
        assert not edition.excludes("core.sdk.manifest"), edition.edition


def test_a_manifest_can_be_built_in_code_as_well_as_loaded() -> None:
    """The installer parses bytes; the tests and the simulator construct one directly."""
    manifest = AppManifest(
        app_id="com.example.thing",
        name="Thing",
        version="0.1.0",
        api_version=API_VERSION,
        requested=frozenset({Capability.surface_write}),
        panels=(
            PanelRequest(
                kind=PanelKind.status,
                min_size_mm=MIN_PANEL_MM,
                preferred_size_mm=(180.0, 120.0),
            ),
        ),
        author="Example",
        description="One panel, one capability.",
    )
    assert manifest.requested <= GRANTABLE_CAPABILITIES
    # Direct construction is validated by the same validators, so it cannot make a manifest
    # `load_manifest` would have refused.
    with pytest.raises(ValidationError):
        AppManifest(
            app_id="com.example.thing",
            name="Thing",
            version="0.1.0",
            api_version=API_VERSION,
            requested=frozenset({Capability.verify_record}),
            panels=(),
            author="Example",
            description="Asks to verify.",
        )
