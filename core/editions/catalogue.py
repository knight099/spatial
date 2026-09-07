"""Every row of spec §11.3, as data a licence tool can refuse to sign.

The catalogue exists so that "what did this customer buy" has one answer, written down, and so
that an incoherent answer cannot be delivered. Three refusals matter more than the listing:

- **A feature the edition does not contain.** `NotInEdition` says the code is not in the
  artefact, not that a switch is off — that is spec §11.1's split, stated at the point where a
  salesperson would otherwise promise it.
- **A feature nothing implements.** Seven §11.3 rows are catalogued with `implemented=False`.
  They stay listed because deleting them would lose the fact that they were promised, and they
  cannot be enabled because a licence granting a feature with no code behind it is a promise the
  artefact cannot keep.
- **A dependency nobody enabled.** Verification without a procedure runner is a station that can
  judge steps nobody is being shown. `MissingDependency` names both halves.

`limits` is in `FeatureGroup` because §11.3 lists it, and holds no `Feature`: site count, bench
count, expiry and offline grace are quantities, and a quantity is not a switch. `Limits` carries
them instead.

`Capability.admin_configure` appears in no feature, deliberately. It is what an administrator
has by role, not something a customer is sold, and `tests/test_stage6a_catalogue.py` names it as
the one deliberate omission rather than letting the coverage test quietly pass over it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, model_validator

from core.do.tokens import Capability
from core.editions.licence import Licence
from core.editions.manifest import Edition

#: Every build. A feature the whole product has.
ALL_EDITIONS: frozenset[Edition] = frozenset(Edition)

#: The desktop builds. Spec §11.4: games, music, cast panes and application launching may not
#: influence the industrial edition, so they are not offered on it at all.
DESKTOP_EDITIONS: frozenset[Edition] = frozenset({Edition.workshop, Edition.developer})


class FeatureGroup(StrEnum):
    """Spec §11.3's groups, exactly."""

    core = "core"
    guidance = "guidance"
    procedure = "procedure"
    verification = "verification"
    measure_scan = "measure_scan"
    content = "content"
    computer_control = "computer_control"
    input = "input"
    voice = "voice"
    customization = "customization"
    developer = "developer"
    extras = "extras"
    limits = "limits"


class Feature(BaseModel):
    """One purchasable line. `requires` names other feature ids; `editions` names builds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    group: FeatureGroup
    label: str
    editions: frozenset[Edition]
    capabilities: frozenset[Capability] = frozenset()
    requires: frozenset[str] = frozenset()
    always_on: bool = False
    #: `False` for a row spec §11.3 promises and this stage has not built. Catalogued so the
    #: promise is visible; unsellable so it is not made twice.
    implemented: bool = True

    @model_validator(mode="after")
    def _coherent(self) -> Feature:
        if not self.id.startswith(f"{self.group}."):
            raise ValueError(f"feature {self.id!r} is not named for its {self.group} group")
        if not self.editions:
            raise ValueError(f"feature {self.id!r} is in no edition, so nothing could sell it")
        if not self.implemented and self.capabilities:
            raise ValueError(
                f"feature {self.id!r} is not built and grants {sorted(self.capabilities)}: an "
                "unbuilt feature cannot grant a capability"
            )
        if self.always_on and not self.implemented:
            raise ValueError(f"feature {self.id!r} is always on and not built")
        return self


def _feature(
    id: str,
    group: FeatureGroup,
    label: str,
    *,
    editions: frozenset[Edition] = ALL_EDITIONS,
    capabilities: Iterable[Capability] = (),
    requires: Iterable[str] = (),
    always_on: bool = False,
    implemented: bool = True,
) -> Feature:
    return Feature(
        id=id,
        group=group,
        label=label,
        editions=editions,
        capabilities=frozenset(capabilities),
        requires=frozenset(requires),
        always_on=always_on,
        implemented=implemented,
    )


_G = FeatureGroup

_FEATURES: tuple[Feature, ...] = (
    # Always on (core). Not sold, not disableable — the desk without these is not a desk.
    _feature("core.desk_recognition", _G.core, "Desk recognition", always_on=True),
    _feature(
        "core.projected_surface",
        _G.core,
        "Projected surface",
        capabilities=(Capability.surface_read, Capability.surface_write),
        always_on=True,
    ),
    _feature("core.fingertip_tracking", _G.core, "Fingertip tracking", always_on=True),
    _feature(
        "core.hover_and_tap",
        _G.core,
        "Hover and tap",
        capabilities=(Capability.surface_read,),
        always_on=True,
    ),
    _feature(
        "core.procedure_display",
        _G.core,
        "Procedure display",
        capabilities=(Capability.surface_read,),
        always_on=True,
    ),
    _feature(
        "core.diagnostics",
        _G.core,
        "Diagnostics",
        capabilities=(Capability.surface_read,),
        always_on=True,
    ),
    _feature("core.simulation_harness", _G.core, "Simulation harness", always_on=True),
    # Guidance.
    _feature(
        "guidance.assembly_steps",
        _G.guidance,
        "Assembly steps",
        capabilities=(Capability.sop_advance,),
    ),
    _feature(
        "guidance.exploded_view",
        _G.guidance,
        "Exploded and breakdown view",
        capabilities=(Capability.surface_write,),
    ),
    _feature(
        "guidance.part_highlight",
        _G.guidance,
        "Part highlight",
        capabilities=(Capability.surface_write,),
    ),
    _feature(
        "guidance.work_instructions",
        _G.guidance,
        "Work instructions",
        # Listing as well as reading: choosing which procedure to run is `files.list`, and a
        # station that can only read a procedure it already knows the name of cannot start one.
        capabilities=(Capability.files_list, Capability.files_read),
    ),
    _feature(
        "guidance.checklists",
        _G.guidance,
        "Checklists",
        capabilities=(Capability.sop_advance,),
    ),
    _feature(
        "guidance.specs_and_torque",
        _G.guidance,
        "Specifications and torque values",
        capabilities=(Capability.files_read,),
    ),
    # Procedure.
    _feature(
        "procedure.sop_runner",
        _G.procedure,
        "SOP runner",
        capabilities=(Capability.sop_advance,),
    ),
    _feature(
        "procedure.role_approvals",
        _G.procedure,
        "Role-based approvals",
        capabilities=(Capability.sop_approve,),
        requires=("procedure.sop_runner",),
    ),
    _feature(
        "procedure.evidence_capture",
        _G.procedure,
        "Evidence capture",
        capabilities=(Capability.files_write,),
        requires=("procedure.sop_runner",),
    ),
    _feature(
        "procedure.audit_records",
        _G.procedure,
        "Audit records",
        capabilities=(Capability.files_read, Capability.files_write),
    ),
    _feature(
        "procedure.defect_logging",
        _G.procedure,
        "Defect logging",
        capabilities=(Capability.verify_record,),
        requires=("procedure.sop_runner",),
    ),
    # Verification. Every row needs a procedure to judge, which is why `requires` is not empty.
    _feature(
        "verification.presence_checks",
        _G.verification,
        "Presence and absence checks",
        capabilities=(Capability.verify_record,),
        requires=("procedure.sop_runner",),
    ),
    _feature(
        "verification.geometry_checks",
        _G.verification,
        "Pose and geometry checks",
        capabilities=(Capability.verify_record,),
        requires=("procedure.sop_runner",),
    ),
    _feature(
        "verification.measurement_checks",
        _G.verification,
        "Measurement-based checks",
        capabilities=(Capability.verify_record,),
        requires=("procedure.sop_runner", "measure_scan.dimensional"),
    ),
    _feature(
        "verification.operator_attestation",
        _G.verification,
        "Operator attestation",
        capabilities=(Capability.verify_record,),
        requires=("procedure.sop_runner",),
    ),
    _feature(
        "verification.production_records",
        _G.verification,
        "Production records",
        capabilities=(Capability.verify_record, Capability.files_write),
        requires=("procedure.sop_runner",),
    ),
    # Measure and scan.
    _feature(
        "measure_scan.dimensional",
        _G.measure_scan,
        "Dimensional measurement",
        capabilities=(Capability.verify_record,),
    ),
    _feature(
        "measure_scan.symbols",
        _G.measure_scan,
        "Barcode, QR and DataMatrix scanning",
        capabilities=(Capability.verify_record,),
    ),
    _feature("measure_scan.ocr", _G.measure_scan, "Label OCR"),
    # Content.
    _feature(
        "content.images",
        _G.content,
        "Reference images",
        capabilities=(Capability.files_read,),
    ),
    _feature(
        "content.branding",
        _G.content,
        "Customer logo and colours",
        capabilities=(Capability.files_read,),
    ),
    _feature(
        "content.video",
        _G.content,
        "Video playback",
        implemented=False,
    ),
    # Computer control — desktop only, spec §11.4.
    _feature(
        "computer_control.file_access",
        _G.computer_control,
        "File access",
        editions=DESKTOP_EDITIONS,
        capabilities=(
            Capability.files_list,
            Capability.files_read,
            Capability.files_write,
            Capability.files_delete,
        ),
    ),
    _feature(
        "computer_control.application_launching",
        _G.computer_control,
        "Application launching",
        editions=DESKTOP_EDITIONS,
        capabilities=(Capability.process_launch,),
    ),
    # Spec §11.3 lists "web and cast panes" as one row. Split in Stage 7 rather than flipped
    # whole: casting a host window exists and is `core.cast`, and a *web* pane — a browser this
    # desk drives itself — does not. One row for the two would either promise the half that is
    # missing or hide the half that is here.
    _feature(
        "computer_control.cast_panes",
        _G.computer_control,
        "Cast panes: a host window on the desk",
        editions=DESKTOP_EDITIONS,
        capabilities=(Capability.cast_panes,),
    ),
    _feature(
        "computer_control.web_panes",
        _G.computer_control,
        "Web panes",
        editions=DESKTOP_EDITIONS,
        implemented=False,
    ),
    # Reading the machine on the desk, and driving it: two rows because §11.3 sells them apart,
    # and a desk may be bought the first without the second. Both were `implemented=False` from
    # Stage 10 Task 1, which landed the edition boundary before any of the code; Tasks 2–7 built
    # the screen model, the accessibility port, the pointer, window and browser skills and the
    # runtime, so both rows now carry their capability. `screen_control` `requires` the reading
    # row rather than repeating `screen_read`: driving without seeing is a licence nobody should
    # be sold, and the dependency says so once.
    _feature(
        "computer_control.screen_reading",
        _G.computer_control,
        "Screen reading: the window list and the accessibility tree",
        editions=DESKTOP_EDITIONS,
        capabilities=(Capability.screen_read,),
    ),
    _feature(
        "computer_control.screen_control",
        _G.computer_control,
        "Screen control: pointer, keys, application focus",
        editions=DESKTOP_EDITIONS,
        capabilities=(Capability.computer_control,),
        requires=("computer_control.screen_reading",),
    ),
    _feature(
        "computer_control.music",
        _G.computer_control,
        "Music",
        editions=DESKTOP_EDITIONS,
        implemented=False,
    ),
    # Input — Stage 7. The restricted keyboard is the base; the full one extends it.
    _feature(
        "input.projected_keyboard",
        _G.input,
        "Projected keyboard, restricted to serials and notes",
        implemented=False,
    ),
    _feature(
        "input.keyboard_full",
        _G.input,
        "Projected keyboard, full",
        requires=("input.projected_keyboard",),
        implemented=False,
    ),
    # Typing into the *host* is a separate purchase from typing on the desk, and a separate row
    # rather than a capability hung on the keyboard: the two desktop editions only, because
    # `core.input.host` is the one module of `core/input/` the industrial manifest excludes. The
    # keyboard rows above stay unbuilt — the model exists and nothing draws it yet — and this one
    # does not depend on them, because a cast pane can be typed into from a real keyboard.
    _feature(
        "input.host_injection",
        _G.input,
        "Typing and clicking into a cast window",
        editions=DESKTOP_EDITIONS,
        capabilities=(Capability.input_inject,),
    ),
    # Voice. The offline half is every edition; the cloud half is not in the industrial build.
    _feature(
        "voice.wake_word_offline_stt",
        _G.voice,
        "Wake word and offline speech-to-text",
        capabilities=(Capability.surface_read,),
    ),
    _feature(
        "voice.local_fast_paths",
        _G.voice,
        "Local fast paths",
        capabilities=(Capability.sop_advance,),
        requires=("voice.wake_word_offline_stt",),
    ),
    _feature(
        "voice.cloud_ai_reasoning",
        _G.voice,
        "Cloud AI reasoning",
        editions=DESKTOP_EDITIONS,
        capabilities=(Capability.sop_advance,),
        requires=("voice.wake_word_offline_stt",),
    ),
    _feature(
        "voice.ai_vision",
        _G.voice,
        "Cloud AI vision",
        editions=DESKTOP_EDITIONS,
    ),
    # Customization. Disabled means locked to authored layouts, which is a feature (§11.3).
    #
    # The shell is desktop-only: `core.shell.skills` is not in the industrial artefact, so
    # offering the row there would sell code the build does not contain.
    _feature(
        "customization.shell",
        _G.customization,
        "Desk shell: panels, layouts and named setups",
        editions=DESKTOP_EDITIONS,
        capabilities=(Capability.shell_layout, Capability.shell_setup),
    ),
    _feature(
        "customization.desk_memory",
        _G.customization,
        "Desk memory: what this bench remembers, and forgetting it",
        capabilities=(Capability.memory_read, Capability.memory_write),
    ),
    _feature(
        "customization.user_editable_setups",
        _G.customization,
        "User-editable setups",
        capabilities=(Capability.surface_write,),
    ),
    # Developer.
    _feature("developer.public_api", _G.developer, "Public HTTP API"),
    _feature("developer.sdk", _G.developer, "SDK", editions=DESKTOP_EDITIONS, implemented=False),
    # Extras — desktop only, spec §11.4.
    _feature("extras.games", _G.extras, "Games", editions=DESKTOP_EDITIONS, implemented=False),
)

CATALOGUE: Mapping[str, Feature] = {feature.id: feature for feature in _FEATURES}

#: The features nobody chooses. `capabilities_for_configuration` adds them unconditionally.
ALWAYS_ON: frozenset[str] = frozenset(
    feature.id for feature in _FEATURES if feature.always_on
)


class Limits(BaseModel):
    """The `limits` group: quantities, not switches."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sites: int
    benches: int
    expires_at_s: float
    offline_grace_s: float

    @model_validator(mode="after")
    def _positive(self) -> Limits:
        if self.sites < 1 or self.benches < 1:
            raise ValueError(f"a licence for {self.sites} sites and {self.benches} benches sells nothing")
        if self.expires_at_s <= 0.0:
            raise ValueError("expiry must be an absolute time in seconds")
        if self.offline_grace_s < 0.0:
            raise ValueError("offline grace cannot be negative")
        return self


class CustomerConfiguration(BaseModel):
    """What one customer is being sold, before it is signed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    customer: str
    edition: Edition
    enabled: frozenset[str]
    limits: Limits


class ConfigurationInvalid(ValueError):
    """This configuration cannot be delivered, so it will not be signed."""


class UnknownFeature(ConfigurationInvalid):
    """A feature id that is in no catalogue row — a typo, or a renamed feature."""


class MissingDependency(ConfigurationInvalid):
    """A feature was enabled and something it needs was not."""


class NotInEdition(ConfigurationInvalid):
    """The code behind this feature is not in that build."""


class FeatureNotBuilt(ConfigurationInvalid):
    """Catalogued because spec §11.3 promises it; not yet implemented, so not sellable."""


def validate(config: CustomerConfiguration) -> None:
    """Raise a `ConfigurationInvalid` unless every enabled feature could actually be delivered."""
    for feature_id in sorted(config.enabled):
        feature = CATALOGUE.get(feature_id)
        if feature is None:
            raise UnknownFeature(f"There is no feature called {feature_id!r}.")
        if not feature.implemented:
            raise FeatureNotBuilt(
                f"{feature_id!r} is catalogued as {feature.label!r} but is not built yet, so it "
                "cannot be sold."
            )
        if config.edition not in feature.editions:
            raise NotInEdition(
                f"{feature_id!r} is not in the {config.edition} build: the code behind it is not "
                "shipped in that artefact, so no licence can enable it."
            )
    available = config.enabled | ALWAYS_ON
    for feature_id in sorted(config.enabled):
        for needed in sorted(CATALOGUE[feature_id].requires):
            if needed not in available:
                raise MissingDependency(
                    f"{feature_id!r} needs {needed!r}, which this configuration does not enable."
                )


def capabilities_for_configuration(config: CustomerConfiguration) -> frozenset[Capability]:
    """The union of the enabled features' capabilities and the always-on ones. Nothing else."""
    validate(config)
    granted: set[Capability] = set()
    for feature_id in config.enabled | ALWAYS_ON:
        granted |= CATALOGUE[feature_id].capabilities
    return frozenset(granted)


def features_for_edition(
    edition: Edition, *, exclude_groups: frozenset[FeatureGroup] = frozenset()
) -> frozenset[str]:
    """Every implemented, non-always-on feature of `edition`, minus the excluded groups.

    The template below is built from this, and so is "give the customer everything in their
    edition" — the two have to agree, and one function is how.
    """
    return frozenset(
        feature.id
        for feature in _FEATURES
        if feature.implemented
        and not feature.always_on
        and edition in feature.editions
        and feature.group not in exclude_groups
    )


#: A template cannot know when a licence expires, and `Limits` refuses a non-positive expiry
#: rather than treating one as "unset". One second past the epoch is the placeholder: it is a
#: real absolute time, so nothing has to special-case it, and it is already expired, so a
#: template that reached a station by mistake would go to safe mode rather than run forever.
PLACEHOLDER_EXPIRY_S = 1.0

#: What an industrial pilot customer gets: everything the industrial artefact contains except
#: the groups spec §11.4 keeps out of it, and except user-editable setups — an assembly line
#: wants the authored layout, and asking for it back is one `--enable` away.
#:
#: The three excluded groups are empty on an industrial edition today for other reasons —
#: computer control is desktop-only and nothing in `input` or `extras` is built — so the
#: exclusion is forward-looking rather than load-bearing. It stays because Stage 7 builds the
#: projected keyboard, and an industrial template that silently gained it on the day the code
#: landed would be a feature nobody sold.
_INDUSTRIAL_TEMPLATE = CustomerConfiguration(
    customer="<industrial customer>",
    edition=Edition.industrial,
    enabled=features_for_edition(
        Edition.industrial,
        exclude_groups=frozenset(
            {FeatureGroup.computer_control, FeatureGroup.input, FeatureGroup.extras}
        ),
    )
    - {"customization.user_editable_setups"},
    limits=Limits(
        sites=1, benches=1, expires_at_s=PLACEHOLDER_EXPIRY_S, offline_grace_s=30 * 86400.0
    ),
)

_HOME_TEMPLATE = CustomerConfiguration(
    customer="<home customer>",
    edition=Edition.workshop,
    enabled=features_for_edition(Edition.workshop),
    limits=Limits(
        sites=1, benches=1, expires_at_s=PLACEHOLDER_EXPIRY_S, offline_grace_s=30 * 86400.0
    ),
)

TEMPLATES: Mapping[str, CustomerConfiguration] = {
    "industrial": _INDUSTRIAL_TEMPLATE,
    "home": _HOME_TEMPLATE,
}


def capabilities_line(capabilities: frozenset[Capability]) -> str:
    """The one line both `describe` and `describe_licence` write, so they cannot disagree."""
    return "capabilities: " + ", ".join(sorted(str(item) for item in capabilities))


def describe(config: CustomerConfiguration) -> str:
    """The customer-readable summary that travels beside the signature (§11.2).

    It states what is *not* included as well as what is, because a summary that only lists
    inclusions cannot be checked against a sales conversation.
    """
    granted = capabilities_for_configuration(config)
    withheld = sorted(
        feature.id
        for feature in _FEATURES
        if feature.id not in config.enabled and not feature.always_on
    )
    lines = [
        f"customer: {config.customer}",
        f"edition: {config.edition}",
        f"sites: {config.limits.sites}",
        f"benches: {config.limits.benches}",
        f"expires_at_s: {config.limits.expires_at_s}",
        f"offline_grace_s: {config.limits.offline_grace_s}",
        capabilities_line(granted),
        "included:",
        *(f"  {item} — {CATALOGUE[item].label}" for item in sorted(config.enabled | ALWAYS_ON)),
        "not included:",
        *(
            f"  {item} — {CATALOGUE[item].label}"
            + ("" if CATALOGUE[item].implemented else " (catalogued, not built)")
            for item in withheld
        ),
    ]
    return "\n".join(lines) + "\n"


def describe_licence(licence: Licence) -> str:
    """The same summary, regenerated from what was actually signed.

    A licence file whose readable half drifts from its signed half is worse than one with no
    readable half at all, so both are written from `capabilities_line`.
    """
    return "\n".join(
        [
            f"customer: {licence.customer}",
            f"edition: {licence.edition}",
            f"expires_at_s: {licence.expires_at_s}",
            capabilities_line(licence.capabilities),
            "stations: " + ", ".join(sorted(licence.station_ids)),
        ]
    ) + "\n"


__all__ = [
    "ALL_EDITIONS",
    "ALWAYS_ON",
    "CATALOGUE",
    "DESKTOP_EDITIONS",
    "PLACEHOLDER_EXPIRY_S",
    "TEMPLATES",
    "ConfigurationInvalid",
    "CustomerConfiguration",
    "Feature",
    "FeatureGroup",
    "FeatureNotBuilt",
    "Limits",
    "MissingDependency",
    "NotInEdition",
    "UnknownFeature",
    "capabilities_for_configuration",
    "capabilities_line",
    "describe",
    "describe_licence",
    "features_for_edition",
    "validate",
]
