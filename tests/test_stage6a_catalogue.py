"""Stage 6A Task 5: the catalogue, and a tool that cannot sign an incoherent configuration.

Spec §11.2's promise — that a customer cannot be delivered a configuration that does not hang
together — is only true if something refuses. Every test below is about a refusal or about the
paired grant that proves the refusal is discriminating rather than blanket.

The two traps this file is written against:

- **A catalogue that grants nothing.** `capabilities_for_configuration` returning an empty set
  would satisfy every "X is not granted" assertion, so each of those is paired with a set
  equality or a named positive over the same configuration.
- **A summary that drifts from the signature.** The readable half of a licence file is written
  from the same `capabilities_line` as the signed half, and the round-trip test regenerates it
  from the *loaded* licence rather than from the configuration it was built from.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from core.do.tokens import EVERY_CAPABILITY, Capability
from core.editions.catalogue import (
    ALWAYS_ON,
    CATALOGUE,
    DESKTOP_EDITIONS,
    PLACEHOLDER_EXPIRY_S,
    TEMPLATES,
    CustomerConfiguration,
    Feature,
    FeatureGroup,
    FeatureNotBuilt,
    Limits,
    MissingDependency,
    NotInEdition,
    UnknownFeature,
    capabilities_for_configuration,
    capabilities_line,
    describe,
    describe_licence,
    features_for_edition,
    validate,
)
from core.editions.licence import load_licence
from core.editions.manifest import INDUSTRIAL, Edition
from scripts.issue_licence import SECRET_ENV, IssueRefused, configuration_from, issue, main, parser

SECRET = b"a-vendor-signing-secret-32-bytes!"
NOW = 1_700_000_000.0
YEAR = 365 * 86400.0

#: The one capability no feature grants, and the reason. An administrator has it by role; it is
#: not something a customer buys, so a licence that granted it would be a promotion.
UNSOLD_CAPABILITIES = frozenset({Capability.admin_configure})

#: Catalogued, and not yet built. **Empty**, and that is the point of naming it rather than
#: counting: Stage 10 Task 1 landed the edition boundary before any of the code, so `screen_read`
#: and `computer_control` sat here as an unsellable promise for six tasks, and Task 8 emptied the
#: set when the two catalogue rows became `implemented=True`. Kept as an empty frozenset because
#: the next stage that catalogues a row ahead of its code has somewhere to put it, and because a
#: capability quietly rejoining this set is then a diff rather than a number moving.
UNBUILT_CAPABILITIES: frozenset[Capability] = frozenset()


def limits(*, sites: int = 1, benches: int = 1) -> Limits:
    return Limits(
        sites=sites, benches=benches, expires_at_s=NOW + YEAR, offline_grace_s=7 * 86400.0
    )


def configuration(
    enabled: frozenset[str] | set[str], *, edition: Edition = Edition.industrial
) -> CustomerConfiguration:
    return CustomerConfiguration(
        customer="Acme Manufacturing",
        edition=edition,
        enabled=frozenset(enabled),
        limits=limits(),
    )


def everything_in(edition: Edition) -> frozenset[str]:
    """Every implemented, non-always-on feature that edition's artefact contains."""
    return features_for_edition(edition)


def test_the_catalogue_covers_every_spec_group_and_is_the_size_it_looks() -> None:
    """A group with no row is a group of the spec nobody wrote down."""
    groups = {feature.group for feature in CATALOGUE.values()}
    # `limits` deliberately holds no `Feature` — quantities live on `Limits` — so the covered set
    # is every group but that one, asserted as an equality so a silently dropped group fails.
    assert groups == set(FeatureGroup) - {FeatureGroup.limits}
    assert 35 < len(CATALOGUE) < 50, len(CATALOGUE)
    assert len(ALWAYS_ON) == 7, sorted(ALWAYS_ON)
    for feature_id, feature in CATALOGUE.items():
        assert feature_id == feature.id
        assert isinstance(feature, Feature)
        assert feature.label.strip() == feature.label and feature.label != ""

    # A configuration that enables nothing still grants the always-on set, and grants exactly
    # it. Asserted on an *empty* `enabled` deliberately: every other test here enables a feature
    # that happens to grant `surface.write` too, so this is the only place where dropping
    # `ALWAYS_ON` from the union would show up.
    bare = capabilities_for_configuration(configuration(frozenset()))
    expected = {Capability.surface_read, Capability.surface_write}
    assert bare == expected, sorted(bare)
    assert len(bare) == 2


def test_an_unimplemented_feature_cannot_be_enabled() -> None:
    """A licence for a feature with no code behind it is a promise the artefact cannot keep."""
    unbuilt = sorted(item.id for item in CATALOGUE.values() if not item.implemented)
    assert unbuilt == [
        "computer_control.music",
        # `screen_control` and `screen_reading` were here from Stage 10 Task 1 until Task 8 built
        # them. `web_panes` stays: a browser this desk drives itself does not exist.
        "computer_control.web_panes",
        "content.video",
        "developer.sdk",
        "extras.games",
        "input.keyboard_full",
        "input.projected_keyboard",
    ], unbuilt
    for feature_id in ("extras.games", "content.video"):
        edition = Edition.workshop if feature_id == "extras.games" else Edition.industrial
        with pytest.raises(FeatureNotBuilt, match="not built"):
            validate(configuration({feature_id}, edition=edition))
    # Paired positive: an implemented feature in the same group validates, so the refusal is the
    # `implemented` flag and not the group.
    validate(configuration({"content.images"}))
    # And nothing unbuilt claims a capability — that is refused at construction.
    for feature in CATALOGUE.values():
        if not feature.implemented:
            assert feature.capabilities == frozenset(), feature.id


def test_every_implemented_catalogue_capability_exists() -> None:
    """A catalogue naming a renamed capability would silently grant nothing."""
    named: set[Capability] = set()
    for feature in CATALOGUE.values():
        if feature.implemented:
            named |= feature.capabilities
    assert named <= EVERY_CAPABILITY
    for item in named:
        assert isinstance(item, Capability)
    assert len(named) == len(EVERY_CAPABILITY) - len(
        UNSOLD_CAPABILITIES | UNBUILT_CAPABILITIES
    ), sorted(named)


def test_every_capability_appears_in_at_least_one_implemented_feature() -> None:
    """The reverse direction: a capability no feature reaches is ungovernable."""
    reached: set[Capability] = set()
    for feature in CATALOGUE.values():
        if feature.implemented:
            reached |= feature.capabilities
    missing = EVERY_CAPABILITY - reached
    # Named, not counted: both omissions are deliberate and are written down above so that a
    # third has to be argued for rather than absorbed into a threshold.
    assert missing == UNSOLD_CAPABILITIES | UNBUILT_CAPABILITIES, sorted(missing)
    assert Capability.process_launch in reached
    assert Capability.files_delete in reached


def test_always_on_features_cannot_be_disabled() -> None:
    """Passing a core feature to `--disable` is refused, not ignored."""
    args = parser().parse_args(
        [
            "--customer",
            "Acme",
            "--edition",
            "industrial",
            "--template",
            "industrial",
            "--disable",
            "core.projected_surface",
            "--stations",
            "bench-7",
            "--expires",
            str(NOW + YEAR),
            "--out",
            "/dev/null",
        ]
    )
    with pytest.raises(IssueRefused, match="always on"):
        configuration_from(args)
    # Paired positive: a disable of something that *is* optional is honoured, and the result is
    # smaller than the template rather than unchanged.
    args.disable = ["guidance.exploded_view"]
    config = configuration_from(args)
    assert "guidance.exploded_view" not in config.enabled
    assert "guidance.part_highlight" in config.enabled
    # And an always-on feature is granted anyway, because it is not a choice.
    assert Capability.surface_write in capabilities_for_configuration(config)


def test_dependency_validation_rejects_an_incoherent_configuration() -> None:
    """Verification without a procedure runner judges steps nobody is being shown."""
    with pytest.raises(MissingDependency) as raised:
        validate(configuration({"verification.presence_checks"}))
    message = str(raised.value)
    assert "verification.presence_checks" in message
    assert "procedure.sop_runner" in message
    # Paired positive: add the dependency and the same configuration validates.
    validate(configuration({"verification.presence_checks", "procedure.sop_runner"}))
    # A two-deep dependency is checked too: measurement needs the measuring feature as well.
    with pytest.raises(MissingDependency, match="measure_scan.dimensional"):
        validate(configuration({"verification.measurement_checks", "procedure.sop_runner"}))
    validate(
        configuration(
            {
                "verification.measurement_checks",
                "procedure.sop_runner",
                "measure_scan.dimensional",
            }
        )
    )
    # And an unknown id is its own refusal, not a missing dependency.
    with pytest.raises(UnknownFeature, match="no feature called"):
        validate(configuration({"guidance.telepathy"}))


def test_a_feature_absent_from_the_edition_cannot_be_ticked_on() -> None:
    """§11.1's split, at the point where a salesperson would otherwise promise it."""
    with pytest.raises(NotInEdition) as raised:
        validate(configuration({"computer_control.application_launching"}))
    message = str(raised.value)
    assert "not shipped" in message, message
    assert "industrial" in message
    # The message must not read as "the feature is off"; the code is not there at all.
    assert "disabled" not in message
    # Paired positive: the same feature on the edition whose artefact contains it validates.
    validate(configuration({"computer_control.application_launching"}, edition=Edition.workshop))
    assert CATALOGUE["computer_control.application_launching"].editions == DESKTOP_EDITIONS


def test_industrial_template_excludes_computer_control_input_and_extras() -> None:
    template = TEMPLATES["industrial"]
    assert template.edition is Edition.industrial
    excluded = {FeatureGroup.computer_control, FeatureGroup.input, FeatureGroup.extras}
    for feature_id in template.enabled:
        assert CATALOGUE[feature_id].group not in excluded, feature_id
    # All three groups are empty on an industrial edition today for other reasons, so the
    # exclusion above cannot fail yet. What can be asserted now is the mechanism it rides on —
    # dropping a group that *is* populated really drops it — so the day Stage 7 builds the
    # keyboard, the template's exclusion is a rule that already works rather than a hope.
    without_guidance = features_for_edition(
        Edition.industrial, exclude_groups=frozenset({FeatureGroup.guidance})
    )
    assert "guidance.exploded_view" in features_for_edition(Edition.industrial)
    assert "guidance.exploded_view" not in without_guidance
    assert "procedure.sop_runner" in without_guidance
    # Paired positive, bounded both ways: the template does sell a substantial product.
    assert 15 < len(template.enabled) < 30, sorted(template.enabled)
    for expected in (
        "procedure.sop_runner",
        "verification.production_records",
        "guidance.exploded_view",
        "voice.wake_word_offline_stt",
    ):
        assert expected in template.enabled, expected
    validate(template)
    # A template cannot know an expiry, and its placeholder is already in the past — so a
    # template that reached a station by mistake is expired rather than perpetual.
    assert template.limits.expires_at_s == PLACEHOLDER_EXPIRY_S
    assert PLACEHOLDER_EXPIRY_S < NOW


def test_home_template_can_be_restricted_below_the_industrial_set() -> None:
    """The vendor's discretion runs both ways."""
    home = TEMPLATES["home"]
    assert home.edition is Edition.workshop
    assert home.enabled > TEMPLATES["industrial"].enabled
    validate(home)
    restricted = CustomerConfiguration(
        customer="A hobbyist",
        edition=Edition.workshop,
        enabled=frozenset({"guidance.work_instructions", "content.images"}),
        limits=limits(),
    )
    validate(restricted)
    granted = capabilities_for_configuration(restricted)
    assert Capability.verify_record not in granted
    assert Capability.process_launch not in granted
    # Paired positive over the same configuration: reading instructions still works.
    assert Capability.files_read in granted
    assert granted < capabilities_for_configuration(home)


def test_an_industrial_customer_can_be_given_everything_in_their_edition() -> None:
    """The product's configurability claim, tested rather than asserted in prose."""
    everything = everything_in(Edition.industrial)
    assert 15 < len(everything) < 35, sorted(everything)
    config = configuration(everything)
    validate(config)
    granted = capabilities_for_configuration(config)
    # Every capability the industrial artefact contains and sells, and nothing more. The
    # exclusions are the desktop file browser's delete and the application launcher — neither is
    # something an assembly line asked for — and the desk shell, cast panes, host typing and
    # Stage 10's screen reading and screen control, whose modules `manifest.py` excludes from the
    # industrial build, so they cannot be sold there at all.
    assert granted == EVERY_CAPABILITY - UNSOLD_CAPABILITIES - UNBUILT_CAPABILITIES - {
        Capability.process_launch,
        Capability.files_delete,
        Capability.shell_layout,
        Capability.shell_setup,
        Capability.cast_panes,
        Capability.input_inject,
        Capability.screen_read,
        Capability.computer_control,
    }
    assert Capability.process_launch not in granted
    assert Capability.files_delete not in granted
    assert Capability.shell_layout not in granted
    assert Capability.files_list in granted


def test_cloud_ai_is_a_switch_not_a_dependency() -> None:
    """An air-gapped factory is a real customer, and this is the test that keeps them one."""
    everything = everything_in(Edition.workshop)
    cloud = {"voice.cloud_ai_reasoning", "voice.ai_vision"}
    assert cloud <= everything
    # An air-gapped factory does not get the switch at all: the industrial artefact does not
    # contain the client, so the catalogue must not offer the row there either. Checked against
    # the manifest, so the two halves of §11.1 cannot drift apart.
    assert not (cloud & everything_in(Edition.industrial)), sorted(cloud)
    for feature_id in sorted(cloud):
        assert CATALOGUE[feature_id].editions == DESKTOP_EDITIONS, feature_id
        with pytest.raises(NotInEdition):
            validate(configuration({feature_id, "voice.wake_word_offline_stt"}))
    assert INDUSTRIAL.excludes("providers.language.gemini")
    assert INDUSTRIAL.excludes("providers.vision.understanding_gemini")
    # Paired positive over the same predicate: the offline half of voice *is* offered there.
    assert "voice.wake_word_offline_stt" in everything_in(Edition.industrial)
    offline = configuration(everything - cloud, edition=Edition.workshop)
    validate(offline)
    granted = capabilities_for_configuration(offline)
    for feature_id in (
        "voice.wake_word_offline_stt",
        "voice.local_fast_paths",
        "guidance.assembly_steps",
        "guidance.exploded_view",
        "measure_scan.symbols",
        "verification.presence_checks",
    ):
        assert feature_id in offline.enabled, feature_id
        assert CATALOGUE[feature_id].capabilities <= granted, feature_id
    # Nothing offline names a cloud feature in `requires`, which is what makes it a switch.
    for feature in CATALOGUE.values():
        assert not (feature.requires & cloud), feature.id
    # And with the cloud on, the capability set is no larger — the difference is which code runs,
    # not which verbs are permitted. Asserted so "it is a switch" is a fact about the catalogue.
    assert capabilities_for_configuration(configuration(everything, edition=Edition.workshop)) == (
        granted
    )


def test_locked_setups_is_expressible() -> None:
    """§11.3: locked to authored layouts is a feature, not a limitation."""
    everything = everything_in(Edition.industrial)
    locked = configuration(everything - {"customization.user_editable_setups"})
    validate(locked)
    assert "customization.user_editable_setups" not in locked.enabled
    # Authored layouts still work: the always-on projected surface grants the write.
    assert Capability.surface_write in capabilities_for_configuration(locked)
    assert "guidance.part_highlight" in locked.enabled
    # And the industrial template is locked by default, which is the point of the row.
    assert "customization.user_editable_setups" not in TEMPLATES["industrial"].enabled
    assert "customization.user_editable_setups" in TEMPLATES["home"].enabled


def test_issued_licence_capabilities_match_the_configuration_exactly() -> None:
    """Set equality through `sign_licence` / `load_licence`, not containment."""
    config = configuration({"procedure.sop_runner", "verification.presence_checks"})
    expected = capabilities_for_configuration(config)
    licence, wire, _ = issue(
        config,
        secret=SECRET,
        stations=frozenset({"bench-7"}),
        licence_id="lic-42",
        issued_at_s=NOW,
    )
    loaded = load_licence(wire, SECRET, NOW + 60.0, station_id="bench-7")
    assert loaded == licence
    assert loaded.capabilities == expected
    assert Capability.sop_approve not in loaded.capabilities
    assert Capability.verify_record in loaded.capabilities
    assert loaded.expires_at_s == config.limits.expires_at_s


def test_the_licence_carries_a_readable_summary_that_matches_its_capabilities() -> None:
    """A summary that drifts from the signature is worse than none."""
    config = configuration({"procedure.sop_runner", "procedure.role_approvals"})
    _, wire, summary = issue(
        config,
        secret=SECRET,
        stations=frozenset({"bench-7"}),
        licence_id="lic-43",
        issued_at_s=NOW,
    )
    loaded = load_licence(wire, SECRET, NOW + 60.0, station_id="bench-7")
    # Regenerated from what was signed, not from what was asked for.
    regenerated = describe_licence(loaded)
    expected_line = capabilities_line(capabilities_for_configuration(config))
    assert expected_line in regenerated
    assert expected_line in summary
    assert expected_line in describe(config)
    # It is readable: the customer's name, the edition, and both halves of the ledger.
    assert "customer: Acme Manufacturing" in summary
    assert "edition: industrial" in summary
    assert "included:\n" in summary
    assert "not included:\n" in summary
    assert "  procedure.role_approvals — Role-based approvals" in summary
    assert "  extras.games — Games (catalogued, not built)" in summary
    # And it says what was withheld: a capability nobody bought appears in neither line.
    assert "process.launch" not in expected_line
    assert "process.launch" not in regenerated


def test_the_tool_refuses_to_sign_an_invalid_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-zero exit, no output file, and no `--force` anywhere in the parser."""
    monkeypatch.setenv(SECRET_ENV, SECRET.decode("ascii"))
    out = tmp_path / "acme.licence.json"
    argv = [
        "--customer",
        "Acme Manufacturing",
        "--edition",
        "industrial",
        "--enable",
        "verification.presence_checks",
        "--stations",
        "bench-7",
        "--expires",
        str(NOW + YEAR),
        "--issued-at",
        str(NOW),
        "--out",
        str(out),
    ]
    assert main(argv) == 1
    assert not out.exists()

    # Paired positive: add the missing dependency and the same invocation signs and writes.
    assert main([*argv, "--enable", "procedure.sop_runner"]) == 0
    assert out.is_file()
    written = out.read_text(encoding="utf-8")
    assert "procedure.sop_runner" in written
    loaded = load_licence(
        __import__("json").loads(written)["licence"], SECRET, NOW + 60.0, station_id="bench-7"
    )
    assert loaded.capabilities == capabilities_for_configuration(
        configuration({"verification.presence_checks", "procedure.sop_runner"})
    )

    options: set[str] = set()
    for action in parser()._actions:
        options |= set(action.option_strings)
    assert "--force" not in options
    assert not any("force" in option for option in options), sorted(options)
    # Paired positive over the same set, so the assertion is about `--force` and not about an
    # empty parser.
    assert {"--customer", "--edition", "--enable", "--disable", "--stations"} <= options

    # And with no secret in the environment nothing is signed either, however valid the config.
    monkeypatch.delenv(SECRET_ENV)
    second = tmp_path / "second.json"
    assert main([*argv, "--enable", "procedure.sop_runner", "--out", str(second)]) == 1
    assert not second.exists()


def test_limits_are_enforced_at_load_not_only_at_issue() -> None:
    """A licence for one bench, loaded on a second station, is refused."""
    config = configuration({"procedure.sop_runner"})
    _, wire, _ = issue(
        config,
        secret=SECRET,
        stations=frozenset({"bench-7"}),
        licence_id="lic-44",
        issued_at_s=NOW,
    )
    from core.editions.licence import LicenceWrongStation

    with pytest.raises(LicenceWrongStation, match="bench-8"):
        load_licence(wire, SECRET, NOW + 60.0, station_id="bench-8")
    assert load_licence(wire, SECRET, NOW + 60.0, station_id="bench-7").id == "lic-44"
    # And the quantity cannot contradict the list: three stations under two benches is refused
    # at issue, so the two ways of saying "how many desks" cannot disagree.
    args = argparse.Namespace(
        customer="Acme",
        edition="industrial",
        template=None,
        enable=["procedure.sop_runner"],
        disable=[],
        stations="bench-1,bench-2,bench-3",
        expires=NOW + YEAR,
        sites=1,
        benches=2,
        offline_grace_s=86400.0,
        licence_id="lic-45",
        issued_at=NOW,
        out=Path("/dev/null"),
    )
    with pytest.raises(IssueRefused, match="fewer than"):
        configuration_from(args)
    args.benches = 3
    assert configuration_from(args).limits.benches == 3
    assert Limits(sites=1, benches=3, expires_at_s=NOW, offline_grace_s=0.0).benches == 3
    with pytest.raises(ValueError, match="sells nothing"):
        Limits(sites=1, benches=0, expires_at_s=NOW, offline_grace_s=0.0)
