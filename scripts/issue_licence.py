#!/usr/bin/env python3
"""Sign one customer's licence, or refuse and say why.

    SPATIAL_LICENCE_SECRET=... python3 scripts/issue_licence.py \
        --customer "Acme Manufacturing" --edition industrial --template industrial \
        --disable customization.user_editable_setups \
        --stations bench-7,bench-8 --expires 1735689600 --out acme.licence.json

It prints the whole configuration — what the customer will have and what they will not — and
only then signs. There is deliberately no `--force`: the refusals in `core.editions.catalogue`
exist because an incoherent configuration cannot be delivered, and an override would turn every
one of them into a warning. A configuration that ought to be signable is made signable by
naming the missing feature, not by suppressing the check.

The signing secret comes from `SPATIAL_LICENCE_SECRET` and has no default. A vendor tool with a
built-in key is a vendor whose licences anyone can mint.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from core.editions.catalogue import (
    ALWAYS_ON,
    CATALOGUE,
    TEMPLATES,
    ConfigurationInvalid,
    CustomerConfiguration,
    Limits,
    capabilities_for_configuration,
    describe,
)
from core.editions.licence import Licence, sign_licence
from core.editions.manifest import Edition

SECRET_ENV = "SPATIAL_LICENCE_SECRET"


class IssueRefused(Exception):
    """Nothing was signed and nothing was written."""


def parser() -> argparse.ArgumentParser:
    """The CLI's own parser, exposed so a test can assert `--force` is not among its options."""
    argument_parser = argparse.ArgumentParser(
        prog="issue_licence", description="Issue a signed customer licence."
    )
    argument_parser.add_argument("--customer", required=True)
    argument_parser.add_argument(
        "--edition", required=True, choices=[item.value for item in Edition]
    )
    argument_parser.add_argument("--template", default=None, choices=sorted(TEMPLATES))
    argument_parser.add_argument("--enable", action="append", default=[], metavar="FEATURE_ID")
    argument_parser.add_argument("--disable", action="append", default=[], metavar="FEATURE_ID")
    argument_parser.add_argument("--stations", required=True, help="comma-separated station ids")
    argument_parser.add_argument("--expires", required=True, type=float, help="absolute seconds")
    argument_parser.add_argument("--sites", type=int, default=1)
    argument_parser.add_argument("--benches", type=int, default=None)
    argument_parser.add_argument("--offline-grace-s", type=float, default=30 * 86400.0)
    argument_parser.add_argument("--licence-id", default=None)
    argument_parser.add_argument("--issued-at", type=float, default=None)
    argument_parser.add_argument("--out", required=True, type=Path)
    return argument_parser


def configuration_from(args: argparse.Namespace) -> CustomerConfiguration:
    """Apply the template, then the enables, then the disables. Refuses a core disable."""
    edition = Edition(args.edition)
    enabled: set[str] = set()
    if args.template is not None:
        template = TEMPLATES[args.template]
        if template.edition is not edition:
            raise IssueRefused(
                f"The {args.template!r} template is for the {template.edition} edition, and this "
                f"licence is for {edition}. Name the matching template or none."
            )
        enabled |= set(template.enabled)
    enabled |= set(args.enable)
    for feature_id in args.disable:
        if feature_id in ALWAYS_ON:
            raise IssueRefused(
                f"{feature_id!r} is always on: it is part of what makes the desk a desk, so it "
                "cannot be sold separately or withheld."
            )
        if feature_id not in CATALOGUE:
            raise IssueRefused(f"There is no feature called {feature_id!r} to disable.")
        enabled.discard(feature_id)
    stations = frozenset(item.strip() for item in args.stations.split(",") if item.strip())
    if not stations:
        raise IssueRefused("A licence names its stations; --stations was empty.")
    benches = args.benches if args.benches is not None else len(stations)
    if benches < len(stations):
        raise IssueRefused(
            f"--benches {benches} is fewer than the {len(stations)} stations named, so the licence "
            "would contradict itself."
        )
    return CustomerConfiguration(
        customer=args.customer,
        edition=edition,
        enabled=frozenset(enabled),
        limits=Limits(
            sites=args.sites,
            benches=benches,
            expires_at_s=args.expires,
            offline_grace_s=args.offline_grace_s,
        ),
    )


def issue(
    config: CustomerConfiguration,
    *,
    secret: bytes,
    stations: frozenset[str],
    licence_id: str,
    issued_at_s: float,
) -> tuple[Licence, str, str]:
    """Validate, summarise and sign. Returns the licence, its wire form and its summary."""
    capabilities = capabilities_for_configuration(config)  # raises `ConfigurationInvalid`
    licence = Licence(
        id=licence_id,
        customer=config.customer,
        edition=config.edition,
        capabilities=capabilities,
        station_ids=stations,
        issued_at_s=issued_at_s,
        expires_at_s=config.limits.expires_at_s,
    )
    return licence, sign_licence(licence, secret), describe(config)


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        config = configuration_from(args)
        stations = frozenset(item.strip() for item in args.stations.split(",") if item.strip())
        secret = os.environ.get(SECRET_ENV, "").encode("utf-8")
        if len(secret) < 16:
            raise IssueRefused(
                f"Set {SECRET_ENV} to the vendor signing secret (at least 16 bytes). There is no "
                "default, deliberately."
            )
        issued_at_s = args.issued_at if args.issued_at is not None else time.time()
        licence, wire, summary = issue(
            config,
            secret=secret,
            stations=stations,
            licence_id=args.licence_id or f"lic-{int(issued_at_s)}",
            issued_at_s=issued_at_s,
        )
    except (ConfigurationInvalid, IssueRefused, ValueError) as refusal:
        # Nothing is written on a refusal: a half-written licence file is one somebody sends.
        print(f"refused: {refusal}", file=sys.stderr)
        return 1

    print(summary, end="")
    args.out.write_text(
        json.dumps({"licence": wire, "summary": summary, "id": licence.id}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"signed:   {licence.id} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
