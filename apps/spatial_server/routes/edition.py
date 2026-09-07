"""What this artefact is, and what its licence still permits. One route, and it reads.

Stage 6A could answer both questions in-process — `current_edition()` reads the stamp, and
`LicenceState` holds the licence — and over HTTP it could answer neither. An auditor at the
bench had to take the edition from a build record and the licence from the file, which is
exactly the pair of facts a station should be able to state about itself.

Three decisions are visible here.

**It reads and it cannot act.** There is no `POST /api/edition/licence`: renewing a licence
replaces a file and restarts a desk, and a route that swapped one mid-shift would be the one
thing `PolicyEngine.narrow_licence` exists to prevent. `tests/test_server.py` asserts the
absence.

**It needs a session.** The response names the customer, the benches the licence covers and
the capability set this desk holds — an inventory of what the station may do. That is not
something anything which can reach the port should be able to enumerate. `SessionDep` already
depends on the gateway, so an uncommissioned desk answers 503 here for the same reason
`/api/do/*` does.

**The licence is read from the one place that holds it.** `context.do.licence` is the
`LicenceState` the gateway was built with, and `capabilities` is `policy.licensed` — what
actually binds, rather than a second computation of what ought to. A desk with no
`licence_path` reports `licence_configured: false` and its capabilities all the same: nothing
is in safe mode, and saying so is not the same as claiming a licence.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from apps.spatial_server.auth import GatewayDep, SessionDep
from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.do_runtime import build_edition
from core.config import settings
from core.editions import UnstampedBuild, read_stamp, stamp_path

router = APIRouter()


def _artefact() -> dict[str, object]:
    """The stamp, or the reason there is none. Never a bare edition with no provenance."""
    try:
        stamp = read_stamp(stamp_path())
    except UnstampedBuild as unstamped:
        # The same fallback the gateway uses, from the same function, so a source checkout
        # cannot describe itself one way here and another way to the policy engine.
        return {
            "edition": str(build_edition()),
            "stamped": False,
            "version": None,
            "built_at_s": None,
            "unstamped_reason": str(unstamped),
        }
    return {
        "edition": str(stamp.edition),
        "stamped": True,
        "version": stamp.version,
        "built_at_s": stamp.built_at_s,
        "unstamped_reason": None,
    }


@router.get("/api/edition/state")
async def edition_state(
    session: SessionDep,
    gateway: GatewayDep,
    context: Annotated[ServerContext, Depends(get_context)],
) -> dict[str, object]:
    """What this desk is, what it was sold, and what it may do right now.

    `licence` is `null` whenever no licence is in force — never configured, or configured and
    refused. `safe_mode` says which of those it is, because "this desk was never licensed" and
    "this desk's licence expired an hour ago" are answers an auditor cannot afford to confuse.
    """
    licence_state = context.do.licence
    licence = licence_state.licence if licence_state is not None else None
    safe_mode = licence_state.safe_mode if licence_state is not None else None
    return {
        **_artefact(),
        "station_id": settings.verify_station_id,
        "asked_by": session.principal.id,
        "licence_configured": settings.licence_path is not None,
        "licence": None
        if licence is None
        else {
            "id": licence.id,
            "customer": licence.customer,
            "edition": str(licence.edition),
            "issued_at_s": licence.issued_at_s,
            "expires_at_s": licence.expires_at_s,
            "station_ids": sorted(licence.station_ids),
        },
        "safe_mode": None
        if safe_mode is None
        else {"reason": safe_mode.reason, "read_only": safe_mode.read_only},
        # What binds, not what ought to: this is the set every token is minted from.
        "capabilities": sorted(str(capability) for capability in gateway.policy.licensed),
    }
