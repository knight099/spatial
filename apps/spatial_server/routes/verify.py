"""Production records over HTTP — reads only.

The four endpoints the plan first named — `POST /api/verify/unit`, `/check`, `/resolve`,
`/seal` — are deliberately absent, for the reason `POST /api/guidance/load` is absent.
Starting a unit, judging a step, signing a resolution and sealing a record all act on the
host, and nothing acts except through `DoGateway`; `routes/do.py` is the only route module
that acts. They are the `verify.start_unit`, `verify.check`, `verify.resolve` and
`verify.seal` skills, so there is one authorisation path, one audit line, and a confirmation
where the tier asks for one. `tests/test_server.py` asserts the four are not routes.

What is left is a read of what this process holds: the unit being recorded, and the records
for one serial. A record is returned whole, including its seal, because a caller that cannot
see the seal cannot check it — and `verify_seal` needs the bytes, not a summary of them.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from apps.spatial_server.context import ServerContext, get_context
from apps.spatial_server.verify_runtime import verification_service

router = APIRouter()


@router.get("/api/verify/state")
async def verify_state(
    context: Annotated[ServerContext, Depends(get_context)],
) -> dict[str, object]:
    """What this station is recording, or that it is recording nothing.

    `200` with `recording: false` rather than a `404`: a station between units is a normal
    station, and an error code would read to a dashboard as a fault. `can_seal` is answered
    here rather than discovered when a seal is refused.
    """
    service = verification_service(context)
    record = service.current_record
    if record is None:
        return {
            "recording": False,
            "station_id": service.station_id,
            "can_seal": service.can_seal,
        }
    summary = record.summary()
    return {
        "recording": True,
        "station_id": service.station_id,
        "can_seal": service.can_seal,
        "record_id": record.id,
        "unit_serial": record.unit_serial,
        "procedure_id": record.procedure_id,
        "procedure_revision": record.procedure_revision,
        "procedure_digest": record.procedure_digest,
        "sealed": record.sealed,
        "entries": summary.total,
        "machine_pass": summary.machine_pass,
        "operator_resolved": summary.operator_resolved,
        "fail": summary.fail,
        "uncertain": summary.uncertain,
        # Never a boolean: `overall` is `PASS`, `FAIL` or `UNCERTAIN`, and an empty record
        # has not passed. A dashboard rendering a tick from a truthy value would be reading
        # the one collapse this whole package exists to prevent.
        "overall": summary.overall.value,
        # Counted, never collapsed to "has defects": a cosmetic defect and a safety one are
        # different facts about the unit, and only one of them can refuse a seal.
        "defects_open": summary.defects_open,
        "defects_by_severity": {
            severity.value: count for severity, count in summary.defects_by_severity.items()
        },
        # Which defects refuse the seal, so a station learns it before `verify.seal` refuses.
        # What each defect *is* comes back whole from `/api/verify/record/{serial}`, inside
        # the seal — this route counts; it does not summarise a defect away.
        "seal_blocked_by": [defect.id for defect in record.defect_log.blocking()],
    }


@router.get("/api/verify/record/{unit_serial}")
async def verify_record(
    context: Annotated[ServerContext, Depends(get_context)], unit_serial: str
) -> dict[str, object]:
    """Every record stored for one serial, newest last. `404` if there are none.

    Plural, because a serial can have more than one record: a unit reworked at a second
    station has a record from each, and returning only one would hide the other.
    """
    records = context.verify.records.load_by_serial(unit_serial)
    if not records:
        raise HTTPException(status_code=404, detail=f"No record is stored for {unit_serial!r}.")
    return {
        "unit_serial": unit_serial,
        "records": [record.model_dump(mode="json") for record in records],
    }
