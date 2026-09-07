from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, Field

from core.calibration.models import PlanarCalibration
from core.world.registries import ProjectorDescriptor


class ProjectorOutputReadiness(BaseModel):
    projector_id: str
    connected: bool
    calibration_id: str | None = None
    desk_id: str | None = None
    status: Literal["ready", "blocked"] = "blocked"
    blockers: list[str] = Field(default_factory=list)


class MultiProjectorOutputDiagnostics(BaseModel):
    """Fail-safe planning status; this model does not drive physical projector output."""

    output_enabled: bool = False
    fail_safe_active: bool = True
    connected_projector_count: int = 0
    calibrated_projector_count: int = 0
    ready_projector_count: int = 0
    shared_desk_id: str | None = None
    active_calibration_ids: dict[str, str] = Field(default_factory=dict)
    blockers: list[str] = Field(default_factory=list)
    projectors: list[ProjectorOutputReadiness] = Field(default_factory=list)


class MultiProjectorOutputSafetyPlanner:
    """Evaluates calibration coverage without enabling unsafe multi-projector output."""

    def evaluate(
        self,
        projectors: list[ProjectorDescriptor],
        calibrations: list[PlanarCalibration],
        output_enabled: bool = False,
        active_calibration_ids: dict[str, str] | None = None,
    ) -> MultiProjectorOutputDiagnostics:
        selected_calibrations = active_calibration_ids or {}
        connected = sorted((projector for projector in projectors if projector.connected), key=lambda item: item.id)
        calibrations_by_projector: dict[str, list[PlanarCalibration]] = defaultdict(list)
        for calibration in calibrations:
            calibrations_by_projector[calibration.projector_id].append(calibration)
        readiness: list[ProjectorOutputReadiness] = []
        shared_desk_ids: set[str] = set()
        for projector in connected:
            matches = sorted(calibrations_by_projector.get(projector.id, []), key=lambda item: item.created_at, reverse=True)
            if not matches:
                readiness.append(
                    ProjectorOutputReadiness(
                        projector_id=projector.id,
                        connected=True,
                        blockers=["No active planar calibration is saved for this projector"],
                    )
                )
                continue
            selected_calibration_id = selected_calibrations.get(projector.id)
            if selected_calibration_id is not None:
                selected_calibration = next((item for item in matches if item.id == selected_calibration_id), None)
                if selected_calibration is None:
                    readiness.append(
                        ProjectorOutputReadiness(
                            projector_id=projector.id,
                            connected=True,
                            blockers=["The selected active calibration is not saved for this projector"],
                        )
                    )
                    continue
                calibration = selected_calibration
            elif len(matches) > 1:
                readiness.append(
                    ProjectorOutputReadiness(
                        projector_id=projector.id,
                        connected=True,
                        blockers=["Multiple planar calibrations exist; choose one explicit active calibration before output"],
                    )
                )
                continue
            else:
                calibration = matches[0]
            shared_desk_ids.add(calibration.desk_id)
            projector_blockers = [] if output_enabled else ["Physical projector output is disabled by the fail-safe policy"]
            readiness.append(
                ProjectorOutputReadiness(
                    projector_id=projector.id,
                    connected=True,
                    calibration_id=calibration.id,
                    desk_id=calibration.desk_id,
                    status="ready" if not projector_blockers else "blocked",
                    blockers=projector_blockers,
                )
            )
        blockers: list[str] = []
        if not connected:
            blockers.append("No connected projectors are registered")
        if not output_enabled:
            blockers.append("Physical projector output is disabled by the fail-safe policy")
        if len(shared_desk_ids) > 1:
            blockers.append("Calibrated projectors do not share one desk coordinate frame")
        if len(connected) > 1:
            blockers.append("Multi-projector scheduling, masks, overlap blending, and physical validation are required before output")
        if blockers:
            readiness = [
                item.model_copy(update={"status": "blocked", "blockers": [*item.blockers, *blockers]})
                if item.status == "ready"
                else item
                for item in readiness
            ]
        calibrated_count = sum(item.calibration_id is not None for item in readiness)
        ready_count = sum(item.status == "ready" for item in readiness)
        return MultiProjectorOutputDiagnostics(
            output_enabled=output_enabled,
            fail_safe_active=ready_count == 0,
            connected_projector_count=len(connected),
            calibrated_projector_count=calibrated_count,
            ready_projector_count=ready_count,
            shared_desk_id=next(iter(shared_desk_ids)) if len(shared_desk_ids) == 1 else None,
            active_calibration_ids=dict(sorted(selected_calibrations.items())),
            blockers=blockers,
            projectors=readiness,
        )
