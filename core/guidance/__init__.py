"""Guidance: work instructions projected onto the bench.

Given a procedure, a step ordinal and what the desk can see, the projected scene is a pure
function. Nothing here decides *when* to advance — that is the SOP host's job, reached
through the `ProcedureHost` port — and nothing here talks to a model.
"""

from __future__ import annotations

from core.guidance.catalogue import PartCatalogue
from core.guidance.exploded import ExplodedItem, ExplodedLayout, LayoutImpossible, explode
from core.guidance.geometry import CadUnavailable, import_part_outline, simplify_polygon
from core.guidance.loader import (
    ProcedureInvalid,
    load_procedure,
    load_procedure_file,
    procedure_digest,
)
from core.guidance.models import (
    Callout,
    CalloutKind,
    ExpectedObservation,
    ObservationKind,
    Part,
    PartId,
    PartState,
    Point,
    Procedure,
    ProcedureStep,
    StepId,
    polygon_is_simple,
)

__all__ = [
    "CadUnavailable",
    "Callout",
    "CalloutKind",
    "ExpectedObservation",
    "ExplodedItem",
    "ExplodedLayout",
    "LayoutImpossible",
    "ObservationKind",
    "Part",
    "PartCatalogue",
    "PartId",
    "PartState",
    "Point",
    "Procedure",
    "ProcedureInvalid",
    "ProcedureStep",
    "StepId",
    "explode",
    "import_part_outline",
    "load_procedure",
    "load_procedure_file",
    "polygon_is_simple",
    "procedure_digest",
    "simplify_polygon",
]
