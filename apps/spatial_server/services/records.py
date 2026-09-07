"""Phase 4 record persistence."""

from __future__ import annotations

import json

from apps.spatial_server.context import ServerContext


def persist_phase4_record(context: ServerContext, category: str, record_id: str, payload: object, actor: str = "operator") -> None:
    payload_json = payload.model_dump_json() if hasattr(payload, "model_dump_json") else json.dumps(payload)
    context.phase4_repository.append(category, record_id, payload_json, actor)
