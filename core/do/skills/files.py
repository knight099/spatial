"""File skills over `FileBroker`.

`files.write` and `files.delete` are `consequential`: they need a confirmation and
they get no undo, because the thing that makes a tier honest is that its promise is
enforced, and "we can un-delete that" is not a promise this system can keep.

`files.open` is `reversible` and its reversal is `files.close` — opening a file on
the desk puts a panel up, and taking the panel down is a real undo.
"""

from __future__ import annotations

from core.do.brokers.files import FileBroker
from core.do.registry import (
    SkillContext,
    SkillRegistry,
    SkillRequest,
    SkillResult,
    SkillSpec,
)
from core.do.risk import RiskTier
from core.do.tokens import Capability
from core.do.undo import Reversal

_MAX_PREVIEW_CHARS = 4000


def _broker(context: SkillContext) -> FileBroker:
    broker = context.brokers.get("files")
    if not isinstance(broker, FileBroker):
        # A LookupError, not a TypeError: the gateway turns this into a refusal an
        # operator can read, and a TypeError would surface as a crash.
        raise LookupError("This desk has no file broker")  # noqa: TRY004
    return broker


def list_files(context: SkillContext, request: SkillRequest) -> SkillResult:
    handles = _broker(context).surface(context.session.id)
    return SkillResult(
        ok=True,
        summary=f"{len(handles)} file(s) available",
        data={"files": [handle.model_dump(mode="json") for handle in handles]},
    )


def read_file(context: SkillContext, request: SkillRequest) -> SkillResult:
    handle_id = str(request.arguments["handle_id"])
    raw = _broker(context).read(context.session.id, handle_id)
    # Decoded leniently and truncated: the caller is a panel or a model, and a
    # decode error is not a reason to fail a read of a mostly-text file.
    text = raw.decode("utf-8", errors="replace")[:_MAX_PREVIEW_CHARS]
    return SkillResult(
        ok=True,
        summary=f"Read {len(raw)} bytes",
        data={"text": text, "bytes": len(raw), "truncated": len(raw) > _MAX_PREVIEW_CHARS},
    )


def open_file(context: SkillContext, request: SkillRequest) -> SkillResult:
    handle_id = str(request.arguments["handle_id"])
    # Opening is surfacing: the file becomes a thing on the desk, and closing it is
    # the reversal. Nothing is launched — that would be the process broker's job.
    handle = next(
        (
            item
            for item in _broker(context).surface(context.session.id)
            if item.id == handle_id
        ),
        None,
    )
    opened = handle.display_name if handle is not None else handle_id
    return SkillResult(ok=True, summary=f"Opened {opened}", data={"handle_id": handle_id})


def close_file(context: SkillContext, request: SkillRequest) -> SkillResult:
    handle_id = str(request.arguments["handle_id"])
    return SkillResult(ok=True, summary="Closed the file", data={"handle_id": handle_id})


def write_file(context: SkillContext, request: SkillRequest) -> SkillResult:
    handle_id = str(request.arguments["handle_id"])
    text = str(request.arguments["text"])
    handle = _broker(context).write(context.session.id, handle_id, text.encode("utf-8"))
    return SkillResult(
        ok=True,
        summary=f"Wrote {handle.size_bytes} bytes to {handle.display_name}",
        data={"handle_id": handle.id, "size_bytes": handle.size_bytes},
    )


def delete_file(context: SkillContext, request: SkillRequest) -> SkillResult:
    handle_id = str(request.arguments["handle_id"])
    _broker(context).delete(context.session.id, handle_id)
    return SkillResult(ok=True, summary="Deleted the file", data={"handle_id": handle_id})


def _reverse_open(request: SkillRequest, result: SkillResult) -> Reversal | None:
    return Reversal(
        skill="files.close",
        arguments={"handle_id": str(request.arguments["handle_id"])},
        label="close that file again",
    )


def _reverse_close(request: SkillRequest, result: SkillResult) -> Reversal | None:
    return Reversal(
        skill="files.open",
        arguments={"handle_id": str(request.arguments["handle_id"])},
        label="open that file again",
    )


def register(registry: SkillRegistry) -> None:
    registry.register(
        SkillSpec(
            name="files.list",
            tier=RiskTier.info,
            capabilities=frozenset({Capability.files_list}),
            argument_schema={},
            handler=list_files,
            description="List the files this desk can reach.",
        )
    )
    registry.register(
        SkillSpec(
            name="files.read",
            tier=RiskTier.info,
            capabilities=frozenset({Capability.files_read}),
            argument_schema={"handle_id": str},
            handler=read_file,
            description="Read a file's text.",
        )
    )
    registry.register(
        SkillSpec(
            name="files.open",
            tier=RiskTier.reversible,
            capabilities=frozenset({Capability.files_read}),
            argument_schema={"handle_id": str},
            handler=open_file,
            description="Put a file on the desk.",
            reverser=_reverse_open,
        )
    )
    registry.register(
        SkillSpec(
            name="files.close",
            tier=RiskTier.reversible,
            capabilities=frozenset({Capability.files_read}),
            argument_schema={"handle_id": str},
            handler=close_file,
            description="Take a file off the desk.",
            reverser=_reverse_close,
        )
    )
    registry.register(
        SkillSpec(
            name="files.write",
            tier=RiskTier.consequential,
            capabilities=frozenset({Capability.files_write}),
            argument_schema={"handle_id": str, "text": str},
            handler=write_file,
            description="Replace a file's contents.",
        )
    )
    registry.register(
        SkillSpec(
            name="files.delete",
            tier=RiskTier.consequential,
            capabilities=frozenset({Capability.files_delete}),
            argument_schema={"handle_id": str},
            handler=delete_file,
            description="Delete a file.",
        )
    )
