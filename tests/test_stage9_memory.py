"""Stage 9 Task 2 — what the desk remembers, and the one thing memory can do that a record cannot.

Every claim about a skill here goes through a real `DoGateway` with a real `SkillRegistry`, real
tokens and a real `AuditLog`, because the claims worth testing are gateway claims: that reading
back a memory asks nothing and forgetting one asks first, and that both are written down.

The trap this file is written against is that an empty store passes almost anything. `recall`
over a store nobody wrote to returns `()`, and so does a store that dropped every record on the
floor. So each assertion below has a populated case with exact counts on both sides of the
thing being tested.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import ValidationError

from core.agent.memory import (
    UNATTRIBUTED,
    Authorship,
    InMemoryMemories,
    MemoryKind,
    MemoryRecord,
    MemoryStore,
    event_key,
)
from core.agent.skills import (
    BROKER_NAME,
    FORGET_SKILL,
    RECALL_SKILL,
    MemoryBroker,
    register,
)
from core.do.audit import AuditLog
from core.do.brokers import ResourceBroker
from core.do.gateway import DoGateway
from core.do.identity import CredentialRecord, HashedCredentialStore, Role, hash_secret
from core.do.policy import PolicyEngine
from core.do.registry import SkillRegistry, SkillRequest, SkillResult
from core.do.risk import RiskTier
from core.do.session import SessionStore
from core.do.tokens import EVERY_CAPABILITY, Capability, TokenMinter
from core.do.undo import UndoJournal
from core.verify.evidence import EvidenceStore
from core.verify.models import MachineDecider, Outcome, Verdict
from core.verify.record import ProductionRecord, RecordEntry
from core.world.timeline import EventKind, Timeline, TimelineEvent
from tests.test_stage5_5_scan import SERIAL, poll, resolver, scanned

MEMORY_MODULE = Path("core/agent/memory.py")
SECRET = "correct horse battery staple"
CHEAP = 12
TOKEN_SECRET = b"sixteen bytes at least, honestly"
DIGEST = "a" * 64

Argument = str | bool | int | float


def store() -> MemoryStore:
    return MemoryStore(InMemoryMemories())


def spatial(text: str, *, record_id: str, at_s: float = 5.0) -> MemoryRecord:
    return MemoryRecord(
        id=record_id,
        kind=MemoryKind.spatial,
        text=text,
        authored_by=Authorship.operator,
        written_at_s=at_s,
    )


def credentials() -> HashedCredentialStore:
    salt_hex, hash_hex = hash_secret(SECRET, iterations=CHEAP)
    return HashedCredentialStore(
        {
            "who": CredentialRecord(
                salt_hex=salt_hex,
                hash_hex=hash_hex,
                role=Role.operator,
                display_name="Who",
                iterations=CHEAP,
            )
        }
    )


class Desk:
    """A gateway holding a memory broker and nothing else that can act."""

    def __init__(self, tmp_path: Path) -> None:
        self.store = store()
        self.broker = MemoryBroker(self.store)
        self.registry = SkillRegistry()
        register(self.registry)
        self.audit = AuditLog(tmp_path / "audit.jsonl")
        brokers: dict[str, ResourceBroker] = {BROKER_NAME: self.broker}
        self.gateway = DoGateway(
            SessionStore(credentials()),
            TokenMinter(TOKEN_SECRET),
            self.registry,
            PolicyEngine(self.registry, licensed=EVERY_CAPABILITY),
            brokers,
            self.audit,
            UndoJournal(),
        )
        self.session = self.gateway.login("who", SECRET, 0.0)
        _, self.wire = self.gateway.issue_token(self.session.id, 0.0)

    def run(
        self,
        skill: str,
        at_s: float = 1.0,
        *,
        confirmation_id: str | None = None,
        **arguments: Argument,
    ) -> SkillResult:
        request = SkillRequest(
            skill=skill, arguments=arguments, confirmation_id=confirmation_id
        )
        return self.gateway.execute(self.wire, request, at_s)

    def confirmed(self, skill: str, at_s: float, **arguments: Argument) -> SkillResult:
        confirmation = self.gateway.request_confirmation(
            self.session.id, SkillRequest(skill=skill, arguments=arguments), at_s
        )
        return self.run(skill, at_s, confirmation_id=confirmation, **arguments)

    def audit_lines(self, skill: str) -> tuple[dict[str, object], ...]:
        return tuple(line for line in self.audit.read_all() if line.get("skill") == skill)


def test_nothing_recalled_is_a_fact() -> None:
    """A remembered serial is prose. Identifying a unit still takes two agreeing reads."""
    remembering = store()
    remembering.remember(
        MemoryRecord(
            id="mem-serial",
            kind=MemoryKind.episodic,
            text=f"the last unit on this bench was {SERIAL}",
            authored_by=Authorship.model,
            written_at_s=4.0,
        )
    )
    recalled = remembering.recall(SERIAL)
    assert len(recalled) == 1
    assert SERIAL in recalled[0].text

    # The resolver has been handed nothing, and still needs its two reads: a memory naming a
    # serial cannot shorten the count, because there is no path from one to the other.
    resolved = resolver((scanned(SERIAL),), (scanned(SERIAL),))
    first, second = poll(resolved, 2)
    assert first is None
    assert second is not None
    assert second.unit_serial == SERIAL

    # Structural pair: `core/verify/` names nothing in this package, at any scope.
    offenders: list[str] = []
    verify_modules = sorted(Path("core/verify").glob("*.py"))
    for module in verify_modules:
        tree = ast.parse(module.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(
                alias.name.startswith("core.agent") for alias in node.names
            ):
                offenders.append(module.name)
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("core.agent"):
                offenders.append(module.name)
    assert offenders == []
    # Paired positive over the same walk: those files really were read.
    assert len(verify_modules) > 10
    assert "identity.py" in {module.name for module in verify_modules}


def test_a_model_authored_memory_is_marked_as_such() -> None:
    """Prose is allowed. Prose passed off as a measurement is not. §21 item 2, settled."""
    remembering = store()
    remembering.remember(
        MemoryRecord(
            id="mem-model",
            kind=MemoryKind.spatial,
            text="the operator seems to keep the jig on the left",
            authored_by=Authorship.model,
            written_at_s=6.0,
        )
    )
    events = (
        TimelineEvent(kind=EventKind.region_occupied, at_s=1.0, region_id="cell-1"),
        TimelineEvent(kind=EventKind.region_released, at_s=2.0, region_id="cell-1"),
    )
    written = remembering.summarise_timeline(events, now_s=7.0, record_id="mem-summary")
    assert len(written) == 1
    assert written[0].authored_by is Authorship.summariser

    # And the marking survives the trip through the store, which is where it would be lost.
    everything = remembering.all()
    assert len(everything) == 2
    by_id = {record.id: record for record in everything}
    assert by_id["mem-model"].authored_by is Authorship.model
    assert by_id["mem-summary"].authored_by is Authorship.summariser

    marked = {record.id: record.authored_by for record in remembering.recall("")}
    assert marked == {
        "mem-model": Authorship.model,
        "mem-summary": Authorship.summariser,
    }
    assert Authorship.model != Authorship.summariser


def test_a_memory_can_be_forgotten_and_a_record_cannot() -> None:
    """Forgetting is real, and it reaches nothing under a seal."""
    remembering = store()
    remembering.remember(spatial("the jig lives at the back left", record_id="mem-1"))
    remembering.remember(spatial("the bin is under the bench", record_id="mem-2"))
    assert len(remembering.recall("")) == 2

    evidence = EvidenceStore()
    image: NDArray[np.uint8] = np.full((8, 8), 200, dtype=np.uint8)
    reference = evidence.store(image, "full_frame", 1.0)
    record = ProductionRecord(
        unit_serial=SERIAL,
        procedure_id="proc-1",
        procedure_revision="A",
        procedure_digest=DIGEST,
        station_id="bench-1",
        started_at_s=0.0,
    ).append(
        RecordEntry(
            id="entry-1",
            step_id="step-1",
            step_ordinal=1,
            verdict=Verdict(
                outcome=Outcome.PASS,
                decider=MachineDecider(verifier="presence", version="1"),
                calibration_id="cal-1",
                calibration_p95_mm=1.5,
                evidence_hash=reference.hash,
                decided_at_s=1.0,
            ),
            evidence=(reference,),
            started_at_s=0.5,
            completed_at_s=1.0,
            operator_id="who",
        )
    )
    entries_before = len(record.entries)
    bytes_before = evidence.load(reference)

    forgotten = remembering.forget("mem-1", at_s=9.0)
    assert forgotten.existed is True
    remaining = remembering.recall("")
    assert len(remaining) == 1
    assert remaining[0].id == "mem-2"

    # Nothing under the seal moved, and nothing the seal points at moved either.
    assert len(record.entries) == entries_before == 1
    assert record.entries[0].verdict.evidence_hash == reference.hash
    assert evidence.exists(reference.hash) is True
    assert evidence.load(reference) == bytes_before

    # And forgetting something that was never there is not a success.
    absent = remembering.forget("mem-1", at_s=10.0)
    assert absent.existed is False
    assert len(remembering.recall("")) == 1


def test_the_store_holds_no_audio_and_no_frames() -> None:
    """A remembered image is a hash this store did not author."""
    tree = ast.parse(MEMORY_MODULE.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module.split(".")[0])
    assert not {"wave", "soundfile", "numpy", "cv2", "pickle"} & imported, sorted(imported)
    # Paired positive over the same walk: the module really was parsed and really imports the
    # timeline it summarises out of.
    assert "core" in imported
    assert "MemoryStore" in {
        node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
    }

    allowed = ("str", "float", "int", "bool", "MemoryKind", "Authorship", "tuple[str, ...]")
    for name, field in MemoryRecord.model_fields.items():
        annotation = str(field.annotation)
        rendered = annotation.replace("<enum '", "").replace("'>", "")
        assert any(term in rendered for term in allowed), f"{name}: {annotation}"
        assert "ndarray" not in annotation
        assert "bytes" not in annotation

    hashed = MemoryRecord(
        id="mem-hash",
        kind=MemoryKind.spatial,
        text="the photo of the jig",
        authored_by=Authorship.operator,
        written_at_s=1.0,
        content_hashes=("b" * 64,),
    )
    assert hashed.content_hashes == ("b" * 64,)
    assert hashed.subject == UNATTRIBUTED

    with pytest.raises(ValidationError):
        MemoryRecord(
            id="mem-bytes",
            kind=MemoryKind.spatial,
            text="the photo itself",
            authored_by=Authorship.operator,
            written_at_s=1.0,
            content_hashes=("not-a-hash",),
        )
    with pytest.raises(ValidationError):
        MemoryRecord(
            id="mem-blob",
            kind=MemoryKind.spatial,
            text="a frame",
            authored_by=Authorship.operator,
            written_at_s=1.0,
            image=b"\x89PNG",  # type: ignore[call-arg]  # extra="forbid" is the assertion
        )

    # There is no durable kind for a conversation.
    assert {str(kind) for kind in MemoryKind} == {"episodic", "spatial"}


def test_the_timeline_is_not_the_memory() -> None:
    """A summary is derived from events and never a widening of them."""
    timeline = Timeline()
    events = (
        TimelineEvent(kind=EventKind.object_appeared, at_s=1.0, object_id="obj-1"),
        TimelineEvent(kind=EventKind.object_moved, at_s=2.0, object_id="obj-1"),
        TimelineEvent(kind=EventKind.object_lost, at_s=3.5, object_id="obj-1"),
    )
    for event in events:
        timeline.append(event)
    length_before = len(timeline)
    assert length_before == 3

    remembering = store()
    written = remembering.summarise_timeline(timeline.since(0.0), now_s=10.0)
    assert len(timeline) == length_before == 3
    assert len(written) == 1
    summary = written[0]
    assert summary.kind is MemoryKind.episodic
    assert summary.derived_from == tuple(event_key(event) for event in events)
    assert len(summary.derived_from) == 3
    assert "2.5s" in summary.text
    assert "1× object_appeared" in summary.text

    # No events is no memory — a record saying "nothing happened" would be a claim about a
    # window nobody looked at.
    assert remembering.summarise_timeline((), now_s=11.0) == ()
    assert len(remembering.all()) == 1

    # Structural pair: the module cannot append to a timeline, because it never holds one.
    # `Timeline` is not imported and no name here is annotated as one, so the only `append`
    # in the file is onto a local list.
    tree = ast.parse(MEMORY_MODULE.read_text(encoding="utf-8"))
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported_names.update(alias.name for alias in node.names)
    assert "Timeline" not in imported_names
    # Paired positive: the event *type* it summarises really is imported.
    assert {"TimelineEvent", "EventKind"} <= imported_names

    appended_to = {
        ast.unparse(node.func.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "append"
    }
    assert appended_to == {"records"}
    assert "Timeline" not in " ".join(
        ast.unparse(node.annotation)
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign)
    )


def test_core_takes_no_path() -> None:
    """No `Path`, no filename, no open file — bytes leave `core/` over a port."""
    tree = ast.parse(MEMORY_MODULE.read_text(encoding="utf-8"))
    annotations: list[str] = []
    argument_names: list[str] = []
    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
    ]
    for node in functions:
        for argument in (*node.args.args, *node.args.kwonlyargs):
            argument_names.append(argument.arg)
            if argument.annotation is not None:
                annotations.append(ast.unparse(argument.annotation))
        if node.returns is not None:
            annotations.append(ast.unparse(node.returns))
    annotations.extend(
        ast.unparse(annotated.annotation)
        for annotated in ast.walk(tree)
        if isinstance(annotated, ast.AnnAssign)
    )

    assert "Path" not in " ".join(annotations), annotations
    assert not {"path", "filename", "directory", "file"} & set(argument_names)
    # Paired positive over the same walk: the signatures really were read.
    assert len(functions) > 5
    assert "remember" in {node.name for node in functions}
    assert any("MemoryRecord" in annotation for annotation in annotations)


def test_the_legacy_spatial_memory_is_resolved() -> None:
    """Revision item 3, by name: option (a) — the module is gone, and `core.memory` points here."""
    assert not Path("core/memory/spatial_memory.py").exists()

    import core.memory as legacy

    assert legacy.MemoryStore is MemoryStore
    assert legacy.MemoryRecord is MemoryRecord
    assert legacy.MemoryKind is MemoryKind
    assert MemoryKind.spatial in set(MemoryKind)
    # The one concept the deleted module held is now a record kind, not a second store.
    remembering = store()
    remembering.remember(spatial("the screwdriver lives in the left drawer", record_id="mem-1"))
    found = remembering.recall("screwdriver", kind=MemoryKind.spatial)
    assert len(found) == 1
    assert remembering.recall("screwdriver", kind=MemoryKind.episodic) == ()


def test_forgetting_is_audited_and_asks(tmp_path: Path) -> None:
    """`memory.recall` asks nothing; `memory.forget` asks first, and both are written down."""
    desk = Desk(tmp_path)
    desk.store.remember(spatial("the jig lives at the back left", record_id="mem-1"))

    assert desk.registry.get(RECALL_SKILL).tier is RiskTier.info
    assert desk.registry.get(FORGET_SKILL).tier is RiskTier.consequential
    # Reading and forgetting are separate capabilities, so a licence may grant one alone.
    assert desk.registry.get(RECALL_SKILL).capabilities == frozenset(
        {Capability.memory_read}
    )
    assert desk.registry.get(FORGET_SKILL).capabilities == frozenset(
        {Capability.memory_write}
    )

    reading = desk.run(RECALL_SKILL, 1.0, query="jig", kind="")
    assert reading.ok is True
    records = reading.data["records"]
    assert isinstance(records, list)  # a runtime type guard over the wire payload
    assert len(records) == 1
    assert records[0]["authored_by"] == "operator"

    refused = desk.run(FORGET_SKILL, 2.0, record_id="mem-1")
    assert refused.ok is False
    assert "confirm" in refused.summary.lower()
    # The refusal changed nothing: the record is still there to forget.
    assert len(desk.store.recall("")) == 1
    denials = desk.audit_lines(FORGET_SKILL)
    assert len(denials) == 1
    assert denials[0]["allowed"] is False

    forgotten = desk.confirmed(FORGET_SKILL, 3.0, record_id="mem-1")
    assert forgotten.ok is True
    assert desk.store.recall("") == ()
    lines = desk.audit_lines(FORGET_SKILL)
    assert len(lines) == 3
    assert [line["event"] for line in lines] == [
        "execute",
        "confirmation_issued",
        "execute",
    ]
    assert [line["allowed"] for line in lines] == [False, True, True]
    assert len(desk.audit_lines(RECALL_SKILL)) == 1

    # And a skill cannot forget what was never remembered.
    missing = desk.confirmed(FORGET_SKILL, 4.0, record_id="mem-9")
    assert missing.ok is False
    assert "mem-9" in missing.summary
