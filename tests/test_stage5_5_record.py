"""Stage 5.5 Task 6: the sealed, append-only production record.

Four claims carry the file, and each is a thing an auditor would ask:

- **A record with a failure, or with anything unresolved, has not passed** — and neither has an
  empty one. A later `PASS` cannot paper over an earlier `UNCERTAIN`.
- **A machine pass and an operator resolution are counted apart.** Spec §7: comparing two
  stations means seeing how often the desk deferred to a person.
- **The seal notices.** One flipped character, two entries swapped, a re-encoded document: the
  first two must fail verification and the third must not, or the seal is decoration.
- **Storage cannot quietly replace a sealed record.** The append-only rule has to survive a
  round trip through a backend, including the real file broker.
"""

from __future__ import annotations

import json

import pytest

from core.do.brokers.files import FileBroker
from core.do.identity import Role
from core.verify.evidence import EvidenceRef
from core.verify.models import (
    MachineDecider,
    Measurement,
    OperatorDecider,
    Outcome,
    UncertainReason,
    Verdict,
)
from core.verify.persistence import (
    BrokeredRecords,
    InMemoryRecords,
    ProductionRecordStore,
    RecordConflict,
)
from core.verify.record import (
    ProductionRecord,
    RecordEntry,
    RecordSealed,
    seal,
    verify_seal,
)

SECRET = b"a-station-secret-that-lives-outside-core"
OTHER_SECRET = b"a-different-station-secret"
DIGEST = "7" * 64
EVIDENCE_HASH = "b" * 64
NOW_S = 1000.0
P95_MM = 1.5


def machine_verdict(
    outcome: Outcome = Outcome.PASS,
    *,
    reason: UncertainReason | None = None,
    at_s: float = NOW_S,
) -> Verdict:
    return Verdict(
        outcome=outcome,
        decider=MachineDecider(verifier="presence", version="1.0"),
        reason=reason,
        measurement=Measurement(value=59.4, unit="mm", target=60.0, tolerance=1.0),
        calibration_id="cal-verify",
        calibration_p95_mm=P95_MM,
        evidence_hash=EVIDENCE_HASH,
        decided_at_s=at_s,
    )


def operator_verdict(outcome: Outcome = Outcome.PASS) -> Verdict:
    return Verdict(
        outcome=outcome,
        decider=OperatorDecider(
            principal_id="lin", role=Role.approver, note="looked at it; the stem is seated"
        ),
        calibration_id="cal-verify",
        calibration_p95_mm=P95_MM,
        evidence_hash=EVIDENCE_HASH,
        decided_at_s=NOW_S + 30.0,
    )


def entry(
    step_id: str,
    ordinal: int,
    verdict: Verdict,
    *,
    entry_id: str | None = None,
    evidence: tuple[EvidenceRef, ...] = (),
) -> RecordEntry:
    return RecordEntry(
        **({"id": entry_id} if entry_id is not None else {}),
        step_id=step_id,
        step_ordinal=ordinal,
        verdict=verdict,
        evidence=evidence,
        started_at_s=NOW_S,
        completed_at_s=NOW_S + 12.0,
        operator_id="sam",
    )


def empty_record() -> ProductionRecord:
    return ProductionRecord(
        id="rec-1",
        unit_serial="SN-00042",
        procedure_id="valve-assembly",
        procedure_revision="C",
        procedure_digest=DIGEST,
        station_id="bench-1",
        started_at_s=NOW_S,
    )


def record_with(*entries: RecordEntry) -> ProductionRecord:
    record = empty_record()
    for item in entries:
        record = record.append(item)
    return record


def test_an_empty_record_has_not_passed() -> None:
    """A vacuous `PASS` is the exact shape of a check that reads as success unexercised."""
    summary = empty_record().summary()
    assert summary.overall is Outcome.UNCERTAIN
    assert summary.total == 0
    assert (summary.machine_pass, summary.operator_resolved, summary.fail) == (0, 0, 0)


def test_overall_is_fail_if_any_step_failed() -> None:
    """Even when the last step passed: a unit is not rescued by finishing well."""
    record = record_with(
        entry("s1", 1, machine_verdict()),
        entry("s2", 2, machine_verdict(Outcome.FAIL)),
        entry("s3", 3, machine_verdict()),
    )
    summary = record.summary()
    assert summary.overall is Outcome.FAIL
    assert summary.total == 3
    assert summary.fail == 1
    assert summary.machine_pass == 2
    assert summary.uncertain == 0


def test_overall_is_uncertain_if_any_step_is_unresolved() -> None:
    """An `UNCERTAIN` step cannot be papered over by the passes on either side of it."""
    record = record_with(
        entry("s1", 1, machine_verdict()),
        entry("s2", 2, machine_verdict(Outcome.UNCERTAIN, reason=UncertainReason.occluded)),
        entry("s3", 3, machine_verdict()),
    )
    summary = record.summary()
    assert summary.overall is Outcome.UNCERTAIN
    assert summary.uncertain == 1
    assert summary.machine_pass == 2
    assert summary.fail == 0
    # And resolving it is what changes the answer — not deleting it.
    resolved = record.append(entry("s2", 2, operator_verdict()))
    assert resolved.summary().overall is Outcome.UNCERTAIN  # the UNCERTAIN entry is still there


def test_operator_resolutions_are_counted_separately_from_machine_passes() -> None:
    """An auditor comparing stations needs to see how often the desk deferred to a person."""
    record = record_with(
        entry("s1", 1, machine_verdict()),
        entry("s2", 2, operator_verdict()),
        entry("s3", 3, operator_verdict()),
    )
    summary = record.summary()
    assert summary.overall is Outcome.PASS
    assert summary.machine_pass == 1
    assert summary.operator_resolved == 2
    assert summary.machine_pass + summary.operator_resolved == summary.total
    # An operator FAIL is a failure, not a resolution: the two counts are not "who touched it".
    failed = record.append(entry("s4", 4, operator_verdict(Outcome.FAIL)))
    assert failed.summary().operator_resolved == 2
    assert failed.summary().fail == 1
    assert failed.summary().overall is Outcome.FAIL


def test_rework_appends_rather_than_replacing() -> None:
    """Whether a unit was reworked is exactly what a record must not be able to hide."""
    record = record_with(
        entry("s1", 1, machine_verdict(Outcome.FAIL)),
        entry("s1", 1, machine_verdict()),
    )
    judgements = record.entries_for("s1")
    assert len(judgements) == 2
    assert [item.verdict.outcome for item in judgements] == [Outcome.FAIL, Outcome.PASS]
    assert record.summary().overall is Outcome.FAIL
    assert record.entries_for("s2") == ()


def test_appending_to_a_sealed_record_raises() -> None:
    sealed = seal(record_with(entry("s1", 1, machine_verdict())), SECRET, NOW_S + 60.0)
    assert sealed.sealed
    assert sealed.sealed_at_s == NOW_S + 60.0
    with pytest.raises(RecordSealed):
        sealed.append(entry("s2", 2, machine_verdict()))
    with pytest.raises(RecordSealed):
        seal(sealed, SECRET, NOW_S + 90.0)
    # The positive control: the open record it came from still accepts one.
    assert len(record_with(entry("s1", 1, machine_verdict())).append(
        entry("s2", 2, machine_verdict())
    ).entries) == 2


def test_an_entry_cannot_carry_a_duplicate_id() -> None:
    """A defect refers to an entry id, so two entries with one id make it ambiguous."""
    record = record_with(entry("s1", 1, machine_verdict(), entry_id="fixed"))
    with pytest.raises(ValueError, match="duplicate entry id"):
        record.append(entry("s2", 2, machine_verdict(), entry_id="fixed"))
    # And ids are distinct by default, so the rule does not depend on the caller passing one.
    generated = record_with(entry("s1", 1, machine_verdict()), entry("s2", 2, machine_verdict()))
    assert generated.entries[0].id != generated.entries[1].id
    assert len(generated.entries[0].id) >= 12


def test_seal_detects_a_single_changed_character() -> None:
    sealed = seal(record_with(entry("s1", 1, machine_verdict())), SECRET, NOW_S + 60.0)
    assert verify_seal(sealed, SECRET)  # the positive half

    tampered = sealed.model_copy(update={"unit_serial": "SN-00043"})
    assert not verify_seal(tampered, SECRET)
    revision = sealed.model_copy(update={"procedure_revision": "D"})
    assert not verify_seal(revision, SECRET)
    digest = sealed.model_copy(update={"procedure_digest": "8" + DIGEST[1:]})
    assert not verify_seal(digest, SECRET)
    # The verdict inside an entry is covered too, not just the record's own fields.
    entries = sealed.entries
    swapped_outcome = sealed.model_copy(
        update={
            "entries": (
                entries[0].model_copy(update={"verdict": machine_verdict(Outcome.FAIL)}),
            )
        }
    )
    assert not verify_seal(swapped_outcome, SECRET)
    # And another station's secret does not verify this station's record.
    assert not verify_seal(sealed, OTHER_SECRET)


def test_seal_detects_a_reordered_entry_list() -> None:
    """Two steps in the other order is a different build, so it is a different record."""
    first = entry("s1", 1, machine_verdict())
    second = entry("s2", 2, machine_verdict())
    sealed = seal(record_with(first, second), SECRET, NOW_S + 60.0)
    assert verify_seal(sealed, SECRET)

    reordered = sealed.model_copy(update={"entries": (second, first)})
    assert not verify_seal(reordered, SECRET)
    assert reordered.summary().overall is sealed.summary().overall  # the summary cannot tell


def test_seal_is_stable_across_key_order_and_process_restart() -> None:
    """The same record, written two ways and round-tripped, is one set of canonical bytes."""
    one = record_with(entry("s1", 1, machine_verdict(), entry_id="e1"))
    sealed = seal(one, SECRET, NOW_S + 60.0)

    revived = ProductionRecord.model_validate_json(sealed.model_dump_json())
    assert revived.canonical_bytes() == sealed.canonical_bytes()
    assert verify_seal(revived, SECRET)

    # The bytes do not depend on the order a mapping happens to iterate in, so re-declaring the
    # model's fields in another order cannot silently invalidate every record ever sealed.
    payload = sealed.model_dump(mode="json", exclude={"seal"})
    shuffled = dict(reversed(list(payload.items())))
    assert list(shuffled) != list(payload)  # the reference really is in a different order
    assert sealed.canonical_bytes() == json.dumps(
        shuffled, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")

    # Constructed with the fields in a different order, and re-sealed at the same moment.
    other = ProductionRecord(
        station_id="bench-1",
        procedure_digest=DIGEST,
        procedure_revision="C",
        procedure_id="valve-assembly",
        unit_serial="SN-00042",
        id="rec-1",
        started_at_s=NOW_S,
    ).append(one.entries[0])
    assert seal(other, SECRET, NOW_S + 60.0).seal == sealed.seal
    # The seal is not a constant: a different moment of sealing is a different seal.
    assert seal(one, SECRET, NOW_S + 61.0).seal != sealed.seal


def test_an_unsealed_record_does_not_verify() -> None:
    """"Not signed" and "altered" are both answers to "may this ship?" — both are `False`."""
    open_record = record_with(entry("s1", 1, machine_verdict()))
    assert open_record.seal is None
    assert not verify_seal(open_record, SECRET)
    assert verify_seal(seal(open_record, SECRET, NOW_S + 60.0), SECRET)


def test_a_seal_without_its_moment_is_not_constructible() -> None:
    payload = empty_record().model_dump(mode="json")
    with pytest.raises(ValueError, match="both a seal and the moment"):
        ProductionRecord.model_validate({**payload, "seal": "c" * 64})
    with pytest.raises(ValueError, match="both a seal and the moment"):
        ProductionRecord.model_validate({**payload, "sealed_at_s": NOW_S + 60.0})
    # The positive control: both together validate.
    both = ProductionRecord.model_validate(
        {**payload, "seal": "c" * 64, "sealed_at_s": NOW_S + 60.0}
    )
    assert both.sealed


def test_record_names_the_procedure_digest() -> None:
    """An id and a revision name a document; only the digest names *this* document."""
    record = record_with(entry("s1", 1, machine_verdict()))
    assert record.procedure_digest == DIGEST
    assert (record.procedure_id, record.procedure_revision) == ("valve-assembly", "C")
    assert DIGEST.encode() in record.canonical_bytes()
    # And a prose description is not a digest: the field will not hold one.
    with pytest.raises(ValueError):
        ProductionRecord.model_validate(
            {**empty_record().model_dump(mode="json"), "procedure_digest": "valve-assembly rev C"}
        )


def test_record_names_the_calibration_of_every_verdict() -> None:
    """A verdict a year old has to say how accurate the desk was when it was made."""
    record = record_with(
        entry("s1", 1, machine_verdict()),
        entry("s2", 2, operator_verdict()),
    )
    assert len(record.entries) == 2
    for item in record.entries:
        assert item.verdict.calibration_id == "cal-verify"
        assert item.verdict.calibration_p95_mm == P95_MM
        assert item.verdict.decided_at_s >= NOW_S


def test_record_is_json_round_trippable() -> None:
    reference = EvidenceRef(
        hash=EVIDENCE_HASH,
        kind="observation_crop",
        width=320,
        height=220,
        bytes_len=4096,
        captured_at_s=NOW_S,
    )
    record = seal(
        record_with(entry("s1", 1, machine_verdict(), evidence=(reference,))),
        SECRET,
        NOW_S + 60.0,
    )

    revived = ProductionRecord.model_validate_json(record.model_dump_json())
    assert revived == record
    assert revived.entries[0].evidence == (reference,)
    assert revived.entries[0].verdict.measurement is not None
    assert revived.entries[0].verdict.measurement.value == 59.4
    # The dumped form is plain JSON an auditor's tooling can read without this codebase.
    payload = json.loads(record.model_dump_json())
    assert payload["entries"][0]["verdict"]["outcome"] == "PASS"
    assert payload["entries"][0]["evidence"][0]["hash"] == EVIDENCE_HASH
    assert payload["seal"] == record.seal


def test_completed_before_started_is_not_an_entry() -> None:
    with pytest.raises(ValueError, match="before"):
        RecordEntry(
            step_id="s1",
            step_ordinal=1,
            verdict=machine_verdict(),
            started_at_s=NOW_S,
            completed_at_s=NOW_S - 1.0,
            operator_id="sam",
        )


def test_nobody_approves_their_own_work() -> None:
    with pytest.raises(ValueError, match="cannot approve their own work"):
        RecordEntry(
            step_id="s1",
            step_ordinal=1,
            verdict=machine_verdict(),
            started_at_s=NOW_S,
            completed_at_s=NOW_S + 1.0,
            operator_id="sam",
            approver_id="sam",
        )
    # The positive control: a different approver is fine, and is carried.
    approved = RecordEntry(
        step_id="s1",
        step_ordinal=1,
        verdict=machine_verdict(),
        started_at_s=NOW_S,
        completed_at_s=NOW_S + 1.0,
        operator_id="sam",
        approver_id="lin",
    )
    assert approved.approver_id == "lin"


def test_repository_refuses_to_overwrite_a_sealed_record() -> None:
    store = ProductionRecordStore(InMemoryRecords())
    sealed = seal(record_with(entry("s1", 1, machine_verdict(), entry_id="e1")), SECRET, NOW_S + 60.0)
    store.save(sealed)

    # Re-saving the identical record is idempotence, not mutation.
    store.save(sealed)
    assert store.load(sealed.id) == sealed

    different = sealed.model_copy(update={"unit_serial": "SN-00043"})
    with pytest.raises(RecordConflict):
        store.save(different)
    assert store.load(sealed.id).unit_serial == "SN-00042"
    # An *open* record is replaceable — that is how entries accumulate before the seal.
    open_record = record_with(entry("s1", 1, machine_verdict(), entry_id="e1"))
    store.save(open_record.model_copy(update={"id": "rec-open"}))
    grown = open_record.append(entry("s2", 2, machine_verdict())).model_copy(
        update={"id": "rec-open"}
    )
    store.save(grown)
    assert len(store.load("rec-open").entries) == 2


def test_records_are_loadable_by_unit_serial() -> None:
    store = ProductionRecordStore(InMemoryRecords())
    first = record_with(entry("s1", 1, machine_verdict()))
    second = first.model_copy(update={"id": "rec-2", "started_at_s": NOW_S + 500.0})
    other_unit = first.model_copy(update={"id": "rec-3", "unit_serial": "SN-00099"})
    for record in (second, other_unit, first):
        store.save(record)

    found = store.load_by_serial("SN-00042")
    assert [record.id for record in found] == ["rec-1", "rec-2"]  # oldest first
    assert [record.id for record in store.load_by_serial("SN-00099")] == ["rec-3"]
    assert store.load_by_serial("SN-11111") == ()
    assert len(store.load_all()) == 3
    with pytest.raises(KeyError):
        store.load("rec-missing")


def test_a_record_id_may_not_name_a_location() -> None:
    """The key reaches a file broker's `create`, which takes a plain name."""
    store = ProductionRecordStore(InMemoryRecords())
    for bad in ("../escape", "nested/id", "", "."):
        with pytest.raises(ValueError, match="plain name"):
            store.key_for(bad)
    assert store.key_for("rec-1") == "rec-1.record.json"


def test_a_record_survives_the_real_file_broker(tmp_path) -> None:
    """The brokered backend is the one authorised write path, and it round-trips.

    Two different session ids, because a handle is per-session but a record is not: the point
    of checking this is that a repository can read what another session wrote.
    """
    broker = FileBroker(tmp_path)
    written = ProductionRecordStore(BrokeredRecords(broker, "session-a"))
    sealed = seal(record_with(entry("s1", 1, machine_verdict())), SECRET, NOW_S + 60.0)
    written.save(sealed)

    # A broker's root is a directory a person can put things in, so the backend names only the
    # records: a repository that tried to parse the operator's notes would fail on the notes.
    (tmp_path / "notes.txt").write_text("swap the o-ring next time", encoding="utf-8")
    assert BrokeredRecords(broker, "session-b").names() == ("rec-1.record.json",)

    read_back = ProductionRecordStore(BrokeredRecords(broker, "session-b"))
    assert read_back.load(sealed.id) == sealed
    assert verify_seal(read_back.load(sealed.id), SECRET)
    assert [record.id for record in read_back.load_all()] == [sealed.id]
    # The bytes really are on disk, under a plain name, and nothing else is.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["notes.txt", "rec-1.record.json"]
    assert json.loads((tmp_path / "rec-1.record.json").read_bytes())["seal"] == sealed.seal
    # And the sealed-record rule holds over the broker, not only in memory.
    with pytest.raises(RecordConflict):
        read_back.save(sealed.model_copy(update={"station_id": "bench-2"}))
