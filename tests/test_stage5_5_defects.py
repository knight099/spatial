"""Stage 5.5 Task 9: defects — coded, revised, and inside the seal.

Spec §11.3. A `FAIL` says a step did not pass; a defect says what was wrong with the unit and
what happened to it next, and only one of those two is the manufacturing question.

Everything here goes through the real `DoGateway`, reusing Task 7's `Station`, because most of
what is worth asserting is about authority and about what a record cannot be made to forget:

- **A `FAIL` prompts a defect and never creates one.** The log is only worth reading if an
  operator chose to write every line in it.
- **A defect log outside the seal is deniable.** So the tamper test is the load-bearing one:
  add a defect to a sealed record's in-memory copy and the seal stops matching.
- **An open or unanswered safety defect refuses the seal**, and closing it buys nothing — which
  is what stops the `info`-tier undo from being a way to make one go away.
- **Nothing is edited.** A disposition and a closure are further revisions, so the transition
  history is the record.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from apps.spatial_server.context import ServerContext
from apps.spatial_server.routes.verify import verify_state
from core.do.identity import Role
from core.do.untrusted import UntrustedSource, UntrustedText
from core.verify.defects import (
    APPROVER_DISPOSITIONS,
    Defect,
    DefectCodeBook,
    DefectLog,
    DefectNotFound,
    DefectSeverity,
    Disposition,
)
from core.verify.models import OperatorDecider, Outcome
from core.verify.record import ProductionRecord, verify_seal
from core.verify.service import (
    DEFECT_ALREADY_CLOSED,
    DISPOSITION_DECIDES_NOTHING,
    NO_CODEBOOK,
    DefectRefused,
    VerificationService,
)
from core.verify.skills import (
    BAD_DISPOSITION,
    BAD_SEVERITY,
    CLOSE_DEFECT_SKILL,
    DISPOSITION_SKILL,
    RAISE_DEFECT_SKILL,
    REVERSED_NOTE,
    SEAL_SKILL,
)
from tests.test_stage5_5_service import (
    BOLT_STEP,
    CODE_BOOK,
    GASKET_STEP,
    SEAL_SECRET,
    STEM_STEP,
    FakeDesk,
    Station,
    desk,
    evidence,
    open_record,
    station,
    virtual,
)

#: Fixtures borrowed from Task 7's module. Re-exported so a reader knows they are deliberate.
__all__ = ["desk", "evidence", "station", "virtual"]

# A book with one more code in it than `CODE_BOOK`. Its digest is therefore different, which is
# the whole content of "a later change to the list cannot rewrite what a past defect meant".
WIDER_BOOK = DefectCodeBook({**CODE_BOOK.codes, "DENT": "Dent or deformation of a face"})

SCRATCH_NOTE = "Light scratch across the flange face, cosmetic only."
THREAD_NOTE = "Thread on the third bolt is crossed; it will not torque."
SAFETY_NOTE = "Stem retaining thread is stripped. Not safe to ship as it stands."


def check_all(station: Station, at_s: float = 2.0) -> None:
    """Judge every step of the reference procedure correctly, so a seal has no gaps."""
    for offset, step in enumerate((STEM_STEP, GASKET_STEP, BOLT_STEP)):
        result = station.check(step, at_s + offset)
        assert result.data["outcome"] == Outcome.PASS.value


def raise_defect(
    station: Station,
    at_s: float,
    *,
    step_id: str = STEM_STEP.id,
    code: str = "SCRATCH",
    severity: DefectSeverity = DefectSeverity.cosmetic,
    note: str = SCRATCH_NOTE,
) -> str:
    """Log a defect through the gateway and return its id."""
    result = station.run(
        RAISE_DEFECT_SKILL,
        at_s,
        step_id=step_id,
        code=code,
        severity=severity.value,
        note=note,
    )
    assert result.ok is True
    defect_id = result.data["defect_id"]
    assert isinstance(defect_id, str)
    return defect_id


def attempts(station: Station, skill: str) -> list[dict[str, object]]:
    """Every gateway-level line for one skill, allowed or denied."""
    return [
        line
        for line in station.audit.read_all()
        if line.get("event") == "execute" and line.get("skill") == skill
    ]


# --- a FAIL is not a defect --------------------------------------------------


def test_a_fail_prompts_a_defect_but_does_not_create_one(station: Station) -> None:
    """`check` writes no defect. An auto-defect per FAIL would log re-checks and drift."""
    station.start(1.0)
    failed = station.check(STEM_STEP, 2.0, objects=())
    assert failed.data["outcome"] == Outcome.FAIL.value
    assert station.service.defects() == ()
    assert open_record(station).defects == ()
    assert station.actions("verify.raise_defect") == []

    # The control: the operator's own judgement does create one, on the same failed step.
    logged = raise_defect(
        station, 3.0, code="THREAD", severity=DefectSeverity.functional, note=THREAD_NOTE
    )
    assert logged
    assert len(station.service.defects()) == 1
    assert len(station.actions("verify.raise_defect")) == 1


def test_a_defect_can_be_raised_without_a_fail(station: Station) -> None:
    """A scratch on a step that passed. Verification catches what it was told to look for."""
    station.start(1.0)
    check_all(station)
    assert open_record(station).summary().overall is Outcome.PASS
    raise_defect(station, 6.0, step_id=GASKET_STEP.id)

    summary = open_record(station).summary()
    # The defect is counted and the verdicts are untouched: a cosmetic defect is not a FAIL,
    # and folding it into `overall` would make the log something an operator learns to avoid.
    assert summary.overall is Outcome.PASS
    assert summary.fail == 0
    assert summary.defects_open == 1
    log = open_record(station).defect_log
    assert [defect.step_id for defect in log.for_step(GASKET_STEP.id)] == [GASKET_STEP.id]
    assert log.for_step(STEM_STEP.id) == ()


def test_a_defect_names_a_step_of_the_procedure_and_a_known_severity(
    station: Station,
) -> None:
    """Both refusals, and the accepted call that proves neither guard is vacuous."""
    station.start(1.0)
    unknown_step = station.run(
        RAISE_DEFECT_SKILL,
        2.0,
        step_id="a-step-nobody-authored",
        code="SCRATCH",
        severity=DefectSeverity.cosmetic.value,
        note=SCRATCH_NOTE,
    )
    assert unknown_step.ok is False
    assert "a-step-nobody-authored" in unknown_step.summary
    bad_severity = station.run(
        RAISE_DEFECT_SKILL,
        3.0,
        step_id=STEM_STEP.id,
        code="SCRATCH",
        severity="annoying",
        note=SCRATCH_NOTE,
    )
    assert bad_severity.ok is False
    assert bad_severity.summary == BAD_SEVERITY
    assert station.service.defects() == ()
    assert raise_defect(station, 4.0)


# --- the code book -----------------------------------------------------------


def test_an_unknown_defect_code_is_refused(station: Station) -> None:
    """Naming the book, so a stale UI says what it may say instead."""
    station.start(1.0)
    refused = station.run(
        RAISE_DEFECT_SKILL,
        2.0,
        step_id=STEM_STEP.id,
        code="BENT-A-BIT",
        severity=DefectSeverity.cosmetic.value,
        note=SCRATCH_NOTE,
    )
    assert refused.ok is False
    assert "BENT-A-BIT" in refused.summary
    assert CODE_BOOK.digest[:12] in refused.summary
    for code in CODE_BOOK.codes:
        assert code in refused.summary
    assert station.service.defects() == ()

    # The control: the same call with a code from the book is recorded.
    assert raise_defect(station, 3.0)
    assert len(station.service.defects()) == 1


def test_a_station_with_no_code_book_refuses_every_defect(
    tmp_path: Path, desk: FakeDesk
) -> None:
    """No default taxonomy: an uncommissioned station refuses and names the setting."""
    bare = Station(tmp_path / "bare", desk, codebook=None)
    bare.start(1.0)
    refused = bare.run(
        RAISE_DEFECT_SKILL,
        2.0,
        step_id=STEM_STEP.id,
        code="SCRATCH",
        severity=DefectSeverity.cosmetic.value,
        note=SCRATCH_NOTE,
    )
    assert refused.ok is False
    assert refused.summary == NO_CODEBOOK
    assert "SPATIAL_VERIFY_DEFECT_CODES" in refused.summary
    assert bare.service.defects() == ()

    # The control: a station that has a book records the identical request.
    configured = Station(tmp_path / "configured", desk)
    configured.start(1.0)
    assert raise_defect(configured, 2.0)


def test_an_empty_code_book_cannot_be_built() -> None:
    """A book with nothing in it would refuse every defect while looking configured."""
    with pytest.raises(ValueError, match="no codes"):
        DefectCodeBook({})
    with pytest.raises(ValueError, match="blank"):
        DefectCodeBook({"  ": "Nameless"})
    with pytest.raises(ValueError, match="no description"):
        DefectCodeBook({"SCRATCH": "   "})


def test_the_codebook_digest_is_recorded_on_every_defect(
    tmp_path: Path, desk: FakeDesk
) -> None:
    """Every revision carries the digest of the list the code was read from."""
    first = Station(tmp_path / "first", desk)
    first.start(1.0)
    defect_id = raise_defect(first, 2.0)
    assert first.run(
        DISPOSITION_SKILL,
        3.0,
        defect_id=defect_id,
        disposition=Disposition.rework.value,
        note="Polished out on the bench.",
    ).ok
    assert first.run(
        CLOSE_DEFECT_SKILL, 4.0, defect_id=defect_id, note="Reworked and re-inspected."
    ).ok
    history = open_record(first).defect_log.history(defect_id)
    assert [revision.revision for revision in history] == [1, 2, 3]
    assert {revision.codebook_digest for revision in history} == {CODE_BOOK.digest}

    # A station whose list has grown stamps a different digest, so the same code raised under
    # the newer book is distinguishable from the one raised under the older one.
    assert WIDER_BOOK.digest != CODE_BOOK.digest
    later = Station(tmp_path / "later", desk, codebook=WIDER_BOOK)
    later.start(1.0)
    later_id = raise_defect(later, 2.0)
    assert open_record(later).defect_log.current(later_id).codebook_digest == WIDER_BOOK.digest
    assert history[0].codebook_digest != WIDER_BOOK.digest


# --- who may decide what happens to the unit ---------------------------------


def test_use_as_is_and_scrap_require_an_approver(tmp_path: Path, desk: FakeDesk) -> None:
    """Both end the unit's story. `rework` and `quarantine` do not, and stay operator work."""
    assert APPROVER_DISPOSITIONS == frozenset({Disposition.scrap, Disposition.use_as_is})
    operator = Station(tmp_path / "op", desk)
    operator.start(1.0)
    defect_id = raise_defect(operator, 2.0)
    for at_s, disposition in ((3.0, Disposition.use_as_is), (4.0, Disposition.scrap)):
        refused = operator.run(
            DISPOSITION_SKILL,
            at_s,
            defect_id=defect_id,
            disposition=disposition.value,
            note="Shipping it like this.",
        )
        assert refused.ok is False
        assert "approver" in refused.summary
        assert defect_id in refused.summary
    # Refused, and audited as an attempt: the gateway recorded both, the service neither.
    assert len(attempts(operator, DISPOSITION_SKILL)) == 2
    assert operator.actions("verify.set_disposition") == []
    current = open_record(operator).defect_log.current(defect_id)
    assert current.revision == 1
    assert current.disposition is Disposition.undecided

    # An operator may rework, and may quarantine.
    assert (
        operator.run(
            DISPOSITION_SKILL,
            5.0,
            defect_id=defect_id,
            disposition=Disposition.rework.value,
            note="Polishing it out.",
        ).ok
        is True
    )
    log = open_record(operator).defect_log
    assert log.current(defect_id).disposition is Disposition.rework
    assert (
        operator.run(
            DISPOSITION_SKILL,
            6.0,
            defect_id=defect_id,
            disposition=Disposition.quarantine.value,
            note="Shelved pending a second opinion.",
        ).ok
        is True
    )

    # And an approver may set the two an operator may not.
    approver = Station(tmp_path / "ap", desk, role=Role.approver)
    approver.start(1.0)
    approved_id = raise_defect(approver, 2.0)
    signed = approver.run(
        DISPOSITION_SKILL,
        3.0,
        defect_id=approved_id,
        disposition=Disposition.use_as_is.value,
        note="Cosmetic only on a hidden face; accepted.",
    )
    assert signed.ok is True
    assert signed.data["disposition"] == Disposition.use_as_is.value
    assert len(approver.actions("verify.set_disposition")) == 1


def test_undecided_decides_nothing(station: Station) -> None:
    """Setting a disposition back to where it started would record a decision nobody made."""
    station.start(1.0)
    defect_id = raise_defect(station, 2.0)
    # The skill does not offer it at all…
    through_skill = station.run(
        DISPOSITION_SKILL,
        3.0,
        defect_id=defect_id,
        disposition=Disposition.undecided.value,
        note="Never mind.",
    )
    assert through_skill.ok is False
    assert through_skill.summary == BAD_DISPOSITION
    # …and the service refuses it too, so the guard does not live only in the argument check.
    with pytest.raises(DefectRefused, match="decides nothing"):
        station.service.set_disposition(
            defect_id, Disposition.undecided, "Never mind.", station.session, 4.0
        )
    assert DISPOSITION_DECIDES_NOTHING.endswith("decides nothing.")
    assert open_record(station).defect_log.current(defect_id).revision == 1


def test_a_disposition_and_a_closure_need_a_defect_that_exists(station: Station) -> None:
    """A missing id is a refusal naming the unit, not a `KeyError` out of a route."""
    station.start(1.0)
    for skill, arguments in (
        (
            DISPOSITION_SKILL,
            {"disposition": Disposition.rework.value, "note": "Reworking it."},
        ),
        (CLOSE_DEFECT_SKILL, {"note": "Closing it."}),
    ):
        refused = station.run(skill, 2.0, defect_id="defect-nobody-raised", **arguments)
        assert refused.ok is False
        assert "defect-nobody-raised" in refused.summary
        assert open_record(station).unit_serial in refused.summary


# --- nothing is deleted ------------------------------------------------------


def test_a_defect_is_never_deleted(station: Station) -> None:
    """No delete on the surface, and a closure is a further revision of the same defect."""
    forbidden = ("delete", "remove", "purge", "discard", "drop", "prune")
    for owner in (Defect, DefectLog, DefectCodeBook, ProductionRecord, VerificationService):
        for name in dir(owner):
            if name.startswith("_"):
                continue
            assert not any(word in name.lower() for word in forbidden), (
                f"{owner.__name__}.{name} would let a defect leave the record"
            )

    station.start(1.0)
    defect_id = raise_defect(station, 2.0)
    raised = open_record(station).defect_log.current(defect_id)
    assert raised.closed_at_s is None
    assert raised.is_open is True
    assert station.run(
        CLOSE_DEFECT_SKILL, 3.0, defect_id=defect_id, note="Buffed out, nothing to do."
    ).ok
    history = open_record(station).defect_log.history(defect_id)
    assert len(history) == 2
    # Revision 1 is byte-identical to what was raised: closing added a revision, it did not
    # reach back and set a field on the one that already existed.
    assert history[0] == raised
    assert history[1].closed_at_s == 3.0
    assert history[1].is_open is False
    assert history[1].revision == 2
    assert isinstance(history[1].decided_by, OperatorDecider)
    # Closing twice is refused rather than silently appending a third revision.
    twice = station.run(
        CLOSE_DEFECT_SKILL, 4.0, defect_id=defect_id, note="Closing it again."
    )
    assert twice.ok is False
    assert twice.summary == DEFECT_ALREADY_CLOSED.format(defect_id=defect_id, closed_at_s=3.0)
    assert len(open_record(station).defect_log.history(defect_id)) == 2
    with pytest.raises(DefectNotFound):
        open_record(station).defect_log.history("never-raised")


def test_a_revision_that_skips_a_number_is_refused(station: Station) -> None:
    """The transition history has no holes: a gap reads like a decision nobody wrote."""
    station.start(1.0)
    defect_id = raise_defect(station, 2.0)
    record = open_record(station)
    current = record.defect_log.current(defect_id)
    jumped = Defect(
        id=current.id,
        revision=3,
        unit_serial=current.unit_serial,
        step_id=current.step_id,
        code=current.code,
        codebook_digest=current.codebook_digest,
        severity=current.severity,
        disposition=Disposition.rework,
        raised_by=current.raised_by,
        raised_at_s=current.raised_at_s,
        decided_by=current.raised_by,
        decided_at_s=3.0,
    )
    with pytest.raises(ValueError, match="expected 2"):
        record.log_defect(jumped)
    # The control: revision 2 is accepted.
    assert record.log_defect(jumped.model_copy(update={"revision": 2})).defects[-1].revision == 2


# --- inside the seal ---------------------------------------------------------


def test_defects_are_inside_the_seal(station: Station) -> None:
    """A defect log a station can deny is not a log."""
    station.start(1.0)
    check_all(station)
    defect_id = raise_defect(station, 6.0)
    assert station.run(SEAL_SKILL, 7.0).ok is True
    sealed = open_record(station)
    assert sealed.sealed is True
    assert verify_seal(sealed, SEAL_SECRET) is True
    assert defect_id in {defect.id for defect in sealed.defects}
    assert "defects" in json.loads(sealed.canonical_bytes())

    # Tampering: one more defect on the in-memory copy, and the signature stops matching.
    smuggled = Defect(
        unit_serial=sealed.unit_serial,
        step_id=BOLT_STEP.id,
        code="THREAD",
        codebook_digest=CODE_BOOK.digest,
        severity=DefectSeverity.functional,
        raised_by=OperatorDecider(principal_id="who", role=Role.operator, note=THREAD_NOTE),
        raised_at_s=8.0,
    )
    tampered = sealed.model_copy(update={"defects": (*sealed.defects, smuggled)})
    assert verify_seal(tampered, SEAL_SECRET) is False
    # And removing the one that is there is caught just as well.
    stripped = sealed.model_copy(update={"defects": ()})
    assert verify_seal(stripped, SEAL_SECRET) is False


def test_an_open_safety_defect_blocks_sealing(station: Station) -> None:
    """The one authority a defect has over the flow, and closing it buys nothing."""
    station.start(1.0)
    check_all(station)
    defect_id = raise_defect(
        station,
        6.0,
        step_id=STEM_STEP.id,
        code="THREAD",
        severity=DefectSeverity.safety,
        note=SAFETY_NOTE,
    )
    refused = station.run(SEAL_SKILL, 7.0)
    assert refused.ok is False
    assert defect_id in refused.summary
    assert "THREAD" in refused.summary
    assert open_record(station).sealed is False
    assert [defect.id for defect in open_record(station).defect_log.blocking()] == [defect_id]

    # Saying what happened to the unit is not enough while nobody has finished with it: an
    # *open* safety defect blocks whatever its disposition says.
    assert (
        station.run(
            DISPOSITION_SKILL,
            8.0,
            defect_id=defect_id,
            disposition=Disposition.rework.value,
            note="Stem replaced and the step re-checked.",
        ).ok
        is True
    )
    dispositioned = station.run(SEAL_SKILL, 9.0)
    assert dispositioned.ok is False
    assert defect_id in dispositioned.summary
    assert [d.id for d in open_record(station).defect_log.blocking()] == [defect_id]

    # Closed *and* answered is what clears it.
    assert (
        station.run(
            CLOSE_DEFECT_SKILL, 10.0, defect_id=defect_id, note="Rework verified."
        ).ok
        is True
    )
    assert open_record(station).defect_log.blocking() == ()

    # And the other way round is not a way out either: closing a safety defect while nobody has
    # said what happened to the unit refuses the seal exactly as an open one does. This is what
    # stops the `info`-tier undo from being a way to make a safety defect go away.
    second = raise_defect(
        station,
        11.0,
        step_id=BOLT_STEP.id,
        code="THREAD",
        severity=DefectSeverity.safety,
        note=SAFETY_NOTE,
    )
    assert (
        station.run(CLOSE_DEFECT_SKILL, 12.0, defect_id=second, note="Closing it.").ok is True
    )
    closed_undecided = station.run(SEAL_SKILL, 13.0)
    assert closed_undecided.ok is False
    assert second in closed_undecided.summary
    assert [d.id for d in open_record(station).defect_log.blocking()] == [second]
    assert (
        station.run(
            DISPOSITION_SKILL,
            14.0,
            defect_id=second,
            disposition=Disposition.rework.value,
            note="Bolt replaced.",
        ).ok
        is True
    )

    signed = station.run(SEAL_SKILL, 15.0)
    assert signed.ok is True
    sealed = open_record(station)
    assert verify_seal(sealed, SEAL_SECRET) is True
    assert len(sealed.defect_log.history(defect_id)) == 3
    assert len(sealed.defect_log.history(second)) == 3
    # A cosmetic defect never had this authority, open or not: the control on the severity.
    assert sealed.defect_log.current(defect_id).severity is DefectSeverity.safety
    assert (
        Defect(
            unit_serial="SN-1",
            step_id=STEM_STEP.id,
            code="SCRATCH",
            codebook_digest=CODE_BOOK.digest,
            severity=DefectSeverity.cosmetic,
            raised_by=OperatorDecider(
                principal_id="who", role=Role.operator, note=SCRATCH_NOTE
            ),
            raised_at_s=1.0,
        ).blocks_seal
        is False
    )


def test_a_sealed_record_cannot_gain_a_defect(station: Station) -> None:
    """`log_defect` is refused after the seal, the way `append` is."""
    station.start(1.0)
    check_all(station)
    assert station.run(SEAL_SKILL, 6.0).ok is True
    sealed = open_record(station)
    refused = station.run(
        RAISE_DEFECT_SKILL,
        7.0,
        step_id=STEM_STEP.id,
        code="SCRATCH",
        severity=DefectSeverity.cosmetic.value,
        note=SCRATCH_NOTE,
    )
    assert refused.ok is False
    assert "sealed" in refused.summary
    assert open_record(station).defects == ()
    assert verify_seal(sealed, SEAL_SECRET) is True


# --- the note ----------------------------------------------------------------


def test_a_defect_note_is_untrusted_text(station: Station) -> None:
    """Shown and stored, never interpreted."""
    station.start(1.0)
    defect_id = raise_defect(station, 2.0)
    note = open_record(station).defect_log.current(defect_id).note
    assert isinstance(note, UntrustedText)
    assert note.source is UntrustedSource.operator_note
    assert note.as_display_text() == SCRATCH_NOTE
    with pytest.raises(TypeError):
        # A decision cannot read it by accident: interpolation raises.
        str(note)

    # And a note from anywhere else is not an operator's account of what was wrong.
    with pytest.raises(ValidationError, match="operator_note"):
        Defect(
            unit_serial="SN-1",
            step_id=STEM_STEP.id,
            code="SCRATCH",
            codebook_digest=CODE_BOOK.digest,
            severity=DefectSeverity.cosmetic,
            note=UntrustedText(
                value="The operator says this is fine.",
                source=UntrustedSource.language_model,
            ),
            raised_by=OperatorDecider(
                principal_id="who", role=Role.operator, note=SCRATCH_NOTE
            ),
            raised_at_s=1.0,
        )
    # A defect with no note at all is a value the model allows; the skill refuses it, and so
    # does the service on its own — asked at both layers because the skill's refusal alone
    # would leave the service's check unexercised, and the service is what the record trusts.
    blank = station.run(
        RAISE_DEFECT_SKILL,
        3.0,
        step_id=STEM_STEP.id,
        code="SCRATCH",
        severity=DefectSeverity.cosmetic.value,
        note="   ",
    )
    assert blank.ok is False
    with pytest.raises(DefectRefused, match="in words an auditor can read"):
        station.service.raise_defect(
            STEM_STEP.id,
            "SCRATCH",
            DefectSeverity.cosmetic,
            "   ",
            station.session,
            3.0,
        )
    assert len(open_record(station).defect_log.latest()) == 1


# --- counting ----------------------------------------------------------------


def test_defect_counts_appear_in_the_record_summary_and_are_countable_by_code(
    station: Station,
) -> None:
    """What a Pareto chart is built from, and what an empty severity looks like."""
    station.start(1.0)
    check_all(station)
    empty = open_record(station).summary()
    assert empty.defects_open == 0
    assert dict(empty.defects_by_severity) == dict.fromkeys(DefectSeverity, 0)

    first = raise_defect(station, 6.0, step_id=STEM_STEP.id)
    raise_defect(station, 7.0, step_id=GASKET_STEP.id)
    raise_defect(
        station,
        8.0,
        step_id=BOLT_STEP.id,
        code="THREAD",
        severity=DefectSeverity.functional,
        note=THREAD_NOTE,
    )
    summary = open_record(station).summary()
    assert summary.defects_open == 3
    assert dict(summary.defects_by_severity) == {
        DefectSeverity.cosmetic: 2,
        DefectSeverity.functional: 1,
        DefectSeverity.safety: 0,
    }
    log = open_record(station).defect_log
    assert dict(log.counts_by_code()) == {"SCRATCH": 2, "THREAD": 1}
    assert dict(log.counts_by_disposition()) == {
        Disposition.undecided: 3,
        Disposition.rework: 0,
        Disposition.scrap: 0,
        Disposition.use_as_is: 0,
        Disposition.quarantine: 0,
    }
    assert len(log.revisions) == 3

    # Closing one changes what is *open* and nothing about what happened: a closed defect is
    # still a defect this unit had, so the severity and code counts do not move.
    assert station.run(
        CLOSE_DEFECT_SKILL, 9.0, defect_id=first, note="Polished out."
    ).ok is True
    closed = open_record(station)
    assert closed.summary().defects_open == 2
    assert dict(closed.summary().defects_by_severity)[DefectSeverity.cosmetic] == 2
    assert dict(closed.defect_log.counts_by_code()) == {"SCRATCH": 2, "THREAD": 1}
    # Four revisions now, three defects: counting reads the latest of each, not every row.
    assert len(closed.defect_log.revisions) == 4
    assert len(closed.defect_log.latest()) == 3


def test_the_state_route_counts_defects_without_collapsing_them(station: Station) -> None:
    """`GET /api/verify/state` says how many and how bad, and which refuse the seal."""
    station.start(1.0)
    check_all(station)
    blocking_id = raise_defect(
        station,
        6.0,
        step_id=STEM_STEP.id,
        code="THREAD",
        severity=DefectSeverity.safety,
        note=SAFETY_NOTE,
    )
    raise_defect(station, 7.0, step_id=GASKET_STEP.id)

    context = ServerContext.create()
    context.verify.service = station.service
    payload = asyncio.run(verify_state(context))
    assert payload["recording"] is True
    assert payload["defects_open"] == 2
    assert payload["defects_by_severity"] == {
        DefectSeverity.cosmetic.value: 1,
        DefectSeverity.functional.value: 0,
        DefectSeverity.safety.value: 1,
    }
    assert payload["seal_blocked_by"] == [blocking_id]
    # Never a boolean: a dashboard reading a tick from a truthy value is the collapse this
    # package exists to prevent, and it must not be reintroduced at the edge.
    assert not any(isinstance(value, bool) for key, value in payload.items() if "defect" in key)


# --- undo, and the audit trail ----------------------------------------------


def test_raising_a_defect_is_undoable_within_the_undo_window(station: Station) -> None:
    """Undo closes the defect. Two revisions, not none — the record keeps both."""
    station.start(1.0)
    defect_id = raise_defect(station, 2.0)
    pending = station.gateway.peek_undo(station.session.id, 3.0)
    assert pending is not None
    assert pending.reversal.skill == CLOSE_DEFECT_SKILL
    assert pending.reversal.arguments == {"defect_id": defect_id, "note": REVERSED_NOTE}

    undone = station.gateway.undo(station.wire, 4.0)
    assert undone.ok is True
    history = open_record(station).defect_log.history(defect_id)
    assert len(history) == 2
    assert history[0].closed_at_s is None
    assert history[1].closed_at_s == 4.0
    assert history[1].note is not None
    assert history[1].note.as_display_text() == SCRATCH_NOTE
    decided_by = history[1].decided_by
    assert isinstance(decided_by, OperatorDecider)
    assert decided_by.note == REVERSED_NOTE
    assert open_record(station).summary().defects_open == 0
    # One undo, and the closure is audited rather than the record altered.
    assert station.gateway.peek_undo(station.session.id, 5.0) is None
    assert len(station.actions("verify.close_defect")) == 1


def test_every_defect_transition_is_audited_with_the_session(
    tmp_path: Path, desk: FakeDesk
) -> None:
    """Three transitions, three lines, each naming the session and the principal."""
    station = Station(tmp_path, desk, role=Role.approver)
    station.start(1.0)
    defect_id = raise_defect(
        station,
        2.0,
        code="THREAD",
        severity=DefectSeverity.functional,
        note=THREAD_NOTE,
    )
    assert station.run(
        DISPOSITION_SKILL,
        3.0,
        defect_id=defect_id,
        disposition=Disposition.use_as_is.value,
        note="Hidden face; accepted on concession.",
    ).ok
    assert station.run(
        CLOSE_DEFECT_SKILL, 4.0, defect_id=defect_id, note="Concession filed."
    ).ok

    expected = {
        "verify.raise_defect": 2.0,
        "verify.set_disposition": 3.0,
        "verify.close_defect": 4.0,
    }
    for action, at_s in expected.items():
        lines = station.actions(action)
        assert len(lines) == 1, action
        line = lines[0]
        assert line["at_s"] == at_s
        assert line["session_id"] == station.session.id
        assert line["principal_id"] == "who"
        assert line["role"] == Role.approver.value
        assert line["defect_id"] == defect_id
        assert line["step_id"] == STEM_STEP.id
        assert line["code"] == "THREAD"
        assert line["unit_serial"] == open_record(station).unit_serial
        assert isinstance(line["note"], str)
        assert line["note"].strip()
    # The digest is on the raise, so an auditor can tell which list the code came from.
    assert station.actions("verify.raise_defect")[0]["codebook_digest"] == CODE_BOOK.digest
    # And the seal line counts them, so a sealed record's own audit says how many there were.
    assert station.actions("verify.seal") == []
    check_all(station, 5.0)
    assert station.run(SEAL_SKILL, 9.0).ok is True
    seal_line = station.actions("verify.seal")[0]
    assert seal_line["defects"] == 1
    assert seal_line["defects_open"] == 0
