"""The step a machine may not pass.

Some steps cannot be observed from above a desk: a torque, a smell of coolant, a click the
operator felt. The procedure says so with `kind="operator_confirm"`, and this verifier's
whole behaviour is to decline — `UNCERTAIN(not_yet_observed)`, for every frame, including a
perfectly clear one.

That is not a placeholder for a detector nobody has written yet. It is the honest answer:
the desk did not observe this, and the only thing that can resolve it is a person, through
the explicit operator path that stamps an `OperatorDecider` with a principal, a role and a
note. A verifier that returned `PASS` here would be signing a person's name.

`requires_region = False` follows: there is no patch of desk to look at, so the base class
does not resolve one and does not refuse for a region it could not see.
"""

from __future__ import annotations

from core.guidance.models import ExpectedObservation
from core.surface.scene import RectMM
from core.verify.base import VerificationContext, Verifier
from core.verify.models import ObservationResult, Outcome, UncertainReason


class OperatorConfirmVerifier(Verifier):
    name = "operator_confirm"
    version = "1.0"
    kind = "operator_confirm"

    #: Nothing about this observation is about a rectangle of desk.
    requires_region = False

    def _observe(
        self,
        expected: ExpectedObservation,
        context: VerificationContext,
        region_mm: RectMM | None,
    ) -> ObservationResult:
        """Always the same answer, and deliberately ignorant of all three arguments."""
        return ObservationResult(
            outcome=Outcome.UNCERTAIN, reason=UncertainReason.not_yet_observed
        )


__all__ = ["OperatorConfirmVerifier"]
