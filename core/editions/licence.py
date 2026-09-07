"""What a customer has paid for, and what happens when that stops being true.

Three separate questions, kept separate on purpose (spec §11.1):

1. **Which code was shipped** — the edition, and `manifest.py` proves it.
2. **Which capabilities the licence grants** — this module.
3. **Which capabilities the person at the desk has** — their role, from `core.do.tokens`.

`effective_capabilities` is the intersection of all three, and only ever an intersection. A
licence that granted `admin.configure` to an operator would be a licence that promoted them,
which is not what a licence is; a licence that granted `process.launch` on an industrial build
would be selling a module that is not in the artefact.

**A lapsed licence must not stop a shift.** A factory station that goes dark mid-unit because a
date passed is worse than one that goes read-only: the unit on the bench is half-built and its
record is half-written, and neither of those is improved by refusing to save it. So a licence
problem enters `SafeMode`, in which the open unit can still be sealed and every record can
still be read and exported, and nothing new can be started.

Safe mode is enforced in two places because one is not enough. Capabilities cannot express it:
`verify.start_unit` and `verify.seal` require the *same* capability at the *same* tier, so no
capability set can permit the second and refuse the first. `SafeMode.permits` does that by
skill name, and the narrowed capability set does the rest.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, ConfigDict, model_validator

from core.do.audit import AuditLog
from core.do.identity import Role
from core.do.tokens import Capability, capabilities_for
from core.editions.manifest import MANIFESTS, Edition

#: Which module implements each capability. Every `Capability` is a key, asserted by
#: `tests/test_stage6a_editions.py`, so a new capability has to say where it lives rather than
#: silently becoming available on every edition.
CAPABILITY_MODULES: Mapping[Capability, str] = {
    Capability.surface_read: "core.do.brokers.surface",
    Capability.surface_write: "core.do.brokers.surface",
    Capability.files_list: "core.do.brokers.files",
    Capability.files_read: "core.do.brokers.files",
    Capability.files_write: "core.do.brokers.files",
    Capability.files_delete: "core.do.brokers.files",
    Capability.process_launch: "core.do.brokers.process",
    Capability.sop_advance: "core.do.skills.sop",
    Capability.sop_approve: "core.do.skills.sop",
    Capability.verify_record: "core.verify.service",
    Capability.shell_layout: "core.shell.skills",
    Capability.shell_setup: "core.shell.skills",
    Capability.cast_panes: "core.cast.skills",
    Capability.input_inject: "core.input.host",
    # Reading a screen and driving it, mapped to two different modules of `core.computer` — the
    # package the industrial manifest excludes whole — so a factory build contains neither and
    # `capabilities_in_edition` drops both without a runtime branch.
    Capability.screen_read: "core.computer.screen",
    Capability.computer_control: "core.computer.pointer",
    Capability.memory_read: "core.agent.memory",
    Capability.memory_write: "core.agent.memory",
    Capability.admin_configure: "core.do.gateway",
}

#: What is left when there is no valid licence: reads, and nothing that changes the desk.
READ_ONLY_CAPABILITIES: frozenset[Capability] = frozenset(
    {Capability.surface_read, Capability.files_list, Capability.files_read}
)

#: The one mutating skill safe mode still permits. A literal rather than an import: pulling
#: `core.verify.skills` in here would drag the whole verification service — and OpenCV with it
#: — into a module the licence tool imports. `tests/test_stage6a_editions.py` asserts this
#: string is `core.verify.skills.SEAL_SKILL`, so the duplication cannot drift.
SEALING_SKILL = "verify.seal"

SAFE_MODE_SKILLS: frozenset[str] = frozenset({SEALING_SKILL})


class LicenceProblem(PermissionError):
    """Something is wrong with this desk's licence. Never a reason to stop working."""


class LicenceInvalid(LicenceProblem):
    """Unparseable, unsigned, or signed by somebody else."""


class LicenceExpired(LicenceProblem):
    """Past its `expires_at_s`."""


class LicenceWrongStation(LicenceProblem):
    """Valid, signed, and issued for a different bench."""


class Licence(BaseModel):
    """What one customer may do, for a period, at named stations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    customer: str
    edition: Edition
    capabilities: frozenset[Capability]
    station_ids: frozenset[str]
    issued_at_s: float
    expires_at_s: float

    @model_validator(mode="after")
    def _coherent(self) -> Licence:
        if self.expires_at_s <= self.issued_at_s:
            raise ValueError(
                f"licence {self.id!r} expires at {self.expires_at_s} and was issued at "
                f"{self.issued_at_s}: it was never valid"
            )
        if not self.station_ids:
            # Not a licence for every desk. An unbound licence is one leaked file away from
            # being a site licence nobody sold.
            raise ValueError(f"licence {self.id!r} names no station")
        return self

    def is_expired(self, now_s: float) -> bool:
        return now_s >= self.expires_at_s

    def covers_station(self, station_id: str) -> bool:
        return station_id in self.station_ids

    def canonical_bytes(self) -> bytes:
        """Deterministic JSON over every field. Same options as a record's seal."""
        payload = self.model_dump(mode="json")
        # Both sets are dumped as sorted arrays, so iteration order cannot change a signature.
        payload["capabilities"] = sorted(str(item) for item in self.capabilities)
        payload["station_ids"] = sorted(self.station_ids)
        return json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")


@dataclass(frozen=True)
class SafeMode:
    """Degraded but working: the unit on the bench can be finished and nothing new begins."""

    reason: str
    read_only: bool = True

    def permits(self, skill: str) -> bool:
        """Whether a named skill may still run.

        A read-only safe mode permits sealing and nothing else that mutates. `read_only=False`
        exists for the safe modes that are not about a licence at all — it permits everything,
        so a caller that constructs one is saying so explicitly.
        """
        if not self.read_only:
            return True
        return skill in SAFE_MODE_SKILLS


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def _mac(payload: bytes, secret: bytes) -> str:
    return _b64(hmac.new(secret, payload, hashlib.sha256).digest())


def sign_licence(licence: Licence, secret: bytes) -> str:
    """`base64url(payload).base64url(hmac)`, the same wire shape as a capability token."""
    if len(secret) < 16:
        raise ValueError("The licence secret must be at least 16 bytes")
    payload = _b64(licence.canonical_bytes())
    return f"{payload}.{_mac(payload.encode('ascii'), secret)}"


def load_licence(wire: str, secret: bytes, now_s: float, *, station_id: str) -> Licence:
    """Parse, check the signature, the clock and the bench. Raises a `LicenceProblem`.

    `station_id` is required rather than optional: a default would mean a caller who forgot it
    got a licence that passed, and the bench check is the one that stops a customer's licence
    being copied to a second desk.
    """
    payload, _, signature = wire.partition(".")
    if not payload or not signature:
        raise LicenceInvalid("That licence is malformed.")
    if not hmac.compare_digest(signature, _mac(payload.encode("ascii"), secret)):
        # Before parsing: an unsigned licence learns nothing about what this desk expects.
        raise LicenceInvalid("That licence is not signed by this vendor.")
    try:
        fields = json.loads(_unb64(payload))
    except (ValueError, UnicodeDecodeError) as error:
        raise LicenceInvalid("That licence is malformed.") from error
    try:
        licence = Licence.model_validate(fields)
    except ValueError as error:
        raise LicenceInvalid(f"That licence is not coherent: {error}") from error
    if licence.is_expired(now_s):
        raise LicenceExpired(
            f"Licence {licence.id!r} expired at {licence.expires_at_s}; this desk is read-only "
            "until it is renewed."
        )
    if not licence.covers_station(station_id):
        raise LicenceWrongStation(f"Licence {licence.id!r} was not issued for station {station_id!r}.")
    return licence


def capabilities_in_edition(edition: Edition) -> frozenset[Capability]:
    """The capabilities whose implementing module this edition actually ships."""
    manifest = MANIFESTS[edition]
    return frozenset(
        capability
        for capability, module in CAPABILITY_MODULES.items()
        if not manifest.excludes(module)
    )


def effective_capabilities(
    licence: Licence | None, edition: Edition, role: Role
) -> frozenset[Capability]:
    """The three-way intersection: what shipped, what was licensed, what the role grants.

    `licence is None` is read-only, and so is a licence issued for a different edition: in both
    cases nothing has established what this desk was sold, and guessing upwards is the one
    mistake that cannot be undone by an audit afterwards.
    """
    shipped = capabilities_in_edition(edition)
    if licence is None or licence.edition is not edition:
        return capabilities_for(role, READ_ONLY_CAPABILITIES) & shipped
    return capabilities_for(role, licence.capabilities) & shipped


class SafeModeSink(Protocol):
    """Told that this desk went read-only, and deliberately not told why.

    A Protocol in this package's own vocabulary, satisfied structurally, because
    `core/editions/` must not import a telemetry module: the reason a licence failed is free
    text that can name a path, a licence id or a customer, and a pilot file has no field for
    any of those. The reason stays in the audit log, where it is already written.

    Only one direction. Leaving safe mode is an audit line and not a number, because a count
    of departures without their durations would make a desk that recovered instantly and one
    that recovered at the end of the shift read the same.
    """

    def note_safe_mode_entered(self, at_s: float) -> None: ...


class LicenceState:
    """This desk's licence, its safe mode, and an audit line for every change of either.

    Both directions are written. A log that records entering safe mode but not leaving it
    cannot answer "was this unit built under a valid licence", which is the only question the
    log exists to answer.
    """

    def __init__(
        self,
        audit: AuditLog,
        *,
        station_id: str,
        edition: Edition,
        sink: SafeModeSink | None = None,
    ) -> None:
        self._audit = audit
        self._sink = sink
        self._station_id = station_id
        self._edition = edition
        self._licence: Licence | None = None
        self._safe_mode: SafeMode | None = SafeMode(reason="no licence has been loaded")

    @property
    def licence(self) -> Licence | None:
        return self._licence

    @property
    def safe_mode(self) -> SafeMode | None:
        return self._safe_mode

    def load(self, wire: str, secret: bytes, now_s: float) -> Licence | None:
        """Adopt a licence, or enter safe mode carrying the reason. Never raises."""
        try:
            licence = load_licence(wire, secret, now_s, station_id=self._station_id)
        except LicenceProblem as problem:
            # The held licence goes too. A licence that has just been found expired is not one
            # this desk may keep running on because it was valid a minute ago.
            self._licence = None
            self._enter(SafeMode(reason=str(problem)), now_s)
            return None
        if licence.edition is not self._edition:
            self._licence = None
            self._enter(
                SafeMode(
                    reason=(
                        f"licence {licence.id!r} is for the {licence.edition} edition and this "
                        f"build is {self._edition}"
                    )
                ),
                now_s,
            )
            return None
        self._adopt(licence, now_s)
        return licence

    def revoke(self, reason: str, now_s: float) -> None:
        """Drop the licence and go read-only — an expiry noticed mid-shift, or a renewal."""
        self._licence = None
        self._enter(SafeMode(reason=reason), now_s)

    def desk_capabilities(self) -> frozenset[Capability]:
        """What this *desk* may do at all, before anybody's role narrows it further.

        Role-free on purpose. The gateway's licence set is desk-wide — a token is minted per
        session with `capabilities_for(role, licensed)` — so a composition that had to name a
        role here would have to pick one, and any pick would be a second opinion about what
        the person at the desk may do.

        In safe mode the set keeps `verify.record`, because the open unit still has to be
        sealable. That is not the same as permitting a new unit: `verify.start_unit` requires
        the identical capability, and `refuse` is what holds it by name.
        """
        shipped = capabilities_in_edition(self._edition)
        if self._safe_mode is not None and self._safe_mode.read_only:
            return (READ_ONLY_CAPABILITIES | {Capability.verify_record}) & shipped
        if self._licence is None:
            # Unreachable while `_safe_mode` and `_licence` move together, and read-only
            # anyway: nothing has established what this desk was sold.
            return READ_ONLY_CAPABILITIES & shipped
        return self._licence.capabilities & shipped

    def capabilities(self, role: Role) -> frozenset[Capability]:
        """What `role` may do right now, licence and safe mode both applied."""
        return capabilities_for(role, self.desk_capabilities())

    def refuse(self, skill: str) -> str | None:
        """Why `skill` may not run, or `None`. Safe mode is the only thing that refuses here.

        A reason rather than a `bool`, because this is the one refusal a capability set cannot
        express — `verify.start_unit` and `verify.seal` require the identical capability at the
        identical tier — so an operator who is refused has no other way to learn why.
        """
        if self._safe_mode is None or self._safe_mode.permits(skill):
            return None
        return f"This desk is in safe mode, so {skill} is held: {self._safe_mode.reason}"

    def permits(self, skill: str) -> bool:
        """Whether a named skill may run at all. One holder: `refuse` decides."""
        return self.refuse(skill) is None

    def _adopt(self, licence: Licence, now_s: float) -> None:
        left = self._safe_mode
        self._licence = licence
        self._safe_mode = None
        if left is not None:
            self._record("licence.safe_mode_left", now_s, reason=left.reason, licence=licence.id)
        self._record("licence.adopted", now_s, licence=licence.id, customer=licence.customer)

    def _enter(self, safe_mode: SafeMode, now_s: float) -> None:
        held = self._safe_mode
        self._safe_mode = safe_mode
        if held is not None and held.reason == safe_mode.reason:
            # The same reason twice is not a transition, and a log that repeated it every
            # perception cycle would bury the ones that are.
            return
        self._record("licence.safe_mode_entered", now_s, reason=safe_mode.reason)
        # After the audit line, and behind the same suppression: a pilot counts transitions
        # into read-only, not the cycles a desk spent there.
        if self._sink is not None:
            self._sink.note_safe_mode_entered(now_s)

    def _record(self, event: str, now_s: float, **fields: object) -> None:
        self._audit.append(
            {
                "event": event,
                "at_s": now_s,
                "station_id": self._station_id,
                "edition": str(self._edition),
                **fields,
            }
        )


__all__ = [
    "CAPABILITY_MODULES",
    "READ_ONLY_CAPABILITIES",
    "SAFE_MODE_SKILLS",
    "SEALING_SKILL",
    "Licence",
    "LicenceExpired",
    "LicenceInvalid",
    "LicenceProblem",
    "LicenceState",
    "LicenceWrongStation",
    "SafeMode",
    "SafeModeSink",
    "capabilities_in_edition",
    "effective_capabilities",
    "load_licence",
    "sign_licence",
]
