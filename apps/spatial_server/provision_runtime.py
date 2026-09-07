"""First-run provisioning: how a desk with no keyboard gets its first principal.

`DoGateway` answers 503 until a credentials file holds a principal *and* a token secret
exists — with no default secret and no seeded account, deliberately (`do_runtime.py`). That
is the right default and it is also a deadlock on a screenless desk: enabling the thing
whose whole premise is that there is no terminal needs a terminal.

**How the credential is entered, and why.** From a phone on the desk's own network — not by
dictation. No desk has a microphone (`ListenRuntime.frames` is `None` on every one today)
and voice is off by default, so a dictated secret is a path nobody could run; and a spoken
password is audible to the whole room and passes through `core.listen.buffer.RingBuffer`,
which is the byte this system holds least carefully. So the desk *projects* a pairing code
and accepts the credential over HTTP: the code proves the person is standing at the desk,
the client address proves they are on its network, and both are required. What that does not
buy: the desk speaks plain HTTP, so the secret crosses the LAN unencrypted. That is written
down in `docs/commissioning.md` rather than papered over.

**What this may never become.** It creates the *first* principal and nothing else. Once one
exists the claim route is gone forever, and "one exists" is read from the credentials file
rather than from a flag in this process, so a restart cannot re-open it. While the desk is
unprovisioned this panel is the only *content* on it: a work instruction beside a "set your
password" panel is a phishing surface. The cursor and the dwell rings are left alone,
because a ring that tracks a fingertip cannot ask anybody for a secret.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from core.config import Settings, settings
from core.do.audit import AuditLog
from core.do.credentials import MalformedCredentials, load_credentials, write_credential
from core.do.identity import Role
from core.surface import AddOp, RectMM, RemoveOp, SceneElement, SceneOp
from core.surface.units import MM_PER_M

if TYPE_CHECKING:  # pragma: no cover - import cycle only at type-check time
    from apps.spatial_server.context import ServerContext

logger = logging.getLogger(__name__)

PROVISION_PREFIX = "provision-"
# The first principal is an admin because the *second* one has to come from somewhere, and
# an operator cannot write credentials. There is no choice of role here: a route that could
# mint any role is the admin panel this must never become.
PROVISION_ROLE = Role.admin
MIN_SECRET_LENGTH = 12
# Five wrong codes and the projected one is replaced, so a guesser at the keyboard has to
# come back and look at the desk again.
MAX_ATTEMPTS = 5
# No O/0, I/1, S/5, B/8, Z/2: this is read off a projected surface at arm's length.
CODE_ALPHABET = "ACDEFGHJKLMNPQRTUVWXY34679"
CODE_LENGTH = 6
# How long the desk says "provisioned" before it goes back to being a desk.
CONFIRMATION_S = 30.0
# Interaction feedback, which carries no content and is left in place.
CURSOR_IDS = frozenset({"pointer"})
CURSOR_PREFIX = "dwell-ring-"

_SECRET_BYTES = 32
_TEXT_STYLE = {"color": "#f4f4f4", "font-size": "14px"}


@dataclass
class ProvisionRuntime:
    """The pairing code and the count of wrong guesses. One `ServerContext` field.

    Here rather than a module global for the reason every other runtime is: two apps in one
    process (which the tests build) must not share a pairing code, and test order must not
    decide which one is projected.
    """

    code: str = ""
    attempts: int = 0
    claims: int = 0
    confirmed_at_s: float | None = None
    confirmed_principal: str = ""

    def pairing_code(self) -> str:
        """The code on the desk, minted once per process on first read."""
        if not self.code:
            self.code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))
        return self.code

    def rotate_code(self) -> str:
        self.code = ""
        self.attempts = 0
        return self.pairing_code()

    def check_code(self, offered: str) -> bool:
        """Whether `offered` is the projected code. Counts, and rotates at the limit."""
        expected = self.pairing_code()
        if secrets.compare_digest(offered.strip().upper(), expected):
            return True
        self.attempts += 1
        if self.attempts >= MAX_ATTEMPTS:
            self.rotate_code()
        return False


def is_provisioned(config: Settings) -> bool:
    """Whether this desk already has a principal.

    A credentials file we cannot parse counts as provisioned. That is the conservative
    answer: an unreadable file is a fault to be fixed, not an invitation to write a fresh
    admin beside whatever is in it.
    """
    try:
        return bool(load_credentials(config.do_credentials_path).principal_ids())
    except MalformedCredentials:
        logger.warning(
            "%s cannot be read as principals; provisioning is closed until it is fixed",
            config.do_credentials_path,
        )
        return True


def is_local_client(host: str | None) -> bool:
    """Whether an address is on this machine or its own network.

    A hostname is not accepted, only a literal address: resolving one would let whoever
    controls DNS decide whether provisioning is local.
    """
    if not host:
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_private or address.is_link_local


def write_token_secret(path: Path, secret: str) -> None:
    """Write the gateway's signing key, never world-readable, not even briefly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(handle, "w", encoding="utf-8") as file:
        file.write(secret + "\n")


def read_token_secret(config: Settings) -> str | None:
    """The signing key from the environment, or the one provisioning wrote.

    The environment wins: a station whose unit file sets a secret is stating it, and a file
    left behind by an earlier provisioning must not quietly override that.
    """
    if config.do_token_secret is not None:
        return config.do_token_secret.get_secret_value()
    path = config.do_token_secret_path
    if not path.exists():
        return None
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        logger.warning("%s exists but cannot be read as a token secret", path)
        return None


def provision(
    config: Settings,
    runtime: ProvisionRuntime,
    principal_id: str,
    secret: str,
    *,
    now_s: float,
) -> str:
    """Write the first principal and a signing key. Returns the principal id.

    The generated key is never returned and never projected: nothing needs to read it but
    the gateway, and a value on the desk is a value a phone camera has.
    """
    write_credential(config.do_credentials_path, principal_id, secret, PROVISION_ROLE)
    if read_token_secret(config) is None:
        write_token_secret(config.do_token_secret_path, secrets.token_hex(_SECRET_BYTES))
    runtime.claims += 1
    runtime.confirmed_at_s = now_s
    runtime.confirmed_principal = principal_id
    # Recorded where every other decision at this desk is recorded. Provisioning is the one
    # action nobody was signed in for, which is exactly why it must not be the one action
    # with no line in the log.
    AuditLog(config.do_audit_path).append(
        {
            "event": "provision.first_principal",
            "principal_id": principal_id,
            "role": PROVISION_ROLE.value,
            "at_s": now_s,
        }
    )
    return principal_id


def _panel_elements(runtime: ProvisionRuntime, config: Settings) -> tuple[SceneElement, ...]:
    width_mm = config.desk_size_m[0] * MM_PER_M
    depth_mm = config.desk_size_m[1] * MM_PER_M
    panel = RectMM(
        x_mm=width_mm * 0.2, y_mm=depth_mm * 0.25, w_mm=width_mm * 0.6, h_mm=depth_mm * 0.5
    )
    line_h = panel.h_mm / 5.0
    return (
        SceneElement(
            id=f"{PROVISION_PREFIX}panel",
            kind="rect",
            bounds=panel,
            z=200,
            style={"background": "#101828", "border": "2px solid #f4f4f4"},
        ),
        SceneElement(
            id=f"{PROVISION_PREFIX}title",
            kind="text",
            bounds=RectMM(
                x_mm=panel.x_mm + 10.0, y_mm=panel.y_mm + line_h * 0.4, w_mm=panel.w_mm - 20.0, h_mm=line_h
            ),
            z=201,
            content="This desk is not provisioned yet",
            style=dict(_TEXT_STYLE),
        ),
        SceneElement(
            id=f"{PROVISION_PREFIX}instruction",
            kind="text",
            bounds=RectMM(
                x_mm=panel.x_mm + 10.0, y_mm=panel.y_mm + line_h * 1.6, w_mm=panel.w_mm - 20.0, h_mm=line_h * 2
            ),
            z=201,
            content=(
                f"On a phone on this network, open this desk on port {config.port} at "
                f"/api/provision/claim and send the code below with the first operator's "
                f"name and a secret of at least {MIN_SECRET_LENGTH} characters."
            ),
            style=dict(_TEXT_STYLE),
        ),
        SceneElement(
            id=f"{PROVISION_PREFIX}code",
            kind="text",
            bounds=RectMM(
                x_mm=panel.x_mm + 10.0, y_mm=panel.y_mm + line_h * 3.6, w_mm=panel.w_mm - 20.0, h_mm=line_h
            ),
            z=201,
            content=runtime.pairing_code(),
            style={"color": "#ffd166", "font-size": "28px", "letter-spacing": "6px"},
        ),
    )


def _confirmation_elements(
    runtime: ProvisionRuntime, config: Settings
) -> tuple[SceneElement, ...]:
    width_mm = config.desk_size_m[0] * MM_PER_M
    depth_mm = config.desk_size_m[1] * MM_PER_M
    return (
        SceneElement(
            id=f"{PROVISION_PREFIX}confirmation",
            kind="text",
            bounds=RectMM(
                x_mm=width_mm * 0.2, y_mm=depth_mm * 0.45, w_mm=width_mm * 0.6, h_mm=depth_mm * 0.1
            ),
            z=201,
            # The principal, never the signing key. A confirmation that quoted the secret
            # would put it on the desk for as long as anybody was looking.
            content=f"Provisioned. {runtime.confirmed_principal} may sign in as "
            f"{PROVISION_ROLE.value}.",
            style=dict(_TEXT_STYLE),
        ),
    )


def _is_cursor(element_id: str) -> bool:
    return element_id in CURSOR_IDS or element_id.startswith(CURSOR_PREFIX)


def provisioning_ops(
    context: ServerContext, *, now_s: float, config: Settings
) -> tuple[SceneOp, ...]:
    """What the scene should become. Pure against the store's current scene."""
    runtime = context.provision
    scene = context.scene_store.scene
    ours = tuple(item for item in scene.element_ids() if item.startswith(PROVISION_PREFIX))
    if is_provisioned(config):
        showing = (
            runtime.confirmed_at_s is not None and now_s - runtime.confirmed_at_s <= CONFIRMATION_S
        )
        if not showing:
            return tuple(RemoveOp(id=item) for item in ours)
        wanted = _confirmation_elements(runtime, config)
        stale = tuple(
            RemoveOp(id=item)
            for item in ours
            if item not in {element.id for element in wanted}
        )
        return stale + tuple(AddOp(element=element) for element in wanted)
    wanted = _panel_elements(runtime, config)
    foreign = tuple(
        RemoveOp(id=item)
        for item in scene.element_ids()
        if not item.startswith(PROVISION_PREFIX) and not _is_cursor(item)
    )
    return foreign + tuple(AddOp(element=element) for element in wanted)


async def refresh_provisioning(context: ServerContext, *, now_s: float) -> bool:
    """Draw or clear the provisioning panel. Returns whether the scene changed.

    Skipped in simulation: a development desk is not an appliance waiting to be
    commissioned, and blanking its scene to demand a password would be a surprise rather
    than a safeguard.
    """
    if settings.simulation:
        return False
    update = context.scene_store.mutate(*provisioning_ops(context, now_s=now_s, config=settings))
    if not update.ops:
        return False
    await context.surface_hub.broadcast()
    return True
