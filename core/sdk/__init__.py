"""The app boundary: what a third-party app may ask for, and how it is run.

Absent from the industrial artefact — `core.editions.manifest.INDUSTRIAL` excludes this package,
because third-party code has no place on a certified production station.

Nothing in here imports `ai`, `providers`, `apps` or `devices`, and nothing in here imports
`core.verify` or `core.guidance`: an app cannot reach a verdict, and the way that is guaranteed is
that the package holding the app boundary cannot name the package holding the verdicts.
"""

from core.sdk.host import (
    AppHost,
    AppProcess,
    AppTimeout,
    FakeAppProcess,
    app_capabilities,
    scene_elements,
)
from core.sdk.limits import AppLimits, AppStatus, RateLimiter
from core.sdk.manifest import (
    API_VERSION,
    FORBIDDEN_CAPABILITIES,
    GRANTABLE_CAPABILITIES,
    MAX_REQUESTED_CAPABILITIES,
    AppId,
    AppManifest,
    ManifestInvalid,
    PanelRequest,
    load_manifest,
)
from core.sdk.protocol import (
    MAX_ELEMENTS_PER_PANEL,
    MAX_MESSAGE_BYTES,
    AppElement,
    AppElementKind,
    AppInputEvent,
    AppInputKind,
    AppMessage,
    AppToHost,
    CallSkill,
    HostToApp,
    Input,
    Log,
    LogLevel,
    ProtocolError,
    Ready,
    SetPanelElements,
    SkillResult,
    Started,
    Stopping,
    app_text,
    decode,
    encode,
)

__all__ = [
    "API_VERSION",
    "FORBIDDEN_CAPABILITIES",
    "GRANTABLE_CAPABILITIES",
    "MAX_ELEMENTS_PER_PANEL",
    "MAX_MESSAGE_BYTES",
    "MAX_REQUESTED_CAPABILITIES",
    "AppElement",
    "AppElementKind",
    "AppHost",
    "AppId",
    "AppInputEvent",
    "AppInputKind",
    "AppLimits",
    "AppManifest",
    "AppMessage",
    "AppProcess",
    "AppStatus",
    "AppTimeout",
    "AppToHost",
    "CallSkill",
    "FakeAppProcess",
    "HostToApp",
    "Input",
    "Log",
    "LogLevel",
    "ManifestInvalid",
    "PanelRequest",
    "ProtocolError",
    "RateLimiter",
    "Ready",
    "SetPanelElements",
    "SkillResult",
    "Started",
    "Stopping",
    "app_capabilities",
    "app_text",
    "decode",
    "encode",
    "load_manifest",
    "scene_elements",
]
