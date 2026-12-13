from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SPATIAL_", env_file=".env", extra="ignore")
    environment: str = Field(default="development", alias="ENV")
    simulation: bool = True
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"
    config_path: Path = Path("configs/default.yaml")
    calibration_directory: Path = Path("configs/calibration")
    database_url: str = Field(
        default="sqlite:///configs/spatial.db",
        validation_alias=AliasChoices("SPATIAL_DATABASE_URL", "DATABASE_URL"),
    )
    camera_device_index: int = 0
    camera_additional_device_indices: str = ""
    camera_auto_discover: bool = False
    camera_discovery_max_index: int = Field(default=8, ge=0, le=64)
    camera_discovery_max_consecutive_unavailable: int = Field(default=2, ge=1, le=16)
    # Streams this station's camera fleet includes, comma-separated (`rtsp://`, `http://`).
    # A URL may carry a password, so nothing renders one: `devices.cameras.network.redact_url`
    # is what reaches a payload or a log.
    camera_network_urls: str = ""
    camera_stream_fps: int = Field(default=12, ge=1, le=30)
    camera_mirrored: bool = True
    projector_id: str = "browser-projector"
    projector_resolution: str = "1920x1080"
    # Which enumerated display the projector is. `None` lets the machine choose, and the
    # choice is never the primary display: a monitor is not a projector. A commissioned
    # station sets this, because "the first non-primary display" changes when someone
    # plugs in a second monitor.
    projector_display_index: int | None = Field(default=None, ge=0)
    vision_backend: str = "contours"
    yolo_model: str = "yolo11n.pt"
    yolo_confidence: float = 0.25
    hand_tracking: bool = False
    hand_confidence: float = 0.5
    # Which hand provider. "legacy" is `mp.solutions.hands`; "tasks" is the MediaPipe Tasks
    # API, which returns metric hand-local world landmarks and a canned gesture category from
    # the same inference. Legacy stays the default until a bench says otherwise: measured on
    # identical frames the two agree to 0.0 px and run within noise, so the switch buys new
    # outputs, not accuracy.
    hands_backend: Literal["legacy", "tasks"] = "legacy"
    hand_max_hands: int = Field(default=2, ge=1, le=4)
    # MediaPipe assigns handedness *assuming a mirrored image*, and offers no option for it.
    # This says whether the frame reaching the detector is mirrored, so it defaults to
    # `camera_mirrored`'s own default: a desk that turns that off has to turn this off too,
    # and a downward or forward camera that never mirrored inverts every label until it does.
    hand_camera_mirrored: bool = True
    # Canned-gesture scores on clean reference images ran 0.5-0.9, so a naive 0.8 threshold
    # suppresses nearly everything. Tuned against desk footage, which is why it is a field.
    gesture_score_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    # Pose, and off by default. Holistic and the gesture recogniser measured 37.6 ms back to
    # back on a developer machine against a 33.3 ms perception period, so this is decimated
    # rather than merely optional: once every ten perception cycles is about 3 Hz, which is the
    # rate a torso moves at. A station has one operator, so the provider behind it is
    # single-person by design — see `core/world/bodies.py`.
    holistic_enabled: bool = False
    holistic_every_n_cycles: int = Field(default=10, ge=1)
    # How near a triangulated hand's wrist must be to a triangulated pose wrist to be called
    # this operator's. Generous, because both ends carry triangulation error no bench has
    # measured yet; a bystander leaning over the same desk is further away than this.
    holistic_hand_attach_distance_m: float = Field(default=0.25, gt=0.0)
    # Where the `.task` bundles live, fetched by `scripts/fetch_models.py` at provision time
    # because a commissioned appliance has no network at boot. Not `model_dir`, which the
    # plan named: pydantic reserves the `model_` prefix and the field would collide.
    models_directory: Path = Path("models")
    # Touch. 700 ms is long enough that a passing hand does not select and short enough
    # that a deliberate rest does not feel like waiting; the ring makes the wait legible.
    dwell_ms: int = Field(default=700, gt=0)
    dwell_release_ms: int = Field(default=150, ge=0)
    hover_margin_m: float = Field(default=0.004, gt=0.0)
    dwell_jitter_tolerance_m: float = Field(default=0.012, gt=0.0)
    # A pinch in real millimetres, used whenever the hand carries a metric skeleton. The
    # normalized-image threshold inside `PlanarInteractionController` is the fallback for the
    # legacy backend, and it is scale-dependent by construction; this one is not.
    pinch_threshold_mm: float = Field(default=35.0, gt=0.0, le=200.0)
    fusion_max_skew_ms: float = 50.0
    camera_time_offsets_ms: str = ""
    room_depth_auto_ingest: bool = False
    room_depth_ingest_interval_ms: int = Field(default=1_000, ge=0)
    room_depth_sample_stride_px: int = Field(default=4, ge=1, le=64)
    room_point_cloud_auto_ingest: bool = False
    room_point_cloud_ingest_interval_ms: int = Field(default=1_000, ge=0)
    # The world timeline is working memory for verification, not production history:
    # whichever ceiling bites first prunes. Roughly twenty minutes of a busy desk.
    desk_id: str = "desk-1"
    # The stated desk size. Until one measurement is spoken this is an assumption, and
    # `ScaleSource.assumed` says so; it is never treated as a measured extent.
    desk_size_m: tuple[float, float] = (1.2, 0.7)
    desk_grid_cols: int = Field(default=8, ge=1)
    desk_grid_rows: int = Field(default=5, ge=1)
    # Drift probing costs four projected frames, so it is rate-limited: the perception
    # loop is already the slow loop, and Stage 1's carry-forward asks it not to grow.
    desk_drift_check_interval_s: float = Field(default=300.0, gt=0.0)
    desk_min_legibility: float = Field(default=0.5, ge=0.0, le=1.0)
    world_timeline_max_events: int = Field(default=4096, ge=1)
    world_timeline_max_age_s: float = Field(default=600.0, gt=0.0)
    # A vision advisor: a model that says what it thinks is on the desk. Advisory and nothing
    # else — nothing it reports can reach a `Verdict`. Empty means no model is asked anything,
    # which is the default, so an unconfigured desk behaves exactly as it did before.
    # A `Literal` rather than a `str`: a station that asked for "yolo" is told so at start-up by
    # pydantic, once and loudly. A free string would need a runtime branch for the unknown name,
    # and the honest behaviour there — refuse every cycle — reads in the state route exactly like
    # a model that keeps timing out.
    vision_advisor: Literal["", "local", "remote", "multimodal"] = ""
    vision_advisor_endpoint: str = ""
    # How often the advisor is consulted, on the slow loop. Not a budget: a slow advisor is
    # skipped, never waited for, and `STAGE0_BUDGETS` is deliberately unchanged by this.
    vision_advisor_interval_s: float = Field(default=2.0, gt=0.0)
    vision_advisor_timeout_s: float = Field(default=2.0, gt=0.0)
    vision_advisor_min_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    # A model's box over glare is a detection of our own light. Below this *measured*
    # coverage the thing is not drawn at all, because a faint outline still invents an object.
    advisory_min_reliable_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    # How many advisory things the desk will draw at once. A bench covered in labels is a
    # bench nobody can work on, and the cap keeps the most confident rather than the first.
    advisory_max_things: int = Field(default=8, ge=0)
    gemini_ocr_enabled: bool = False
    gemini_scene_enabled: bool = False
    gemini_agent_enabled: bool = False
    gemini_use_api_key: bool = Field(
        default=False,
        validation_alias=AliasChoices("SPATIAL_GEMINI_USE_API_KEY", "GEMINI_USE_API_KEY"),
    )
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_GEMINI_API_KEY", "GEMINI_API_KEY"),
    )
    gemini_project: str | None = Field(
        default=None,
        validation_alias=AliasChoices("SPATIAL_GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_PROJECT"),
    )
    gemini_location: str = Field(
        default="global",
        validation_alias=AliasChoices("SPATIAL_GOOGLE_CLOUD_LOCATION", "GOOGLE_CLOUD_LOCATION"),
    )
    gemini_model: str = "gemini-3.7-flash"
    # Development only: seed a scene and a warp at startup so the projector renderer
    # has something to draw. Off by default — the test suite must see an empty scene.
    surface_dev_scene: bool = False
    # Do — the capability gateway. There is no default token secret: without one the
    # gateway refuses to be built and `/api/do/*` answers 503. A shipped default would
    # be a signing key every install shared, which is the same as no signature at all.
    do_token_secret: SecretStr | None = None
    # Where first-run provisioning writes a generated signing key, and the fallback the
    # gateway reads when the environment holds no secret. A screenless desk cannot be given
    # one by an installer at a terminal; `provision_runtime.py` is how it gets one instead.
    # The environment still wins, so a station whose unit file states a secret keeps it.
    do_token_secret_path: Path = Path("configs/do-token-secret")
    do_token_ttl_s: float = Field(default=300.0, gt=0.0)
    do_session_ttl_s: float = Field(default=8 * 3600.0, gt=0.0)
    # The only directory file skills can reach. Handles are minted from what is inside
    # it; nothing above it is representable, because no skill takes a path.
    do_file_root: Path = Path("configs/do-files")
    do_audit_path: Path = Path("configs/do-audit.jsonl")
    # Principals and pbkdf2 hashes. An absent file means nobody can sign in, which is
    # the right default for a desk that has not been given operators yet.
    do_credentials_path: Path = Path("configs/do-credentials.json")
    # Comma-separated capability names, or empty for "every capability this build has".
    # A licence only ever narrows what a role already granted (spec §11).
    do_licensed_capabilities: str = ""
    # The MCP bridge (`python3 -m apps.spatial_mcp`): a separate process an MCP client such as
    # Claude Desktop launches over stdio. It is an HTTP client of *this* server and acts only
    # through `/api/do/*`, so it holds no authority of its own — a principal signs it in like any
    # operator. Plain `http` is accepted only for a loopback host, because the secret travels in
    # the login body. No default principal and no default secret: an unconfigured bridge reads
    # the desk and refuses to act, saying which setting is missing.
    mcp_desk_url: str = "http://127.0.0.1:8000"
    mcp_principal_id: str = ""
    mcp_secret: SecretStr | None = None
    mcp_http_timeout_s: float = Field(default=10.0, gt=0.0)
    # Listening. Off until a desk is commissioned: a microphone that starts with the
    # server is not a decision an installer should discover after the fact.
    listen_enabled: bool = False
    listen_wake_word: str = "spatial"
    # A local speech model on disk. `None` means no transcription on this desk, which
    # leaves `POST /api/listen/text` as the way in.
    listen_stt_model_path: Path | None = None
    listen_max_turns: int = Field(default=6, gt=0)
    listen_deadline_s: float = Field(default=20.0, gt=0.0)
    # How long the desk waits before a mutating spoken command takes effect, and how
    # long it waits for the model before falling back to the phrase table. The hold is
    # the operator's window to say "no, not that"; the deadline is shorter than any
    # patience for a cloud round trip.
    listen_hold_s: float = Field(default=4.0, gt=0.0)
    listen_cloud_deadline_s: float = Field(default=2.0, gt=0.0)
    # The microphone. Off separately from `listen_enabled`, because a commissioned desk with
    # a dead capture device should say so rather than look like a desk nobody spoke to.
    microphone_enabled: bool = False
    # A device name or index as `sounddevice` spells it. `None` is the system default.
    microphone_device: str | None = None
    # 100 frames is two seconds at 20 ms. Deep enough for a wake word plus a short utterance
    # to survive one slow perception cycle, shallow enough that a stalled drain is heard as
    # dropped audio rather than as latency.
    microphone_queue_frames: int = Field(default=100, gt=0)
    # Work instructions. A photograph has to survive being looked at from arm's length on
    # a lit bench, so it asks more of the surface than text does — hence a threshold of its
    # own, above `desk_min_legibility`.
    guidance_min_legibility: float = Field(default=0.55, ge=0.0, le=1.0)
    # An ArUco dictionary *name*. Resolved to an int inside `MarkerDetector.__init__`, and
    # an unknown name raises: a detector quietly reading the wrong dictionary finds nothing
    # and looks exactly like an empty desk.
    guidance_marker_dictionary: str = "DICT_4X4_50"
    # The desk shell. Off by default: a station running a work instruction has no use for
    # movable panels, and the industrial artefact does not contain the code at all.
    shell_enabled: bool = False
    # Panels hold text a person reads at arm's length, so the floor is the desk's own rather
    # than a photograph's. Below it a panel is refused a spot and says so.
    shell_min_legibility: float = Field(default=0.5, ge=0.0, le=1.0)
    # A ceiling on panels, not a suggestion: `place` searches the desk per panel, and a desk
    # holding thirty panels has no room left to work on anyway. The literal rather than
    # `core.shell.models.MAX_PANELS`: settings must not import the shell, because the shell is
    # the package the industrial build does not contain.
    shell_max_panels: int = Field(default=12, gt=0)
    shell_workspace_root: Path = Path("configs/shell")
    # Casting a host window onto the desk. Off by default for two reasons, and the second is the
    # one that matters: the industrial artefact does not contain `core.cast` at all, and screen
    # capture needs a permission a person grants on both platforms this runs on — a desk that
    # started grabbing windows because a default said so would be doing it unasked.
    cast_enabled: bool = False
    # Grabs a second, per pane. Ten is for reading and pointing at a window, not for watching
    # video in one; see `core.cast.controller.MAX_FPS`. The literal rather than that constant,
    # because settings must not import the package the industrial build does not contain.
    cast_max_fps: float = Field(default=10.0, gt=0.0, le=30.0)
    # A legibility limit rather than a performance one: a fifth window on a 600 mm desk is
    # smaller than its own scrollbars.
    cast_max_panes: int = Field(default=4, gt=0, le=8)
    # Reading the machine beside the desk. Off by default for the two reasons casting is, and a
    # third: reading somebody's screen at all is something a person consents to once, so a desk
    # that did it because a default said so would have consent to nothing. With it on, the screen
    # is read through whatever pane casting already opened — there is no second grabber.
    computer_use_enabled: bool = False
    # Driving the machine beside the desk. Off by default for the same three reasons
    # `computer_use_enabled` is, and a fourth: moving somebody's cursor is acting on their machine,
    # which needs permission separately from reading it. With it on, exactly four mouse skills are
    # registered — the keyboard is excluded by not being registered, and applications and the
    # browser arrive through their own adapters and their own settings rather than through this one.
    computer_pointer_enabled: bool = False
    # Seconds between reads. Two, not thirty a second: a screen read at camera rate is a
    # recording, and nothing the agent does with it needs a frame it could not have asked for.
    # Deliberately not in `STAGE0_BUDGETS` — a slow screen does not make a slower desk acceptable.
    computer_screen_interval_s: float = Field(default=2.0, gt=0.0, le=60.0)
    #: The display this station drives, in pixels. `None` — the default — is a
    #: station with no configured display, which has no pointer target at all. A
    #: zero would be a target every click is inside the bounds of by accident.
    computer_display_width_px: int | None = None
    computer_display_height_px: int | None = None
    #: How far a click may land from where it was aimed and still be worth sending.
    #: A mapping whose measured accuracy is worse than this refuses rather than
    #: clicking approximately.
    computer_pointer_tolerance_px: float = 2.0
    #: How long a consequential host action may hold the pointer before the lock is
    #: treated as stuck. An expiry is counted and published; it is never silent.
    computer_action_lock_timeout_s: float = 5.0
    #: The debugging port a person started their *own* browser with. `0` — the default — is a
    #: station with no browser endpoint at all, and there is no host setting beside it: the
    #: endpoint is loopback, because a debugging port carries no authentication and a station that
    #: could be pointed at another machine's browser could be pointed at somebody's session. This
    #: desk attaches to a browser somebody opened; nothing here starts one.
    computer_browser_debug_port: int = Field(default=0, ge=0, le=65_535)
    #: How long the desk waits for that browser to answer. A browser a person is using is either
    #: there or gone; a long wait would hold a skill call open across a page load.
    computer_browser_timeout_s: float = Field(default=2.0, gt=0.0, le=30.0)
    #: Every address this desk may open, stated by a person at commissioning. Empty by default, so
    #: an unconfigured station can navigate nowhere: `browser.navigate` takes a handle for one of
    #: these and there is no argument anywhere that holds a URL a caller composed. Normalised to
    #: scheme and host by `core.computer.browser.origin_of`, so a path here grants the origin.
    computer_browser_origins: list[str] = Field(default_factory=list)
    # Physical / digital fusion (spec §18.5). Off by default, and it stays useless until a
    # display has a pose: half of every link is a screen element.
    fusion_enabled: bool = False
    # Where each screen is, stated by an operator with a tape measure at commissioning:
    # `{"display-1": [1920, 1080]}` and `{"display-1": [x0, y0, x1, y1, x2, y2, x3, y3]}`, the
    # active area's corners in desk millimetres, clockwise from top-left. Plain numbers rather
    # than a pose type because settings must not import the package the industrial build does
    # not contain — `core.fusion.display.configured_displays` is what turns these into poses,
    # and a pose built from them carries `accuracy_mm is None`, because nobody measured one.
    fusion_display_size_px: dict[str, list[int]] = Field(default_factory=dict)
    fusion_display_corners_mm: dict[str, list[float]] = Field(default_factory=dict)
    # Seconds between correlation passes. One, not thirty a second: a link is a claim about two
    # things being the same thing, and re-deciding that at camera rate would make the store churn
    # rather than settle. Deliberately not in `STAGE0_BUDGETS` — slow correlation does not make a
    # slower desk acceptable, the same reason `computer_screen_interval_s` is not in it.
    fusion_interval_s: float = Field(default=1.0, gt=0.0, le=60.0)
    # Verification. There is no default seal secret, for the reason there is no default
    # `do_token_secret`: a shipped key would sign every station's records identically, and a
    # signature every desk can produce evidences nothing. Without one, `check` and `resolve`
    # still work and `seal` refuses and says why.
    verify_seal_secret: SecretStr | None = None
    # What a record says it was built at. The default names itself as unset rather than
    # naming a plausible station: a record claiming to come from `station-1` when nobody
    # configured a station is the kind of quiet wrong answer this stage exists to prevent.
    verify_station_id: str = "unnamed-station"
    # What a serial looks like here. No default, deliberately: every customer's serials
    # differ, and a permissive pattern would happily accept a scan of the carton's shipping
    # barcode or the tool's asset tag and open a record for a unit that does not exist.
    # Without one a unit still starts — a person naming a unit meant that unit — but no
    # `IdentityResolver` is built, so every serial is recorded as `entered` rather than
    # `scanned`. A resolver could not otherwise tell this unit's label from the carton's.
    verify_serial_pattern: str | None = None
    # The customer's defect codes, `{"code": "what it means"}`. Empty by default, and an empty
    # book means `verify.raise_defect` refuses and names this setting: a shipped taxonomy is
    # somebody else's, and a defect counted under a code that does not mean what the customer
    # thinks it means is worse than a defect nobody counted. The digest of this exact mapping
    # travels on every defect raised under it.
    verify_defect_codes: dict[str, str] = Field(default_factory=dict)
    # Where a reference photograph and an evidence crop live after a restart. Off by default,
    # for the reason `core/verify/evidence.py` has no `delete`: keeping bytes is a retention
    # decision, the customer's, and deliberately made outside `core/`. With it off both stores
    # are in memory and a restarted desk serves 404 for every hash a procedure names, falling
    # back to the caption — the Stage 5 carry-forward's item 6, stated as a measurement rather
    # than a surprise. The two kinds get a directory each under this root so an auditor can tell
    # a customer's photograph from a crop the desk kept to substantiate a verdict.
    content_persistence_enabled: bool = False
    content_root: Path = Path("configs/content")
    # The signed licence this desk runs under (spec §11.1), and the vendor secret that
    # verifies it. Both unset by default, which leaves `do_licensed_capabilities` above as the
    # only narrowing — the development arrangement. A station is commissioned with both, and
    # from then on the signed licence governs: it is checked against `verify_station_id`, so a
    # licence copied to a second bench does not run there, and any problem with it puts this
    # desk into read-only safe mode rather than stopping the shift. There is no default secret,
    # for the reason there is no default `do_token_secret`.
    licence_path: Path | None = None
    licence_secret: SecretStr | None = None
    # Pilot telemetry (spec §13.1). Off by default: measuring how long each operator takes is a
    # thing a customer agrees to, not a thing a desk starts doing on their behalf.
    pilot_telemetry_enabled: bool = False
    pilot_telemetry_path: Path = Path("configs/pilot-telemetry.jsonl")
    # The salt that turns a principal id into a pseudonym. No default, for the reason there is no
    # default seal secret: a shared salt would give the same person the same pseudonym at every
    # site, and two sites' exports could then be joined to follow them between benches.
    pilot_telemetry_salt: SecretStr | None = None
    # The spatial agent runtime (Stage 9). Off by default: a desk that plans and acts on its own
    # initiative is a decision a customer makes, and the whole loop is bounded either way.
    agent_runtime_enabled: bool = False
    # The five ceilings of one turn. Four of them are `AgentLoopLimits`; the fifth — turns, tool
    # calls, output length and the model's own deadline — belongs to `core.listen.agent`. None of
    # these numbers is measured: no `agent_plan` p95 exists on this repository, because Stage 5.95
    # Task 5 has not run at a bench, so they are deliberately conservative rather than tuned.
    agent_max_plan_steps: int = Field(default=3, ge=1)
    agent_max_recovery_attempts: int = Field(default=1, ge=0)
    agent_deadline_s: float = Field(default=30.0, gt=0.0)
    agent_max_evidence_fetches: int = Field(default=4, ge=0)
    # Which model answers which question (spec §18.7), as `task=adapter:port:cost` pairs —
    # for example `planning=house-llm:LanguageModel:self_hosted`. Empty means no task is routed,
    # and an unrouted task *refuses* rather than falling back to whatever else is configured: a
    # station that thought it had bought long visual reasoning must not quietly receive a local
    # detector's opinion instead. The port and the cost tier are stated by the station because
    # only the station knows whether the thing it pointed at is on its own network.
    agent_model_routes: str = ""
    # The bound on one model call, shared by every route. Not a budget and never in
    # `STAGE0_BUDGETS`: a slow model is refused, not waited for, and none of this runs in the
    # fast loop. The ceiling matches `core.agent.router.ROUTE_TIMEOUT_CEILING_S`, stated as a
    # literal because settings must not import the package.
    agent_route_timeout_s: float = Field(default=10.0, gt=0.0, le=30.0)
    # Proactive assistance (spec §18.10). Off by default, and this default is the strongest one in
    # this file: a desk that volunteers ideas is a desk that interrupts, and nobody has measured
    # what an interruption costs the person at this bench.
    proactive_enabled: bool = False
    # The interruption budget. **Neither number is measured.** §21 item 5 asks what a proactive
    # suggestion costs an operator, and the instrument for that answer is Stage 6A's pilot
    # telemetry, which has never run because it needs a factory. So these are conservative
    # instruments, in the same sense the `agent_*` ceilings above are: two suggestions a minute
    # and twenty seconds between them is quiet enough to be ignorable, and a pilot that measures
    # an acceptance rate is what would justify moving either. Do not tune them against a guess.
    proactive_max_per_minute: int = Field(default=2, ge=0, le=30)
    proactive_min_gap_s: float = Field(default=20.0, ge=0.0, le=600.0)
    # Whether the desk goes silent while a `consequential` action is held or in flight. True, and
    # the false branch is **not implemented** — `InterruptionBudget` refuses to be built with it
    # off. A prompt arriving mid-confirmation is how an operator confirms the wrong thing, so a
    # station that wants this has to ask, and then somebody measures the cost first.
    proactive_silence_during_consequential: bool = True


settings = Settings()
