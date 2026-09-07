"""Long-lived server singletons.

Replaces module-level globals in main.py. Holding them on an explicit object means
two apps in one process (as tests create) do not share mutable state, and every
route declares what it needs.

Only pure state is built by create(). Camera handles, YOLO weights, MediaPipe
detectors and Gemini clients are `cached_property`, constructed lazily on first
use: the test suite builds several apps per run and must not open hardware or load
model weights once per app.

Three groups of them live on mixins, moved out because this file is at its 400-line limit
and the same attributes from a caller's side: the three Gemini members on `ProvidersMixin`
in `providers_runtime.py`, the four AI applications on `AssistantsMixin` in
`assistants_runtime.py`, and the five vision models on `VisionMixin` in `vision_runtime.py`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
from numpy.typing import NDArray
from starlette.requests import HTTPConnection

from ai.applications.scene import SceneIntentStore
from ai.applications.workflow import SOPWorkflowController
from apps.spatial_server.advisor_runtime import AdvisorRuntime
from apps.spatial_server.agent_runtime import AgentRuntime
from apps.spatial_server.assistants_runtime import AssistantsMixin
from apps.spatial_server.cast_runtime import CastRuntime
from apps.spatial_server.computer_runtime import ComputerRuntime
from apps.spatial_server.do_runtime import DoRuntime
from apps.spatial_server.dwell_metrics import DwellMetrics
from apps.spatial_server.fusion_runtime import FusionRuntime
from apps.spatial_server.guidance_runtime import GuidanceRuntime
from apps.spatial_server.listen_runtime import ListenRuntime
from apps.spatial_server.proactive_runtime import ProactiveRuntime
from apps.spatial_server.providers_runtime import ProvidersMixin
from apps.spatial_server.provision_runtime import ProvisionRuntime
from apps.spatial_server.raster_runtime import RasterRuntime
from apps.spatial_server.settings_parsing import (
    parse_additional_camera_indices,
    parse_camera_network_urls,
    parse_camera_time_offsets,
    parse_display_resolution,
)
from apps.spatial_server.shell_runtime import ShellRuntime
from apps.spatial_server.surface_hub import SurfaceHub
from apps.spatial_server.verify_runtime import VerifyRuntime
from apps.spatial_server.vision_runtime import VisionMixin
from apps.spatial_server.warp_derivation import CalibrationWarp
from core.calibration.charuco import CharucoCameraCalibrator
from core.calibration.measurement import PlanarMeasurementService
from core.calibration.models import (
    CameraExtrinsics,
    CameraIntrinsics,
    PlanarCalibration,
    SensorExtrinsics,
)
from core.calibration.persistence import (
    CameraExtrinsicsRepository,
    CameraIntrinsicsRepository,
    PlanarCalibrationRepository,
    SensorExtrinsicsRepository,
)
from core.config import settings
from core.desk_sense.autocal import AutoCalibrator, CaptureFn
from core.desk_sense.service import DeskSenseService
from core.events import EventBus
from core.interaction.hand_association import MultiViewHandAssociator
from core.interaction.planar import PlanarInteractionController
from core.interaction.three_d_runtime import ThreeDInteractionRuntime
from core.interaction.validation import PlanarInteractionValidation
from core.perception.fusion import (
    MultiCameraFusionDiagnostics,
    MultiCameraHandFusion,
    PlanarWorldProjector,
)
from core.persistence.phase4 import Phase4Repository
from core.projection.planar import PlanarSurfaceController
from core.room.depth_runtime import CalibratedDepthObservationIngestor
from core.room.point_cloud_runtime import NativePointCloudObservationIngestor
from core.surface import SceneStore
from core.telemetry import LatencyRecorder
from core.telemetry.pilot import MetricsSink
from core.world.world import SpatialWorld
from devices.cameras.discovery import DiscoveredCamera, OpenCVCameraDiscovery
from devices.cameras.network import NetworkCamera
from devices.cameras.opencv import OpenCVCamera
from devices.cameras.rgb import SimulatedRGBCamera
from devices.projectors.browser import BrowserProjector
from devices.projectors.simulated import SimulatedProjector
from providers.vision.qr import QRCodeScanner

# A network stream is a fleet member like any other: the perception loop asks each source
# for an `Observation` and does not know whether it arrived over USB or over the network.
RGBCameraSource = SimulatedRGBCamera | OpenCVCamera | NetworkCamera
ProjectorTarget = SimulatedProjector | BrowserProjector


@dataclass
class ServerContext(ProvidersMixin, AssistantsMixin, VisionMixin):
    """Server state for exactly one app.

    Fields are eager: pure in-process state whose constructors only store
    arguments. `cached_property` members are lazy: they open devices, load model
    weights, or construct API clients, so create() must never touch them.
    """

    world: SpatialWorld
    events: EventBus
    scene_store: SceneStore
    surface_hub: SurfaceHub
    camera_planar_calibrations: dict[str, PlanarCalibration]
    fusion_world_projector: PlanarWorldProjector
    planar_interaction: PlanarInteractionController
    three_d_interaction: ThreeDInteractionRuntime
    recorder: LatencyRecorder = field(default_factory=LatencyRecorder)
    camera_discovery: OpenCVCameraDiscovery = field(default_factory=OpenCVCameraDiscovery)
    additional_camera_indices: list[int] = field(default_factory=parse_additional_camera_indices)
    camera_time_offsets_ms: dict[str, float] = field(
        default_factory=lambda: parse_camera_time_offsets(settings.camera_time_offsets_ms)
    )
    hand_fusion: MultiCameraHandFusion = field(default_factory=MultiCameraHandFusion)
    hand_associator: MultiViewHandAssociator = field(default_factory=MultiViewHandAssociator)
    # Two loops, so two tasks: the camera-rate fast loop and the slow perception loop.
    pipeline_tasks: list[asyncio.Task[None]] = field(default_factory=list)
    charuco_calibrator: CharucoCameraCalibrator | None = None
    latest_intrinsics: CameraIntrinsics | None = None
    latest_planar_calibration: PlanarCalibration | None = None
    intrinsics_repository: CameraIntrinsicsRepository = field(
        default_factory=lambda: CameraIntrinsicsRepository(settings.calibration_directory)
    )
    extrinsics_repository: CameraExtrinsicsRepository = field(
        default_factory=lambda: CameraExtrinsicsRepository(settings.calibration_directory)
    )
    sensor_extrinsics_repository: SensorExtrinsicsRepository = field(
        default_factory=lambda: SensorExtrinsicsRepository(settings.calibration_directory)
    )
    planar_calibration_repository: PlanarCalibrationRepository = field(
        default_factory=lambda: PlanarCalibrationRepository(settings.calibration_directory)
    )
    active_projector_calibration_ids: dict[str, str] = field(default_factory=dict)
    camera_extrinsics: dict[str, CameraExtrinsics] = field(default_factory=dict)
    sensor_extrinsics: dict[str, SensorExtrinsics] = field(default_factory=dict)
    planar_surface: PlanarSurfaceController = field(default_factory=PlanarSurfaceController)
    interaction_validation: PlanarInteractionValidation = field(
        default_factory=PlanarInteractionValidation
    )
    # One cycle of dwell memory, so an abandoned charge is a measurement rather than an absence.
    dwell_metrics: DwellMetrics = field(default_factory=DwellMetrics)
    planar_measurement: PlanarMeasurementService = field(default_factory=PlanarMeasurementService)
    scene_intent: SceneIntentStore = field(default_factory=SceneIntentStore)
    sop_workflow: SOPWorkflowController = field(default_factory=SOPWorkflowController)
    phase4_repository: Phase4Repository = field(
        default_factory=lambda: Phase4Repository(settings.database_url)
    )
    fusion_diagnostics: MultiCameraFusionDiagnostics = field(
        default_factory=lambda: MultiCameraFusionDiagnostics(settings.fusion_max_skew_ms)
    )
    qr_scanner: QRCodeScanner = field(default_factory=QRCodeScanner)
    device_runtime_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # The development fallback warp, written only by `dev_scene.apply_dev_scene`. The
    # warp a real desk uses is derived from the active calibration; this is what a desk
    # with no calibration at all renders with.
    dev_warp_matrix: tuple[float, ...] | None = None
    warp: CalibrationWarp = field(default_factory=CalibrationWarp)
    # The perception loop swallows every exception so one bad frame cannot stop the desk, and
    # counts it: a silent swallow is how a total perception failure once stayed green.
    perception_failures: int = 0
    # The perception log's once-a-second throttle, monotonic seconds. Here rather than a module
    # global: two apps in one process must not share it, and test order must not decide who logs.
    perception_last_report_s: float = 0.0
    # Desk Sense's remaining seam; see `desk_runtime` for why it is explicit. It is
    # `None` on a desk with no project-then-capture path, and the routes and the loop
    # say so rather than substituting a guess.
    desk_capture: CaptureFn | None = None
    desk_last_drift_check_s: float = 0.0
    # The raster the projector is painting, derived from the scene; see `raster_runtime`.
    raster: RasterRuntime = field(default_factory=RasterRuntime)
    # Observations skipped for want of a projector raster or a calibration. Counted for
    # the same reason `perception_failures` is: a silent skip reads as a healthy loop.
    desk_observation_skips: int = 0
    # The capability gateway, built on first use. `do_runtime.DoRuntime` holds it and
    # the reason there is none, so this file keeps one line for all of `Do`.
    do: DoRuntime = field(default_factory=DoRuntime)
    # The listener, built on first use; see `listen_runtime.py`. One field, like `do`.
    listen: ListenRuntime = field(default_factory=ListenRuntime)
    # The running work instruction; see `guidance_runtime.py`. One field, same reason.
    guidance: GuidanceRuntime = field(default_factory=GuidanceRuntime)
    # The unit being recorded; see `verify_runtime.py`. One field, same reason.
    verify: VerifyRuntime = field(default_factory=VerifyRuntime)
    # The pairing code a screenless desk is provisioned with; see `provision_runtime.py`.
    provision: ProvisionRuntime = field(default_factory=ProvisionRuntime)
    # The panels on the desk; see `shell_runtime.py`. One field, same reason — and `None`
    # inside it until `shell_enabled`, because the industrial build has no shell to hold.
    shell: ShellRuntime = field(default_factory=ShellRuntime)
    # The host windows on the desk; see `cast_runtime.py`. One field, same reason — and `None`
    # inside it until `cast_enabled`, because the industrial build has no `core.cast` to hold.
    cast: CastRuntime = field(default_factory=CastRuntime)
    # What the desk reads of the machine beside it; see `computer_runtime.py`. One field, same
    # reason — and `None` inside it until `computer_use_enabled`, because the industrial build
    # has no `core.computer` to hold.
    computer: ComputerRuntime = field(default_factory=ComputerRuntime)
    # What the desk believes connects the bench to that machine; see `fusion_runtime.py`. One
    # field, same reason — and `None` inside it until `fusion_enabled`, because the industrial
    # build has no `core.fusion` to hold. The links sit here beside the world, never on it.
    fusion: FusionRuntime = field(default_factory=FusionRuntime)
    # What the desk noticed and chose to say about it; see `proactive_runtime.py`. One field, same
    # reason — and `None` inside it until `proactive_enabled`, because the industrial build has no
    # `core.proactive` to hold. Nothing in it acts: an offer holds no handle.
    proactive: ProactiveRuntime = field(default_factory=ProactiveRuntime)
    # The vision advisor; see `advisor_runtime.py`. One field; what it saw is on the world.
    advisor: AdvisorRuntime = field(default_factory=AdvisorRuntime)
    # The spatial agent; see `agent_runtime.py`. One field, same reason — and it holds the
    # reason there is no runtime, which on every desk in this repository there is not.
    agent: AgentRuntime = field(default_factory=AgentRuntime)

    @classmethod
    def create(cls) -> ServerContext:
        events = EventBus()
        recorder = LatencyRecorder()
        world = SpatialWorld(events)
        camera_planar_calibrations: dict[str, PlanarCalibration] = {}
        scene_store = SceneStore(recorder=recorder)
        return cls(
            world=world,
            events=events,
            scene_store=scene_store,
            surface_hub=SurfaceHub(scene_store),
            camera_planar_calibrations=camera_planar_calibrations,
            fusion_world_projector=PlanarWorldProjector(camera_planar_calibrations),
            planar_interaction=PlanarInteractionController(
                events,
                dwell_ms=float(settings.dwell_ms),
                release_ms=float(settings.dwell_release_ms),
                hover_margin_m=settings.hover_margin_m,
                jitter_tolerance_m=settings.dwell_jitter_tolerance_m,
                pinch_threshold_mm=settings.pinch_threshold_mm,
            ),
            three_d_interaction=ThreeDInteractionRuntime(world),
            recorder=recorder,
        )

    # --- The projector raster, derived rather than assigned. ------------------

    @property
    def desk_projector_image(self) -> Callable[[], NDArray[np.uint8]] | None:
        """What normalization divides by, or `None` when nothing is being projected.

        A property rather than a field so there is no way to assign a raster from
        somewhere else: two answers to "what is the projector painting" is the failure
        this seam exists to prevent.
        """
        return self.raster.image_fn(
            self.scene_store, self.latest_planar_calibration, self.surface_hub.connections
        )

    # --- The desk→projector warp, derived rather than assigned. --------------

    @property
    def warp_matrix(self) -> tuple[float, ...] | None:
        """The desk→projector warp for the active calibration. See `warp_derivation`."""
        return self.warp.matrix(self.latest_planar_calibration, self.dev_warp_matrix)

    @property
    def warp_derivation_failures(self) -> int:
        """Calibrations that validated but could not produce a CSS matrix."""
        return self.warp.failures

    # --- Pilot telemetry, off unless the customer asked for it. ---------------

    @cached_property
    def pilot_metrics(self) -> MetricsSink | None:
        """Where a pilot's numbers are appended, or `None` — which is the default.

        Both settings are required: a sink with no `pilot_telemetry_salt` could only write
        `UNATTRIBUTED`, so per-operator numbers would silently all be one operator's.

        Imported from `core.telemetry.pilot` rather than the package, because that module reads
        `Outcome` and `Disposition` and re-exporting it would pull `core.verify` into everything
        that imports `core.telemetry` — `core/verify/` included.
        """
        if not settings.pilot_telemetry_enabled or settings.pilot_telemetry_salt is None:
            return None
        return MetricsSink(settings.pilot_telemetry_path)

    # --- Lazy members: hardware, model weights, and API clients. -------------

    @cached_property
    def auto_discovered_cameras(self) -> list[DiscoveredCamera]:
        if not settings.camera_auto_discover or settings.simulation:
            return []
        return self.camera_discovery.discover(
            settings.camera_discovery_max_index,
            max_consecutive_unavailable=settings.camera_discovery_max_consecutive_unavailable,
            network_urls=parse_camera_network_urls(),
        )

    @cached_property
    def primary_camera_index(self) -> int:
        # Lazy, not eager: reading it can probe camera devices.
        # Only a locally-addressed camera can be an *index*. A discovered network stream has
        # no device index and is not a candidate here; it is opened by URL or not at all.
        local = [item.device_index for item in self.auto_discovered_cameras if item.device_index is not None]
        return local[0] if local else settings.camera_device_index

    @cached_property
    def camera(self) -> RGBCameraSource:
        if settings.simulation:
            return SimulatedRGBCamera()
        return OpenCVCamera(
            camera_id=f"opencv-camera-{self.primary_camera_index}",
            device_index=self.primary_camera_index,
            mirrored=settings.camera_mirrored,
        )

    @cached_property
    def cameras(self) -> list[RGBCameraSource]:
        return [
            self.camera,
            *[
                SimulatedRGBCamera(camera_id=f"sim-rgb-camera-{index + 2}")
                if settings.simulation
                else OpenCVCamera(
                    camera_id=f"opencv-camera-{device_index}",
                    device_index=device_index,
                    mirrored=settings.camera_mirrored,
                )
                for index, device_index in enumerate(self.additional_camera_indices)
            ],
        ]

    @cached_property
    def projector(self) -> ProjectorTarget:
        if settings.simulation:
            return SimulatedProjector()
        return BrowserProjector(
            settings.projector_id,
            parse_display_resolution(settings.projector_resolution),
        )

    @cached_property
    def depth_observation_ingestor(self) -> CalibratedDepthObservationIngestor:
        return CalibratedDepthObservationIngestor(
            enabled=settings.room_depth_auto_ingest,
            interval_ms=settings.room_depth_ingest_interval_ms,
            sample_stride_px=settings.room_depth_sample_stride_px,
        )

    @cached_property
    def point_cloud_observation_ingestor(self) -> NativePointCloudObservationIngestor:
        return NativePointCloudObservationIngestor(
            enabled=settings.room_point_cloud_auto_ingest,
            interval_ms=settings.room_point_cloud_ingest_interval_ms,
        )

    @cached_property
    def desk_sense(self) -> DeskSenseService:
        # Lazy because the camera resolution it needs opens the camera. Nothing else
        # here touches hardware: the calibrator and the repository only store arguments.
        return DeskSenseService(
            AutoCalibrator(),
            self.planar_calibration_repository,
            desk_id=settings.desk_id,
            camera_id=self.camera.id,
            projector_id=settings.projector_id,
            camera_size=self.camera.get_resolution(),
            projector_size=parse_display_resolution(settings.projector_resolution),
            desk_size_m=settings.desk_size_m,
            grid_cols=settings.desk_grid_cols,
            grid_rows=settings.desk_grid_rows,
            min_legibility=settings.desk_min_legibility,
            timeline=self.world.timeline,
        )


def get_context(connection: HTTPConnection) -> ServerContext:
    context: ServerContext = connection.app.state.context
    return context
