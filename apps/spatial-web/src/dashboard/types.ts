import type { Dispatch, SetStateAction } from 'react'

export type WorldObject = { id: string; label: string; confidence: number; position_2d: [number, number] | null; bounding_box?: [number, number, number, number] | null; visibility?: string; updated_at?: string; last_seen?: string | null };
export type HandState = { id: string; landmarks_2d: Record<string, [number, number]>; handedness: string; confidence: number };
export type RoomModel = {
  id: string;
  floor_id: string | null;
  ceiling_id: string | null;
  wall_ids: string[];
  door_ids: string[];
  window_ids: string[];
  obstacle_ids: string[];
  surface_ids: string[];
  confidence: number | null;
};
export type World = { objects: WorldObject[]; hands: HandState[]; surfaces: unknown[]; sensors: string[]; projectors: string[]; room: RoomModel | null };
export type Diagnostics = {
  fps: number;
  connected: boolean;
  resolution: [number, number];
  dropped_frames: number;
  capture_latency_ms: number;
  consecutive_failures: number;
  reconnect_count: number;
  last_error: string | null;
};
export type CameraDiagnostics = Diagnostics & { camera_id: string };
export type DeviceCamera = {
  // Null for a camera the server opens by URL rather than by index; such a camera cannot
  // be selected through the index route, so the button below is disabled for it.
  device_index: number | null;
  camera_id: string;
  available: boolean;
  active: boolean;
  resolution: [number, number] | null;
  driver: string;
  transport: string;
  source: string | null;
  limitation: string | null;
};
export type DeviceProjector = {
  projector_id: string;
  resolution: [number, number];
  transport: 'simulated' | 'browser_display';
  connected: boolean;
  calibration_target_url: string;
  projection_url: string;
  instruction: string;
  limitation: string;
};
export type DeviceOnboardingReadiness = {
  status: 'needs_setup' | 'ready_for_browser_surface';
  camera_id: string;
  camera_connected: boolean;
  camera_intrinsics_saved: boolean;
  projector_id: string;
  projector_resolution: [number, number];
  projector_transport: 'simulated' | 'browser_display';
  planar_calibration_id: string | null;
  ready_to_open_calibrated_surface: boolean;
  physical_projection_verified: false;
  requires_operator_validation: true;
  blockers: string[];
  next_steps: string[];
};
export type VoiceRecognition = {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  start: () => void;
  onerror: ((event: { error: string }) => void) | null;
  onresult: ((event: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null;
  onend: (() => void) | null;
};
export type VoiceRecognitionConstructor = new () => VoiceRecognition;
export type FusionDiagnostics = {
  max_skew_ms: number;
  last_skew_ms: number;
  fused_groups: number;
  degraded_groups: number;
  rejected_observations: number;
};
export type FusionReadiness = {
  ready_for_planar_fusion: boolean;
  ready_for_triangulation: boolean;
  cameras: {
    camera_id: string;
    planar_ready: boolean;
    triangulation_ready: boolean;
    issues: string[];
  }[];
};
export type InteractionDiagnostics = {
  three_d_hand_count: number;
  state: string;
  active_grabs: { object_id: string; hand_id: string }[];
  pointing_relationships: unknown[];
};
export type RoomDiagnostics = {
  has_room: boolean;
  surface_count: number;
  missing_elements: string[];
  ready_for_semantic_room: boolean;
  ready_for_metric_reconstruction: boolean;
};
export type RoomObjectDiagnostics = {
  inside_bounds_ids: string[];
  outside_bounds_ids: string[];
  unlocalized_ids: string[];
};
export type RoomOccupancy = {
  status: 'ready' | 'unavailable' | 'too_large';
  cell_count: number;
  localized_object_count: number;
  occupied_cells: unknown[];
};
export type RoomMesh = {
  status: 'ready' | 'unavailable' | 'too_large';
  triangle_count: number;
  surface_meshes: unknown[];
  unmeshed_surface_ids: string[];
};
export type RoomSafetyZones = {
  zones: unknown[];
  protected_surface_ids: string[];
};
export type RoomSurfaceSemanticValidation = {
  status: 'ready' | 'unavailable';
  requires_operator_review: true;
  checked_surface_count: number;
  issues: { surface_id: string | null; code: string; message: string }[];
  blockers: string[];
};
export type RoomPointCloudDiagnostics = {
  source_count: number;
  registered_source_count: number;
  total_points: number;
  inside_room_points: number;
  outside_room_points: number;
  unclassified_points: number;
};
export type DepthIngestionDiagnostics = {
  enabled: boolean;
  interval_ms: number;
  registered_frame_count: number;
  skipped_no_depth_count: number;
  skipped_non_metric_count: number;
  skipped_throttled_count: number;
  skipped_uncalibrated_count: number;
  rejected_frame_count: number;
  last_error: string | null;
};
export type PointCloudIngestionDiagnostics = {
  enabled: boolean;
  interval_ms: number;
  registered_frame_count: number;
  skipped_no_point_cloud_count: number;
  skipped_non_metric_count: number;
  skipped_missing_coordinate_frame_count: number;
  skipped_throttled_count: number;
  skipped_uncalibrated_count: number;
  rejected_frame_count: number;
  last_error: string | null;
};
export type RoomFusedPointCloud = {
  status: 'ready' | 'unavailable' | 'too_large';
  input_source_count: number;
  input_point_count: number;
  fused_point_count: number;
};
export type RoomPlaneDiagnostics = {
  status: 'ready' | 'unavailable';
  input_point_count: number;
  candidate: {
    inlier_count: number;
    inlier_ratio: number;
    rms_error_m: number;
  } | null;
};
export type RoomPlanePatchDiagnostics = {
  status: 'ready' | 'unavailable';
  patch: {
    area_m2: number;
    inlier_count: number;
    polygon: unknown[];
  } | null;
};
export type RoomPlaneSegmentationDiagnostics = {
  status: 'ready' | 'unavailable';
  input_point_count: number;
  remaining_point_count: number;
  candidates: {
    index: number;
    patch: { area_m2: number };
  }[];
};
export type RoomPlaneSemanticReview = {
  status: 'ready' | 'unavailable';
  requires_operator_review: boolean;
  proposals: {
    index: number;
    orientation: 'horizontal' | 'vertical' | 'inclined';
    suggested_surface_types: string[];
    rationale: string;
  }[];
  blockers: string[];
};
export type RoomScanReadiness = {
  status: 'ready' | 'unavailable';
  ready_for_plane_review: boolean;
  ready_for_metric_reconstruction: false;
  input_source_count: number;
  fused_point_count: number;
  plane_candidate_count: number;
  blockers: string[];
};
export type RoomScanSessionDiagnostics = {
  scan_id: string | null;
  status: 'idle' | 'active';
  captured_frame_count: number;
  source_count: number;
  total_point_count: number;
  skipped_duplicate_frame_count: number;
};
export type RoomSnapshot = {
  id: number;
  room_id: string;
  created_at: string;
  room: RoomModel;
};
export type RoomScanCoverageDiagnostics = {
  status: 'ready' | 'unavailable';
  captured_frame_count: number;
  source_count: number;
  total_point_count: number;
  inside_room_points: number;
  outside_room_points: number;
  unclassified_points: number;
};
export type RoomReconstructionEvidence = {
  status: 'ready' | 'unavailable';
  ready_for_operator_validation: boolean;
  ready_for_metric_reconstruction: false;
  captured_frame_count: number;
  source_count: number;
  total_point_count: number;
  registered_frame_count: number;
  world_declared_frame_count: number;
  source_coordinate_frames: string[];
  operator_validation_blockers: string[];
  metric_reconstruction_blockers: string[];
};
export type PlanePatchPromotionReadiness = {
  ready: boolean;
  reasons: string[];
};
export type PlanePatchSemanticHint = {
  status: 'ready' | 'unavailable';
  orientation: 'horizontal' | 'vertical' | 'inclined' | 'unknown';
  suggested_surface_types: string[];
  normal_alignment_to_world_up: number | null;
  requires_operator_review: boolean;
  rationale: string;
};
export type CalibrationSession = {
  active: boolean;
  observation_count: number;
  minimum_observations: number;
  last_corner_count?: number;
  intrinsics: { reprojection_error_px: number } | null;
  planar_calibration: {
    id: string;
    camera_to_desk_error: number;
    desk_to_projector_error_px: number;
    camera_to_desk_inlier_count: number;
    desk_to_projector_inlier_count: number;
  } | null;
};
export type ExtrinsicsStatus = {
  extrinsics: Record<string, {
    world_frame: string;
    reprojection_error_px: number;
  }>;
};
export type InteractionStatus = {
  hovered: Record<string, string>;
  recent_events: { type: string; payload: { action?: string } }[];
  surface: { folder_open: boolean };
  validation: {
    active: boolean;
    hover_count: number;
    click_count: number;
    max_update_ms: number;
    interaction_budget_ms: number;
    software_signal_passed: boolean;
  };
};
export type AIResponse = { answer: string; tool_calls: { name: string }[] };
export type VisionScan = { qr_codes: string[]; text: string | null; ocr_provider: string | null };
export type SceneUnderstanding = { summary: string; goal: string | null; source: string; recommendations: string[] };
export type SceneAgentAction = { kind: 'highlight' | 'message' | 'application'; label: string; object_ids: string[]; message: string | null };
export type SceneAgentStatus = {
  stage: 'idle' | 'awaiting_goal' | 'pending_approval' | 'applied';
  observation: SceneUnderstanding | null;
  question: string | null;
  plan: {
    instruction: string;
    actions: SceneAgentAction[];
    explanation: string;
    safety_note: string;
    status: 'pending_approval' | 'applied';
  } | null;
  last_interaction: string | null;
};
export type WorkflowStatus = {
  stage: 'needs_sop' | 'ready' | 'active' | 'paused' | 'completed';
  title: string | null;
  steps: { index: number; instruction: string }[];
  current_step: { index: number; instruction: string } | null;
  expected_visible_objects: string[];
  safety_note: string;
};
export type AuditRecord = { id: number; record_id: string; actor: string; created_at: string; payload: Record<string, unknown> };
export type RoomDiagnosticsSetters = {
  setRoomDiagnostics: Dispatch<SetStateAction<RoomDiagnostics | null>>;
  setRoomObjectDiagnostics: Dispatch<SetStateAction<RoomObjectDiagnostics | null>>;
  setRoomOccupancy: Dispatch<SetStateAction<RoomOccupancy | null>>;
  setRoomMesh: Dispatch<SetStateAction<RoomMesh | null>>;
  setRoomSafetyZones: Dispatch<SetStateAction<RoomSafetyZones | null>>;
  setRoomSemanticValidation: Dispatch<SetStateAction<RoomSurfaceSemanticValidation | null>>;
  setDepthIngestionDiagnostics: Dispatch<SetStateAction<DepthIngestionDiagnostics | null>>;
  setPointCloudIngestionDiagnostics: Dispatch<SetStateAction<PointCloudIngestionDiagnostics | null>>;
  setRoomPointCloudDiagnostics: Dispatch<SetStateAction<RoomPointCloudDiagnostics | null>>;
  setRoomFusedPointCloud: Dispatch<SetStateAction<RoomFusedPointCloud | null>>;
  setRoomPlaneDiagnostics: Dispatch<SetStateAction<RoomPlaneDiagnostics | null>>;
  setRoomPlanePatchDiagnostics: Dispatch<SetStateAction<RoomPlanePatchDiagnostics | null>>;
  setRoomPlaneSegmentationDiagnostics: Dispatch<SetStateAction<RoomPlaneSegmentationDiagnostics | null>>;
  setRoomPlaneSemanticReview: Dispatch<SetStateAction<RoomPlaneSemanticReview | null>>;
  setRoomScanReadiness: Dispatch<SetStateAction<RoomScanReadiness | null>>;
  setPlanePatchPromotionReadiness: Dispatch<SetStateAction<PlanePatchPromotionReadiness | null>>;
  setPlanePatchSemanticHint: Dispatch<SetStateAction<PlanePatchSemanticHint | null>>;
  setRoomScanSession: Dispatch<SetStateAction<RoomScanSessionDiagnostics | null>>;
  setRoomScanCoverage: Dispatch<SetStateAction<RoomScanCoverageDiagnostics | null>>;
  setRoomScanReconstructionEvidence: Dispatch<SetStateAction<RoomReconstructionEvidence | null>>;
  setRoomScanFusedPointCloud: Dispatch<SetStateAction<RoomFusedPointCloud | null>>;
  setRoomScanPlaneDiagnostics: Dispatch<SetStateAction<RoomPlaneDiagnostics | null>>;
  setRoomScanPlanePatchDiagnostics: Dispatch<SetStateAction<RoomPlanePatchDiagnostics | null>>;
  setRoomScanPlaneSegmentationDiagnostics: Dispatch<SetStateAction<RoomPlaneSegmentationDiagnostics | null>>;
  setRoomScanPlaneSemanticReview: Dispatch<SetStateAction<RoomPlaneSemanticReview | null>>;
  setRoomScanPlanePatchPromotionReadiness: Dispatch<SetStateAction<PlanePatchPromotionReadiness | null>>;
  setRoomScanPlanePatchSemanticHint: Dispatch<SetStateAction<PlanePatchSemanticHint | null>>;
};
export type RoomPromotionDeps = {
  planePatchSurfaceId: string;
  planePatchSurfaceType: string;
  planeSegmentIndex: string;
  planeSegmentSurfaceId: string;
  planeSegmentSurfaceType: string;
  roomScanPatchSurfaceId: string;
  roomScanPatchSurfaceType: string;
  roomScanSegmentIndex: string;
  roomScanSegmentSurfaceId: string;
  roomScanSegmentSurfaceType: string;
  setPlanePatchMessage: Dispatch<SetStateAction<string>>;
  setPlaneSegmentMessage: Dispatch<SetStateAction<string>>;
  setRoomScanPatchMessage: Dispatch<SetStateAction<string>>;
  setRoomScanSegmentMessage: Dispatch<SetStateAction<string>>;
};
// Do — the capability gateway. A signed-in session is the only thing that proves a
// role; the dashboard used to send `X-Spatial-Role: approver`, which proved nothing.
export type DoSession = {
  session_id: string;
  principal_id: string;
  display_name: string;
  role: string;
  expires_at_s: number;
};
