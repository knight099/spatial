import { useEffect, useState } from 'react';
import type { DepthIngestionDiagnostics, PlanePatchPromotionReadiness, PlanePatchSemanticHint, PointCloudIngestionDiagnostics, RoomDiagnostics, RoomFusedPointCloud, RoomMesh, RoomModel, RoomObjectDiagnostics, RoomOccupancy, RoomPlaneDiagnostics, RoomPlanePatchDiagnostics, RoomPlaneSegmentationDiagnostics, RoomPlaneSemanticReview, RoomPointCloudDiagnostics, RoomReconstructionEvidence, RoomSafetyZones, RoomScanCoverageDiagnostics, RoomScanReadiness, RoomScanSessionDiagnostics, RoomSnapshot, RoomSurfaceSemanticValidation, World } from './types';
import type { RoomModelState } from './state';
import { ROOM_REFRESH_MS } from './constants';
import { refreshRoomDiagnostics } from './roomDiagnosticsRefresh';
import { promotePlanePatch as promotePlanePatchImpl, promoteRoomScanPlanePatch as promoteRoomScanPlanePatchImpl, promotePlaneSegment as promotePlaneSegmentImpl, promoteRoomScanPlaneSegment as promoteRoomScanPlaneSegmentImpl } from './roomPromotions';

export function useRoomModel(world: World | null): RoomModelState {
  const [roomDiagnostics, setRoomDiagnostics] = useState<RoomDiagnostics | null>(null);
  const [roomObjectDiagnostics, setRoomObjectDiagnostics] = useState<RoomObjectDiagnostics | null>(null);
  const [roomOccupancy, setRoomOccupancy] = useState<RoomOccupancy | null>(null);
  const [roomMesh, setRoomMesh] = useState<RoomMesh | null>(null);
  const [roomSafetyZones, setRoomSafetyZones] = useState<RoomSafetyZones | null>(null);
  const [roomSemanticValidation, setRoomSemanticValidation] = useState<RoomSurfaceSemanticValidation | null>(null);
  const [roomPointCloudDiagnostics, setRoomPointCloudDiagnostics] = useState<RoomPointCloudDiagnostics | null>(null);
  const [depthIngestionDiagnostics, setDepthIngestionDiagnostics] = useState<DepthIngestionDiagnostics | null>(null);
  const [pointCloudIngestionDiagnostics, setPointCloudIngestionDiagnostics] = useState<PointCloudIngestionDiagnostics | null>(null);
  const [roomFusedPointCloud, setRoomFusedPointCloud] = useState<RoomFusedPointCloud | null>(null);
  const [roomPlaneDiagnostics, setRoomPlaneDiagnostics] = useState<RoomPlaneDiagnostics | null>(null);
  const [roomPlanePatchDiagnostics, setRoomPlanePatchDiagnostics] = useState<RoomPlanePatchDiagnostics | null>(null);
  const [roomPlaneSegmentationDiagnostics, setRoomPlaneSegmentationDiagnostics] = useState<RoomPlaneSegmentationDiagnostics | null>(null);
  const [roomPlaneSemanticReview, setRoomPlaneSemanticReview] = useState<RoomPlaneSemanticReview | null>(null);
  const [planePatchSemanticHint, setPlanePatchSemanticHint] = useState<PlanePatchSemanticHint | null>(null);
  const [roomScanReadiness, setRoomScanReadiness] = useState<RoomScanReadiness | null>(null);
  const [roomScanSession, setRoomScanSession] = useState<RoomScanSessionDiagnostics | null>(null);
  const [roomScanCoverage, setRoomScanCoverage] = useState<RoomScanCoverageDiagnostics | null>(null);
  const [roomScanReconstructionEvidence, setRoomScanReconstructionEvidence] = useState<RoomReconstructionEvidence | null>(null);
  const [roomScanFusedPointCloud, setRoomScanFusedPointCloud] = useState<RoomFusedPointCloud | null>(null);
  const [roomScanPlaneDiagnostics, setRoomScanPlaneDiagnostics] = useState<RoomPlaneDiagnostics | null>(null);
  const [roomScanPlanePatchDiagnostics, setRoomScanPlanePatchDiagnostics] = useState<RoomPlanePatchDiagnostics | null>(null);
  const [roomScanPlaneSegmentationDiagnostics, setRoomScanPlaneSegmentationDiagnostics] = useState<RoomPlaneSegmentationDiagnostics | null>(null);
  const [roomScanPlaneSemanticReview, setRoomScanPlaneSemanticReview] = useState<RoomPlaneSemanticReview | null>(null);
  const [roomScanPlanePatchPromotionReadiness, setRoomScanPlanePatchPromotionReadiness] = useState<PlanePatchPromotionReadiness | null>(null);
  const [roomScanPlanePatchSemanticHint, setRoomScanPlanePatchSemanticHint] = useState<PlanePatchSemanticHint | null>(null);
  const [roomScanId, setRoomScanId] = useState('room-scan');
  const [roomScanMessage, setRoomScanMessage] = useState('Start a scan, update a registered point cloud, then capture it.');
  const [roomScanPatchSurfaceId, setRoomScanPatchSurfaceId] = useState('captured-scan-surface');
  const [roomScanPatchSurfaceType, setRoomScanPatchSurfaceType] = useState('floor');
  const [roomScanPatchMessage, setRoomScanPatchMessage] = useState('Review the captured-scan patch before explicitly creating a semantic surface.');
  const [roomScanSegmentIndex, setRoomScanSegmentIndex] = useState('1');
  const [roomScanSegmentSurfaceId, setRoomScanSegmentSurfaceId] = useState('captured-scan-segment');
  const [roomScanSegmentSurfaceType, setRoomScanSegmentSurfaceType] = useState('floor');
  const [roomScanSegmentMessage, setRoomScanSegmentMessage] = useState('Select a captured segmented plane and explicitly approve its semantic type.');
  const [roomSnapshots, setRoomSnapshots] = useState<RoomSnapshot[]>([]);
  const [roomSnapshotId, setRoomSnapshotId] = useState('');
  const [planePatchPromotionReadiness, setPlanePatchPromotionReadiness] = useState<PlanePatchPromotionReadiness | null>(null);
  const [planePatchSurfaceId, setPlanePatchSurfaceId] = useState('suggested-surface');
  const [planePatchSurfaceType, setPlanePatchSurfaceType] = useState('floor');
  const [planePatchMessage, setPlanePatchMessage] = useState('Review the suggested patch before explicitly creating a semantic surface.');
  const [planeSegmentIndex, setPlaneSegmentIndex] = useState('1');
  const [planeSegmentSurfaceId, setPlaneSegmentSurfaceId] = useState('segmented-surface');
  const [planeSegmentSurfaceType, setPlaneSegmentSurfaceType] = useState('floor');
  const [planeSegmentMessage, setPlaneSegmentMessage] = useState('Select a segmented plane and explicitly approve its semantic type.');
  const [roomMessage, setRoomMessage] = useState('Build a semantic room model from known world surfaces.');
  const [roomSurfacePayload, setRoomSurfacePayload] = useState(JSON.stringify({
    id: 'manual-floor',
    type: 'floor',
    origin: { x: 0, y: 0, z: 0 },
    normal: { x: 0, y: 0, z: 1 },
    polygon: [],
    confidence: 1,
  }, null, 2));
  const [roomSurfaceMessage, setRoomSurfaceMessage] = useState('Provide a validated semantic surface only when its geometry is known.');
  useEffect(() => {
    const refresh = () => fetch('/api/room/snapshots')
      .then((response) => response.json())
      .then((snapshots: RoomSnapshot[]) => setRoomSnapshots(snapshots))
      .catch(() => setRoomSnapshots([]));
    refresh();
    const timer = window.setInterval(refresh, ROOM_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, []);
  useEffect(() => {
    const refresh = () => refreshRoomDiagnostics({
      setRoomDiagnostics,
      setRoomObjectDiagnostics,
      setRoomOccupancy,
      setRoomMesh,
      setRoomSafetyZones,
      setRoomSemanticValidation,
      setDepthIngestionDiagnostics,
      setPointCloudIngestionDiagnostics,
      setRoomPointCloudDiagnostics,
      setRoomFusedPointCloud,
      setRoomPlaneDiagnostics,
      setRoomPlanePatchDiagnostics,
      setRoomPlaneSegmentationDiagnostics,
      setRoomPlaneSemanticReview,
      setRoomScanReadiness,
      setPlanePatchPromotionReadiness,
      setPlanePatchSemanticHint,
      setRoomScanSession,
      setRoomScanCoverage,
      setRoomScanReconstructionEvidence,
      setRoomScanFusedPointCloud,
      setRoomScanPlaneDiagnostics,
      setRoomScanPlanePatchDiagnostics,
      setRoomScanPlaneSegmentationDiagnostics,
      setRoomScanPlaneSemanticReview,
      setRoomScanPlanePatchPromotionReadiness,
      setRoomScanPlanePatchSemanticHint,
    });
    refresh();
    const timer = window.setInterval(refresh, ROOM_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, []);
  const rebuildRoom = async () => {
    try {
      const response = await fetch('/api/room/rebuild', { method: 'POST' });
      const result = await response.json() as RoomModel | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Room rebuild failed');
      const room = result as RoomModel;
      setRoomMessage(
        `${room.surface_ids.length} surfaces · ${room.wall_ids.length} walls · ${room.confidence === null ? '—' : `${Math.round(room.confidence * 100)}%`} confidence`,
      );
      const diagnosticsResponse = await fetch('/api/room/diagnostics');
      if (diagnosticsResponse.ok) setRoomDiagnostics(await diagnosticsResponse.json() as RoomDiagnostics);
      const objectsResponse = await fetch('/api/room/objects');
      if (objectsResponse.ok) setRoomObjectDiagnostics(await objectsResponse.json() as RoomObjectDiagnostics);
      const occupancyResponse = await fetch('/api/room/occupancy');
      if (occupancyResponse.ok) setRoomOccupancy(await occupancyResponse.json() as RoomOccupancy);
      const meshResponse = await fetch('/api/room/mesh');
      if (meshResponse.ok) setRoomMesh(await meshResponse.json() as RoomMesh);
      const safetyZonesResponse = await fetch('/api/room/safety-zones');
      if (safetyZonesResponse.ok) setRoomSafetyZones(await safetyZonesResponse.json() as RoomSafetyZones);
      const pointCloudResponse = await fetch('/api/room/point-clouds');
      if (pointCloudResponse.ok) setRoomPointCloudDiagnostics(await pointCloudResponse.json() as RoomPointCloudDiagnostics);
      const fusedPointCloudResponse = await fetch('/api/room/point-clouds/fused');
      if (fusedPointCloudResponse.ok) setRoomFusedPointCloud(await fusedPointCloudResponse.json() as RoomFusedPointCloud);
      const planeResponse = await fetch('/api/room/point-clouds/planes');
      if (planeResponse.ok) setRoomPlaneDiagnostics(await planeResponse.json() as RoomPlaneDiagnostics);
      const planePatchResponse = await fetch('/api/room/point-clouds/plane-patch');
      if (planePatchResponse.ok) setRoomPlanePatchDiagnostics(await planePatchResponse.json() as RoomPlanePatchDiagnostics);
      const planeSegmentsResponse = await fetch('/api/room/point-clouds/plane-segments');
      if (planeSegmentsResponse.ok) setRoomPlaneSegmentationDiagnostics(await planeSegmentsResponse.json() as RoomPlaneSegmentationDiagnostics);
      const scanReadinessResponse = await fetch('/api/room/point-clouds/readiness');
      if (scanReadinessResponse.ok) setRoomScanReadiness(await scanReadinessResponse.json() as RoomScanReadiness);
      const planePatchReadinessResponse = await fetch('/api/room/point-clouds/plane-patch/readiness');
      if (planePatchReadinessResponse.ok) setPlanePatchPromotionReadiness(await planePatchReadinessResponse.json() as PlanePatchPromotionReadiness);
      const planePatchSemanticHintResponse = await fetch('/api/room/point-clouds/plane-patch/semantic-hint');
      if (planePatchSemanticHintResponse.ok) setPlanePatchSemanticHint(await planePatchSemanticHintResponse.json() as PlanePatchSemanticHint);
    } catch (error) {
      setRoomMessage(error instanceof Error ? error.message : 'Room rebuild failed');
    }
  };
  const startRoomScan = async () => {
    try {
      const response = await fetch(`/api/room/scan/${encodeURIComponent(roomScanId)}/start`, { method: 'POST' });
      const result = await response.json() as RoomScanSessionDiagnostics | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Room scan could not start');
      setRoomScanSession(result as RoomScanSessionDiagnostics);
      setRoomScanCoverage(null);
      setRoomScanReconstructionEvidence(null);
      setRoomScanFusedPointCloud(null);
      setRoomScanPlaneDiagnostics(null);
      setRoomScanPlanePatchDiagnostics(null);
      setRoomScanPlaneSegmentationDiagnostics(null);
      setRoomScanPlaneSemanticReview(null);
      setRoomScanPlanePatchPromotionReadiness(null);
      setRoomScanMessage('Scan started. Move the depth-capable sensor, submit a new WORLD cloud, then capture it.');
    } catch (error) {
      setRoomScanMessage(error instanceof Error ? error.message : 'Room scan could not start');
    }
  };
  const captureRoomScan = async () => {
    try {
      const response = await fetch('/api/room/scan/capture', { method: 'POST' });
      const result = await response.json() as RoomScanSessionDiagnostics | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Room scan capture failed');
      const diagnostics = result as RoomScanSessionDiagnostics;
      setRoomScanSession(diagnostics);
      const fusedResponse = await fetch('/api/room/scan/fused');
      if (fusedResponse.ok) setRoomScanFusedPointCloud(await fusedResponse.json() as RoomFusedPointCloud);
      const coverageResponse = await fetch('/api/room/scan/coverage');
      if (coverageResponse.ok) setRoomScanCoverage(await coverageResponse.json() as RoomScanCoverageDiagnostics);
      const evidenceResponse = await fetch('/api/room/scan/evidence');
      if (evidenceResponse.ok) setRoomScanReconstructionEvidence(await evidenceResponse.json() as RoomReconstructionEvidence);
      const planeResponse = await fetch('/api/room/scan/planes');
      if (planeResponse.ok) setRoomScanPlaneDiagnostics(await planeResponse.json() as RoomPlaneDiagnostics);
      const planePatchResponse = await fetch('/api/room/scan/plane-patch');
      if (planePatchResponse.ok) setRoomScanPlanePatchDiagnostics(await planePatchResponse.json() as RoomPlanePatchDiagnostics);
      const planeSegmentsResponse = await fetch('/api/room/scan/plane-segments');
      if (planeSegmentsResponse.ok) setRoomScanPlaneSegmentationDiagnostics(await planeSegmentsResponse.json() as RoomPlaneSegmentationDiagnostics);
      const planeSemanticReviewResponse = await fetch('/api/room/scan/plane-segments/semantic-review');
      if (planeSemanticReviewResponse.ok) setRoomScanPlaneSemanticReview(await planeSemanticReviewResponse.json() as RoomPlaneSemanticReview);
      const planePatchReadinessResponse = await fetch('/api/room/scan/plane-patch/readiness');
      if (planePatchReadinessResponse.ok) setRoomScanPlanePatchPromotionReadiness(await planePatchReadinessResponse.json() as PlanePatchPromotionReadiness);
      const planePatchSemanticHintResponse = await fetch('/api/room/scan/plane-patch/semantic-hint');
      if (planePatchSemanticHintResponse.ok) setRoomScanPlanePatchSemanticHint(await planePatchSemanticHintResponse.json() as PlanePatchSemanticHint);
      setRoomScanMessage(`${diagnostics.captured_frame_count} captured frames from ${diagnostics.source_count} sources.`);
    } catch (error) {
      setRoomScanMessage(error instanceof Error ? error.message : 'Room scan capture failed');
    }
  };
  const saveRoomScan = async () => {
    try {
      const response = await fetch('/api/room/scan/save', { method: 'POST' });
      const result = await response.json() as RoomScanSessionDiagnostics | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Room scan save failed');
      setRoomScanSession(result as RoomScanSessionDiagnostics);
      setRoomScanMessage(`Saved scan ${(result as RoomScanSessionDiagnostics).scan_id}.`);
    } catch (error) {
      setRoomScanMessage(error instanceof Error ? error.message : 'Room scan save failed');
    }
  };
  const restoreRoomScan = async () => {
    try {
      const response = await fetch(`/api/room/scan/${encodeURIComponent(roomScanId)}/restore`, { method: 'POST' });
      const result = await response.json() as RoomScanSessionDiagnostics | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Room scan restore failed');
      setRoomScanSession(result as RoomScanSessionDiagnostics);
      setRoomScanMessage(`Restored scan ${(result as RoomScanSessionDiagnostics).scan_id}.`);
    } catch (error) {
      setRoomScanMessage(error instanceof Error ? error.message : 'Room scan restore failed');
    }
  };
  const saveRoom = async () => {
    try {
      const response = await fetch('/api/room/save', { method: 'POST' });
      const result = await response.json() as RoomModel | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Room save failed');
      setRoomMessage(`Saved room snapshot: ${(result as RoomModel).id}`);
    } catch (error) {
      setRoomMessage(error instanceof Error ? error.message : 'Room save failed');
    }
  };
  const restoreRoom = async () => {
    const roomId = world?.room?.id;
    if (!roomId) {
      setRoomMessage('Build or load a room before restoring it.');
      return;
    }
    try {
      const response = await fetch(`/api/room/${encodeURIComponent(roomId)}/restore`, { method: 'POST' });
      const result = await response.json() as RoomModel | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Room restore failed');
      setRoomMessage(`Restored saved room snapshot: ${(result as RoomModel).id}`);
    } catch (error) {
      setRoomMessage(error instanceof Error ? error.message : 'Room restore failed');
    }
  };
  const restoreRoomSnapshot = async () => {
    const snapshotId = Number.parseInt(roomSnapshotId, 10);
    if (!Number.isSafeInteger(snapshotId) || snapshotId < 1) {
      setRoomMessage('Select a saved room version to restore.');
      return;
    }
    try {
      const response = await fetch(`/api/room/snapshots/${snapshotId}/restore`, { method: 'POST' });
      const result = await response.json() as RoomModel | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Room version restore failed');
      setRoomMessage(`Restored room version #${snapshotId}: ${(result as RoomModel).id}`);
    } catch (error) {
      setRoomMessage(error instanceof Error ? error.message : 'Room version restore failed');
    }
  };
  const saveRoomSurface = async () => {
    try {
      const surface = JSON.parse(roomSurfacePayload) as { id?: unknown };
      if (typeof surface.id !== 'string' || !surface.id.trim()) throw new Error('Surface JSON needs a non-empty id.');
      const response = await fetch(`/api/room/surfaces/${encodeURIComponent(surface.id)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: roomSurfacePayload,
      });
      const result = await response.json() as { id?: string; detail?: string };
      if (!response.ok) throw new Error(result.detail ?? 'Surface save failed');
      setRoomSurfaceMessage(`Saved ${result.id ?? surface.id}; room model was refreshed.`);
    } catch (error) {
      setRoomSurfaceMessage(error instanceof Error ? error.message : 'Surface save failed');
    }
  };
  const deleteRoomSurface = async () => {
    try {
      const surface = JSON.parse(roomSurfacePayload) as { id?: unknown };
      if (typeof surface.id !== 'string' || !surface.id.trim()) throw new Error('Surface JSON needs a non-empty id.');
      const response = await fetch(`/api/room/surfaces/${encodeURIComponent(surface.id)}`, { method: 'DELETE' });
      const result = await response.json() as { id?: string; detail?: string };
      if (!response.ok) throw new Error(result.detail ?? 'Surface deletion failed');
      setRoomSurfaceMessage(`Removed ${result.id ?? surface.id}; detached object links were cleared.`);
    } catch (error) {
      setRoomSurfaceMessage(error instanceof Error ? error.message : 'Surface deletion failed');
    }
  };
  const promotionDeps = {
    planePatchSurfaceId,
    planePatchSurfaceType,
    planeSegmentIndex,
    planeSegmentSurfaceId,
    planeSegmentSurfaceType,
    roomScanPatchSurfaceId,
    roomScanPatchSurfaceType,
    roomScanSegmentIndex,
    roomScanSegmentSurfaceId,
    roomScanSegmentSurfaceType,
    setPlanePatchMessage,
    setPlaneSegmentMessage,
    setRoomScanPatchMessage,
    setRoomScanSegmentMessage,
  };
  const promotePlanePatch = async () => promotePlanePatchImpl(promotionDeps);
  const promoteRoomScanPlanePatch = async () => promoteRoomScanPlanePatchImpl(promotionDeps);
  const promotePlaneSegment = async () => promotePlaneSegmentImpl(promotionDeps);
  const promoteRoomScanPlaneSegment = async () => promoteRoomScanPlaneSegmentImpl(promotionDeps);
  return {
    roomDiagnostics,
    roomObjectDiagnostics,
    roomOccupancy,
    roomMesh,
    roomSafetyZones,
    roomSemanticValidation,
    roomPointCloudDiagnostics,
    depthIngestionDiagnostics,
    pointCloudIngestionDiagnostics,
    roomFusedPointCloud,
    roomPlaneDiagnostics,
    roomPlanePatchDiagnostics,
    roomPlaneSegmentationDiagnostics,
    roomPlaneSemanticReview,
    planePatchSemanticHint,
    roomScanReadiness,
    roomScanSession,
    roomScanCoverage,
    roomScanReconstructionEvidence,
    roomScanFusedPointCloud,
    roomScanPlaneDiagnostics,
    roomScanPlanePatchDiagnostics,
    roomScanPlaneSegmentationDiagnostics,
    roomScanPlaneSemanticReview,
    roomScanPlanePatchPromotionReadiness,
    roomScanPlanePatchSemanticHint,
    roomScanId,
    setRoomScanId,
    roomScanMessage,
    roomScanPatchSurfaceId,
    setRoomScanPatchSurfaceId,
    roomScanPatchSurfaceType,
    setRoomScanPatchSurfaceType,
    roomScanPatchMessage,
    roomScanSegmentIndex,
    setRoomScanSegmentIndex,
    roomScanSegmentSurfaceId,
    setRoomScanSegmentSurfaceId,
    roomScanSegmentSurfaceType,
    setRoomScanSegmentSurfaceType,
    roomScanSegmentMessage,
    roomSnapshots,
    roomSnapshotId,
    setRoomSnapshotId,
    planePatchPromotionReadiness,
    planePatchSurfaceId,
    setPlanePatchSurfaceId,
    planePatchSurfaceType,
    setPlanePatchSurfaceType,
    planePatchMessage,
    planeSegmentIndex,
    setPlaneSegmentIndex,
    planeSegmentSurfaceId,
    setPlaneSegmentSurfaceId,
    planeSegmentSurfaceType,
    setPlaneSegmentSurfaceType,
    planeSegmentMessage,
    roomMessage,
    roomSurfacePayload,
    setRoomSurfacePayload,
    roomSurfaceMessage,
    rebuildRoom,
    startRoomScan,
    captureRoomScan,
    saveRoomScan,
    restoreRoomScan,
    saveRoom,
    restoreRoom,
    restoreRoomSnapshot,
    saveRoomSurface,
    deleteRoomSurface,
    promotePlanePatch,
    promoteRoomScanPlanePatch,
    promotePlaneSegment,
    promoteRoomScanPlaneSegment,
  };
}
