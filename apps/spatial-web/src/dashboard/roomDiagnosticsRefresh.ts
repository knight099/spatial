import type { DepthIngestionDiagnostics, PlanePatchPromotionReadiness, PlanePatchSemanticHint, PointCloudIngestionDiagnostics, RoomDiagnostics, RoomFusedPointCloud, RoomMesh, RoomObjectDiagnostics, RoomOccupancy, RoomPlaneDiagnostics, RoomPlanePatchDiagnostics, RoomPlaneSegmentationDiagnostics, RoomPlaneSemanticReview, RoomPointCloudDiagnostics, RoomReconstructionEvidence, RoomSafetyZones, RoomScanCoverageDiagnostics, RoomScanReadiness, RoomScanSessionDiagnostics, RoomSurfaceSemanticValidation, RoomDiagnosticsSetters } from './types';

export function refreshRoomDiagnostics(setters: RoomDiagnosticsSetters) {
  return Promise.all([
    fetch('/api/room/diagnostics'),
    fetch('/api/room/objects'),
    fetch('/api/room/occupancy'),
    fetch('/api/room/mesh'),
    fetch('/api/room/safety-zones'),
    fetch('/api/room/semantic-validation'),
    fetch('/api/room/depth-ingestion'),
    fetch('/api/room/point-cloud-ingestion'),
    fetch('/api/room/point-clouds'),
    fetch('/api/room/point-clouds/fused'),
    fetch('/api/room/point-clouds/planes'),
    fetch('/api/room/point-clouds/plane-patch'),
    fetch('/api/room/point-clouds/plane-segments'),
    fetch('/api/room/point-clouds/plane-segments/semantic-review'),
    fetch('/api/room/point-clouds/readiness'),
    fetch('/api/room/point-clouds/plane-patch/readiness'),
    fetch('/api/room/point-clouds/plane-patch/semantic-hint'),
    fetch('/api/room/scan'),
    fetch('/api/room/scan/coverage'),
    fetch('/api/room/scan/evidence'),
    fetch('/api/room/scan/fused'),
    fetch('/api/room/scan/planes'),
    fetch('/api/room/scan/plane-patch'),
    fetch('/api/room/scan/plane-segments'),
    fetch('/api/room/scan/plane-segments/semantic-review'),
    fetch('/api/room/scan/plane-patch/readiness'),
    fetch('/api/room/scan/plane-patch/semantic-hint'),
  ])
    .then(async ([diagnosticsResponse, objectsResponse, occupancyResponse, meshResponse, safetyZonesResponse, semanticValidationResponse, depthIngestionResponse, pointCloudIngestionResponse, pointCloudResponse, fusedPointCloudResponse, planeResponse, planePatchResponse, planeSegmentsResponse, planeSemanticReviewResponse, scanReadinessResponse, planePatchReadinessResponse, planePatchSemanticHintResponse, scanSessionResponse, scanCoverageResponse, scanEvidenceResponse, scanFusedResponse, scanPlaneResponse, scanPlanePatchResponse, scanPlaneSegmentsResponse, scanPlaneSemanticReviewResponse, scanPlanePatchReadinessResponse, scanPlanePatchSemanticHintResponse]) => {
      setters.setRoomDiagnostics(await diagnosticsResponse.json() as RoomDiagnostics);
      setters.setRoomObjectDiagnostics(await objectsResponse.json() as RoomObjectDiagnostics);
      setters.setRoomOccupancy(await occupancyResponse.json() as RoomOccupancy);
      setters.setRoomMesh(await meshResponse.json() as RoomMesh);
      setters.setRoomSafetyZones(await safetyZonesResponse.json() as RoomSafetyZones);
      setters.setRoomSemanticValidation(await semanticValidationResponse.json() as RoomSurfaceSemanticValidation);
      setters.setDepthIngestionDiagnostics(await depthIngestionResponse.json() as DepthIngestionDiagnostics);
      setters.setPointCloudIngestionDiagnostics(await pointCloudIngestionResponse.json() as PointCloudIngestionDiagnostics);
      setters.setRoomPointCloudDiagnostics(await pointCloudResponse.json() as RoomPointCloudDiagnostics);
      setters.setRoomFusedPointCloud(await fusedPointCloudResponse.json() as RoomFusedPointCloud);
      setters.setRoomPlaneDiagnostics(await planeResponse.json() as RoomPlaneDiagnostics);
      setters.setRoomPlanePatchDiagnostics(await planePatchResponse.json() as RoomPlanePatchDiagnostics);
      setters.setRoomPlaneSegmentationDiagnostics(await planeSegmentsResponse.json() as RoomPlaneSegmentationDiagnostics);
      setters.setRoomPlaneSemanticReview(await planeSemanticReviewResponse.json() as RoomPlaneSemanticReview);
      setters.setRoomScanReadiness(await scanReadinessResponse.json() as RoomScanReadiness);
      setters.setPlanePatchPromotionReadiness(await planePatchReadinessResponse.json() as PlanePatchPromotionReadiness);
      setters.setPlanePatchSemanticHint(await planePatchSemanticHintResponse.json() as PlanePatchSemanticHint);
      setters.setRoomScanSession(await scanSessionResponse.json() as RoomScanSessionDiagnostics);
      setters.setRoomScanCoverage(await scanCoverageResponse.json() as RoomScanCoverageDiagnostics);
      setters.setRoomScanReconstructionEvidence(await scanEvidenceResponse.json() as RoomReconstructionEvidence);
      setters.setRoomScanFusedPointCloud(await scanFusedResponse.json() as RoomFusedPointCloud);
      setters.setRoomScanPlaneDiagnostics(await scanPlaneResponse.json() as RoomPlaneDiagnostics);
      setters.setRoomScanPlanePatchDiagnostics(await scanPlanePatchResponse.json() as RoomPlanePatchDiagnostics);
      setters.setRoomScanPlaneSegmentationDiagnostics(await scanPlaneSegmentsResponse.json() as RoomPlaneSegmentationDiagnostics);
      setters.setRoomScanPlaneSemanticReview(await scanPlaneSemanticReviewResponse.json() as RoomPlaneSemanticReview);
      setters.setRoomScanPlanePatchPromotionReadiness(await scanPlanePatchReadinessResponse.json() as PlanePatchPromotionReadiness);
      setters.setRoomScanPlanePatchSemanticHint(await scanPlanePatchSemanticHintResponse.json() as PlanePatchSemanticHint);
    })
    .catch(() => {
      setters.setRoomDiagnostics(null);
      setters.setRoomObjectDiagnostics(null);
      setters.setRoomOccupancy(null);
      setters.setRoomMesh(null);
      setters.setRoomSafetyZones(null);
      setters.setRoomSemanticValidation(null);
      setters.setDepthIngestionDiagnostics(null);
      setters.setPointCloudIngestionDiagnostics(null);
      setters.setRoomPointCloudDiagnostics(null);
      setters.setRoomFusedPointCloud(null);
      setters.setRoomPlaneDiagnostics(null);
      setters.setRoomPlanePatchDiagnostics(null);
      setters.setRoomPlaneSegmentationDiagnostics(null);
      setters.setRoomPlaneSemanticReview(null);
      setters.setPlanePatchSemanticHint(null);
      setters.setRoomScanReadiness(null);
      setters.setRoomScanSession(null);
      setters.setRoomScanCoverage(null);
      setters.setRoomScanReconstructionEvidence(null);
      setters.setRoomScanFusedPointCloud(null);
      setters.setRoomScanPlaneDiagnostics(null);
      setters.setRoomScanPlanePatchDiagnostics(null);
      setters.setRoomScanPlaneSegmentationDiagnostics(null);
      setters.setRoomScanPlaneSemanticReview(null);
      setters.setRoomScanPlanePatchPromotionReadiness(null);
      setters.setRoomScanPlanePatchSemanticHint(null);
      setters.setPlanePatchPromotionReadiness(null);
    });
}
