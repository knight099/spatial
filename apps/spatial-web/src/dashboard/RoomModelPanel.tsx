import React from 'react';
import type { World } from './types';
import type { RoomModelState } from './state';
type RoomModelPanelProps = {
  roomModel: RoomModelState;
  world: World | null;
};

export function RoomModelPanel({ roomModel, world }: RoomModelPanelProps) {
  return (
    <article className="room-panel">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">Phase 7</p>
          <h2>Room Model</h2>
        </div>
        <span className="item-count">{roomModel.roomDiagnostics?.surface_count ?? 0} surfaces</span>
      </div>
      <p className="room-summary">
        {roomModel.roomDiagnostics?.ready_for_semantic_room
          ? `Semantic room ready · ${world?.room?.wall_ids.length ?? 0} walls · ${world?.room?.door_ids.length ?? 0} doors · ${world?.room?.window_ids.length ?? 0} windows`
          : `Needs: ${(roomModel.roomDiagnostics?.missing_elements ?? ['room_model']).join(', ')}`}
      </p>
      <p className="room-localization">
        {roomModel.roomObjectDiagnostics
          ? `${roomModel.roomObjectDiagnostics.inside_bounds_ids.length} inside · ${roomModel.roomObjectDiagnostics.outside_bounds_ids.length} outside · ${roomModel.roomObjectDiagnostics.unlocalized_ids.length} without 3D position`
          : 'Waiting for room-object diagnostics.'}
      </p>
      <p className="room-localization">
        {roomModel.roomOccupancy?.status === 'ready'
          ? `${roomModel.roomOccupancy.occupied_cells.length} occupied / ${roomModel.roomOccupancy.cell_count} cells · ${roomModel.roomOccupancy.localized_object_count} localized`
          : roomModel.roomOccupancy?.status === 'too_large'
            ? 'Occupancy grid exceeds the safe cell limit.'
            : 'Occupancy needs bounded 3D room geometry.'}
      </p>
      <p className="room-localization">
        {roomModel.roomMesh?.status === 'ready'
          ? `${roomModel.roomMesh.triangle_count} known-surface triangles · ${roomModel.roomMesh.unmeshed_surface_ids.length} surfaces without mesh polygons`
          : roomModel.roomMesh?.status === 'too_large'
            ? 'Surface mesh exceeds the safe triangle limit.'
            : 'Mesh needs non-degenerate surface polygons.'}
      </p>
      <p className="room-localization">
        {roomModel.roomSafetyZones
          ? `${roomModel.roomSafetyZones.zones.length} no-projection safety zones from ${roomModel.roomSafetyZones.protected_surface_ids.length} explicit protected surfaces`
          : 'Waiting for room safety-zone diagnostics.'}
      </p>
      <p className="room-localization">
        {roomModel.roomSemanticValidation?.status === 'ready'
          ? roomModel.roomSemanticValidation.issues.length
            ? `Surface semantic review: ${roomModel.roomSemanticValidation.issues.length} geometry-label caution${roomModel.roomSemanticValidation.issues.length === 1 ? '' : 's'} require operator review.`
            : `Surface semantic review: ${roomModel.roomSemanticValidation.checked_surface_count} declared surfaces have no basic geometry-label cautions. Operator review remains required.`
          : `Surface semantic review unavailable: ${roomModel.roomSemanticValidation?.blockers.join(' · ') || 'build a room model first.'}`}
      </p>
      <p className="room-localization">
        {roomModel.roomPointCloudDiagnostics?.source_count
          ? `${roomModel.roomPointCloudDiagnostics.total_points} point samples from ${roomModel.roomPointCloudDiagnostics.source_count} sources · ${roomModel.roomPointCloudDiagnostics.registered_source_count} registered · ${roomModel.roomPointCloudDiagnostics.inside_room_points} in bounds · ${roomModel.roomPointCloudDiagnostics.outside_room_points} outside`
          : 'No world-framed point-cloud input yet.'}
      </p>
      <p className="room-localization">
        {roomModel.depthIngestionDiagnostics?.enabled
          ? `Auto RGB-D ingestion: ${roomModel.depthIngestionDiagnostics.registered_frame_count} frames · ${roomModel.depthIngestionDiagnostics.skipped_throttled_count} throttled · ${roomModel.depthIngestionDiagnostics.last_error || 'calibrated metric depth only'}`
          : 'Auto RGB-D ingestion is disabled; calibrated depth can still use the registration API.'}
      </p>
      <p className="room-localization">
        {roomModel.pointCloudIngestionDiagnostics?.enabled
          ? `Auto native cloud ingestion: ${roomModel.pointCloudIngestionDiagnostics.registered_frame_count} frames · ${roomModel.pointCloudIngestionDiagnostics.skipped_throttled_count} throttled · ${roomModel.pointCloudIngestionDiagnostics.last_error || 'metric cloud and WORLD pose required'}`
          : 'Auto native cloud ingestion is disabled; calibrated LiDAR clouds can still use the registration API.'}
      </p>
      <p className="room-localization">
        {roomModel.roomFusedPointCloud?.status === 'ready'
          ? `${roomModel.roomFusedPointCloud.fused_point_count} fused voxels from ${roomModel.roomFusedPointCloud.input_point_count} point samples`
          : roomModel.roomFusedPointCloud?.status === 'too_large'
            ? 'Point-cloud fusion exceeds the safe voxel limit.'
            : 'No WORLD-registered point clouds to fuse.'}
      </p>
      {roomModel.roomFusedPointCloud?.status === 'ready'
        ? <a className="board-link" href="/api/room/point-clouds/fused.ply">Export live PLY</a>
        : null}
      <p className="room-localization">
        {roomModel.roomPlaneDiagnostics?.status === 'ready' && roomModel.roomPlaneDiagnostics.candidate
          ? `Dominant plane: ${roomModel.roomPlaneDiagnostics.candidate.inlier_count}/${roomModel.roomPlaneDiagnostics.input_point_count} inliers · ${(roomModel.roomPlaneDiagnostics.candidate.inlier_ratio * 100).toFixed(0)}% · ${roomModel.roomPlaneDiagnostics.candidate.rms_error_m.toFixed(3)} m RMS`
          : 'Dominant plane needs at least three non-collinear fused points.'}
      </p>
      <p className="room-localization">
        {roomModel.roomPlanePatchDiagnostics?.status === 'ready' && roomModel.roomPlanePatchDiagnostics.patch
          ? `Suggested plane patch: ${roomModel.roomPlanePatchDiagnostics.patch.area_m2.toFixed(3)} m² · ${roomModel.roomPlanePatchDiagnostics.patch.polygon.length} vertices · ${roomModel.roomPlanePatchDiagnostics.patch.inlier_count} inliers`
          : 'Plane patch needs a stable convex dominant-plane footprint.'}
      </p>
      <p className="room-localization">
        {roomModel.roomPlaneSegmentationDiagnostics?.status === 'ready'
          ? `${roomModel.roomPlaneSegmentationDiagnostics.candidates.length} unlabelled high-quality plane segments · ${roomModel.roomPlaneSegmentationDiagnostics.remaining_point_count}/${roomModel.roomPlaneSegmentationDiagnostics.input_point_count} points remain`
          : 'Plane segmentation needs a high-quality fused plane candidate.'}
      </p>
      {roomModel.roomPlaneSemanticReview?.status === 'ready' ? (
        <p className="room-localization">
          Multi-plane review — {roomModel.roomPlaneSemanticReview.proposals.map((proposal) => `#${proposal.index} ${proposal.suggested_surface_types[0]}`).join(' · ')}. Operator review required.
        </p>
      ) : null}
      <p className="room-localization">
        {roomModel.roomScanReadiness?.ready_for_plane_review
          ? `${roomModel.roomScanReadiness.fused_point_count} fused points across ${roomModel.roomScanReadiness.plane_candidate_count} plane candidates are ready for review`
          : `Scan evidence not ready for plane review: ${roomModel.roomScanReadiness?.blockers.join(' · ') || 'waiting for diagnostics'}`}
      </p>
      <p className="room-localization">
        {roomModel.roomScanSession?.status === 'active'
          ? `Scan ${roomModel.roomScanSession.scan_id}: ${roomModel.roomScanSession.captured_frame_count} captured frames · ${roomModel.roomScanSession.total_point_count} points · ${roomModel.roomScanSession.skipped_duplicate_frame_count} duplicate frames skipped`
          : 'No multi-frame room scan session is active.'}
      </p>
      <p className="room-localization">
        {roomModel.roomScanCoverage?.status === 'ready'
          ? `Captured scan coverage: ${roomModel.roomScanCoverage.inside_room_points} in bounds · ${roomModel.roomScanCoverage.outside_room_points} outside · ${roomModel.roomScanCoverage.unclassified_points} unclassified`
          : 'Captured scan coverage needs at least one captured point cloud.'}
      </p>
      <p className="room-localization">
        {roomModel.roomScanReconstructionEvidence?.ready_for_operator_validation
          ? `Captured scan provenance: ${roomModel.roomScanReconstructionEvidence.registered_frame_count}/${roomModel.roomScanReconstructionEvidence.captured_frame_count} registered frames · ${roomModel.roomScanReconstructionEvidence.source_coordinate_frames.join(', ')} · physical metric validation still required`
          : `Captured scan provenance incomplete: ${roomModel.roomScanReconstructionEvidence?.operator_validation_blockers.join(' · ') || 'waiting for a captured registered cloud'}`}
      </p>
      <p className="room-localization">
        {roomModel.roomScanFusedPointCloud?.status === 'ready'
          ? `Captured scan fusion: ${roomModel.roomScanFusedPointCloud.fused_point_count} voxels from ${roomModel.roomScanFusedPointCloud.input_point_count} point samples`
          : 'Captured scan fusion will appear after the first capture.'}
      </p>
      {roomModel.roomScanFusedPointCloud?.status === 'ready'
        ? <a className="board-link" href="/api/room/scan/fused.ply">Export captured scan PLY</a>
        : null}
      <p className="room-localization">
        {roomModel.roomScanPlaneDiagnostics?.status === 'ready' && roomModel.roomScanPlaneDiagnostics.candidate
          ? `Captured scan plane: ${roomModel.roomScanPlaneDiagnostics.candidate.inlier_count}/${roomModel.roomScanPlaneDiagnostics.input_point_count} inliers · ${(roomModel.roomScanPlaneDiagnostics.candidate.inlier_ratio * 100).toFixed(0)}%`
          : 'Captured scan plane diagnostics need at least three non-collinear points.'}
      </p>
      <p className="room-localization">
        {roomModel.roomScanPlanePatchDiagnostics?.status === 'ready' && roomModel.roomScanPlanePatchDiagnostics.patch
          ? `Captured scan patch: ${roomModel.roomScanPlanePatchDiagnostics.patch.area_m2.toFixed(3)} m² · ${roomModel.roomScanPlanePatchDiagnostics.patch.inlier_count} inliers`
          : 'Captured scan patch diagnostics need a stable footprint.'}
      </p>
      {roomModel.roomScanPlanePatchSemanticHint?.status === 'ready' ? (
        <p className="room-localization">
          Captured scan review hint — {roomModel.roomScanPlanePatchSemanticHint.orientation}: {roomModel.roomScanPlanePatchSemanticHint.suggested_surface_types.join(', ')}. {roomModel.roomScanPlanePatchSemanticHint.rationale}
        </p>
      ) : null}
      <p className="room-localization">
        {roomModel.roomScanPlaneSegmentationDiagnostics?.status === 'ready'
          ? `Captured scan segments: ${roomModel.roomScanPlaneSegmentationDiagnostics.candidates.length} unlabelled candidates`
          : 'Captured scan segmentation is waiting for stable plane evidence.'}
      </p>
      {roomModel.roomScanPlaneSemanticReview?.status === 'ready' ? (
        <p className="room-localization">
          Captured multi-plane review — {roomModel.roomScanPlaneSemanticReview.proposals.map((proposal) => `#${proposal.index} ${proposal.suggested_surface_types[0]}`).join(' · ')}. Operator review required.
        </p>
      ) : null}
      <div className="room-patch-promotion">
        <input aria-label="Room scan ID" value={roomModel.roomScanId} onChange={(event) => roomModel.setRoomScanId(event.target.value)} />
        <button onClick={() => void roomModel.startRoomScan()}>Start scan</button>
        <button disabled={roomModel.roomScanSession?.status !== 'active'} onClick={() => void roomModel.captureRoomScan()}>Capture cloud</button>
        <button disabled={roomModel.roomScanSession?.status !== 'active'} onClick={() => void roomModel.saveRoomScan()}>Save scan</button>
        <button onClick={() => void roomModel.restoreRoomScan()}>Restore scan</button>
        <p className="calibration-message">{roomModel.roomScanMessage}</p>
      </div>
      {roomModel.roomScanPlanePatchDiagnostics?.status === 'ready' && roomModel.roomScanPlanePatchDiagnostics.patch && roomModel.roomScanPlanePatchPromotionReadiness?.ready ? (
        <div className="room-patch-promotion">
          <input aria-label="Captured scan promoted surface ID" value={roomModel.roomScanPatchSurfaceId} onChange={(event) => roomModel.setRoomScanPatchSurfaceId(event.target.value)} />
          <select aria-label="Captured scan promoted surface type" value={roomModel.roomScanPatchSurfaceType} onChange={(event) => roomModel.setRoomScanPatchSurfaceType(event.target.value)}>
            <option value="floor">Floor</option>
            <option value="wall">Wall</option>
            <option value="ceiling">Ceiling</option>
            <option value="table">Table</option>
            <option value="desk">Desk</option>
            <option value="obstacle">Obstacle</option>
            <option value="unknown">Unknown</option>
          </select>
          <button onClick={() => void roomModel.promoteRoomScanPlanePatch()}>Approve captured scan patch</button>
          <p className="calibration-message">{roomModel.roomScanPatchMessage}</p>
        </div>
      ) : roomModel.roomScanPlanePatchDiagnostics?.status === 'ready' && roomModel.roomScanPlanePatchDiagnostics.patch ? (
        <p className="agent-safety">Captured scan promotion blocked: {roomModel.roomScanPlanePatchPromotionReadiness?.reasons.join(' · ') || 'Checking patch quality.'}</p>
      ) : null}
      {roomModel.roomScanPlaneSegmentationDiagnostics?.candidates.length ? (
        <div className="room-patch-promotion">
          <select aria-label="Captured scan segmented plane" value={roomModel.roomScanSegmentIndex} onChange={(event) => roomModel.setRoomScanSegmentIndex(event.target.value)}>
            {roomModel.roomScanPlaneSegmentationDiagnostics.candidates.map((candidate) => (
              <option key={candidate.index} value={candidate.index}>Segment #{candidate.index} · {candidate.patch.area_m2.toFixed(3)} m²</option>
            ))}
          </select>
          <input aria-label="Captured scan segmented surface ID" value={roomModel.roomScanSegmentSurfaceId} onChange={(event) => roomModel.setRoomScanSegmentSurfaceId(event.target.value)} />
          <select aria-label="Captured scan segmented surface type" value={roomModel.roomScanSegmentSurfaceType} onChange={(event) => roomModel.setRoomScanSegmentSurfaceType(event.target.value)}>
            <option value="floor">Floor</option>
            <option value="wall">Wall</option>
            <option value="ceiling">Ceiling</option>
            <option value="door">Door</option>
            <option value="window">Window</option>
            <option value="table">Table</option>
            <option value="desk">Desk</option>
            <option value="obstacle">Obstacle</option>
            <option value="unknown">Unknown</option>
          </select>
          <button onClick={() => void roomModel.promoteRoomScanPlaneSegment()}>Approve captured segment</button>
          <p className="calibration-message">{roomModel.roomScanSegmentMessage}</p>
        </div>
      ) : null}
      {roomModel.roomPlanePatchDiagnostics?.status === 'ready' && roomModel.roomPlanePatchDiagnostics.patch && roomModel.planePatchPromotionReadiness?.ready ? (
        <div className="room-patch-promotion">
          <input aria-label="Promoted plane surface ID" value={roomModel.planePatchSurfaceId} onChange={(event) => roomModel.setPlanePatchSurfaceId(event.target.value)} />
          <select aria-label="Promoted plane surface type" value={roomModel.planePatchSurfaceType} onChange={(event) => roomModel.setPlanePatchSurfaceType(event.target.value)}>
            <option value="floor">Floor</option>
            <option value="wall">Wall</option>
            <option value="ceiling">Ceiling</option>
            <option value="table">Table</option>
            <option value="desk">Desk</option>
            <option value="obstacle">Obstacle</option>
            <option value="unknown">Unknown</option>
          </select>
          <button onClick={() => void roomModel.promotePlanePatch()}>Approve patch</button>
          <p className="calibration-message">{roomModel.planePatchMessage}</p>
        </div>
      ) : roomModel.roomPlanePatchDiagnostics?.status === 'ready' && roomModel.roomPlanePatchDiagnostics.patch ? (
        <p className="agent-safety">Promotion blocked: {roomModel.planePatchPromotionReadiness?.reasons.join(' · ') || 'Checking patch quality.'}</p>
      ) : null}
      {roomModel.roomPlaneSegmentationDiagnostics?.candidates.length ? (
        <div className="room-patch-promotion">
          <select aria-label="Segmented plane" value={roomModel.planeSegmentIndex} onChange={(event) => roomModel.setPlaneSegmentIndex(event.target.value)}>
            {roomModel.roomPlaneSegmentationDiagnostics.candidates.map((candidate) => (
              <option key={candidate.index} value={candidate.index}>Segment #{candidate.index} · {candidate.patch.area_m2.toFixed(3)} m²</option>
            ))}
          </select>
          <input aria-label="Segmented surface ID" value={roomModel.planeSegmentSurfaceId} onChange={(event) => roomModel.setPlaneSegmentSurfaceId(event.target.value)} />
          <select aria-label="Segmented surface type" value={roomModel.planeSegmentSurfaceType} onChange={(event) => roomModel.setPlaneSegmentSurfaceType(event.target.value)}>
            <option value="floor">Floor</option>
            <option value="wall">Wall</option>
            <option value="ceiling">Ceiling</option>
            <option value="door">Door</option>
            <option value="window">Window</option>
            <option value="table">Table</option>
            <option value="desk">Desk</option>
            <option value="obstacle">Obstacle</option>
            <option value="unknown">Unknown</option>
          </select>
          <button onClick={() => void roomModel.promotePlaneSegment()}>Approve segment</button>
          <p className="calibration-message">{roomModel.planeSegmentMessage}</p>
        </div>
      ) : null}
      {roomModel.planePatchSemanticHint?.status === 'ready' ? (
        <p className="room-localization">
          Live patch review hint — {roomModel.planePatchSemanticHint.orientation}: {roomModel.planePatchSemanticHint.suggested_surface_types.join(', ')}. {roomModel.planePatchSemanticHint.rationale}
        </p>
      ) : null}
      <div className="room-actions">
        <button onClick={() => void roomModel.rebuildRoom()}>Rebuild</button>
        <button disabled={!world?.room} onClick={() => void roomModel.saveRoom()}>Save</button>
        <button disabled={!world?.room} onClick={() => void roomModel.restoreRoom()}>Restore</button>
        <select aria-label="Saved room version" value={roomModel.roomSnapshotId} onChange={(event) => roomModel.setRoomSnapshotId(event.target.value)}>
          <option value="">Saved room version</option>
          {roomModel.roomSnapshots.map((snapshot) => (
            <option key={snapshot.id} value={snapshot.id}>#{snapshot.id} · {snapshot.room_id} · {new Date(snapshot.created_at).toLocaleString()}</option>
          ))}
        </select>
        <button disabled={!roomModel.roomSnapshotId} onClick={() => void roomModel.restoreRoomSnapshot()}>Restore version</button>
        {roomModel.roomMesh?.status === 'ready'
          ? <a className="board-link" href="/api/room/mesh.obj">Export OBJ</a>
          : null}
      </div>
      <p className="calibration-message">{roomModel.roomMessage}</p>
      <details className="room-editor">
        <summary>Manual semantic surface</summary>
        <p className="room-localization">Use only measured or otherwise known coordinates. This does not infer 3D geometry.</p>
        <textarea aria-label="Manual semantic surface JSON" value={roomModel.roomSurfacePayload} onChange={(event) => roomModel.setRoomSurfacePayload(event.target.value)} />
        <div className="room-actions">
          <button onClick={() => void roomModel.saveRoomSurface()}>Save surface</button>
          <button onClick={() => void roomModel.deleteRoomSurface()}>Delete surface</button>
        </div>
        <p className="calibration-message">{roomModel.roomSurfaceMessage}</p>
      </details>
    </article>
  );
}
