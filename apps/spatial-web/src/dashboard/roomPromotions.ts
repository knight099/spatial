import type { RoomPromotionDeps } from './types';

export async function promotePlanePatch(deps: RoomPromotionDeps) {
  const surfaceId = deps.planePatchSurfaceId.trim();
  if (!surfaceId) {
    deps.setPlanePatchMessage('Provide a surface ID before promotion.');
    return;
  }
  try {
    const response = await fetch('/api/room/point-clouds/plane-patch/promote', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        surface_id: surfaceId,
        surface_type: deps.planePatchSurfaceType,
        approved: true,
      }),
    });
    const result = await response.json() as { id?: string; detail?: string };
    if (!response.ok) throw new Error(result.detail ?? 'Plane patch promotion failed');
    deps.setPlanePatchMessage(`Promoted ${result.id ?? surfaceId} as ${deps.planePatchSurfaceType}.`);
  } catch (error) {
    deps.setPlanePatchMessage(error instanceof Error ? error.message : 'Plane patch promotion failed');
  }
}

export async function promoteRoomScanPlanePatch(deps: RoomPromotionDeps) {
  const surfaceId = deps.roomScanPatchSurfaceId.trim();
  if (!surfaceId) {
    deps.setRoomScanPatchMessage('Provide a surface ID before approval.');
    return;
  }
  try {
    const response = await fetch('/api/room/scan/plane-patch/promote', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        surface_id: surfaceId,
        surface_type: deps.roomScanPatchSurfaceType,
        approved: true,
      }),
    });
    const result = await response.json() as { id?: string; detail?: string };
    if (!response.ok) throw new Error(result.detail ?? 'Captured scan patch promotion failed');
    deps.setRoomScanPatchMessage(`Promoted ${result.id ?? surfaceId} as ${deps.roomScanPatchSurfaceType}.`);
  } catch (error) {
    deps.setRoomScanPatchMessage(error instanceof Error ? error.message : 'Captured scan patch promotion failed');
  }
}

export async function promotePlaneSegment(deps: RoomPromotionDeps) {
  const surfaceId = deps.planeSegmentSurfaceId.trim();
  const segmentIndex = Number.parseInt(deps.planeSegmentIndex, 10);
  if (!surfaceId) {
    deps.setPlaneSegmentMessage('Provide a surface ID before promotion.');
    return;
  }
  if (!Number.isSafeInteger(segmentIndex) || segmentIndex < 1) {
    deps.setPlaneSegmentMessage('Select a valid segmented plane.');
    return;
  }
  try {
    const response = await fetch(`/api/room/point-clouds/plane-segments/${segmentIndex}/promote`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        surface_id: surfaceId,
        surface_type: deps.planeSegmentSurfaceType,
        approved: true,
      }),
    });
    const result = await response.json() as { id?: string; detail?: string };
    if (!response.ok) throw new Error(result.detail ?? 'Segmented plane promotion failed');
    deps.setPlaneSegmentMessage(`Promoted segment #${segmentIndex} as ${deps.planeSegmentSurfaceType}: ${result.id ?? surfaceId}.`);
  } catch (error) {
    deps.setPlaneSegmentMessage(error instanceof Error ? error.message : 'Segmented plane promotion failed');
  }
}

export async function promoteRoomScanPlaneSegment(deps: RoomPromotionDeps) {
  const surfaceId = deps.roomScanSegmentSurfaceId.trim();
  const segmentIndex = Number.parseInt(deps.roomScanSegmentIndex, 10);
  if (!surfaceId) {
    deps.setRoomScanSegmentMessage('Provide a surface ID before approval.');
    return;
  }
  if (!Number.isSafeInteger(segmentIndex) || segmentIndex < 1) {
    deps.setRoomScanSegmentMessage('Select a valid captured segmented plane.');
    return;
  }
  try {
    const response = await fetch(`/api/room/scan/plane-segments/${segmentIndex}/promote`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        surface_id: surfaceId,
        surface_type: deps.roomScanSegmentSurfaceType,
        approved: true,
      }),
    });
    const result = await response.json() as { id?: string; detail?: string };
    if (!response.ok) throw new Error(result.detail ?? 'Captured segmented plane promotion failed');
    deps.setRoomScanSegmentMessage(`Promoted captured segment #${segmentIndex} as ${deps.roomScanSegmentSurfaceType}: ${result.id ?? surfaceId}.`);
  } catch (error) {
    deps.setRoomScanSegmentMessage(error instanceof Error ? error.message : 'Captured segmented plane promotion failed');
  }
}
