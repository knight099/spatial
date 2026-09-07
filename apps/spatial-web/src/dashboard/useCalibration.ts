import { useEffect, useState } from 'react';
import type { Dispatch, SetStateAction } from 'react';
import type { CalibrationSession, ExtrinsicsStatus, InteractionStatus, World } from './types';
import type { CalibrationState } from './state';
import { STATUS_REFRESH_MS } from './constants';

export function useCalibration(
  calibration: CalibrationSession | null,
  // The real useState setter types. Narrowing them to value-only setters silently
  // removed the updater form from callers of this hook.
  setCalibration: Dispatch<SetStateAction<CalibrationSession | null>>,
  world: World | null,
  setInteraction: Dispatch<SetStateAction<InteractionStatus | null>>,
): CalibrationState {
  const [calibrationMessage, setCalibrationMessage] = useState('Open the board, then start a session.');
  const [extrinsics, setExtrinsics] = useState<ExtrinsicsStatus | null>(null);
  const [extrinsicCameraId, setExtrinsicCameraId] = useState('');
  const [extrinsicMessage, setExtrinsicMessage] = useState('Save intrinsics for every camera, then keep one board fixed while capturing its pose.');
  const [planarPayload, setPlanarPayload] = useState(JSON.stringify({
    calibration_id: 'desk-1-projector-1',
    desk_id: 'desk-1',
    projector_id: 'projector-1',
    camera_points: [],
    desk_points: [],
    projector_points: [],
  }, null, 2));
  const [planarMessage, setPlanarMessage] = useState('Projector hardware is required before saving this mapping.');
  useEffect(() => {
    const refresh = () => fetch('/api/calibration/extrinsics/cameras')
      .then((response) => response.json())
      .then((status: ExtrinsicsStatus) => setExtrinsics(status))
      .catch(() => setExtrinsics(null));
    refresh();
    const timer = window.setInterval(refresh, STATUS_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, []);
  const runCalibrationAction = async (path: string, message: string) => {
    try {
      const response = await fetch(path, { method: 'POST' });
      const result = await response.json() as CalibrationSession | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Calibration request failed');
      const session = result as CalibrationSession;
      setCalibration(session);
      setCalibrationMessage(session.intrinsics ? `Intrinsics saved · ${session.intrinsics.reprojection_error_px.toFixed(2)} px RMS` : message);
    } catch (error) {
      setCalibrationMessage(error instanceof Error ? error.message : 'Calibration request failed');
    }
  };
  const savePlanarCalibration = async () => {
    try {
      const response = await fetch('/api/calibration/planar', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(JSON.parse(planarPayload)),
      });
      const result = await response.json() as CalibrationSession['planar_calibration'] | { detail: string } | null;
      if (!response.ok) {
        const detail = result && typeof result === 'object' && 'detail' in result ? result.detail : 'Planar calibration request failed';
        throw new Error(detail);
      }
      const calibrationResult = result as NonNullable<CalibrationSession['planar_calibration']>;
      setPlanarMessage(`Saved ${calibrationResult.id} · ${calibrationResult.desk_to_projector_error_px.toFixed(2)} px RMS`);
    } catch (error) {
      setPlanarMessage(error instanceof Error ? error.message : 'Planar calibration request failed');
    }
  };
  const captureExtrinsics = async () => {
    const cameraId = extrinsicCameraId || world?.sensors[0];
    if (!cameraId) {
      setExtrinsicMessage('No configured camera is available.');
      return;
    }
    try {
      const response = await fetch('/api/calibration/extrinsics/charuco', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ camera_id: cameraId }),
      });
      const result = await response.json() as { camera_id: string; world_frame: string; reprojection_error_px: number } | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Extrinsic calibration request failed');
      const pose = result as { camera_id: string; world_frame: string; reprojection_error_px: number };
      setExtrinsicMessage(`${pose.camera_id} saved in ${pose.world_frame} · ${pose.reprojection_error_px.toFixed(2)} px RMS`);
      const statusResponse = await fetch('/api/calibration/extrinsics/cameras');
      if (statusResponse.ok) setExtrinsics(await statusResponse.json() as ExtrinsicsStatus);
    } catch (error) {
      setExtrinsicMessage(error instanceof Error ? error.message : 'Extrinsic calibration request failed');
    }
  };
  const runValidationAction = async (path: string) => {
    try {
      const response = await fetch(path, { method: 'POST' });
      if (!response.ok) throw new Error('Validation request failed');
      setInteraction(await response.json() as InteractionStatus);
    } catch (error) {
      setPlanarMessage(error instanceof Error ? error.message : 'Validation request failed');
    }
  };
  return {
    calibrationMessage,
    setCalibrationMessage,
    extrinsics,
    extrinsicCameraId,
    setExtrinsicCameraId,
    extrinsicMessage,
    planarPayload,
    setPlanarPayload,
    planarMessage,
    runCalibrationAction,
    savePlanarCalibration,
    captureExtrinsics,
    runValidationAction,
  };
}
