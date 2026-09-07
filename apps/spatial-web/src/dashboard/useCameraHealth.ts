import { useEffect, useState } from 'react';
import type { CalibrationSession, CameraDiagnostics, DeviceCamera, DeviceOnboardingReadiness, DeviceProjector, FusionDiagnostics, FusionReadiness, InteractionDiagnostics } from './types';
import type { CameraHealthState } from './state';
import { DEVICE_REFRESH_MS, FALLBACK_FRAME_REFRESH_MS, STATUS_REFRESH_MS } from './constants';

export function useCameraHealth(calibration: CalibrationSession | null): CameraHealthState {
  const [cameraDiagnostics, setCameraDiagnostics] = useState<CameraDiagnostics[]>([]);
  const [deviceCameras, setDeviceCameras] = useState<DeviceCamera[]>([]);
  const [deviceProjectors, setDeviceProjectors] = useState<DeviceProjector[]>([]);
  const [deviceReadiness, setDeviceReadiness] = useState<DeviceOnboardingReadiness | null>(null);
  const [deviceMessage, setDeviceMessage] = useState('Scan OpenCV/UVC cameras, then select one as the primary live camera.');
  const [browserProjectorId, setBrowserProjectorId] = useState('browser-projector');
  const [browserProjectorWidth, setBrowserProjectorWidth] = useState('1920');
  const [browserProjectorHeight, setBrowserProjectorHeight] = useState('1080');
  const [fusionDiagnostics, setFusionDiagnostics] = useState<FusionDiagnostics | null>(null);
  const [fusionReadiness, setFusionReadiness] = useState<FusionReadiness | null>(null);
  const [interactionDiagnostics, setInteractionDiagnostics] = useState<InteractionDiagnostics | null>(null);
  const [streamUnavailable, setStreamUnavailable] = useState(false);
  const [frameUrl, setFrameUrl] = useState('/api/camera/stream');
  useEffect(() => {
    const refresh = () => Promise.all([fetch('/api/diagnostics/cameras'), fetch('/api/diagnostics/fusion'), fetch('/api/calibration/fusion/readiness'), fetch('/api/diagnostics/interaction')])
      .then(async ([camerasResponse, fusionResponse, readinessResponse, interactionResponse]) => {
        setCameraDiagnostics(await camerasResponse.json() as CameraDiagnostics[]);
        setFusionDiagnostics(await fusionResponse.json() as FusionDiagnostics);
        setFusionReadiness(await readinessResponse.json() as FusionReadiness);
        setInteractionDiagnostics(await interactionResponse.json() as InteractionDiagnostics);
      })
      .catch(() => {
        setCameraDiagnostics([]);
        setFusionDiagnostics(null);
        setFusionReadiness(null);
        setInteractionDiagnostics(null);
      });
    refresh();
    const timer = window.setInterval(refresh, STATUS_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, []);
  useEffect(() => {
    const refresh = () => Promise.all([fetch('/api/devices/cameras'), fetch('/api/devices/projectors'), fetch('/api/devices/readiness')])
      .then(async ([camerasResponse, projectorsResponse, readinessResponse]) => {
        if (!camerasResponse.ok || !projectorsResponse.ok || !readinessResponse.ok) throw new Error('Device discovery is unavailable');
        setDeviceCameras(await camerasResponse.json() as DeviceCamera[]);
        setDeviceProjectors(await projectorsResponse.json() as DeviceProjector[]);
        setDeviceReadiness(await readinessResponse.json() as DeviceOnboardingReadiness);
      })
      .catch(() => {
        setDeviceCameras([]);
        setDeviceProjectors([]);
        setDeviceReadiness(null);
      });
    refresh();
    const timer = window.setInterval(refresh, DEVICE_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, []);
  useEffect(() => {
    const streamEndpoint = calibration?.active ? '/api/calibration/charuco/stream' : '/api/camera/stream';
    setStreamUnavailable(false);
    setFrameUrl(streamEndpoint);
  }, [calibration?.active]);
  useEffect(() => {
    if (!streamUnavailable) return;
    const snapshotEndpoint = calibration?.active ? '/api/calibration/charuco/preview' : '/api/camera/frame';
    const refresh = () => setFrameUrl(`${snapshotEndpoint}?t=${Date.now()}`);
    refresh();
    const timer = window.setInterval(refresh, FALLBACK_FRAME_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [calibration?.active, streamUnavailable]);
  const scanDevices = async () => {
    try {
      const [camerasResponse, projectorsResponse, readinessResponse] = await Promise.all([
        fetch('/api/devices/cameras'),
        fetch('/api/devices/projectors'),
        fetch('/api/devices/readiness'),
      ]);
      if (!camerasResponse.ok || !projectorsResponse.ok || !readinessResponse.ok) throw new Error('Device discovery is unavailable');
      setDeviceCameras(await camerasResponse.json() as DeviceCamera[]);
      setDeviceProjectors(await projectorsResponse.json() as DeviceProjector[]);
      setDeviceReadiness(await readinessResponse.json() as DeviceOnboardingReadiness);
      setDeviceMessage('Device scan complete. Selecting a physical camera clears its active calibration session.');
    } catch (error) {
      setDeviceMessage(error instanceof Error ? error.message : 'Device scan failed');
    }
  };
  const connectCamera = async (deviceIndex: number) => {
    try {
      const response = await fetch(`/api/devices/cameras/${deviceIndex}/connect`, { method: 'POST' });
      const result = await response.json() as { camera_id?: string; calibration_reset?: boolean; detail?: string };
      if (!response.ok) throw new Error(result.detail ?? 'Camera connection failed');
      setDeviceMessage(`Connected ${result.camera_id ?? `camera ${deviceIndex}`}. Calibrate this camera before projection.`);
      await scanDevices();
    } catch (error) {
      setDeviceMessage(error instanceof Error ? error.message : 'Camera connection failed');
    }
  };
  const configureBrowserProjector = async () => {
    const width = Number.parseInt(browserProjectorWidth, 10);
    const height = Number.parseInt(browserProjectorHeight, 10);
    if (!browserProjectorId.trim() || !Number.isSafeInteger(width) || !Number.isSafeInteger(height)) {
      setDeviceMessage('Provide a projector ID and integer display resolution.');
      return;
    }
    try {
      const response = await fetch('/api/devices/projectors/browser', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ projector_id: browserProjectorId.trim(), width, height }),
      });
      const result = await response.json() as { projector_id?: string; resolution?: [number, number]; detail?: string };
      if (!response.ok) throw new Error(result.detail ?? 'Projector profile update failed');
      setDeviceMessage(`Browser projector ${result.projector_id} is ready at ${result.resolution?.join(' × ')}. Open the target or surface on the external display, then calibrate.`);
      await scanDevices();
    } catch (error) {
      setDeviceMessage(error instanceof Error ? error.message : 'Projector profile update failed');
    }
  };
  return {
    cameraDiagnostics,
    deviceCameras,
    deviceProjectors,
    deviceReadiness,
    deviceMessage,
    browserProjectorId,
    setBrowserProjectorId,
    browserProjectorWidth,
    setBrowserProjectorWidth,
    browserProjectorHeight,
    setBrowserProjectorHeight,
    fusionDiagnostics,
    fusionReadiness,
    interactionDiagnostics,
    streamUnavailable,
    setStreamUnavailable,
    frameUrl,
    scanDevices,
    connectCamera,
    configureBrowserProjector,
  };
}
