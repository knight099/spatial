import React from 'react';
import type { CalibrationSession, Diagnostics, World, WorldObject } from './types';
import type { CameraHealthState } from './state';
import { handBones } from './constants';

type CameraStagePanelProps = {
  cameraHealth: Pick<CameraHealthState, 'frameUrl' | 'setStreamUnavailable'>;
  world: World | null;
  diagnostics: Diagnostics | null;
  calibration: CalibrationSession | null;
  currentObjects: WorldObject[];
};

export function CameraStagePanel({ cameraHealth, world, diagnostics, calibration, currentObjects }: CameraStagePanelProps) {
  return (
    <article className="camera-panel">
      <div className="panel-heading">
        <div>
          <p className="eyebrow">Live input</p>
          <h2>Camera Debug View</h2>
        </div>
        <span className="resolution">{diagnostics?.resolution.join(' × ') ?? '—'}</span>
      </div>
      <div className="scene">
        <img
          key={cameraHealth.frameUrl}
          src={cameraHealth.frameUrl}
          alt="RGB camera feed"
          onError={() => cameraHealth.setStreamUnavailable(true)}
        />
        <svg className="hand-overlay" viewBox="0 0 1 1" preserveAspectRatio="none" aria-label="Hand pose overlay">
          {world?.hands?.map((hand) => (
            <g key={hand.id} className="hand-skeleton">
              {handBones.map(([from, to]) => {
                const first = hand.landmarks_2d[from];
                const second = hand.landmarks_2d[to];
                return first && second ? <line key={`${from}-${to}`} x1={first[0]} y1={first[1]} x2={second[0]} y2={second[1]} /> : null;
              })}
              {Object.entries(hand.landmarks_2d).map(([joint, point]) => <circle key={joint} cx={point[0]} cy={point[1]} r="0.008" />)}
              <text x={hand.landmarks_2d.wrist[0]} y={hand.landmarks_2d.wrist[1] - 0.025}>{hand.id} · {hand.handedness}</text>
            </g>
          ))}
        </svg>
        {currentObjects.map((object) => {
          const box = object.bounding_box;
          if (!box) return null;
          const [x, y, width, height] = box;
          return <div className="detection-box" key={object.id} style={{ left: `${x * 100}%`, top: `${y * 100}%`, width: `${width * 100}%`, height: `${height * 100}%` }}><span>{object.label} · {object.id}</span></div>;
        })}
        <div className="feed-label">{calibration?.active ? 'ChArUco preview' : 'RGB feed'}</div>
        <div className="overlay-summary">{currentObjects.length} objects · {world?.hands?.length ?? 0} hands</div>
      </div>
    </article>
  );
}

type CameraSidebarPanelsProps = {
  cameraHealth: Pick<CameraHealthState, 'cameraDiagnostics' | 'fusionDiagnostics' | 'fusionReadiness' | 'interactionDiagnostics' | 'deviceCameras' | 'deviceProjectors' | 'deviceReadiness' | 'deviceMessage' | 'browserProjectorId' | 'setBrowserProjectorId' | 'browserProjectorWidth' | 'setBrowserProjectorWidth' | 'browserProjectorHeight' | 'setBrowserProjectorHeight' | 'scanDevices' | 'connectCamera' | 'configureBrowserProjector'>;
  world: World | null;
  diagnostics: Diagnostics | null;
  currentObjects: WorldObject[];
};

export function CameraSidebarPanels({ cameraHealth, world, diagnostics, currentObjects }: CameraSidebarPanelsProps) {
  return (
    <>
      <article className="metrics-panel">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">System health</p>
            <h2>Diagnostics</h2>
          </div>
        </div>
        <div className="metrics">
          <div><span>FPS</span><strong>{diagnostics?.fps.toFixed(1) ?? '—'}</strong></div>
          <div><span>Latency</span><strong>{diagnostics?.capture_latency_ms.toFixed(1) ?? '—'}<small> ms</small></strong></div>
          <div><span>Objects</span><strong>{currentObjects.length}</strong></div>
          <div><span>Hands</span><strong>{world?.hands?.length ?? 0}</strong></div>
          <div><span>Frames dropped</span><strong>{diagnostics?.dropped_frames ?? '—'}</strong></div>
          <div><span>Sensors</span><strong>{world?.sensors.length ?? '—'}</strong></div>
        </div>
      </article>

      <article className="fusion-panel">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">Phase 5</p>
            <h2>Fusion Health</h2>
          </div>
          <span className="item-count">{cameraHealth.cameraDiagnostics.length} cameras</span>
        </div>
        <div className="fusion-metrics">
          <span>Sync {cameraHealth.fusionDiagnostics?.last_skew_ms.toFixed(1) ?? '—'} / {cameraHealth.fusionDiagnostics?.max_skew_ms.toFixed(0) ?? '—'} ms</span>
          <span>{cameraHealth.fusionDiagnostics?.fused_groups ?? 0} fused · {cameraHealth.fusionDiagnostics?.degraded_groups ?? 0} degraded</span>
          <span>{cameraHealth.fusionReadiness?.ready_for_planar_fusion ? 'Planar fusion ready' : 'Planar fusion needs calibration'} · {cameraHealth.fusionReadiness?.ready_for_triangulation ? '3D ready' : '3D pose pending'}</span>
          <span>3D interaction: {cameraHealth.interactionDiagnostics?.three_d_hand_count ?? 0} hands · {cameraHealth.interactionDiagnostics?.active_grabs.length ?? 0} grabs · {cameraHealth.interactionDiagnostics?.state ?? 'idle'}</span>
        </div>
        <div className="camera-health-list">
          {cameraHealth.cameraDiagnostics.map((item) => (
            <div className="camera-health-row" key={item.camera_id}>
              <span className={item.connected ? 'camera-health-dot online' : 'camera-health-dot'} />
              <strong>{item.camera_id}</strong>
              <small>{item.fps.toFixed(1)} FPS · {item.capture_latency_ms.toFixed(1)} ms · {item.reconnect_count} reconnects · {item.last_error || (cameraHealth.fusionReadiness?.cameras.find((camera) => camera.camera_id === item.camera_id)?.issues ?? []).join(', ') || 'ready'}</small>
            </div>
          ))}
          {!cameraHealth.cameraDiagnostics.length ? <p className="calibration-message">No camera diagnostics available.</p> : null}
        </div>
      </article>

      <article className="device-panel">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">Hardware onboarding</p>
            <h2>Camera & Display</h2>
          </div>
          <button onClick={() => void cameraHealth.scanDevices()}>Scan</button>
        </div>
        <p className="calibration-copy">Standard UVC/OpenCV cameras can be selected here. Changing cameras clears the active calibration session and requires recalibration.</p>
        <div className="camera-health-list">
          {cameraHealth.deviceCameras.map((item) => (
            <div className="camera-health-row" key={`${item.driver}-${item.camera_id}`}>
              <span className={item.active ? 'camera-health-dot online' : 'camera-health-dot'} />
              <strong>{item.camera_id}</strong>
              <small>{item.resolution?.join(' × ') ?? 'resolution unavailable'} · {item.driver}{item.source ? ` · ${item.source}` : ''}</small>
              <button disabled={item.active || !item.available || item.driver === 'simulation' || item.device_index === null} onClick={() => { if (item.device_index !== null) void cameraHealth.connectCamera(item.device_index); }}>
                {item.active ? 'Active' : 'Use'}
              </button>
            </div>
          ))}
          {!cameraHealth.deviceCameras.length ? <p className="calibration-message">No OpenCV/UVC camera was discovered.</p> : null}
        </div>
        {cameraHealth.deviceProjectors.map((item) => (
          <div className="device-projector" key={item.projector_id}>
            <p className="room-localization">{item.projector_id} · {item.resolution.join(' × ')} · {item.transport}</p>
            {item.transport === 'browser_display' ? (
              <div className="calibration-actions">
                <a className="board-link" href={item.calibration_target_url} target="_blank" rel="noreferrer">Open target</a>
                <a className="board-link" href={item.projection_url} target="_blank" rel="noreferrer">Open surface</a>
              </div>
            ) : null}
            <p className="room-localization">{item.instruction}</p>
          </div>
        ))}
        {cameraHealth.deviceProjectors.some((item) => item.transport === 'browser_display') ? (
          <div className="device-projector-form">
            <input aria-label="Browser projector ID" value={cameraHealth.browserProjectorId} onChange={(event) => cameraHealth.setBrowserProjectorId(event.target.value)} />
            <input aria-label="Browser projector width" inputMode="numeric" value={cameraHealth.browserProjectorWidth} onChange={(event) => cameraHealth.setBrowserProjectorWidth(event.target.value)} />
            <input aria-label="Browser projector height" inputMode="numeric" value={cameraHealth.browserProjectorHeight} onChange={(event) => cameraHealth.setBrowserProjectorHeight(event.target.value)} />
            <button onClick={() => void cameraHealth.configureBrowserProjector()}>Set display profile</button>
          </div>
        ) : null}
        <p className={cameraHealth.deviceReadiness?.ready_to_open_calibrated_surface ? 'validation-pass' : 'agent-safety'}>
          {cameraHealth.deviceReadiness?.ready_to_open_calibrated_surface
            ? `Calibration path ready for ${cameraHealth.deviceReadiness.projector_id}. Open the surface and complete physical validation.`
            : `Setup remaining: ${cameraHealth.deviceReadiness?.blockers.join(' · ') || 'waiting for device readiness.'}`}
        </p>
        {cameraHealth.deviceReadiness?.next_steps.map((step) => <p className="room-localization" key={step}>Next: {step}</p>)}
        <p className="calibration-message">{cameraHealth.deviceMessage}</p>
      </article>
    </>
  );
}
