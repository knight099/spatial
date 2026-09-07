import React from 'react';
import type { CalibrationSession, InteractionStatus, World } from './types';
import type { CalibrationState } from './state';

type CalibrationPanelsProps = {
  calibrationState: CalibrationState;
  calibration: CalibrationSession | null;
  world: World | null;
  projectionReady: boolean;
  agentPending: boolean;
  surfaceMessage: string;
  validationMessage: string;
  interaction: InteractionStatus | null;
  restoreProjectionLayout: () => Promise<void>;
};

export function CalibrationPanels({ calibrationState, calibration, world, projectionReady, agentPending, surfaceMessage, validationMessage, interaction, restoreProjectionLayout }: CalibrationPanelsProps) {
  return (
    <>
      <article className="calibration-panel">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">Phase 2</p>
            <h2>Camera Calibration</h2>
          </div>
          <span className="item-count">{calibration?.observation_count ?? 0}/{calibration?.minimum_observations ?? 3}</span>
        </div>
        <p className="calibration-copy">Print or show the board on another screen, then capture it from different angles.</p>
        <div className="calibration-actions">
          <a className="board-link" href="/api/calibration/charuco/board" target="_blank" rel="noreferrer">Phone board</a>
          <a className="board-link" href="/api/calibration/charuco/board.svg" target="_blank" rel="noreferrer">Print-ready board</a>
          <button onClick={() => calibrationState.runCalibrationAction('/api/calibration/charuco/session', 'Session started. Capture a clear board view.')}>{calibration?.active ? 'Restart session' : 'Start session'}</button>
          <button disabled={!calibration?.active} onClick={() => calibrationState.runCalibrationAction('/api/calibration/charuco/session/capture', 'Board view captured. Move the board, then capture again.')}>Capture view</button>
          <button disabled={(calibration?.observation_count ?? 0) < (calibration?.minimum_observations ?? 3)} onClick={() => calibrationState.runCalibrationAction('/api/calibration/charuco/session/finalize', 'Estimating camera intrinsics...')}>Save intrinsics</button>
        </div>
        <p className="calibration-message">{calibrationState.calibrationMessage}</p>
      </article>

      <article className="calibration-panel">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">Phase 5</p>
            <h2>Multi-Camera Pose</h2>
          </div>
          <span className="item-count">{Object.keys(calibrationState.extrinsics?.extrinsics ?? {}).length}/{world?.sensors.length ?? 0}</span>
        </div>
        <p className="calibration-copy">Keep the printed ChArUco board fixed in the shared world position. Select each camera after its intrinsics are saved, then capture its board pose.</p>
        <div className="extrinsics-actions">
          <select aria-label="Camera for extrinsic calibration" value={calibrationState.extrinsicCameraId} onChange={(event) => calibrationState.setExtrinsicCameraId(event.target.value)}>
            <option value="">Primary camera</option>
            {(world?.sensors ?? []).map((sensorId) => <option key={sensorId} value={sensorId}>{sensorId}</option>)}
          </select>
          <button onClick={() => void calibrationState.captureExtrinsics()}>Capture board pose</button>
        </div>
        <p className="calibration-message">{calibrationState.extrinsicMessage}</p>
        {Object.entries(calibrationState.extrinsics?.extrinsics ?? {}).map(([cameraId, pose]) => (
          <p className="extrinsic-row" key={cameraId}>{cameraId} · {pose.world_frame} · {pose.reprojection_error_px.toFixed(2)} px</p>
        ))}
      </article>

      <article className="planar-panel">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">Projector mapping</p>
            <h2>Planar Calibration</h2>
          </div>
          <span className="item-count">{calibration?.planar_calibration ? 'Saved' : 'Deferred'}</span>
        </div>
        <p className="calibration-copy">Open the target on the projector, record matching camera pixels, desk metres, and labeled projector pixels, then paste four or more rows below.</p>
        <a className="board-link" href="/api/calibration/projector/target.svg" target="_blank" rel="noreferrer">Open projector target</a>
        <textarea aria-label="Planar calibration correspondences" value={calibrationState.planarPayload} onChange={(event) => calibrationState.setPlanarPayload(event.target.value)} spellCheck="false" />
        <button className="planar-save" onClick={calibrationState.savePlanarCalibration}>Save planar mapping</button>
        <p className="calibration-message">{calibrationState.planarMessage}</p>
      </article>

      <article className="projection-panel">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">Phase 3</p>
            <h2>Interactive Surface</h2>
          </div>
          <span className="item-count">{projectionReady ? 'Ready' : 'Needs mapping'}</span>
        </div>
        <p className="calibration-copy">Open this calibrated surface on the projector. Move an index finger over the folder and pinch to emit local hover and click events.</p>
        {projectionReady
          ? <a className="board-link" href="/surface.html" target="_blank" rel="noreferrer">Open projector surface</a>
          : <p className="calibration-message">Save a planar mapping to enable the surface.</p>}
        <button disabled={agentPending || !projectionReady} onClick={() => void restoreProjectionLayout()}>Restore saved agent layout</button>
        {projectionReady ? <p className="calibration-message">{surfaceMessage}</p> : null}
        <div className="validation-actions">
          <button disabled={!projectionReady || interaction?.validation.active} onClick={() => calibrationState.runValidationAction('/api/interaction/validation/start')}>Start live validation</button>
          <button disabled={!interaction?.validation.active} onClick={() => calibrationState.runValidationAction('/api/interaction/validation/stop')}>Stop validation</button>
        </div>
        <p className="calibration-message">{validationMessage}</p>
        {interaction?.validation.software_signal_passed ? <p className="validation-pass">Local interaction signal passed.</p> : null}
      </article>
    </>
  );
}
