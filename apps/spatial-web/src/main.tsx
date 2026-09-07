import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './dashboard-base.css';
import './dashboard-panels.css';
import type { CalibrationSession, Diagnostics, InteractionStatus, World } from './dashboard/types';
import { LIVE_REFRESH_MS, STATUS_REFRESH_MS } from './dashboard/constants';
import { useCameraHealth } from './dashboard/useCameraHealth';
import { CameraStagePanel, CameraSidebarPanels } from './dashboard/CameraPanels';
import { useRoomModel } from './dashboard/useRoomModel';
import { RoomModelPanel } from './dashboard/RoomModelPanel';
import { useCalibration } from './dashboard/useCalibration';
import { CalibrationPanels } from './dashboard/CalibrationPanels';
import { useAssistant } from './dashboard/useAssistant';
import { AssistantPanels } from './dashboard/AssistantPanels';
import { useDoSession } from './dashboard/useDoSession';

function App() {
  const [world, setWorld] = useState<World | null>(null);
  const [diagnostics, setDiagnostics] = useState<Diagnostics | null>(null);

  const [objectPage, setObjectPage] = useState(0);
  const [calibration, setCalibration] = useState<CalibrationSession | null>(null);
  const [interaction, setInteraction] = useState<InteractionStatus | null>(null);
  const cameraHealth = useCameraHealth(calibration);
  const roomModel = useRoomModel(world);
  const calibrationState = useCalibration(calibration, setCalibration, world, setInteraction);
  // The session is read before the assistant hook because the six projection-agent verbs now
  // travel with it: they change the desk, and the server wants to know who asked.
  const doSession = useDoSession();
  const assistant = useAssistant(calibration, doSession.session);
  useEffect(() => { const refresh = () => { Promise.all([fetch('/api/world'), fetch('/api/diagnostics/camera')]).then(async ([worldResponse, diagnosticsResponse]) => { setWorld(await worldResponse.json()); setDiagnostics(await diagnosticsResponse.json()); }).catch(() => { setWorld(null); setDiagnostics(null); }); }; refresh(); const timer = window.setInterval(refresh, LIVE_REFRESH_MS); return () => window.clearInterval(timer); }, []);

  useEffect(() => {
    const refresh = () => fetch('/api/calibration/charuco/session')
      .then((response) => response.json())
      .then((session: CalibrationSession) => setCalibration(session))
      .catch(() => setCalibration(null));
    refresh();
    const timer = window.setInterval(refresh, STATUS_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, []);
  useEffect(() => {
    const refresh = () => fetch('/api/interaction/status')
      .then((response) => response.json())
      .then((status: InteractionStatus) => setInteraction(status))
      .catch(() => setInteraction(null));
    refresh();
    const timer = window.setInterval(refresh, STATUS_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, []);
  const currentObjects = (world?.objects ?? []).filter((object) => object.visibility !== 'lost');
  const sortedObjects = [...currentObjects].sort((a, b) => {
    const aTime = Date.parse(a.updated_at ?? a.last_seen ?? '') || 0;
    const bTime = Date.parse(b.updated_at ?? b.last_seen ?? '') || 0;
    return bTime - aTime || b.id.localeCompare(a.id);
  });
  const pageCount = Math.max(1, Math.ceil(sortedObjects.length / 10));
  const visibleObjects = sortedObjects.slice(objectPage * 10, (objectPage + 1) * 10);
  const projectionReady = calibration?.planar_calibration != null;
  const latestInteraction = interaction?.recent_events[interaction.recent_events.length - 1];
  const surfaceMessage = interaction?.surface.folder_open
    ? 'Folder opened · Spatial workspace ready.'
    : latestInteraction
      ? `${latestInteraction.type}${latestInteraction.payload.action ? ` · ${latestInteraction.payload.action}` : ''}`
      : 'Waiting for a tracked hand.';
  const validationMessage = interaction?.validation
    ? `${interaction.validation.hover_count} hovers · ${interaction.validation.click_count} clicks · ${interaction.validation.max_update_ms.toFixed(2)} ms max`
    : 'Start a validation run after opening the projector surface.';
  useEffect(() => { if (objectPage >= pageCount) setObjectPage(pageCount - 1); }, [objectPage, pageCount]);
  return (
    <main className="console">
      <header className="topbar">
        <div className="brand">
          <span className="mark">◈</span>
          <div>
            <h1>Spatial</h1>
            <p>Live perception console</p>
          </div>
        </div>
        <div className="system-state">
          <span className="status-dot" />
          {diagnostics?.connected ? 'Camera online' : 'Simulation mode'}
        </div>
      </header>

      <section className="workspace">
        <CameraStagePanel cameraHealth={cameraHealth} world={world} diagnostics={diagnostics} calibration={calibration} currentObjects={currentObjects} />
        <aside className="sidebar">
          <CameraSidebarPanels cameraHealth={cameraHealth} world={world} diagnostics={diagnostics} currentObjects={currentObjects} />
          <RoomModelPanel roomModel={roomModel} world={world} />

          <CalibrationPanels calibrationState={calibrationState} calibration={calibration} world={world} projectionReady={projectionReady} agentPending={assistant.agentPending} surfaceMessage={surfaceMessage} validationMessage={validationMessage} interaction={interaction} restoreProjectionLayout={assistant.restoreProjectionLayout} />

          <AssistantPanels assistant={assistant} currentObjects={currentObjects} visibleObjects={visibleObjects} objectPage={objectPage} setObjectPage={setObjectPage} pageCount={pageCount} doSession={doSession} />
        </aside>
      </section>

      <footer>Deterministic RGB perception · AI-independent tracking path</footer>
    </main>
  );
}
const container = document.getElementById('root')
if (container === null) {
  throw new Error('#root is missing from index.html')
}
createRoot(container).render(<React.StrictMode><App /></React.StrictMode>);
