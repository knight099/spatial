import React from 'react';
import type { Dispatch, SetStateAction } from 'react';
import type { WorldObject } from './types';
import type { AssistantState, DoSessionState } from './state';

type AssistantPanelsProps = {
  assistant: AssistantState;
  // `WorldObject[]`, matching CameraPanels: one spelling of the same type across the
  // dashboard rather than two.
  currentObjects: WorldObject[];
  visibleObjects: WorldObject[];
  objectPage: number;
  // The real setter type, not a narrowing of it: `setObjectPage` is a useState setter and
  // the updater form `setObjectPage((page) => page + 1)` must stay available to callers.
  setObjectPage: Dispatch<SetStateAction<number>>;
  pageCount: number;
  // The signed-in gateway session. Approval is the one dashboard action that needs a
  // real identity, so the control that grants it lives beside the button that uses it.
  doSession: DoSessionState;
};

export function AssistantPanels({ assistant, currentObjects, visibleObjects, objectPage, setObjectPage, pageCount, doSession }: AssistantPanelsProps) {
  return (
    <>
      <article className="assistant-panel">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">Phase 4</p>
            <h2>Spatial Assistant</h2>
          </div>
          <span className="item-count">Local</span>
        </div>
        <p className="calibration-copy">Queries only semantic world state. Try “list objects”, “find cup”, or “measure cup”.</p>
        <div className="assistant-actions">
          <input aria-label="Spatial assistant query" value={assistant.aiQuery} onChange={(event) => assistant.setAiQuery(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter') void assistant.askAssistant(); }} placeholder="Find an object" />
          <button disabled={assistant.aiPending || !assistant.aiQuery.trim()} onClick={() => void assistant.askAssistant()}>{assistant.aiPending ? 'Checking…' : 'Ask'}</button>
        </div>
        <p className="assistant-response">{assistant.aiResponse?.answer ?? 'No query yet.'}</p>
      </article>

      <article className="vision-panel">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">Phase 4</p>
            <h2>QR + OCR</h2>
          </div>
          <span className="item-count">On demand</span>
        </div>
        <p className="calibration-copy">QR stays local. Gemini OCR is opt-in and uses the configured authentication mode.</p>
        <div className="vision-actions">
          <button disabled={assistant.visionPending} onClick={() => void assistant.scanVision(false)}>Scan QR</button>
          <button disabled={assistant.visionPending} onClick={() => void assistant.scanVision(true)}>Scan QR + OCR</button>
        </div>
        <p className="assistant-response">{assistant.visionResult ? `${assistant.visionResult.qr_codes.length ? assistant.visionResult.qr_codes.join(' · ') : 'No QR code found.'}${assistant.visionResult.text ? ` ${assistant.visionResult.text}` : ''}` : 'No scan yet.'}</p>
      </article>

      <article className="scene-panel">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">Phase 4</p>
            <h2>Scene Goal</h2>
          </div>
          <span className="item-count">{assistant.sceneResult?.source ?? 'Local'}</span>
        </div>
        <p className="calibration-copy">Define what you want to do, then understand the semantic scene locally or with Gemini Vision.</p>
        <div className="scene-actions">
          <input aria-label="Scene goal" value={assistant.sceneGoal} onChange={(event) => assistant.setSceneGoal(event.target.value)} placeholder="What do you want to do?" />
          <button disabled={!assistant.sceneGoal.trim()} onClick={() => void assistant.saveSceneGoal()}>Set goal</button>
        </div>
        <div className="vision-actions">
          <button disabled={assistant.scenePending} onClick={() => void assistant.understandScene(false)}>Understand locally</button>
          <button disabled={assistant.scenePending} onClick={() => void assistant.understandScene(true)}>Understand with Gemini</button>
        </div>
        <p className="assistant-response">{assistant.sceneResult?.summary ?? 'No scene analysis yet.'}</p>
      </article>

      <article className="agent-panel">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">Phase 4</p>
            <h2>Projection Agent</h2>
          </div>
          <span className="item-count">{assistant.agentStatus?.stage ?? 'Idle'}</span>
        </div>
        <p className="calibration-copy">1. Analyze the camera scene. 2. Tell the agent what you want. 3. Approve, then pinch and drag an agent card on the projected surface.</p>
        <div className="vision-actions">
          <button disabled={assistant.agentPending} onClick={() => void assistant.observeAgent(false)}>Analyze scene</button>
          <button disabled={assistant.agentPending} onClick={() => void assistant.observeAgent(true)}>Analyze with Gemini</button>
        </div>
        <p className="assistant-response">{assistant.agentStatus?.question ?? assistant.agentStatus?.observation?.summary ?? 'Analyze the scene to begin.'}</p>
        <div className="agent-actions">
          <input aria-label="Projection agent request" value={assistant.agentInstruction} onChange={(event) => assistant.setAgentInstruction(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter') void assistant.createAgentPlan(false); }} placeholder="Example: highlight the cup" />
          <button disabled={assistant.agentPending || !assistant.agentInstruction.trim() || assistant.agentStatus?.stage !== 'awaiting_goal'} onClick={() => void assistant.createAgentPlan(false)}>Plan</button>
          <button disabled={assistant.agentPending || !assistant.agentInstruction.trim() || assistant.agentStatus?.stage !== 'awaiting_goal'} onClick={() => void assistant.createAgentPlan(true)}>Plan with Gemini</button>
          <button disabled={assistant.voiceListening || assistant.agentPending || assistant.agentStatus?.stage !== 'awaiting_goal'} onClick={assistant.startVoiceAgentPlan}>{assistant.voiceListening ? 'Listening…' : 'Voice command'}</button>
        </div>
        <div className="agent-app-actions">
          <input aria-label="Generated application request" value={assistant.applicationRequest} onChange={(event) => assistant.setApplicationRequest(event.target.value)} placeholder="Create a checklist, guide, or workspace" />
          <button disabled={assistant.agentPending || !assistant.applicationRequest.trim() || assistant.agentStatus?.stage !== 'awaiting_goal'} onClick={() => void assistant.createAgentApplication(false)}>Create app</button>
          <button disabled={assistant.agentPending || !assistant.applicationRequest.trim() || assistant.agentStatus?.stage !== 'awaiting_goal'} onClick={() => void assistant.createAgentApplication(true)}>Create with Gemini</button>
        </div>
        <p className="assistant-response">{assistant.agentStatus?.plan ? `${assistant.agentStatus.plan.explanation} ${assistant.agentStatus.plan.actions.map((action) => action.label).join(' · ')}` : 'No projection plan yet.'}</p>
        <div className="vision-actions">
          <button disabled={assistant.agentPending || assistant.agentStatus?.stage !== 'pending_approval'} onClick={() => void assistant.approveAgentPlan()}>Approve projection</button>
          <button disabled={assistant.agentPending || !assistant.agentStatus || assistant.agentStatus.stage === 'idle'} onClick={() => void assistant.clearAgentPlan()}>Clear agent</button>
        </div>
        {assistant.agentStatus?.plan ? <p className="agent-safety">{assistant.agentStatus.plan.safety_note}</p> : null}
        {assistant.agentStatus?.last_interaction ? <p className="agent-safety">Latest: {assistant.agentStatus.last_interaction}</p> : null}
      </article>

      <article className="workflow-panel">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">Guided work</p>
            <h2>SOP Workflow</h2>
          </div>
          <span className="item-count">{assistant.workflowStatus?.stage ?? 'Needs SOP'}</span>
        </div>
        <p className="calibration-copy">For assembly or other high-consequence work, paste an approved SOP. The agent does not invent procedural instructions.</p>
        <div className="workflow-title-row">
          <input aria-label="SOP workflow title" value={assistant.workflowTitle} onChange={(event) => assistant.setWorkflowTitle(event.target.value)} placeholder="Workflow name" />
          <button disabled={assistant.workflowPending || !assistant.workflowTitle.trim() || !assistant.workflowSop.trim()} onClick={() => void assistant.loadWorkflowSop()}>Load SOP</button>
        </div>
        <button disabled={assistant.workflowPending || !assistant.workflowTitle.trim()} onClick={() => void assistant.restoreWorkflowSop()}>Restore saved SOP</button>
        <textarea aria-label="Approved standard operating procedure" value={assistant.workflowSop} onChange={(event) => assistant.setWorkflowSop(event.target.value)} placeholder={'1. Pick the approved part\n2. Place it in the marked fixture\n3. Confirm alignment'} />
        <div className="workflow-title-row">
          <input aria-label="Approver id" value={doSession.principalId} onChange={(event) => doSession.setPrincipalId(event.target.value)} placeholder="Approver id" />
          <input aria-label="Approver secret" type="password" value={doSession.secret} onChange={(event) => doSession.setSecret(event.target.value)} placeholder="Secret" />
          {doSession.session === null
            ? <button disabled={doSession.pending || !doSession.principalId.trim() || !doSession.secret} onClick={() => void doSession.signIn()}>Sign in</button>
            : <button disabled={doSession.pending} onClick={() => void doSession.signOut()}>Sign out {doSession.session.display_name}</button>}
        </div>
        <p className="calibration-copy" data-testid="do-session-message">{doSession.message}</p>
        <div className="vision-actions">
          <button disabled={doSession.pending || doSession.session === null || assistant.workflowPending || assistant.workflowStatus?.stage !== 'ready'} onClick={() => void doSession.approveSop()}>Approve SOP</button>
          <button disabled={assistant.workflowPending || assistant.workflowStatus?.stage !== 'ready'} onClick={() => void assistant.workflowAction('/api/workflow/start')}>Start projection</button>
        </div>
        <div className="vision-actions">
          <button disabled={assistant.workflowPending || assistant.workflowStatus?.stage !== 'active'} onClick={() => void assistant.workflowAction('/api/workflow/advance')}>Confirm next</button>
        </div>
        <div className="vision-actions">
          <button disabled={assistant.workflowPending || assistant.workflowStatus?.stage !== 'active'} onClick={() => void assistant.workflowAction('/api/workflow/pause')}>Pause</button>
          <button disabled={assistant.workflowPending || assistant.workflowStatus?.stage !== 'paused'} onClick={() => void assistant.workflowAction('/api/workflow/resume')}>Resume</button>
        </div>
        <div className="vision-actions">
          <button disabled={assistant.workflowPending || !['active', 'paused'].includes(assistant.workflowStatus?.stage ?? '')} onClick={() => void assistant.workflowAction('/api/workflow/rollback')}>Rollback step</button>
          <button disabled={assistant.workflowPending || assistant.workflowStatus?.stage === 'needs_sop'} onClick={() => void assistant.workflowAction('/api/workflow')}>Clear workflow</button>
        </div>
        <div className="workflow-title-row">
          <input aria-label="Workflow evidence note" value={assistant.workflowEvidence} onChange={(event) => assistant.setWorkflowEvidence(event.target.value)} placeholder="Evidence note or checkpoint" />
          <button disabled={assistant.workflowPending || !['active', 'paused'].includes(assistant.workflowStatus?.stage ?? '')} onClick={() => void fetch('/api/workflow/evidence', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ note: assistant.workflowEvidence }) }).then((response) => { if (!response.ok) throw new Error('Evidence capture failed'); assistant.setWorkflowMessage('Evidence saved.'); })}>Save evidence</button>
        </div>
        <p className="assistant-response">{assistant.workflowStatus?.current_step ? `Step ${assistant.workflowStatus.current_step.index}/${assistant.workflowStatus.steps.length}: ${assistant.workflowStatus.current_step.instruction}` : assistant.workflowMessage}</p>
        {assistant.workflowStatus?.expected_visible_objects.length ? <p className="agent-safety">Visible parts: {assistant.workflowStatus.expected_visible_objects.join(' · ')}</p> : null}
        <p className="agent-safety">{assistant.workflowStatus?.safety_note}</p>
        <p className="agent-safety">Audit events: {assistant.auditRecords.slice(0, 3).map((record) => record.record_id).join(' · ') || 'None yet.'}</p>
      </article>

      <article className="objects-panel">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">World state</p>
            <h2>Tracked Objects</h2>
          </div>
          <span className="item-count">{currentObjects.length}</span>
        </div>
        <div className="object-list">
          {visibleObjects.length ? visibleObjects.map((object) => (
            <div className="object-row" key={object.id}>
              <span className="object-label">{object.label}</span>
              <span className="object-id">{object.id}</span>
              <span className="object-confidence">{Math.round(object.confidence * 100)}%</span>
            </div>
          )) : <p className="empty-state">No active objects detected.</p>}
        </div>
        <nav aria-label="Tracked object pages">
          <button disabled={objectPage === 0} onClick={() => setObjectPage(objectPage - 1)}>Previous</button>
          <span>Page {objectPage + 1} / {pageCount}</span>
          <button disabled={objectPage >= pageCount - 1} onClick={() => setObjectPage(objectPage + 1)}>Next</button>
        </nav>
      </article>
    </>
  );
}
