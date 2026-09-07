import { useEffect, useState } from 'react';
import type { AIResponse, AuditRecord, CalibrationSession, DoSession, SceneAgentStatus, SceneUnderstanding, VisionScan, VoiceRecognitionConstructor, WorkflowStatus } from './types';
import type { AssistantState } from './state';
import { ROOM_REFRESH_MS, STATUS_REFRESH_MS } from './constants';

// What the desk says when nobody is signed in. The six projection-agent verbs now need a
// session — they put light on the bench and append a record, and the server audits who asked —
// so the hook refuses before it fetches rather than letting the desk answer 401 and reporting
// that as a failure the operator cannot act on.
export const AGENT_SIGN_IN = 'Sign in on the Do panel before asking the projection agent to change the desk.';

// Buttons are deliberately *not* disabled when there is no session: an operator who has not
// signed in still needs to find out that is why, and a silently dead button does not tell them.
function agentHeaders(session: DoSession | null, body: boolean): HeadersInit {
  if (!session) throw new Error(AGENT_SIGN_IN);
  const authorized: Record<string, string> = { Authorization: `Bearer ${session.session_id}` };
  if (body) authorized['Content-Type'] = 'application/json';
  return authorized;
}

export function useAssistant(calibration: CalibrationSession | null, doSession: DoSession | null): AssistantState {
  const [aiQuery, setAiQuery] = useState('');
  const [aiResponse, setAiResponse] = useState<AIResponse | null>(null);
  const [aiPending, setAiPending] = useState(false);
  const [visionResult, setVisionResult] = useState<VisionScan | null>(null);
  const [visionPending, setVisionPending] = useState(false);
  const [sceneGoal, setSceneGoal] = useState('');
  const [sceneResult, setSceneResult] = useState<SceneUnderstanding | null>(null);
  const [scenePending, setScenePending] = useState(false);
  const [agentInstruction, setAgentInstruction] = useState('');
  const [applicationRequest, setApplicationRequest] = useState('');
  const [agentStatus, setAgentStatus] = useState<SceneAgentStatus | null>(null);
  const [agentPending, setAgentPending] = useState(false);
  const [voiceListening, setVoiceListening] = useState(false);
  const [workflowTitle, setWorkflowTitle] = useState('');
  const [workflowSop, setWorkflowSop] = useState('');
  const [workflowStatus, setWorkflowStatus] = useState<WorkflowStatus | null>(null);
  const [workflowPending, setWorkflowPending] = useState(false);
  const [workflowMessage, setWorkflowMessage] = useState('Paste an approved SOP before projecting guidance.');
  const [workflowEvidence, setWorkflowEvidence] = useState('');
  const [auditRecords, setAuditRecords] = useState<AuditRecord[]>([]);
  useEffect(() => {
    const refresh = () => fetch('/api/records/audit').then((response) => response.json()).then((records: AuditRecord[]) => setAuditRecords(records)).catch(() => setAuditRecords([]));
    refresh();
    const timer = window.setInterval(refresh, ROOM_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, []);
  useEffect(() => {
    const refresh = () => fetch('/api/workflow')
      .then((response) => response.json())
      .then((status: WorkflowStatus) => setWorkflowStatus(status))
      .catch(() => setWorkflowStatus(null));
    refresh();
    const timer = window.setInterval(refresh, STATUS_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, []);
  useEffect(() => {
    const refresh = () => fetch('/api/agent')
      .then((response) => response.json())
      .then((status: SceneAgentStatus) => setAgentStatus(status))
      .catch(() => setAgentStatus(null));
    refresh();
    const timer = window.setInterval(refresh, STATUS_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, []);
  const askAssistant = async () => {
    const query = aiQuery.trim();
    if (!query) return;
    setAiPending(true);
    try {
      const response = await fetch('/api/ai/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query }),
      });
      const result = await response.json() as AIResponse | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Assistant request failed');
      setAiResponse(result as AIResponse);
    } catch (error) {
      setAiResponse({ answer: error instanceof Error ? error.message : 'Assistant request failed', tool_calls: [] });
    } finally {
      setAiPending(false);
    }
  };
  const scanVision = async (ocr: boolean) => {
    setVisionPending(true);
    try {
      const response = await fetch('/api/vision/scan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ocr }),
      });
      const result = await response.json() as VisionScan | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Vision request failed');
      setVisionResult(result as VisionScan);
    } catch (error) {
      setVisionResult({ qr_codes: [], text: error instanceof Error ? error.message : 'Vision request failed', ocr_provider: null });
    } finally {
      setVisionPending(false);
    }
  };
  const understandScene = async (useGemini: boolean) => {
    setScenePending(true);
    try {
      const response = await fetch('/api/scene/understand', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ goal: sceneGoal || null, use_gemini: useGemini }),
      });
      const result = await response.json() as SceneUnderstanding | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Scene request failed');
      setSceneResult(result as SceneUnderstanding);
    } catch (error) {
      setSceneResult({ summary: error instanceof Error ? error.message : 'Scene request failed', goal: null, source: 'error', recommendations: [] });
    } finally {
      setScenePending(false);
    }
  };
  const saveSceneGoal = async () => {
    const goal = sceneGoal.trim();
    if (!goal) return;
    const response = await fetch('/api/scene/intent', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ goal }),
    });
    if (response.ok) setSceneGoal((await response.json() as { goal: string }).goal);
  };
  const observeAgent = async (useGemini: boolean) => {
    setAgentPending(true);
    try {
      const response = await fetch('/api/agent/observe', {
        method: 'POST',
        headers: agentHeaders(doSession, true),
        body: JSON.stringify({ goal: sceneGoal || null, use_gemini: useGemini }),
      });
      const result = await response.json() as SceneAgentStatus | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Agent observation failed');
      setAgentStatus(result as SceneAgentStatus);
    } catch (error) {
      setAgentStatus(null);
      setSceneResult({ summary: error instanceof Error ? error.message : 'Agent observation failed', goal: null, source: 'error', recommendations: [] });
    } finally {
      setAgentPending(false);
    }
  };
  const createAgentPlan = async (useGemini: boolean, voiceInstruction?: string) => {
    const instruction = (voiceInstruction ?? agentInstruction).trim();
    if (!instruction) return;
    setAgentPending(true);
    try {
      const response = await fetch('/api/agent/plan', {
        method: 'POST',
        headers: agentHeaders(doSession, true),
        body: JSON.stringify({ instruction, use_gemini: useGemini }),
      });
      const result = await response.json() as SceneAgentStatus | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Agent planning failed');
      setAgentStatus(result as SceneAgentStatus);
    } catch (error) {
      setSceneResult({ summary: error instanceof Error ? error.message : 'Agent planning failed', goal: null, source: 'error', recommendations: [] });
    } finally {
      setAgentPending(false);
    }
  };
  const startVoiceAgentPlan = () => {
    const voiceWindow = window as typeof window & {
      SpeechRecognition?: VoiceRecognitionConstructor;
      webkitSpeechRecognition?: VoiceRecognitionConstructor;
    };
    const Recognition = voiceWindow.SpeechRecognition ?? voiceWindow.webkitSpeechRecognition;
    if (!Recognition) {
      setSceneResult({
        summary: 'Voice commands require a browser with Web Speech API support.',
        goal: null,
        source: 'voice-unavailable',
        recommendations: [],
      });
      return;
    }
    const recognition = new Recognition();
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.lang = navigator.language || 'en-US';
    recognition.onerror = (event) => {
      setVoiceListening(false);
      setSceneResult({
        summary: `Voice command failed: ${event.error}`,
        goal: null,
        source: 'voice-error',
        recommendations: [],
      });
    };
    recognition.onresult = (event) => {
      const transcript = event.results[0]?.[0]?.transcript.trim() ?? '';
      setVoiceListening(false);
      if (!transcript) return;
      setAgentInstruction(transcript);
      void createAgentPlan(true, transcript);
    };
    recognition.onend = () => setVoiceListening(false);
    setVoiceListening(true);
    recognition.start();
  };
  const createAgentApplication = async (useGemini: boolean) => {
    const request = applicationRequest.trim();
    if (!request) return;
    setAgentPending(true);
    try {
      const response = await fetch('/api/agent/application', {
        method: 'POST',
        headers: agentHeaders(doSession, true),
        body: JSON.stringify({ request, use_gemini: useGemini }),
      });
      const result = await response.json() as SceneAgentStatus | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Application planning failed');
      setAgentStatus(result as SceneAgentStatus);
    } catch (error) {
      setSceneResult({ summary: error instanceof Error ? error.message : 'Application planning failed', goal: null, source: 'error', recommendations: [] });
    } finally {
      setAgentPending(false);
    }
  };
  const approveAgentPlan = async () => {
    setAgentPending(true);
    try {
      const response = await fetch('/api/agent/approve', { method: 'POST', headers: agentHeaders(doSession, false) });
      const result = await response.json() as SceneAgentStatus | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Projection approval failed');
      setAgentStatus(result as SceneAgentStatus);
    } catch (error) {
      setSceneResult({ summary: error instanceof Error ? error.message : 'Projection approval failed', goal: null, source: 'error', recommendations: [] });
    } finally {
      setAgentPending(false);
    }
  };
  const clearAgentPlan = async () => {
    setAgentPending(true);
    try {
      const response = await fetch('/api/agent', { method: 'DELETE', headers: agentHeaders(doSession, false) });
      const result = await response.json() as SceneAgentStatus | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Agent reset failed');
      setAgentStatus(result as SceneAgentStatus);
      setAgentInstruction('');
      setApplicationRequest('');
    } catch (error) {
      setSceneResult({ summary: error instanceof Error ? error.message : 'Agent reset failed', goal: null, source: 'error', recommendations: [] });
    } finally {
      setAgentPending(false);
    }
  };
  const loadWorkflowSop = async () => {
    const title = workflowTitle.trim();
    const sop = workflowSop.trim();
    if (!title || !sop) return;
    setWorkflowPending(true);
    try {
      const response = await fetch('/api/workflow/sop', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title, sop }),
      });
      const result = await response.json() as WorkflowStatus | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'SOP load failed');
      const status = result as WorkflowStatus;
      setWorkflowStatus(status);
      setWorkflowMessage(`${status.steps.length} approved steps ready for projection.`);
    } catch (error) {
      setWorkflowMessage(error instanceof Error ? error.message : 'SOP load failed');
    } finally {
      setWorkflowPending(false);
    }
  };
  const restoreWorkflowSop = async () => {
    const title = workflowTitle.trim();
    if (!title) return;
    setWorkflowPending(true);
    try {
      const response = await fetch(`/api/workflow/sop/${encodeURIComponent(title)}/restore`, { method: 'POST' });
      const result = await response.json() as WorkflowStatus | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'SOP restore failed');
      const status = result as WorkflowStatus;
      setWorkflowStatus(status);
      setWorkflowSop(status.steps.map((step) => `${step.index}. ${step.instruction}`).join('\n'));
      setWorkflowMessage(`Restored ${status.steps.length} SOP steps.`);
    } catch (error) {
      setWorkflowMessage(error instanceof Error ? error.message : 'SOP restore failed');
    } finally {
      setWorkflowPending(false);
    }
  };
  const restoreProjectionLayout = async () => {
    const calibrationId = calibration?.planar_calibration?.id;
    if (!calibrationId) return;
    setAgentPending(true);
    try {
      const response = await fetch(`/api/agent/layout/${encodeURIComponent(calibrationId)}/restore`, { method: 'POST', headers: agentHeaders(doSession, false) });
      const result = await response.json() as SceneAgentStatus | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Layout restore failed');
      setAgentStatus(result as SceneAgentStatus);
    } catch (error) {
      setSceneResult({ summary: error instanceof Error ? error.message : 'Layout restore failed', goal: null, source: 'error', recommendations: [] });
    } finally {
      setAgentPending(false);
    }
  };
  const workflowAction = async (path: string) => {
    setWorkflowPending(true);
    try {
      const response = await fetch(path, { method: path === '/api/workflow' ? 'DELETE' : 'POST' });
      const result = await response.json() as WorkflowStatus | { detail: string };
      if (!response.ok) throw new Error('detail' in result ? result.detail : 'Workflow request failed');
      const status = result as WorkflowStatus;
      setWorkflowStatus(status);
      setWorkflowMessage(status.current_step ? `Step ${status.current_step.index}: ${status.current_step.instruction}` : status.stage === 'completed' ? 'Workflow completed.' : 'Workflow cleared.');
    } catch (error) {
      setWorkflowMessage(error instanceof Error ? error.message : 'Workflow request failed');
    } finally {
      setWorkflowPending(false);
    }
  };
  return {
    aiQuery,
    setAiQuery,
    aiResponse,
    aiPending,
    visionResult,
    visionPending,
    sceneGoal,
    setSceneGoal,
    sceneResult,
    scenePending,
    agentInstruction,
    setAgentInstruction,
    applicationRequest,
    setApplicationRequest,
    agentStatus,
    agentPending,
    voiceListening,
    workflowTitle,
    setWorkflowTitle,
    workflowSop,
    setWorkflowSop,
    workflowStatus,
    workflowPending,
    workflowMessage,
    setWorkflowMessage,
    workflowEvidence,
    setWorkflowEvidence,
    auditRecords,
    askAssistant,
    scanVision,
    understandScene,
    saveSceneGoal,
    observeAgent,
    createAgentPlan,
    startVoiceAgentPlan,
    createAgentApplication,
    approveAgentPlan,
    clearAgentPlan,
    loadWorkflowSop,
    restoreWorkflowSop,
    restoreProjectionLayout,
    workflowAction,
  };
}
