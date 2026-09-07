import { useState } from 'react';
import type { DoSession } from './types';
import type { DoSessionState } from './state';

// The session id travels as a bearer credential and lives only in this component's
// state: not in localStorage, because a projected desk in a shared workshop should
// forget who approved something when the tab closes.
function bearer(session: DoSession): HeadersInit {
  return { Authorization: `Bearer ${session.session_id}` };
}

export function useDoSession(): DoSessionState {
  const [principalId, setPrincipalId] = useState('');
  const [secret, setSecret] = useState('');
  const [session, setSession] = useState<DoSession | null>(null);
  const [message, setMessage] = useState('Sign in to approve work. An approval needs a real approver.');
  const [pending, setPending] = useState(false);

  const signIn = async () => {
    if (!principalId.trim() || !secret) return;
    setPending(true);
    try {
      const response = await fetch('/api/do/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ principal_id: principalId.trim(), secret }),
      });
      const body = await response.json() as DoSession & { detail?: string };
      if (!response.ok) {
        setSession(null);
        setMessage(body.detail ?? 'Those credentials were not accepted.');
        return;
      }
      setSession(body);
      // The secret is dropped the moment it has been exchanged for a session.
      setSecret('');
      setMessage(`Signed in as ${body.display_name} (${body.role}).`);
    } catch {
      setSession(null);
      setMessage('The desk did not answer the sign-in request.');
    } finally {
      setPending(false);
    }
  };

  const signOut = async () => {
    if (!session) return;
    setPending(true);
    try {
      await fetch('/api/do/logout', { method: 'POST', headers: bearer(session) });
      setMessage('Signed out. Handles from that session are gone.');
    } catch {
      setMessage('Sign-out could not reach the desk; the session will expire on its own.');
    } finally {
      setSession(null);
      setPending(false);
    }
  };

  const approveSop = async () => {
    if (!session) {
      setMessage('Sign in as an approver before approving an SOP.');
      return;
    }
    setPending(true);
    try {
      const response = await fetch('/api/workflow/sop/approve', { method: 'POST', headers: bearer(session) });
      const body = await response.json() as { detail?: string; title?: string };
      setMessage(response.ok
        ? `SOP approved by ${session.display_name}.`
        : body.detail ?? 'SOP approval failed.');
    } catch {
      setMessage('The desk did not answer the approval request.');
    } finally {
      setPending(false);
    }
  };

  return {
    principalId,
    setPrincipalId,
    secret,
    setSecret,
    session,
    message,
    pending,
    signIn,
    signOut,
    approveSop,
  };
}
