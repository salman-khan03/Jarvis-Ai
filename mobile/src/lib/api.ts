// The JARVIS HTTP API (src/jarvis/api.py), shared with the Streamlit website's back end.
import { fetch as streamingFetch } from 'expo/fetch';
import * as SecureStore from 'expo-secure-store';
import { Platform } from 'react-native';

import { type ChatEvent, SSEParser } from './sse';
import { recordingName } from './text';

export const API_URL = (process.env.EXPO_PUBLIC_API_URL ?? 'http://localhost:8000').replace(/\/+$/, '');

const TOKEN_KEY = 'jarvis.session';

export type Session = { token: string; username: string };
export type Model = {
  key: string;
  provider: string;
  model: string;
  label: string;
  free: boolean;
  context_length: number | null;
  default: boolean;
};
export type DocumentInfo = { id: number; filename: string; pages: number; chunks: number; created_at: string };
export type Note = { id: string; text: string; created_at: string };
export type Metrics = {
  messages: number;
  conversations: number;
  est_cost_usd: number | null;
  avg_tokens_per_conversation: number | null;
  avg_cost_per_conversation_usd: number | null;
  avg_latency_ms: number | null;
  tokens: number;
  tool_calls: number;
  blocked: number;
};

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

// --- session storage --------------------------------------------------------------------
// Devices: the OS keychain/keystore. Web: sessionStorage, so a refresh keeps you signed in but
// closing the tab signs you out (a long-lived token in localStorage is easier to steal via XSS).

function webStorage(): Storage | null {
  try {
    return typeof window !== 'undefined' ? window.sessionStorage : null;
  } catch {
    return null; // storage disabled (private mode, blocked cookies)
  }
}

export async function loadSession(): Promise<Session | null> {
  const raw = Platform.OS === 'web' ? (webStorage()?.getItem(TOKEN_KEY) ?? null) : await SecureStore.getItemAsync(TOKEN_KEY);
  if (!raw) return null;
  try {
    return JSON.parse(raw) as Session;
  } catch {
    return null;
  }
}

export async function saveSession(session: Session | null): Promise<void> {
  const raw = session ? JSON.stringify(session) : null;
  if (Platform.OS === 'web') {
    const storage = webStorage();
    if (raw) storage?.setItem(TOKEN_KEY, raw);
    else storage?.removeItem(TOKEN_KEY);
  } else if (raw) {
    await SecureStore.setItemAsync(TOKEN_KEY, raw);
  } else {
    await SecureStore.deleteItemAsync(TOKEN_KEY);
  }
}

// --- requests -----------------------------------------------------------------------------

async function errorMessage(response: { status: number; text(): Promise<string> }): Promise<string> {
  try {
    const body = JSON.parse(await response.text()) as { detail?: unknown };
    if (typeof body.detail === 'string') return body.detail;
    if (Array.isArray(body.detail) && body.detail.length > 0) {
      const first = body.detail[0] as { msg?: string };
      return first.msg ?? 'Invalid request.';
    }
  } catch {
    // fall through to the generic message
  }
  return `Request failed (${response.status}).`;
}

async function request<T>(
  path: string,
  options: { method?: string; token?: string; json?: unknown; form?: FormData } = {},
): Promise<T> {
  const headers: Record<string, string> = { Accept: 'application/json' };
  if (options.token) headers.Authorization = `Bearer ${options.token}`;
  if (options.json !== undefined) headers['Content-Type'] = 'application/json';
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      method: options.method ?? 'GET',
      headers,
      body: options.form ?? (options.json !== undefined ? JSON.stringify(options.json) : undefined),
    });
  } catch {
    throw new ApiError(0, `Can't reach JARVIS at ${API_URL}. Check the server and your network.`);
  }
  if (!response.ok) throw new ApiError(response.status, await errorMessage(response));
  return (await response.json()) as T;
}

/** A picked or recorded file: a file:// URI on devices, a blob:/data: URL on the web. */
type DeviceFile = { uri: string; name: string; type: string };

async function fileForm(file: DeviceFile): Promise<FormData> {
  const form = new FormData();
  if (Platform.OS === 'web') {
    // The browser's FormData needs the bytes, not a URL: read the blob/data URL back.
    const blob = await (await fetch(file.uri)).blob();
    form.append('file', blob, file.name);
  } else {
    // React Native's FormData takes { uri, name, type } for files; the DOM typings do not know it.
    form.append('file', file as unknown as Blob);
  }
  return form;
}

async function transcribeForm(uri: string): Promise<FormData> {
  if (Platform.OS !== 'web') return fileForm({ uri, name: 'speech.m4a', type: 'audio/m4a' });
  const blob = await (await fetch(uri)).blob();
  const form = new FormData();
  form.append('file', blob, recordingName(blob.type));
  return form;
}

export const api = {
  signup: (username: string, password: string) =>
    request<Session>('/auth/signup', { method: 'POST', json: { username, password } }),
  login: (username: string, password: string) =>
    request<Session>('/auth/login', { method: 'POST', json: { username, password } }),
  me: (token: string) => request<{ id: number; username: string; model: string }>('/me', { token }),
  models: (token: string) => request<Model[]>('/models', { token }),
  documents: (token: string) => request<DocumentInfo[]>('/documents', { token }),
  uploadDocument: async (token: string, file: DeviceFile) =>
    request<{ document_id: number; filename: string; pages: number; chunks: number }>('/documents', {
      method: 'POST',
      token,
      form: await fileForm(file),
    }),
  deleteDocument: (token: string, id: number) =>
    request<{ deleted: boolean }>(`/documents/${id}`, { method: 'DELETE', token }),
  notes: (token: string) => request<Note[]>('/notes', { token }),
  deleteNote: (token: string, id: string) =>
    request<{ deleted: boolean }>(`/notes/${encodeURIComponent(id)}`, { method: 'DELETE', token }),
  metrics: (token: string) => request<Metrics>('/metrics', { token }),
  transcribe: async (token: string, uri: string) =>
    request<{ text: string }>('/voice/transcribe', { method: 'POST', token, form: await transcribeForm(uri) }),
  clearChat: (token: string, conversationId: string) =>
    request<{ cleared: boolean }>(`/chat/${conversationId}`, { method: 'DELETE', token }),
};

/** Send one message and call `onEvent` for each streamed event until the turn ends. */
export async function streamChat(
  token: string,
  body: { message: string; conversation_id: string; model?: string },
  onEvent: (event: ChatEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  let response;
  try {
    response = await streamingFetch(`${API_URL}/chat`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${token}`, 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if (signal?.aborted) return;
    throw new ApiError(0, `Can't reach JARVIS at ${API_URL}. Check the server and your network.`);
  }
  if (!response.ok) throw new ApiError(response.status, await errorMessage(response));
  if (!response.body) throw new ApiError(0, 'The server sent an empty response.');

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  const parser = new SSEParser();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    for (const event of parser.push(value)) onEvent(event);
  }
}
