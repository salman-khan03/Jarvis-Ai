import { createContext, type ReactNode, useCallback, useContext, useEffect, useMemo, useState } from 'react';

import { ApiError, api, loadSession, saveSession, type Session } from './api';

type AuthState = {
  session: Session | null;
  ready: boolean;
  signIn: (mode: 'login' | 'signup', username: string, password: string) => Promise<void>;
  signOut: () => Promise<void>;
  /** Signs out when the server says the session expired; returns the error otherwise. */
  handle: (error: unknown) => string;
};

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    let active = true;
    (async () => {
      const stored = await loadSession();
      if (stored) {
        try {
          await api.me(stored.token); // drop tokens the server no longer accepts
          if (active) setSession(stored);
        } catch (error) {
          if (error instanceof ApiError && error.status === 401) await saveSession(null);
          else if (active) setSession(stored); // offline: keep the session, retry later
        }
      }
      if (active) setReady(true);
    })();
    return () => {
      active = false;
    };
  }, []);

  const signIn = useCallback(async (mode: 'login' | 'signup', username: string, password: string) => {
    const result = mode === 'login' ? await api.login(username, password) : await api.signup(username, password);
    const next = { token: result.token, username: result.username };
    await saveSession(next);
    setSession(next);
  }, []);

  const signOut = useCallback(async () => {
    await saveSession(null);
    setSession(null);
  }, []);

  const handle = useCallback(
    (error: unknown) => {
      if (error instanceof ApiError) {
        if (error.status === 401) void signOut();
        return error.message;
      }
      return 'Something went wrong. Try again.';
    },
    [signOut],
  );

  const value = useMemo(() => ({ session, ready, signIn, signOut, handle }), [session, ready, signIn, signOut, handle]);
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthState {
  const context = useContext(AuthContext);
  if (!context) throw new Error('useAuth must be used inside <AuthProvider>');
  return context;
}

/** The signed-in session; only call from screens behind the sign-in redirect. */
export function useSession(): Session {
  const { session } = useAuth();
  if (!session) throw new Error('not signed in');
  return session;
}
