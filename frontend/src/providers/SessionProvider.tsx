import { createContext, useContext, useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { api, attachQueryClient, getStoredSessionId } from "@/api/client";

type SessionContextShape = {
  sessionId: string | null;
};

const SessionContext = createContext<SessionContextShape>({ sessionId: null });

export function SessionProvider({ children }: { children: React.ReactNode }) {
  const queryClient = useQueryClient();
  const [sessionId, setSessionId] = useState<string | null>(() => getStoredSessionId());
  const [ready, setReady] = useState<boolean>(false);
  const bootstrapped = useRef(false);

  useEffect(() => {
    attachQueryClient(queryClient, (newId) => setSessionId(newId));
    if (bootstrapped.current) return;
    bootstrapped.current = true;
    // Always bootstrap: a stale session id in localStorage (from a backend restart
    // or TTL cleanup) would race N concurrent queries through the session middleware,
    // each creating a new server-side session. A single pre-mount request guarantees
    // a valid session id is stored before any children query fires.
    api
      // silent: the backend may not be up yet at first launch — the splash polls
      // /health and waits. A failure here is expected and must NOT toast.
      .get("/status", undefined, { silent: true })
      .catch((err) => {
        // eslint-disable-next-line no-console
        console.error("[SessionProvider] bootstrap failed:", err);
      })
      .finally(() => setReady(true));
  }, [queryClient]);

  if (!ready) return null;
  return <SessionContext.Provider value={{ sessionId }}>{children}</SessionContext.Provider>;
}

export const useSession = () => useContext(SessionContext);
