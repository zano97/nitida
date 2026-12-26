import { useEffect, useState } from "react";
import { api, onSessionChange, setStoredSessionId } from "@/api/client";
import { sessionReplaced } from "@/lib/workspaces";
import { useAppStore } from "@/store/appStore";

/** Shows the app once it is known which workspace this window works in. */
export function SessionProvider({ children }: { children: React.ReactNode }) {
  const [ready, setReady] = useState(false);

  useEffect(() => {
    onSessionChange(sessionReplaced);
    // The peak table and the options in the browser's storage say which workspace they belong to.
    const { workspaceId } = useAppStore.getState();
    if (workspaceId) setStoredSessionId(workspaceId);
    // One request before anything else: a session id left over from an earlier run would
    // otherwise make each of the first queries create a session of its own.
    api
      // silent: the backend may not be up yet at first launch — the splash polls
      // /health and waits. A failure here is expected and must NOT toast.
      .get("/status", undefined, { silent: true })
      .catch((err) => {
        // eslint-disable-next-line no-console
        console.error("[SessionProvider] bootstrap failed:", err);
      })
      .finally(() => setReady(true));
  }, []);

  return ready ? <>{children}</> : null;
}
