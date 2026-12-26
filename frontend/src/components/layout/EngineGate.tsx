import { useEffect, useState, type ReactNode } from "react";
import { invoke } from "@tauri-apps/api/core";
import { relaunch } from "@tauri-apps/plugin-process";

import { Logo } from "@/components/brand/Logo";

const inDesktopApp = () => "__TAURI_INTERNALS__" in window;

/**
 * The desktop program starts its engine on a fixed port. When it could not (see `start_backend` in
 * src-tauri/src/lib.rs), whatever answers there is not ours, for example the engine of another user of
 * this computer: nothing is sent, and the user reads what to do.
 */
export function EngineGate({ children }: { children: ReactNode }) {
  const [problem, setProblem] = useState<string | null | undefined>(() => (inDesktopApp() ? undefined : null));

  useEffect(() => {
    if (!inDesktopApp()) return;
    // Without an answer the app is shown: its first page says when no engine is there.
    invoke<string | null>("backend_status").then(setProblem, () => setProblem(null));
  }, []);

  if (problem === undefined) return null;
  if (problem === null) return <>{children}</>;
  return (
    <div className="relative flex min-h-screen flex-col items-center justify-center gap-6 overflow-hidden p-8 text-center"
      style={{ background: "var(--bg)", color: "var(--ink)" }}>
      <div className="aurora-soft" aria-hidden />
      <div className="relative"><Logo variant="d" size={28} withWordmark /></div>
      <h1 className="relative text-2xl font-medium">Nitida could not start</h1>
      <p className="relative max-w-xl break-words text-base" style={{ color: "var(--ink-muted)" }} role="alert">{problem}</p>
      <button type="button" className="btn accent relative" onClick={() => void relaunch()}>Try again</button>
    </div>
  );
}
