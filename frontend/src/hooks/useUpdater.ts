import { useCallback, useEffect, useRef, useState } from "react";
import { check, type Update, type DownloadEvent } from "@tauri-apps/plugin-updater";
import { relaunch } from "@tauri-apps/plugin-process";

export type UpdateStatus =
  | "idle" // checked, nothing available (or running on the web)
  | "available" // an update was found, waiting for the user
  | "downloading" // download in progress (app keeps working normally)
  | "ready" // downloaded — waiting for the user to click "install & restart"
  | "installing" // installing + about to relaunch (user clicked)
  | "error";

export interface UpdaterState {
  available: boolean;
  version: string | null;
  status: UpdateStatus;
  progress: number; // 0..100 (0 if total size unknown)
  error: string | null;
  /** Phase 1 — download only. Never restarts the app. */
  download: () => Promise<void>;
  /** Phase 2 — install + relaunch. ONLY call from an explicit user click. */
  install: () => Promise<void>;
}

// Only the packaged desktop app has the Tauri runtime; on the web build the
// updater APIs aren't available, so the hook stays a silent no-op.
const IS_TAURI =
  typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

export function useUpdater(): UpdaterState {
  const [available, setAvailable] = useState(false);
  const [version, setVersion] = useState<string | null>(null);
  const [status, setStatus] = useState<UpdateStatus>("idle");
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const updateRef = useRef<Update | null>(null);
  const downloadedRef = useRef(false);

  useEffect(() => {
    if (!IS_TAURI) return;
    let cancelled = false;
    (async () => {
      try {
        const update = await check();
        if (cancelled || !update) return;
        updateRef.current = update;
        setVersion(update.version);
        setAvailable(true);
        setStatus("available");
      } catch (e) {
        // Routine background check — never block the app (e.g. offline).
        console.warn("[updater] check failed:", e);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  // Phase 1: download the update in the background. Deliberately does NOT
  // install or relaunch — the download can take minutes and the user may be
  // mid-analysis; an unexpected restart would lose their session.
  const download = useCallback(async () => {
    const update = updateRef.current;
    if (!update || downloadedRef.current) return;

    setStatus("downloading");
    setError(null);
    setProgress(0);

    let total = 0;
    let received = 0;

    try {
      await update.download((event: DownloadEvent) => {
        switch (event.event) {
          case "Started":
            total = event.data.contentLength ?? 0;
            break;
          case "Progress":
            received += event.data.chunkLength;
            setProgress(total ? Math.min(100, Math.round((received / total) * 100)) : 0);
            break;
          case "Finished":
            setProgress(100);
            break;
        }
      });
      downloadedRef.current = true;
      setStatus("ready"); // wait for the user — no auto-restart
    } catch (e) {
      console.error("[updater] download failed:", e);
      setError(e instanceof Error ? e.message : String(e));
      setStatus("error");
    }
  }, []);

  // Phase 2: install + relaunch. Must ONLY run from an explicit user click.
  const install = useCallback(async () => {
    const update = updateRef.current;
    if (!update) return;
    // If somehow called before the download finished, do the download first
    // (still user-initiated, so restarting afterwards is expected).
    if (!downloadedRef.current) {
      await download();
      if (!downloadedRef.current) return; // download failed — bail out
    }

    setStatus("installing");
    setError(null);
    try {
      await update.install();
      // install() does NOT relaunch on macOS/Linux — do it explicitly.
      // (On Windows the NSIS installer exits the app itself; this line is
      // simply never reached there.) Exiting triggers RunEvent::Exit in Rust,
      // which kills the old sidecar, so the relaunched app starts fresh.
      await relaunch();
    } catch (e) {
      console.error("[updater] install failed:", e);
      setError(e instanceof Error ? e.message : String(e));
      setStatus("error");
    }
  }, [download]);

  return { available, version, status, progress, error, download, install };
}
