import { useCallback, useEffect, useRef, useState } from "react";
import { check, type Update, type DownloadEvent } from "@tauri-apps/plugin-updater";
import { relaunch } from "@tauri-apps/plugin-process";

export type UpdateStatus =
  | "idle" // checked, nothing available (or running on the web)
  | "available" // an update was found, waiting for the user
  | "downloading" // download + install in progress
  | "installed" // installed, about to relaunch
  | "error";

export interface UpdaterState {
  available: boolean;
  version: string | null;
  status: UpdateStatus;
  progress: number; // 0..100 (0 if total size unknown)
  error: string | null;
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

  const install = useCallback(async () => {
    const update = updateRef.current;
    if (!update) return;

    setStatus("downloading");
    setError(null);
    setProgress(0);

    let total = 0;
    let received = 0;

    try {
      await update.downloadAndInstall((event: DownloadEvent) => {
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
      setStatus("installed");
      // downloadAndInstall() does NOT relaunch on macOS — do it explicitly.
      // Exiting triggers RunEvent::Exit in Rust, which kills the old sidecar,
      // so the relaunched app starts a fresh backend.
      await relaunch();
    } catch (e) {
      console.error("[updater] install failed:", e);
      setError(e instanceof Error ? e.message : String(e));
      setStatus("error");
    }
  }, []);

  return { available, version, status, progress, error, install };
}
