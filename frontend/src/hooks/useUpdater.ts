import { useCallback, useEffect, useRef, useState } from "react";
import { check, type Update, type DownloadEvent } from "@tauri-apps/plugin-updater";
import { relaunch } from "@tauri-apps/plugin-process";
import { invoke } from "@tauri-apps/api/core";
import { getHealth, shutdownApp } from "@/api/system";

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

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

// Every wait below is bounded on OUR side. apiClient's own timeout is 30
// minutes (src/api/client.ts) because a 1 GB map really can take that long to
// parse — but that also means a backend stuck inside a long synchronous handler
// (numpy/pandas work in an `async def`) accepts the TCP connection and then
// never answers, so a bare `await` here would sit there for half an hour. A
// try/catch does not help: it bounds a rejection, not a promise that never
// settles. The user would be left staring at "installing" forever.
const SHUTDOWN_REQUEST_MS = 1500; // POST /api/shutdown
const HEALTH_PROBE_MS = 1000; // one GET /api/health
const BACKEND_GONE_MS = 3000; // total time we wait for it to disappear
const PREPARE_SHUTDOWN_MS = 3000; // invoke("prepare_shutdown") — 2 s grace + reap
const TEARDOWN_TOTAL_MS = 8000; // backstop over all of the above

/**
 * Reject if `p` has not settled within `ms`. The loser of the race is left
 * pending on purpose — we are seconds away from being replaced by the
 * installer, and Promise.race has already attached a handler to it, so a late
 * rejection cannot surface as an unhandled one.
 */
function withTimeout<T>(p: Promise<T>, ms: number, what: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout>;
  return Promise.race([
    p,
    new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error(`${what} timed out after ${ms} ms`)), ms);
    }),
  ]).finally(() => clearTimeout(timer)) as Promise<T>;
}

/**
 * Poll /api/health until it stops answering, for at most `timeoutMs`.
 *
 * A probe that times out counts as "gone": either it is, or the backend is too
 * wedged to answer — and the force path below deals with both.
 */
async function waitForBackendGone(timeoutMs: number): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const left = deadline - Date.now();
    if (left <= 0) return;
    try {
      await withTimeout(getHealth(), Math.min(left, HEALTH_PROBE_MS), "GET /api/health");
    } catch {
      return; // no longer answering — it's down
    }
    await sleep(Math.min(250, Math.max(0, deadline - Date.now())));
  }
}

/**
 * Stop the Python sidecar BEFORE the installer touches any file.
 *
 * Nothing else will do it on this path: the Windows installer is launched by
 * tauri-plugin-updater, which ends in std::process::exit(0) — our RunEvent::Exit
 * handler never runs. A surviving backend keeps the bundled *.dll files mapped,
 * Windows then refuses to overwrite them and the (UI-less) passive installer
 * aborts, which is exactly how v2.1.4 stranded its testers.
 *
 * Graceful first, force second, and every step fault-tolerant: failing to tear
 * the backend down must never stop the user from installing an update. "Fault"
 * includes never answering at all, so every step is time-boxed (see the
 * constants above) and the whole thing races one last deadline.
 */
async function teardownSteps(): Promise<void> {
  try {
    await withTimeout(shutdownApp(), SHUTDOWN_REQUEST_MS, "POST /api/shutdown");
    await waitForBackendGone(BACKEND_GONE_MS);
  } catch (e) {
    // Includes the timeout: a backend that will not answer a shutdown request
    // will not answer a health probe either, so skip straight to the force path.
    console.warn("[updater] graceful backend shutdown failed:", e);
  }
  try {
    // The force path (job object on Windows, killpg on POSIX). Runs even when
    // the graceful stop worked — it is what reaps orphaned Pool workers.
    await withTimeout(invoke("prepare_shutdown"), PREPARE_SHUTDOWN_MS, "prepare_shutdown");
  } catch (e) {
    console.warn("[updater] prepare_shutdown failed:", e);
  }
}

async function teardownBackend(): Promise<void> {
  if (!IS_TAURI) return;
  try {
    // The per-step budgets already sum to less than this; the outer race is the
    // invariant, not the schedule — install() runs no matter what happens here.
    await withTimeout(teardownSteps(), TEARDOWN_TOTAL_MS, "backend teardown");
  } catch (e) {
    console.warn("[updater] backend teardown did not finish:", e);
  }
}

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
      // Order matters: the sidecar must be gone before the installer runs.
      await teardownBackend();
      await update.install();
      // install() does NOT relaunch on macOS/Linux — do it explicitly. (On
      // Windows the NSIS installer exits the app itself; this line is simply
      // never reached there.) relaunch() does not reach RunEvent::Exit either —
      // AppHandle::restart() also ends in process::exit(0) — which is why the
      // teardown above is explicit instead of relying on the Rust exit hook.
      await relaunch();
    } catch (e) {
      console.error("[updater] install failed:", e);
      setError(e instanceof Error ? e.message : String(e));
      setStatus("error");
    }
  }, [download]);

  return { available, version, status, progress, error, download, install };
}
