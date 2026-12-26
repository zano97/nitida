import { useEffect } from "react";
import { check, type Update, type DownloadEvent } from "@tauri-apps/plugin-updater";
import { relaunch } from "@tauri-apps/plugin-process";
import { invoke } from "@tauri-apps/api/core";
import { create } from "zustand";
import { getHealth, shutdownApp } from "@/api/system";
import { useUiStore } from "@/store/uiStore";

export type UpdateStatus =
  | "idle" // checked, nothing available (or running on the web)
  | "available" // an update was found, waiting for the user
  | "downloading" // download in progress (app keeps working normally)
  | "ready" // downloaded — waiting for the user to click "install & restart"
  | "installing" // installing + about to relaunch (user clicked)
  | "error";

interface UpdateState {
  version: string | null;
  status: UpdateStatus;
  progress: number; // 0..100 (0 if total size unknown)
  /** The file is here. With the status "error": the installation has failed, and the engine is off. */
  downloaded: boolean;
  error: string | null;
}

export interface Updater extends UpdateState {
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
// Total time we wait for it to disappear. It answers until the open analyses are saved, which takes
// seconds for a file of 1 GB, and gives up after 10 s itself (`flush` in services/session.py).
const BACKEND_GONE_MS = 12_000;
const PREPARE_SHUTDOWN_MS = 3000; // invoke("prepare_shutdown") — 2 s grace + reap
const TEARDOWN_TOTAL_MS = 17_000; // backstop over all of the above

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
    // the graceful stop worked: it also ends processes that the backend started.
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

// Not in the component: the sidebar with the banner is mounted anew for every analysis, and the
// download goes on. It would also be lost memory: the shell keeps what `download` has brought until
// it is installed, however often one downloads.
const useUpdate = create<UpdateState>(() => ({
  version: null, status: "idle", progress: 0, downloaded: false, error: null,
}));
const set = useUpdate.setState;
let update: Update | null = null;
let looking: Promise<void> | null = null;

function failed(what: string, e: unknown): void {
  console.error(`[updater] ${what} failed:`, e);
  set({ status: "error", error: e instanceof Error ? e.message : String(e) });
}

async function look(): Promise<void> {
  try {
    update = await check();
    if (update) set({ version: update.version, status: "available" });
  } catch (e) {
    // Routine background check — never block the app (e.g. offline). The next analysis asks again.
    console.warn("[updater] check failed:", e);
    looking = null;
  }
}

// Phase 1: download the update in the background. Deliberately does NOT
// install or relaunch — the download can take minutes and the user may be
// mid-analysis; an unexpected restart would lose their session.
async function download(): Promise<void> {
  const { status, downloaded } = useUpdate.getState();
  if (!update || downloaded || status === "downloading") return;

  set({ status: "downloading", error: null, progress: 0 });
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
          set({ progress: total ? Math.min(100, Math.round((received / total) * 100)) : 0 });
          break;
        case "Finished":
          set({ progress: 100 });
          break;
      }
    });
    set({ status: "ready", downloaded: true }); // wait for the user — no auto-restart
  } catch (e) {
    failed("download", e);
  }
}

// Phase 2: install + relaunch. Must ONLY run from an explicit user click.
async function install(): Promise<void> {
  if (!update || useUpdate.getState().status === "installing") return;
  // If somehow called before the download finished, do the download first
  // (still user-initiated, so restarting afterwards is expected).
  await download();
  if (!useUpdate.getState().downloaded) return; // download failed — bail out

  set({ status: "installing", error: null });
  // Without its engine the app can do nothing any more: it says what it is waiting for instead.
  const { setLoadingOverlay } = useUiStore.getState();
  setLoadingOverlay(true, "Installing the update. Nitida opens again by itself.");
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
    setLoadingOverlay(false);
    failed("install", e);
  }
}

export function useUpdater(): Updater {
  const state = useUpdate();
  useEffect(() => {
    if (IS_TAURI) looking ??= look(); // once per run of the program
  }, []);
  return { ...state, download, install };
}
