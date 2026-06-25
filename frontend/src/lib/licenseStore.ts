// Persisted license record.
//
// Desktop (Tauri): OS app-data dir via tauri-plugin-store.
// Web/dev:         localStorage.
//
// Either way the API is async. The record is the single source of truth the
// anti-tamper logic in api/license.ts reads on every launch.

const IS_TAURI = typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
const FILE = "nitida-license.json";
const KEY = "record";

// Lazily import the Tauri store plugin only when actually running under Tauri,
// so the web build never pulls it at runtime.
let storePromise: Promise<{ get: <T>(k: string) => Promise<T | undefined>; set: (k: string, v: unknown) => Promise<void>; save: () => Promise<void>; delete: (k: string) => Promise<boolean> }> | null = null;
async function tauriStore() {
  if (!storePromise) {
    storePromise = import("@tauri-apps/plugin-store").then((m) => m.load(FILE, { autoSave: true }));
  }
  return storePromise;
}

export async function readRecord<T = unknown>(): Promise<T | null> {
  if (IS_TAURI) {
    const s = await tauriStore();
    return (await s.get<T>(KEY)) ?? null;
  }
  try {
    const raw = localStorage.getItem(FILE);
    return raw ? (JSON.parse(raw) as T) : null;
  } catch {
    return null;
  }
}

export async function writeRecord(value: unknown): Promise<void> {
  if (IS_TAURI) {
    const s = await tauriStore();
    await s.set(KEY, value);
    await s.save();
    return;
  }
  try {
    localStorage.setItem(FILE, JSON.stringify(value));
  } catch {
    /* ignore quota / private-mode errors */
  }
}

export async function clearRecord(): Promise<void> {
  if (IS_TAURI) {
    const s = await tauriStore();
    await s.delete(KEY);
    await s.save();
    return;
  }
  try {
    localStorage.removeItem(FILE);
  } catch {
    /* ignore */
  }
}

/** Open a URL in the system browser (Tauri) or a new tab (web). */
export async function openExternal(url: string): Promise<void> {
  if (IS_TAURI) {
    const { open } = await import("@tauri-apps/plugin-shell");
    await open(url);
    return;
  }
  window.open(url, "_blank", "noopener,noreferrer");
}
