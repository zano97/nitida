import axios, { AxiosInstance, AxiosResponse } from "axios";
import { toast } from "sonner";

const STORAGE_KEY = "nitida.sessionId";
export const SESSION_HEADER = "X-Session-ID";

// Inside the Tauri desktop app the UI is served over `tauri://` and cannot use
// Vite's dev proxy, so it talks to the bundled Python sidecar directly on
// loopback. On the web it uses the configured base (dev: localhost:8000/api;
// production web build: /api).
const IS_TAURI = typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
// Exported so the raw-`fetch` SSE helpers (ai.ts) hit the SAME backend as axios.
// In the Tauri app the UI origin is tauri://localhost, so a relative "/api" would
// resolve to tauri://localhost/api (NOT the sidecar) — they must use this base.
export const BASE_URL = IS_TAURI
  ? "http://127.0.0.1:8000/api"
  : (import.meta.env.VITE_API_BASE_URL ?? "/api");

export function getStoredSessionId(): string | null {
  try {
    return localStorage.getItem(STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setStoredSessionId(id: string): void {
  try {
    localStorage.setItem(STORAGE_KEY, id);
  } catch {
    /* ignore */
  }
}

/** Counts the workspaces shown in this window. */
let opened = 0;

/** About all workspaces, or about the program: such an answer is as good in the next workspace. */
const FOR_ALL = /^\/(workspaces|status|health|shutdown|settings\/presets)\b/;

/** Moves this window to another session. Whatever else was asked for the one it leaves is not answered
 *  any more: a fit that ends late must not end up in the wrong analysis. */
export function openSession(id: string): void {
  opened += 1;
  setStoredSessionId(id);
}

/** Set by the request interceptor on what is asked for the session on screen. */
type Sent = { opened?: number } | undefined;
const isOutdated = (config: Sent) => config?.opened !== undefined && config.opened !== opened;
const noAnswer = () => new Promise<never>(() => undefined);

export const apiClient: AxiosInstance = axios.create({
  baseURL: BASE_URL,
  withCredentials: false,
  // 30 minutes — large Raman maps (1+ GB) can take a few minutes to read + parse.
  // Map analysis can also be slow.
  timeout: 30 * 60 * 1000,
  headers: { "Content-Type": "application/json" },
});

apiClient.interceptors.request.use(
  (config) => {
    // A caller may address another session than the open one.
    if (config.headers.has(SESSION_HEADER)) return config;
    const sid = getStoredSessionId();
    if (sid) config.headers.set(SESSION_HEADER, sid);
    return FOR_ALL.test(config.url ?? "") ? config : Object.assign(config, { opened });
  },
  undefined,
  { synchronous: true }, // the session of the moment of the call, not of a moment later
);

type SessionListener = (id: string, lost: boolean) => void;
let sessionListener: SessionListener | null = null;

/** Called when the server puts this window into another session. `lost`: the one we
 *  asked for does not exist any more, and the file loaded in it is gone. */
export function onSessionChange(listener: SessionListener): void {
  sessionListener = listener;
}

/** Take over the session a response, error or not, belongs to. True = the old one was lost. */
function adoptSession(response: AxiosResponse | undefined): boolean {
  const id = response?.headers["x-session-id"];
  if (!response || typeof id !== "string") return false;
  const lost = response.headers["x-session-lost"] === "1";
  // Every request that was in flight comes back with a new session of its own: only the
  // answer to the session still open here counts.
  const asked = response.config.headers.get(SESSION_HEADER) ?? null;
  const current = getStoredSessionId();
  if (asked === current && id !== current) {
    setStoredSessionId(id);
    sessionListener?.(id, lost);
  }
  return lost;
}

let unanswered = false;
let backListener: (() => void) | null = null;

/** Called when the engine answers after requests that it did not answer. */
export function onEngineBack(listener: () => void): void {
  backListener = listener;
}

function answered(yes: boolean): void {
  const back = yes && unanswered;
  unanswered = !yes;
  if (back) backListener?.();
}

/** What the server says went wrong, or what stopped the request. A value it refuses comes back as
 *  a list: [{ loc: ["body", "degree"], msg: "Input should be greater than 0" }]. */
export function reasonOf(error: any): string {
  const detail = error?.response?.data?.detail;
  if (Array.isArray(detail)) return detail.map(({ loc, msg }) => `${loc?.[loc.length - 1]}: ${msg}`).join("\n");
  return detail ?? error?.message ?? "Unknown error";
}

apiClient.interceptors.response.use(
  (response: AxiosResponse) => {
    answered(true);
    if (isOutdated(response.config as Sent)) return noAnswer();
    adoptSession(response);
    return response;
  },
  async (error) => {
    if (error?.response || error?.code === "ERR_NETWORK") answered(!!error.response);
    if (isOutdated(error?.config)) return noAnswer();
    // Blob endpoints (`postBlob`, responseType "blob") receive their ERROR body as a
    // Blob too, so FastAPI's {"detail": "…"} was invisible and every failed export
    // read "Request failed with status code 500". Unwrap it back into JSON.
    const body = error?.response?.data;
    if (typeof Blob !== "undefined" && body instanceof Blob) {
      try {
        const parsed = JSON.parse(await body.text());
        if (parsed && typeof parsed === "object") error.response.data = parsed;
      } catch {
        /* not JSON — keep the generic message */
      }
    }
    // "No data loaded" says nothing new when the session itself is gone.
    const lost = adoptSession(error?.response);
    // eslint-disable-next-line no-console
    console.error("[apiClient] error:", error?.config?.url, error?.response?.status, error?.message);
    // Note: callers should handle their own error toasts. We only emit a generic
    // toast for unhandled errors (e.g. network failures with no caller handler).
    if (!error?.config?.skipErrorToast) {
      if (error?.response) {
        // Once, however often it is asked: what is asked again and again fails again and again.
        const reason = reasonOf(error);
        if (!lost) toast.error(reason, { id: reason });
      } else if (error?.code === "ERR_NETWORK" && error.config?.method !== "get") {
        // Polling fails like this on every launch, while the sidecar is still booting:
        // only an action of the user that came to nothing is worth a message.
        toast.error("Nitida's engine is not answering", {
          id: "engine-down",
          description: "Wait a moment and try again. If it goes on, close Nitida and open it again.",
        });
      }
    }
    return Promise.reject(error);
  },
);

interface CallOptions {
  /** The caller shows what goes wrong, or nothing has to be shown. */
  silent?: boolean;
  /** Another session than the one on screen. */
  session?: string;
}

const configOf = ({ silent, session }: CallOptions = {}): any => ({
  ...(silent ? { skipErrorToast: true } : {}),
  ...(session ? { headers: { [SESSION_HEADER]: session } } : {}),
});

/** Type-safe helpers on top of axios. */
export const api = {
  get: <T = unknown>(url: string, params?: Record<string, unknown>, opts?: CallOptions) =>
    apiClient.get<T>(url, { params, ...configOf(opts) }).then((r) => r.data),
  post: <T = unknown>(url: string, body?: unknown, opts?: CallOptions) =>
    apiClient.post<T>(url, body, configOf(opts)).then((r) => r.data),
  put: <T = unknown>(url: string, body?: unknown, opts?: CallOptions) =>
    apiClient.put<T>(url, body, configOf(opts)).then((r) => r.data),
  patch: <T = unknown>(url: string, body?: unknown) => apiClient.patch<T>(url, body).then((r) => r.data),
  del: <T = unknown>(url: string, opts?: CallOptions) =>
    apiClient.delete<T>(url, configOf(opts)).then((r) => r.data),
  /** Send multipart form data — used for file uploads. */
  postForm: <T = unknown>(url: string, form: FormData) =>
    apiClient
      .post<T>(url, form, { headers: { "Content-Type": "multipart/form-data" } })
      .then((r) => r.data),
  /** Download a binary blob from the server. */
  postBlob: (url: string, body?: unknown, filename = "download"): Promise<{ blob: Blob; filename: string }> =>
    apiClient.post(url, body, { responseType: "blob" }).then((r) => {
      const cd = (r.headers["content-disposition"] as string | undefined) ?? "";
      const match = cd.match(/filename="?([^";]+)"?/i);
      return { blob: r.data as Blob, filename: match?.[1] ?? filename };
    }),
};
