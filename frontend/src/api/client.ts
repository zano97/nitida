import axios, { AxiosInstance, AxiosResponse } from "axios";
import type { QueryClient } from "@tanstack/react-query";
import { toast } from "sonner";

const STORAGE_KEY = "nitida.sessionId";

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

function setStoredSessionId(id: string): void {
  try {
    localStorage.setItem(STORAGE_KEY, id);
  } catch {
    /* ignore */
  }
}

export const apiClient: AxiosInstance = axios.create({
  baseURL: BASE_URL,
  withCredentials: false,
  // 30 minutes — large Raman maps (1+ GB) can take a few minutes to read + parse.
  // Map analysis can also be slow.
  timeout: 30 * 60 * 1000,
  headers: { "Content-Type": "application/json" },
});

apiClient.interceptors.request.use((config) => {
  const sid = getStoredSessionId();
  if (sid) {
    config.headers = config.headers ?? {};
    (config.headers as Record<string, string>)["X-Session-ID"] = sid;
  }
  return config;
});

let queryClientRef: QueryClient | null = null;
let onSessionChange: ((id: string) => void) | null = null;

export function attachQueryClient(qc: QueryClient, onChange?: (id: string) => void) {
  queryClientRef = qc;
  if (onChange) onSessionChange = onChange;
}

apiClient.interceptors.response.use(
  (response: AxiosResponse) => {
    const returned = (response.headers?.["x-session-id"] ?? response.headers?.["X-Session-ID"]) as string | undefined;
    if (returned) {
      const existing = getStoredSessionId();
      if (returned !== existing) {
        setStoredSessionId(returned);
        onSessionChange?.(returned);
        // If the session changed server-side (timeout), invalidate everything
        if (existing && existing !== returned) {
          queryClientRef?.invalidateQueries();
        }
      }
    }
    return response;
  },
  async (error) => {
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
    // eslint-disable-next-line no-console
    console.error("[apiClient] error:", error?.config?.url, error?.response?.status, error?.message);
    // Note: callers should handle their own error toasts. We only emit a generic
    // toast for unhandled errors (e.g. network failures with no caller handler).
    const msg = error?.response?.data?.detail ?? error?.message ?? "Unknown error";
    // Only surface REAL API errors (the server actually responded with one).
    // Bare connection failures (no `response`) are transient — they fire on every
    // launch while the sidecar backend is still booting, and on restart — so we let
    // the UI's loading states handle them instead of a misleading "Network Error".
    if (error?.response && typeof msg === "string" && !error?.config?.silent && !error?.config?.skipErrorToast) {
      toast.error(msg);
    }
    return Promise.reject(error);
  },
);

/** Type-safe helpers on top of axios. */
export const api = {
  get: <T = unknown>(url: string, params?: Record<string, unknown>, opts?: { silent?: boolean }) =>
    apiClient
      .get<T>(url, { params, ...(opts?.silent ? { skipErrorToast: true } : {}) } as any)
      .then((r) => r.data),
  post: <T = unknown>(url: string, body?: unknown, opts?: { silent?: boolean }) =>
    apiClient
      .post<T>(url, body, opts?.silent ? ({ skipErrorToast: true } as any) : undefined)
      .then((r) => r.data),
  put: <T = unknown>(url: string, body?: unknown) => apiClient.put<T>(url, body).then((r) => r.data),
  del: <T = unknown>(url: string) => apiClient.delete<T>(url).then((r) => r.data),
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

/** Reset the session — used in tests. */
export function resetSession(): void {
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    /* ignore */
  }
}
