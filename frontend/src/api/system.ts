import { api } from "./client";
import type { SystemStatusResponse } from "@/types/api";

export function getSystemStatus() {
  return api.get<SystemStatusResponse>("/status");
}

export function getHealth() {
  return api.get<{ status: string; app: string; version: string; bundled?: boolean }>("/health");
}

export function shutdownApp() {
  return api.post<{ shutting_down: boolean }>("/shutdown", undefined, { silent: true });
}

/**
 * Ask the backend to open a URL in the OS default browser.
 * Needed because pywebview captures `target="_blank"` / `window.open` inside
 * its embedded webview instead of handing them off to Safari/Chrome/etc.
 */
export function openSystemUrl(url: string) {
  return api.post<{ ok: boolean }>("/system/open-url", { url }, { silent: true });
}
