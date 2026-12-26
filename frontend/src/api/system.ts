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
