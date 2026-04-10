import { api } from "./client";
import type { SettingsResponse } from "@/types/api";

export function getPresets() {
  return api.get<{ presets: Record<string, unknown> }>("/settings/presets");
}

export function loadPreset(preset_name: string) {
  return api.post<SettingsResponse>("/settings/presets/load", { preset_name });
}

export function exportSettings() {
  return api.postBlob("/settings/export", undefined, "ramanlab_settings.json");
}

export function importSettings(settings: Record<string, unknown>) {
  return api.post<SettingsResponse>("/settings/import", { settings });
}

export function applySettings() {
  return api.post<SettingsResponse>("/settings/apply");
}

export function getCurrentSettings() {
  return api.get<{ settings: Record<string, unknown> }>("/settings/current");
}
