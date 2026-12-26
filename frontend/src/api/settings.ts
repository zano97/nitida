import { api } from "./client";
import type { AppSettings, FitSettings, SettingsResponse } from "@/types/api";

/** What the server cannot know: the peak table of the Fit page, and a name for the file. */
export interface SettingsRequest {
  fit?: FitSettings;
  name?: string;
}

/** The built-in presets for common materials, by name. */
export function getPresets() {
  return api.get<{ presets: Record<string, AppSettings> }>("/settings/presets");
}

/** The whole analysis (background, crop, peak table, limits) as a settings file. */
export function getCurrentSettings(body: SettingsRequest) {
  return api.post<{ settings: AppSettings }>("/settings/current", body).then((r) => r.settings);
}

/**
 * Check a settings file and put its processing into the session. With no dataset loaded
 * it waits for the next one. The peak table comes back in `fit`: it lives in the app store.
 */
export function applySettings(settings: AppSettings) {
  return api.post<SettingsResponse>("/settings/apply", { settings });
}
