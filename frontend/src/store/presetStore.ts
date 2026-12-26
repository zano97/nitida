/* The user's presets, kept on this computer: whole analyses (background, crop, peak table
 * with its limits) under a name, plus the settings of the last fit or map. */
import { create } from "zustand";
import { persist } from "zustand/middleware";
import { getCurrentSettings } from "@/api/settings";
import { buildFitSettings, enabledPeaks } from "@/lib/peakModel";
import { useAppStore } from "@/store/appStore";
import type { AppSettings } from "@/types/api";

export interface SavedPreset {
  name: string;
  /** ISO 8601 */
  savedAt: string;
  /** What is in it, in a few words. */
  summary: string;
  settings: AppSettings;
}

interface PresetState {
  /** Sorted by name. */
  presets: SavedPreset[];
  lastUsed: SavedPreset | null;
  /** Adds the preset, or replaces the one with the same name. */
  savePreset: (preset: SavedPreset) => void;
  deletePreset: (name: string) => void;
  setLastUsed: (preset: SavedPreset) => void;
}

export const usePresetStore = create<PresetState>()(
  persist(
    (set) => ({
      presets: [],
      lastUsed: null,
      savePreset: (preset) =>
        set((s) => ({
          presets: [...s.presets.filter((p) => p.name !== preset.name), preset].sort((a, b) =>
            a.name.localeCompare(b.name, undefined, { numeric: true }),
          ),
        })),
      deletePreset: (name) => set((s) => ({ presets: s.presets.filter((p) => p.name !== name) })),
      setLastUsed: (lastUsed) => set({ lastUsed }),
    }),
    { name: "nitida.presets", version: 1 },
  ),
);

/** The background and the crop that settings switch on, in a few words each. */
export function processingOf({ background_subtraction: background, spectrum_cropping: crop }: AppSettings): string[] {
  const range = crop?.enabled && Array.isArray(crop.params) ? crop.params : null;
  return [
    background?.enabled ? `${background.params?.method} background` : "",
    range ? `${Math.round(range[0])}–${Math.round(range[1])} cm⁻¹` : "",
  ].filter(Boolean);
}

/** The analysis as it is now: the processing from the server, the peak table from here. */
export async function currentPreset(name: string): Promise<SavedPreset> {
  const state = useAppStore.getState();
  const settings = await getCurrentSettings({ fit: buildFitSettings(state), name });
  const rows = state.peaks.length;
  const used = enabledPeaks(state.peaks).length;
  const summary = [
    `${used < rows ? `${used} of ` : ""}${rows} ${rows === 1 ? "peak" : "peaks"}`,
    used && state.useRigidConstraints ? "rigid limits" : "",
    ...processingOf(settings),
  ].filter(Boolean).join(" · ");
  return { name, savedAt: new Date().toISOString(), summary, settings };
}

/** Called after every fit and map, so that a good set of limits is never lost. */
export async function rememberLastUsed(): Promise<void> {
  usePresetStore.getState().setLastUsed(await currentPreset("Last used settings"));
}
