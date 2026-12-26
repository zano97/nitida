import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { applySettings } from "@/api/settings";
import { useAppStore } from "@/store/appStore";
import type { AppSettings } from "@/types/api";

/**
 * Puts a preset or a settings file into the analysis at once: background and crop on the
 * server (with no file loaded they wait for the next one), the peak table here.
 */
export function useApplySettings() {
  const qc = useQueryClient();
  const hydrateSettings = useAppStore((s) => s.hydrateSettings);
  return useMutation({
    mutationFn: ({ settings }: NamedSettings) => applySettings(settings),
    // What is wrong with a file that cannot be used is shown by the API client.
    onSuccess: (r, { name }) => {
      hydrateSettings(r.settings, r.fit);
      qc.invalidateQueries();
      const peaks = r.fit.peaks.length;
      toast.success(r.message, {
        id: "settings-applied",
        description: [`${name}${peaks ? `: ${peaks === 1 ? "1 peak" : `${peaks} peaks`} in the table` : ""}.`, ...r.notes].join(" "),
        duration: r.notes.length ? 15_000 : 5_000,
      });
    },
  });
}

/** What a settings file or a preset puts into an analysis, and what it is called. */
export interface NamedSettings {
  settings: AppSettings;
  name: string;
}

const SETTINGS_FILE = /\.json$/i;
export const isSettingsFile = (file: File) => SETTINGS_FILE.test(file.name);

/** What is in a settings file. Of any other file nothing: it says so. */
export async function readSettingsFile(file: File): Promise<NamedSettings | null> {
  try {
    const settings: AppSettings = JSON.parse(await file.text());
    if (settings?.metadata) return { settings, name: settings.metadata.name || file.name.replace(SETTINGS_FILE, "") };
  } catch {
    /* not JSON */
  }
  toast.error(`${file.name} is not a Nitida settings file.`);
  return null;
}
