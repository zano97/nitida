import { useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Download, FolderInput, Save, Trash2 } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Panel } from "@/components/ui/Panel";
import { toastExportError } from "@/components/charts/FigureExportButtons";
import { getPresets } from "@/api/settings";
import { readSettingsFile, useApplySettings } from "@/hooks/useApplySettings";
import { saveText } from "@/lib/saveFile";
import { currentPreset, usePresetStore, type SavedPreset } from "@/store/presetStore";
import { formatWhen } from "@/utils/format";

/** Save the whole analysis under a name, get one back, or move it to another computer. */
export function PresetsPanel() {
  const { presets, lastUsed, savePreset, deletePreset } = usePresetStore();
  const { data: materials } = useQuery({ queryKey: ["settings", "presets"], queryFn: getPresets });
  const [name, setName] = useState("");
  const picker = useRef<HTMLInputElement>(null);
  const apply = useApplySettings();

  const saveMut = useMutation({
    mutationFn: currentPreset,
    onSuccess: (preset) => {
      savePreset(preset);
      setName("");
      toast.success(`Preset “${preset.name}” saved`, { description: preset.summary });
    },
  });
  const exportMut = useMutation({
    mutationFn: async (preset: SavedPreset | null) => {
      const { name: title, settings } = preset ?? (await currentPreset(name.trim()));
      return saveText(JSON.stringify(settings, null, 2), `${title || "nitida_preset"}.json`, "application/json");
    },
    onSuccess: (result) => {
      if (result === "saved") toast.success("Settings file saved");
    },
    onError: (e) => toastExportError("Settings export", e),
  });
  const importFile = async (file: File) => {
    const opened = await readSettingsFile(file);
    if (opened) apply.mutate(opened);
  };

  const newName = name.trim();
  const row = (preset: SavedPreset, own: boolean) => (
    <li key={own ? preset.name : "last-used"} className="flex items-center gap-1.5 border-b py-2 last:border-b-0">
      <div className="min-w-0 flex-1">
        <span className="block truncate text-sm font-medium" title={preset.name}>{preset.name}</span>
        <span className="block text-xs text-muted-foreground">
          {formatWhen(preset.savedAt)} · {preset.summary}
        </span>
      </div>
      <Button size="sm" variant="outline" disabled={apply.isPending}
        onClick={() => apply.mutate({ settings: preset.settings, name: preset.name })}>
        Apply
      </Button>
      <Button size="sm" variant="ghost" onClick={() => exportMut.mutate(preset)}
        title="Save as a file" aria-label={`Save ${preset.name} as a file`}>
        <Download className="h-3.5 w-3.5" />
      </Button>
      {own && (
        <Button size="sm" variant="ghost" title="Delete" aria-label={`Delete ${preset.name}`}
          onClick={() => {
            deletePreset(preset.name);
            toast(`Preset “${preset.name}” deleted`, { duration: 10_000, action: { label: "Undo", onClick: () => savePreset(preset) } });
          }}>
          <Trash2 className="h-3.5 w-3.5" />
        </Button>
      )}
    </li>
  );

  return (
    <Panel title="Presets" sub="Peaks, limits, background, crop" bodyClassName="space-y-4">
      <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); if (newName) saveMut.mutate(newName); }}>
        <Input value={name} onChange={(e) => setName(e.target.value)} placeholder="Name this analysis, e.g. MoS₂ film"
          aria-label="Name of the preset" maxLength={80} />
        <Button type="submit" disabled={!newName || saveMut.isPending}>
          <Save className="h-3.5 w-3.5" /> {presets.some((p) => p.name === newName) ? "Replace" : "Save"}
        </Button>
      </form>

      {(lastUsed || presets.length > 0) && (
        <ul>
          {lastUsed && row(lastUsed, false)}
          {presets.map((preset) => row(preset, true))}
        </ul>
      )}

      <div className="flex gap-2">
        <input ref={picker} type="file" accept=".json,application/json" className="hidden" aria-label="Settings file"
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";      // the same file can be opened again
            if (file) importFile(file);
          }} />
        <Button size="sm" variant="outline" className="flex-1" onClick={() => picker.current?.click()} disabled={apply.isPending}>
          <FolderInput className="h-3.5 w-3.5" /> Open a file…
        </Button>
        <Button size="sm" variant="outline" className="flex-1" onClick={() => exportMut.mutate(null)} disabled={exportMut.isPending}
          title="The analysis as it is now, to keep or to send to a colleague">
          <Download className="h-3.5 w-3.5" /> Save to a file…
        </Button>
      </div>

      {materials && (
        <div>
          <span className="text-xs text-muted-foreground">Start from a known material</span>
          <div className="mt-1.5 flex flex-wrap gap-1.5">
            {Object.entries(materials.presets).map(([material, settings]) => (
              <Button key={material} size="sm" variant="outline" disabled={apply.isPending}
                onClick={() => apply.mutate({ settings, name: material })}>
                {material}
              </Button>
            ))}
          </div>
        </div>
      )}
    </Panel>
  );
}
