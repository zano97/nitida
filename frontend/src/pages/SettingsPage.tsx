import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { Download, Upload, Package, Check, X } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { Section } from "@/components/common/Section";

import {
  getPresets,
  loadPreset,
  exportSettings,
  importSettings,
  applySettings,
} from "@/api/settings";
import { toast } from "sonner";

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function SettingsPage() {
  const qc = useQueryClient();
  const [presetName, setPresetName] = useState("");
  const [pending, setPending] = useState<Record<string, unknown> | null>(null);
  const [previewPreset, setPreviewPreset] = useState<string | null>(null);

  const { data: presets } = useQuery({ queryKey: ["settings", "presets"], queryFn: getPresets });

  const exportMut = useMutation({
    mutationFn: () => exportSettings(),
    onSuccess: (r) => {
      const name = presetName.trim() || "ramanlab_preset";
      downloadBlob(r.blob, `${name}.json`);
    },
  });

  const importMut = useMutation({
    mutationFn: (settings: Record<string, unknown>) => importSettings(settings),
    onSuccess: (r) => {
      if (r.success) {
        setPending(r.settings ?? null);
      } else {
        toast.error(r.message);
      }
    },
  });

  const applyMut = useMutation({
    mutationFn: () => applySettings(),
    onSuccess: (r) => {
      if (r.success) {
        setPending(null);
        qc.invalidateQueries();
      } else {
        toast.error(r.message);
      }
    },
  });

  const loadPresetMut = useMutation({
    mutationFn: (name: string) => loadPreset(name),
    onSuccess: async (r) => {
      if (r.success) {
        await applySettings();
        qc.invalidateQueries();
      }
    },
  });

  const onFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(reader.result as string);
        importMut.mutate(parsed);
      } catch {
        toast.error("Invalid JSON file");
      }
    };
    reader.readAsText(file);
  };

  return (
    <div className="space-y-6">
      <Section title="Settings management" description="Export, import, and load analysis presets.">
        <div className="grid gap-4 md:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <Download className="h-4 w-4" /> Export settings
              </CardTitle>
              <CardDescription>
                Saves the current background, crop, fitting method, peak constraints, and more.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <div>
                <Label className="text-xs">Preset name (filename)</Label>
                <Input
                  value={presetName}
                  onChange={(e) => setPresetName(e.target.value)}
                  placeholder="ramanlab_preset"
                />
              </div>
              <Button onClick={() => exportMut.mutate()} disabled={exportMut.isPending}>
                <Download className="mr-1.5 h-3.5 w-3.5" /> Export JSON
              </Button>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2 text-base">
                <Upload className="h-4 w-4" /> Import settings
              </CardTitle>
              <CardDescription>
                Upload a previously exported preset file to stage it, then review & apply.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <Input type="file" accept=".json" onChange={onFileChange} />
              {pending && (
                <>
                  <pre className="max-h-40 overflow-auto rounded-md border bg-muted/20 p-2 text-xs">
                    {JSON.stringify(pending, null, 2)}
                  </pre>
                  <div className="flex gap-2">
                    <Button onClick={() => applyMut.mutate()} disabled={applyMut.isPending}>
                      <Check className="mr-1.5 h-3.5 w-3.5" /> Apply
                    </Button>
                    <Button variant="outline" onClick={() => setPending(null)}>
                      <X className="mr-1.5 h-3.5 w-3.5" /> Cancel
                    </Button>
                  </div>
                </>
              )}
            </CardContent>
          </Card>
        </div>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Package className="h-4 w-4" /> Built-in presets
            </CardTitle>
            <CardDescription>
              Quick-start configurations for common materials. Apply a preset to instantly
              populate background, peak positions, and fit method.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            <Select onValueChange={setPreviewPreset}>
              <SelectTrigger>
                <SelectValue placeholder="Choose a preset…" />
              </SelectTrigger>
              <SelectContent>
                {presets &&
                  Object.keys(presets.presets).map((name) => (
                    <SelectItem key={name} value={name}>
                      {name}
                    </SelectItem>
                  ))}
              </SelectContent>
            </Select>
            {previewPreset && presets && (
              <pre className="max-h-48 overflow-auto rounded-md border bg-muted/20 p-2 text-xs">
                {JSON.stringify((presets.presets as any)[previewPreset], null, 2)}
              </pre>
            )}
            {previewPreset && (
              <Button onClick={() => loadPresetMut.mutate(previewPreset)}>
                Load preset
              </Button>
            )}
          </CardContent>
        </Card>
      </Section>
    </div>
  );
}
