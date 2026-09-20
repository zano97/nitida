import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { Download, Upload, Save, Target, Power } from "lucide-react";
import { toast } from "sonner";
import axios from "axios";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { PageHead } from "@/components/ui/PageHead";
import { Panel } from "@/components/ui/Panel";
import { LicensePanel } from "@/components/licensing/LicensePanel";
import { shutdownApp } from "@/api/system";

import { useAppStore } from "@/store/appStore";
import {
  getPresets,
  loadPreset,
  exportSettings,
  importSettings,
  applySettings,
} from "@/api/settings";
import { saveBlob } from "@/lib/saveFile";

const MATERIAL_ICON_FALLBACK = ["Graphene", "Silicon", "Diamond", "MoS2", "h-BN", "Polyethylene"];

export function SettingsPage() {
  const qc = useQueryClient();
  const [presetName, setPresetName] = useState("");
  const [pending, setPending] = useState<Record<string, unknown> | null>(null);
  const [importing, setImporting] = useState(false);

  // Current configuration — derived directly from the app store
  const bgParams = useAppStore((s) => s.backgroundParams);
  const excluded = useAppStore((s) => s.excludedRegions);
  const cosmic = useAppStore((s) => s.cosmicRayRemoval);
  const cropRange = useAppStore((s) => s.cropRange);
  const peakShape = useAppStore((s) => s.peakShape);
  const numPeaks = useAppStore((s) => s.numPeaks);
  const fitMethod = useAppStore((s) => s.fitMethod);
  const useRigid = useAppStore((s) => s.useRigidConstraints);
  const rigid = useAppStore((s) => s.rigidConstraints);

  const { data: presets } = useQuery({ queryKey: ["settings", "presets"], queryFn: getPresets });

  const exportMut = useMutation({
    mutationFn: async () => {
      const r = await exportSettings();
      const name = presetName.trim() || "nitida_preset";
      // Native Save dialog in the desktop app; "cancelled" = user closed it.
      return saveBlob(r.blob, `${name}.json`);
    },
    onSuccess: (result) => {
      if (result === "saved") toast.success("Preset exported");
    },
    onError: (e) => {
      // API errors are already toasted by the axios interceptor (src/api/client.ts);
      // only report what it cannot see — a failed dialog or file write.
      if (axios.isAxiosError(e) && e.response) return;
      toast.error(`Preset export failed: ${e instanceof Error ? e.message : String(e)}`);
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
        toast.success("Settings applied");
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
        toast.success("Preset loaded");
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

  // `rigidConstraints` is keyed by PEAK INDEX, and each entry holds absolute
  // [min, max] bounds for amplitude / position / width — not a symmetric
  // percentage. So there is no single "±x%" to report here; summarise how many
  // peaks carry explicit bounds instead. Peaks with no entry fall back to the
  // backend's own bounds (see _normalize_rigid_constraints in
  // backend/core/fitting.py), which is what "auto bounds" means below.
  const rigidCount = Object.keys(rigid ?? {}).length;
  const constraintSummary = !useRigid
    ? "free"
    : rigidCount === 0
      ? "rigid (auto bounds)"
      : `rigid (${rigidCount} peak${rigidCount === 1 ? "" : "s"} bounded)`;

  // Current configuration rows
  const cfgRows: [string, string][] = [
    ["Background method", bgParams.method === "polynomial" ? `Polynomial deg=${bgParams.degree}` : bgParams.method],
    ["Excluded regions", excluded.length === 0 ? "—" : excluded.map((r) => `${r[0]}-${r[1]}`).join(", ")],
    ["Cosmic ray removal", cosmic ? "enabled" : "disabled"],
    ["Crop range", cropRange[0] == null || cropRange[1] == null ? "full" : `${cropRange[0].toFixed(0)} – ${cropRange[1].toFixed(0)} cm⁻¹`],
    ["Peak shape", peakShape],
    ["Number of peaks", String(numPeaks)],
    ["Fitting engine", fitMethod],
    ["Constraints", constraintSummary],
  ];

  const presetNames = presets ? Object.keys(presets.presets) : [];

  return (
    <div className="space-y-6">
      <PageHead
        eyebrow="Tool"
        title="Settings & export"
        desc="Save or load complete analysis configurations. Share reproducible workflows as JSON."
        actions={
          <>
            <label>
              <input type="file" accept=".json" className="hidden" onChange={onFileChange} />
              <Button
                size="sm"
                variant="outline"
                type="button"
                onClick={(e) => {
                  const input = e.currentTarget.parentElement?.querySelector("input[type=file]") as HTMLInputElement | null;
                  input?.click();
                }}
                disabled={importMut.isPending}
              >
                <Upload className="mr-1.5 h-3.5 w-3.5" /> Import
              </Button>
            </label>
            <Button size="sm" variant="outline" onClick={() => exportMut.mutate()} disabled={exportMut.isPending}>
              <Download className="mr-1.5 h-3.5 w-3.5" /> Export
            </Button>
            <Button size="sm" variant="accent" onClick={() => exportMut.mutate()} disabled={exportMut.isPending}>
              <Save className="mr-1.5 h-3.5 w-3.5" /> Save preset
            </Button>
          </>
        }
      />

      <div className="grid gap-5" style={{ gridTemplateColumns: "1fr 1fr" }}>
        {/* Current configuration */}
        <Panel title="Current configuration" sub="Review">
          <div className="mono" style={{ fontSize: 12 }}>
            {cfgRows.map(([k, v], i) => (
              <div
                key={k}
                className="flex items-center justify-between"
                style={{
                  padding: "10px 0",
                  borderBottom: i < cfgRows.length - 1 ? "1px solid var(--line)" : "none",
                }}
              >
                <span style={{ color: "var(--ink-muted)" }}>{k}</span>
                <span style={{ color: "var(--ink)" }}>{v}</span>
              </div>
            ))}
          </div>

          {pending && (
            <div className="mt-4">
              <div className="eyebrow mb-2">Pending import</div>
              <pre
                style={{
                  maxHeight: 160,
                  overflow: "auto",
                  borderRadius: "var(--radius-sm)",
                  border: "1px solid var(--line)",
                  background: "var(--bg-sunken)",
                  padding: 8,
                  fontSize: 11,
                  fontFamily: "var(--font-mono)",
                }}
              >
                {JSON.stringify(pending, null, 2)}
              </pre>
              <div className="flex gap-2 mt-3">
                <Button size="sm" variant="accent" onClick={() => applyMut.mutate()} disabled={applyMut.isPending}>
                  Apply import
                </Button>
                <Button size="sm" variant="outline" onClick={() => setPending(null)}>
                  Cancel
                </Button>
              </div>
            </div>
          )}
        </Panel>

        {/* Right stack: Presets, Export figure, About */}
        <div className="space-y-5">
          <Panel title="Presets" sub="Materials">
            {presetNames.length === 0 ? (
              <div className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                No built-in presets available.
              </div>
            ) : (
              <div className="grid gap-2" style={{ gridTemplateColumns: "1fr 1fr" }}>
                {(presetNames.length ? presetNames : MATERIAL_ICON_FALLBACK).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => loadPresetMut.mutate(m)}
                    disabled={loadPresetMut.isPending}
                    className="panel text-left cursor-pointer transition-colors hover:border-accent-ink"
                    style={{ padding: 12 }}
                  >
                    <div className="flex items-center gap-2">
                      <div
                        style={{
                          width: 24,
                          height: 24,
                          borderRadius: 4,
                          background: "var(--bg-sunken)",
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                          color: "var(--accent-ink)",
                        }}
                      >
                        <Target className="h-3 w-3" />
                      </div>
                      <span style={{ fontSize: 12, fontWeight: 500, color: "var(--ink)" }}>{m}</span>
                    </div>
                  </button>
                ))}
              </div>
            )}
          </Panel>

          <Panel title="Export figure" sub="Format">
            <div className="grid gap-2" style={{ gridTemplateColumns: "1fr 1fr 1fr" }}>
              {[
                { label: "PNG", hint: "2x res" },
                { label: "SVG", hint: "vector" },
                { label: "HTML", hint: "interactive" },
              ].map((f) => (
                <button
                  key={f.label}
                  type="button"
                  className="panel cursor-pointer text-center transition-colors hover:border-accent-ink"
                  style={{ padding: 16 }}
                  title={`Export figure as ${f.label}`}
                >
                  <div style={{ fontSize: 14, fontWeight: 500, color: "var(--ink)" }}>{f.label}</div>
                  <div className="mono" style={{ fontSize: 10, color: "var(--ink-muted)", marginTop: 2, letterSpacing: "0.04em" }}>
                    {f.hint}
                  </div>
                </button>
              ))}
            </div>
          </Panel>

          <Panel title="Preset filename" sub="Export">
            <div className="field">
              <label>Preset name</label>
              <Input
                value={presetName}
                onChange={(e) => setPresetName(e.target.value)}
                placeholder="nitida_preset"
              />
            </div>
          </Panel>

          <LicensePanel />

          <Panel title="About" sub="Build">
            <div
              className="mono"
              style={{ fontSize: 11, color: "var(--ink-muted)", lineHeight: 1.8 }}
            >
              Nitida v{import.meta.env.VITE_APP_VERSION ?? "2.0.0"}
              <br />
              Local-first Raman analysis suite
              <br />
              © 2026 Michele Zanotti · All rights reserved
              <br />
              <span style={{ color: "var(--accent-ink)" }}>support.nitida@gmail.com</span>
            </div>

            <div
              style={{
                marginTop: 16,
                paddingTop: 14,
                borderTop: "1px solid var(--line)",
                display: "flex",
                justifyContent: "flex-end",
              }}
            >
              <Button
                size="sm"
                variant="outline"
                type="button"
                onClick={async () => {
                  try {
                    await shutdownApp();
                    toast.success("Nitida is closing…");
                    setTimeout(() => window.close(), 500);
                  } catch {
                    toast.error("Could not reach the backend");
                  }
                }}
                title="Stop the Nitida backend and close the app"
              >
                <Power className="mr-1.5 h-3.5 w-3.5" /> Quit Nitida
              </Button>
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}
