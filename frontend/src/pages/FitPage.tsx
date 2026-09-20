import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useMutation, useQueryClient, keepPreviousData } from "@tanstack/react-query";
import axios from "axios";
import { Activity, Play, Download, CheckCircle2, AlertTriangle, Scale, Tag, Star, Loader2, FileSpreadsheet, FileJson, Sheet } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Input } from "@/components/ui/input";
import { Select, SelectTrigger, SelectValue, SelectContent, SelectItem } from "@/components/ui/select";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { Checkbox } from "@/components/ui/checkbox";
import { PageHead } from "@/components/ui/PageHead";
import { NumberInput } from "@/components/common/NumberInput";
import { PeakShapeCard } from "@/components/fit/PeakShapeCard";
import { PeakColorPicker } from "@/components/fit/PeakColorPicker";
import { buildInitialParams } from "@/utils/peakSeed";
import { SliderWithValue } from "@/components/common/SliderWithValue";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { EmptyState } from "@/components/common/EmptyState";

import { useAppStore, type ManualPeak, type PeakSelectionMode } from "@/store/appStore";
import { getDataInfo } from "@/api/data";
import { getSystemStatus } from "@/api/system";
import { getPresets, loadPreset, applySettings } from "@/api/settings";
import { detectPeaks, runFit, getFitResults, compareFits, exportFitResultsXlsx } from "@/api/fitting";
import { getFitPlot, getSpectrumPlot, exportFigure } from "@/api/visualization";
import type { FitMethod, FontSizes, DetectedPeak, PlotlyJSON } from "@/types/api";
import { figureToBlob, withViewState, EXPORT_PRESETS, type PlotlyGraphDivLike } from "@/lib/plotlyExport";
import { saveBlob, saveText } from "@/lib/saveFile";
import { CsvDialectSelect } from "@/components/common/CsvDialectSelect";
import { resolveCsvDialect } from "@/lib/csvDialect";
import {
  buildFitResultsCsv,
  buildFitResultsJson,
  buildFitResultsXlsxRequest,
  fitExportFilename,
  fitExportMeta,
} from "@/utils/fitExport";
import { toast } from "sonner";

export function FitPage() {
  const qc = useQueryClient();
  const { data: info } = useQuery({ queryKey: ["data", "info"], queryFn: getDataInfo });
  const { data: status } = useQuery({ queryKey: ["system", "status"], queryFn: getSystemStatus });

  const fitMethod = useAppStore((s) => s.fitMethod);
  const setFitMethod = useAppStore((s) => s.setFitMethod);
  const peakShape = useAppStore((s) => s.peakShape);
  const setPeakShape = useAppStore((s) => s.setPeakShape);
  const numPeaks = useAppStore((s) => s.numPeaks);
  const setNumPeaks = useAppStore((s) => s.setNumPeaks);
  const mode = useAppStore((s) => s.peakSelectionMode);
  const setMode = useAppStore((s) => s.setPeakSelectionMode);
  const peakSensitivity = useAppStore((s) => s.peakSensitivity);
  const setPeakSensitivity = useAppStore((s) => s.setPeakSensitivity);
  const minPeakWidth = useAppStore((s) => s.minPeakWidth);
  const setMinPeakWidth = useAppStore((s) => s.setMinPeakWidth);
  const manualPeaks = useAppStore((s) => s.manualPeaks);
  const setManualPeaks = useAppStore((s) => s.setManualPeaks);
  const useRigid = useAppStore((s) => s.useRigidConstraints);
  const setUseRigid = useAppStore((s) => s.setUseRigidConstraints);
  const rigidConstraints = useAppStore((s) => s.rigidConstraints);
  const setRigidConstraints = useAppStore((s) => s.setRigidConstraints);
  const literaturePeaks = useAppStore((s) => s.literaturePeaks);
  const pubLabels = useAppStore((s) => s.publicationLabels);
  const setPubLabels = useAppStore((s) => s.setPublicationLabels);
  const pubFonts = useAppStore((s) => s.publicationFonts);
  const setPubFonts = useAppStore((s) => s.setPublicationFonts);
  const pubColors = useAppStore((s) => s.publicationColors);
  const peakColors = useAppStore((s) => s.peakColors);
  const peakFillOpacity = useAppStore((s) => s.peakFillOpacity);
  const setPubColors = useAppStore((s) => s.setPublicationColors);
  const pubLegends = useAppStore((s) => s.publicationLegends);
  const setPubLegends = useAppStore((s) => s.setPublicationLegends);
  const peakAssignments = useAppStore((s) => s.peakAssignments);
  const setPeakAssignment = useAppStore((s) => s.setPeakAssignment);
  const materialName = useAppStore((s) => s.materialName);
  const csvDialectPref = useAppStore((s) => s.csvDialect);
  const [comparison, setComparison] = useState<any>(null);
  // Residual strip under the fit (data − fit). On by default: it is the quickest
  // visual check of fit quality, and the export follows what is on screen.
  const [showResiduals, setShowResiduals] = useState(true);
  // Live Plotly graph div of the fit chart: the PNG/SVG export reads the CURRENT
  // view (zoom of every axis, legend state) from it, so the file is what is on screen.
  const fitGraphDivRef = useRef<PlotlyGraphDivLike | null>(null);
  const [detectedPeaks, setDetectedPeaks] = useState<DetectedPeak[]>([]);
  const [selectedPeakIndices, setSelectedPeakIndices] = useState<Set<number>>(new Set());

  const lmfitAvailable = status?.lmfit_available ?? true;

  useEffect(() => {
    if (!lmfitAvailable && fitMethod === "lmfit") setFitMethod("curve_fit");
  }, [lmfitAvailable, fitMethod, setFitMethod]);

  // Sync manual peaks array size to numPeaks
  useEffect(() => {
    if (mode === "manual") {
      const maxShift = info?.shift_range?.[1] ?? 2000;
      const minShift = info?.shift_range?.[0] ?? 100;
      if (manualPeaks.length !== numPeaks) {
        const next: ManualPeak[] = [];
        for (let i = 0; i < numPeaks; i++) {
          next.push(
            manualPeaks[i] ?? {
              amplitude: 1000,
              position: minShift + ((i + 1) * (maxShift - minShift)) / (numPeaks + 1),
              width: 5,
            },
          );
        }
        setManualPeaks(next);
      }
    }
  }, [numPeaks, mode, manualPeaks, setManualPeaks, info]);

  // Auto peak detection
  const detectMut = useMutation({
    mutationFn: () =>
      detectPeaks({
        prominence: peakSensitivity,
        width: minPeakWidth,
        adaptive: true,
        snr_threshold: 3.0,
      }),
    onSuccess: (r) => {
      setDetectedPeaks(r.peaks);
      setSelectedPeakIndices(new Set(r.peaks.map((_, i) => i)));
    },
  });

  // Shared "re-pull everything" handler so fit-plot always redraws after a fit,
  // even when the user just flips peak shape or tweaks peak selection.
  const onFitSuccess = (data: any) => {
    // Seed fitResults with the mutation response so the UI reflects the new fit
    // immediately (no waiting on the GET /fitting/results roundtrip).
    // The response also carries `fit_context` — method, peak shape and sample point
    // recorded by the backend when the fit ran — which is what the exports label the
    // results with (see `fitExportMeta`); it lives and dies with this cache entry.
    if (data) qc.setQueryData(["fitting", "results"], data);
    // Force an immediate refetch of the fit plot — `refetchQueries` bypasses
    // staleTime and data-equality checks that `invalidateQueries` relies on.
    qc.refetchQueries({ queryKey: ["viz", "fit-plot"] });
    qc.invalidateQueries({ queryKey: ["fitting", "results"] });
    qc.invalidateQueries({ queryKey: ["data", "info"] });
  };

  // Fit
  const fitMut = useMutation({
    mutationFn: () => {
      const initial_params =
        mode === "manual"
          ? buildInitialParams(peakShape, manualPeaks)
          : undefined;
      const peaks =
        mode === "literature"
          ? literaturePeaks.map((p) => ({ position: p.position, assignment: p.assignment }))
          : undefined;
      return runFit({
        num_peaks: numPeaks,
        method: fitMethod,
        peak_shape: peakShape,
        initial_params,
        peaks,
        use_rigid_constraints: useRigid,
        rigid_constraints: useRigid ? rigidConstraintsPayload(rigidConstraints) : undefined,
        max_iterations: 5,
      });
    },
    onSuccess: onFitSuccess,
  });

  // Fit selected detected peaks directly
  const fitSelectedMut = useMutation({
    mutationFn: () => {
      const selected = detectedPeaks.filter((_, i) => selectedPeakIndices.has(i));
      if (selected.length === 0) throw new Error("Select at least one peak");
      return runFit({
        num_peaks: selected.length,
        method: fitMethod,
        peak_shape: peakShape,
        initial_params: buildInitialParams(
          peakShape,
          selected.map((p) => ({
            amplitude: p.height,
            position: p.position,
            width: p.width,
          })),
        ),
        use_rigid_constraints: false,
        max_iterations: 5,
      });
    },
    onSuccess: onFitSuccess,
  });

  const { data: fitResults } = useQuery({
    queryKey: ["fitting", "results"],
    queryFn: getFitResults,
    enabled: !!info?.loaded,
  });

  // Fetch raw fit plot once after fit — cosmetic changes applied client-side
  // (`onFitSuccess` refetches by the ["viz","fit-plot"] prefix, so both variants
  // of the key are refreshed after a new fit.)
  const { data: rawFitPlot } = useQuery({
    queryKey: ["viz", "fit-plot", showResiduals],
    queryFn: () =>
      getFitPlot({
        show_components: true,
        show_residuals: showResiduals,
      }),
    enabled: !!fitResults?.success,
    // Keep the current chart on screen while the other variant loads.
    placeholderData: keepPreviousData,
  });

  // Apply all cosmetic customizations client-side (instant updates, no network)
  const fitPlot = useMemo(() => {
    if (!rawFitPlot) return undefined;
    const fig = structuredClone(rawFitPlot) as any;

    // With the residual strip the figure is a 2-row shared-x subplot: `xaxis` is
    // the tick-less top axis and the visible bottom one is `xaxis2`, so the x
    // label / fonts must go there (`yaxis2` is the residual axis).
    const xKey = fig.layout.xaxis2 ? "xaxis2" : "xaxis";

    // Title & labels
    if (pubLabels.title) {
      fig.layout.title = { ...(fig.layout.title ?? {}), text: pubLabels.title };
    }
    if (pubLabels.xLabel) {
      fig.layout[xKey] = {
        ...(fig.layout[xKey] ?? {}),
        title: { ...(fig.layout[xKey]?.title ?? {}), text: pubLabels.xLabel },
      };
    }
    if (pubLabels.yLabel) {
      fig.layout.yaxis = {
        ...(fig.layout.yaxis ?? {}),
        title: { ...(fig.layout.yaxis?.title ?? {}), text: pubLabels.yLabel },
      };
    }

    // Fonts
    if (fig.layout.title) {
      fig.layout.title.font = { ...(fig.layout.title.font ?? {}), size: pubFonts.title };
    }
    for (const key of [xKey, "yaxis", "yaxis2"]) {
      const axis = fig.layout[key];
      if (!axis) continue;
      if (axis.title) {
        axis.title.font = { ...(axis.title.font ?? {}), size: pubFonts.axes };
      }
      axis.tickfont = { ...(axis.tickfont ?? {}), size: pubFonts.ticks };
    }
    if (fig.layout.legend) {
      fig.layout.legend.font = { ...(fig.layout.legend.font ?? {}), size: pubFonts.legend };
    }

    // Colors & legend names — applied to traces by their original name.
    // Per-peak colors come from the user's palette (or explicit color picker);
    // fill style controls whether the area under the peak is a flat tint or a
    // gradient that brightens towards the peak top.
    const hexToRgb = (hex: string): [number, number, number] => {
      const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex);
      if (!m) return [0, 0, 0];
      return [parseInt(m[1], 16), parseInt(m[2], 16), parseInt(m[3], 16)];
    };
    const rgba = (c: string, a: number): string => {
      if (c.startsWith("rgb")) return c;
      const [r, g, b] = hexToRgb(c);
      return `rgba(${r}, ${g}, ${b}, ${a})`;
    };

    for (const trace of fig.data ?? []) {
      if (trace.name === "Data") {
        if (pubColors.data) {
          trace.marker = { ...(trace.marker ?? {}), color: pubColors.data };
        }
        if (pubLegends.data) trace.name = pubLegends.data;
      }
      if (trace.name === "Total Fit") {
        if (pubColors.fit) {
          trace.line = { ...(trace.line ?? {}), color: pubColors.fit };
        }
        if (pubLegends.fit) trace.name = pubLegends.fit;
      }
      if (trace.name === "Background") {
        if (pubLegends.background) trace.name = pubLegends.background;
      }
      // Peak assignments — update trace names and apply per-peak color + fill
      const peakMatch = trace.name?.match(/^Peak (\d+)$/);
      if (peakMatch) {
        const idx = parseInt(peakMatch[1], 10) - 1;
        const customColor = peakColors[idx];
        if (customColor) {
          trace.line = { ...(trace.line ?? {}), color: customColor };
          trace.fill = trace.fill ?? "tozeroy";
          trace.fillcolor = rgba(customColor, peakFillOpacity);
        }
        if (peakAssignments[idx]) trace.name = peakAssignments[idx];
      }
    }

    // Update annotation texts with peak assignments
    for (const ann of fig.layout?.annotations ?? []) {
      if (typeof ann.text !== "string") continue;
      const annMatch = ann.text.match(/^Peak (\d+)<br>/);
      if (annMatch) {
        const idx = parseInt(annMatch[1], 10) - 1;
        if (peakAssignments[idx]) {
          ann.text = ann.text.replace(/^Peak \d+/, peakAssignments[idx]);
        }
      }
    }

    return fig;
  }, [rawFitPlot, pubLabels, pubFonts, pubColors, pubLegends, peakAssignments, peakColors, peakFillOpacity]);

  // Spectrum preview (shown before fitting)
  const { data: previewPlot } = useQuery({
    queryKey: ["viz", "spectrum-plot", "fit-preview"],
    queryFn: () => getSpectrumPlot({ show_processed: true }),
    enabled: !!info?.loaded,
  });

  // Augment spectrum plot with detected peak markers.
  const augmentedPreview = useMemo(() => {
    if (!previewPlot) return undefined;
    if (detectedPeaks.length === 0) return previewPlot;

    const fig = structuredClone(previewPlot) as PlotlyJSON & { data: unknown[] };

    // Unselected peaks — dimmed open diamonds
    const unselected = detectedPeaks.filter((_, i) => !selectedPeakIndices.has(i));
    if (unselected.length > 0) {
      fig.data.push({
        type: "scatter",
        mode: "markers",
        x: unselected.map((p) => p.position),
        y: unselected.map((p) => p.height),
        marker: {
          symbol: "diamond-open",
          size: 9,
          color: "#9ca3af",
          line: { width: 1.5, color: "#6b7280" },
        },
        name: "Unselected",
        showlegend: false,
      });
    }

    // Selected peaks — filled stars
    const selected = detectedPeaks.filter((_, i) => selectedPeakIndices.has(i));
    if (selected.length > 0) {
      fig.data.push({
        type: "scatter",
        mode: "markers",
        x: selected.map((p) => p.position),
        y: selected.map((p) => p.height),
        marker: {
          symbol: "star",
          size: 14,
          color: "#f59e0b",
          line: { width: 1, color: "#92400e" },
        },
        name: `Selected (${selected.length})`,
        showlegend: true,
      });
    }

    return fig;
  }, [previewPlot, detectedPeaks, selectedPeakIndices]);

  // Compare methods (runs both lmfit and curve_fit side-by-side)
  const compareMut = useMutation({
    mutationFn: () =>
      compareFits({
        num_peaks: numPeaks,
        method: fitMethod,
        peak_shape: peakShape,
        max_iterations: 5,
      }),
    onSuccess: (r) => {
      setComparison(r);
    },
  });

  // Presets
  const { data: presets } = useQuery({ queryKey: ["settings", "presets"], queryFn: getPresets });
  const loadPresetMut = useMutation({
    mutationFn: (name: string) => loadPreset(name),
    onSuccess: async () => {
      await applySettings();
      qc.invalidateQueries({ queryKey: ["settings"] });
      qc.invalidateQueries({ queryKey: ["data"] });
    },
  });

  // API errors are already toasted by the axios interceptor (src/api/client.ts);
  // report only what it cannot see (render / dialog / file-write failures).
  const toastExportError = (what: string, e: unknown) => {
    if (axios.isAxiosError(e) && e.response) return;
    toast.error(`${what} failed: ${e instanceof Error ? e.message : String(e)}`);
  };

  // Figure export. PNG/SVG are rendered here in the webview from the figure on
  // screen (so they carry the peak colours, legend names and residual strip);
  // the server-side kaleido path returned HTTP 500 in the bundled app.
  // HTML stays a server rebuild. "cancelled" = the user closed the Save dialog.
  const exportMut = useMutation({
    mutationFn: async ({ format }: { format: "png" | "svg" | "html" }) => {
      if (format === "html") {
        const { blob, filename } = await exportFigure("fit", "html", {
          title: pubLabels.title,
          x_label: pubLabels.xLabel,
          y_label: pubLabels.yLabel,
          fonts: pubFonts,
          data_color: pubColors.data,
          fit_color: pubColors.fit,
          show_components: true,
          show_residuals: showResiduals,
        });
        return saveBlob(blob, filename);
      }
      if (!fitPlot) throw new Error("the fit figure is not ready yet");
      const preset = fitPlot.layout?.yaxis2 ? EXPORT_PRESETS.fitWithResiduals : EXPORT_PRESETS.fit;
      // WYSIWYG: the publication-styled figure + the view the user set up on the
      // chart (x AND y of both panels). Not zoomed → the full figure.
      const blob = await figureToBlob(withViewState(fitPlot, fitGraphDivRef.current), format, preset);
      return saveBlob(blob, `nitida_fit.${format}`);
    },
    onSuccess: (result, { format }) => {
      if (result === "saved") toast.success(`Figure saved (${format.toUpperCase()})`);
    },
    onError: (e) => toastExportError("Figure export", e),
  });

  // Fit results table → CSV / JSON, built client-side from the fit response, so it
  // works for single spectra and collections too (no Map Analysis needed); XLSX is
  // built by the backend (real numeric cells: a comma CSV opens as ONE column in an
  // Excel whose list separator is ";" — Belgium, Italy, …).
  const exportResultsMut = useMutation({
    mutationFn: async (kind: "csv" | "json" | "xlsx") => {
      if (!fitResults?.success) throw new Error("no fit results yet");
      // Labelled with what was ACTUALLY fitted (`fitResults.fit_context`, recorded by
      // the backend at fit time) — not with the selectors / sample point as they are
      // now, which the user can change without refitting.
      const meta = fitExportMeta(
        fitResults,
        {
          method: fitMethod,
          peakShape,
          sampleCoords: info?.sample_coords ?? null,
          dataMode: info?.data_mode ?? null,
        },
        peakAssignments,
      );
      if (kind === "xlsx") {
        const blob = await exportFitResultsXlsx(buildFitResultsXlsxRequest(fitResults, meta, materialName));
        return saveBlob(blob, fitExportFilename(meta, "xlsx"));
      }
      return kind === "csv"
        // Same separator (and BOM) as the map export, resolved from the system
        // locale unless the user pinned one in Map ▸ Export.
        ? saveText(
            buildFitResultsCsv(fitResults, meta, resolveCsvDialect(csvDialectPref)),
            fitExportFilename(meta, "csv"),
            "text/csv;charset=utf-8",
          )
        : saveText(buildFitResultsJson(fitResults, meta), fitExportFilename(meta, "json"), "application/json");
    },
    onSuccess: (result, kind) => {
      if (result === "saved") toast.success(`Fit results saved (${kind.toUpperCase()})`);
    },
    onError: (e) => toastExportError("Fit results export", e),
  });

  if (!info?.loaded) {
    return (
      <EmptyState
        icon={Activity}
        title="Load a dataset first"
        description="Peak fitting requires data. Go back to the Data tab to upload a file."
      />
    );
  }

  return (
    <div className="space-y-6">
      <PageHead
        eyebrow="Step 04 · Deconvolution"
        title="Peak fitting"
        desc="Fit Lorentzian, Gaussian, or pseudo-Voigt peaks to the current sample spectrum. Use lmfit for robust convergence or curve_fit for speed."
        actions={
          <>
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                setMode("auto");
                detectMut.mutate();
              }}
              disabled={detectMut.isPending}
              title="Auto-detect peaks with the current sensitivity settings"
            >
              {detectMut.isPending ? (
                <><Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" /> Detecting…</>
              ) : (
                <>Auto-detect</>
              )}
            </Button>
            <Button
              variant="accent"
              size="sm"
              onClick={() => fitMut.mutate()}
              disabled={fitMut.isPending}
              className={fitResults?.success ? "" : "guide-glow"}
            >
              {fitMut.isPending ? (
                <><Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" /> Fitting…</>
              ) : (
                <>Run fit</>
              )}
            </Button>
          </>
        }
      />
        <div className="grid gap-6 lg:grid-cols-[400px_1fr]">
          <div className="space-y-4">
            {/* Method — radio cards, matches Background Method panel */}
            <section className="panel">
              <header>
                <h3>Fitting method</h3>
                <span className="panel-sub">Engine</span>
              </header>
              <div className="panel-body space-y-2">
                {[
                  { v: "lmfit" as FitMethod, name: "Enhanced (lmfit)", hint: lmfitAvailable ? "Robust convergence, preferred" : "— not installed", disabled: !lmfitAvailable },
                  { v: "curve_fit" as FitMethod, name: "Standard (scipy curve_fit)", hint: "Fast, no extra deps" },
                ].map((o) => {
                  const active = fitMethod === o.v;
                  return (
                    <button
                      key={o.v}
                      type="button"
                      onClick={() => !o.disabled && setFitMethod(o.v)}
                      disabled={o.disabled}
                      className="w-full text-left cursor-pointer transition-all disabled:opacity-40 disabled:cursor-not-allowed"
                      style={{
                        padding: "10px 12px",
                        borderRadius: "var(--radius-sm)",
                        border: `1px solid ${active ? "var(--accent)" : "var(--line)"}`,
                        background: active ? "color-mix(in oklch, var(--accent) 10%, var(--panel-bg))" : "var(--panel-bg)",
                        display: "flex",
                        alignItems: "center",
                        gap: 10,
                      }}
                    >
                      <span
                        style={{
                          width: 14,
                          height: 14,
                          borderRadius: "50%",
                          border: `2px solid ${active ? "var(--accent)" : "var(--line-strong)"}`,
                          position: "relative",
                          flexShrink: 0,
                        }}
                      >
                        {active && (
                          <span
                            style={{ position: "absolute", inset: 2, background: "var(--accent)", borderRadius: "50%" }}
                          />
                        )}
                      </span>
                      <span className="flex-1">
                        <span style={{ display: "block", fontSize: 13, fontWeight: 500, color: "var(--ink)" }}>{o.name}</span>
                        <span className="mono" style={{ display: "block", fontSize: 10, color: "var(--ink-muted)", letterSpacing: "0.04em" }}>
                          {o.hint}
                        </span>
                      </span>
                    </button>
                  );
                })}
              </div>
            </section>

            {/* Peak shape */}
            <PeakShapeCard value={peakShape} onChange={setPeakShape} />

            {/* Peak selection mode — radio cards */}
            <section className="panel">
              <header>
                <h3>Peak selection</h3>
                <span className="panel-sub">Source</span>
              </header>
              <div className="panel-body space-y-4">
                <div className="space-y-2">
                  {([
                    { v: "auto" as PeakSelectionMode, name: "Auto-detect from spectrum", hint: "prominence-based" },
                    { v: "manual" as PeakSelectionMode, name: "Manual input", hint: "set position & width" },
                    ...(literaturePeaks.length > 0 ? [{ v: "literature" as PeakSelectionMode, name: `Literature (${literaturePeaks.length})`, hint: "from AI assistant" }] : []),
                  ]).map((o) => {
                    const active = mode === o.v;
                    return (
                      <button
                        key={o.v}
                        type="button"
                        onClick={() => setMode(o.v)}
                        className="w-full text-left cursor-pointer transition-all"
                        style={{
                          padding: "10px 12px",
                          borderRadius: "var(--radius-sm)",
                          border: `1px solid ${active ? "var(--accent)" : "var(--line)"}`,
                          background: active ? "color-mix(in oklch, var(--accent) 10%, var(--panel-bg))" : "var(--panel-bg)",
                          display: "flex",
                          alignItems: "center",
                          gap: 10,
                        }}
                      >
                        <span
                          style={{
                            width: 14,
                            height: 14,
                            borderRadius: "50%",
                            border: `2px solid ${active ? "var(--accent)" : "var(--line-strong)"}`,
                            position: "relative",
                            flexShrink: 0,
                          }}
                        >
                          {active && (
                            <span
                              style={{ position: "absolute", inset: 2, background: "var(--accent)", borderRadius: "50%" }}
                            />
                          )}
                        </span>
                        <span className="flex-1">
                          <span style={{ display: "block", fontSize: 13, fontWeight: 500, color: "var(--ink)" }}>{o.name}</span>
                          <span className="mono" style={{ display: "block", fontSize: 10, color: "var(--ink-muted)", letterSpacing: "0.04em" }}>
                            {o.hint}
                          </span>
                        </span>
                      </button>
                    );
                  })}
                </div>

                <div>
                  <Label className="text-xs">Number of peaks</Label>
                  <NumberInput value={numPeaks} onChange={setNumPeaks} min={1} max={10} step={1} />
                </div>

                {mode === "auto" && (
                  <>
                    <SliderWithValue
                      label="Detection sensitivity (prominence)"
                      value={peakSensitivity}
                      onChange={setPeakSensitivity}
                      min={0.01}
                      max={1.0}
                      step={0.01}
                      precision={2}
                    />
                    <div>
                      <Label className="text-xs">Min peak width (cm⁻¹)</Label>
                      <NumberInput
                        value={minPeakWidth}
                        onChange={setMinPeakWidth}
                        min={1}
                        max={50}
                        step={0.5}
                        precision={1}
                      />
                    </div>
                    <Button
                      variant="outline"
                      size="sm"
                      className="w-full"
                      onClick={() => detectMut.mutate()}
                      disabled={detectMut.isPending}
                    >
                      {detectMut.isPending ? <><Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" /> Detecting…</> : "Detect peaks"}
                    </Button>
                  </>
                )}

                {mode === "manual" && (
                  <div className="space-y-2 border-t pt-3">
                    {manualPeaks.map((p, i) => (
                      <ManualPeakRow
                        key={i}
                        index={i}
                        peak={p}
                        onChange={(next) => {
                          const cp = [...manualPeaks];
                          cp[i] = next;
                          setManualPeaks(cp);
                        }}
                      />
                    ))}
                  </div>
                )}
              </div>
            </section>

            {/* Rigid constraints */}
            <Card>
              <CardHeader className="pb-3">
                <div className="flex items-center justify-between">
                  <CardTitle className="text-base">Rigid constraints</CardTitle>
                  <Checkbox checked={useRigid} onCheckedChange={(v) => setUseRigid(v === true)} />
                </div>
                <CardDescription>
                  Enforce bounds on amplitude, position, and width for each peak.
                </CardDescription>
              </CardHeader>
              {useRigid && mode === "manual" && (
                <CardContent className="space-y-3">
                  {manualPeaks.map((p, i) => {
                    const rc = rigidConstraints[i] ?? {
                      amplitude: [0, p.amplitude * 1.5],
                      position: [p.position - 10, p.position + 10],
                      width: [p.width * 0.5, p.width * 2],
                    };
                    return (
                      <details
                        key={i}
                        className="rounded-md border bg-muted/20 p-3 text-sm [&[open]>summary]:mb-3"
                      >
                        <summary className="cursor-pointer font-medium">Peak {i + 1}</summary>
                        <div className="grid grid-cols-2 gap-2">
                          <LabeledRange
                            label="Amp"
                            value={rc.amplitude}
                            onChange={(v) =>
                              setRigidConstraints({ ...rigidConstraints, [i]: { ...rc, amplitude: v } })
                            }
                          />
                          <LabeledRange
                            label="Pos"
                            value={rc.position}
                            onChange={(v) =>
                              setRigidConstraints({ ...rigidConstraints, [i]: { ...rc, position: v } })
                            }
                          />
                          <LabeledRange
                            label="Width"
                            value={rc.width}
                            onChange={(v) =>
                              setRigidConstraints({ ...rigidConstraints, [i]: { ...rc, width: v } })
                            }
                          />
                        </div>
                      </details>
                    );
                  })}
                </CardContent>
              )}
            </Card>

            {/* Presets */}
            <Card>
              <CardHeader>
                <CardTitle className="text-base">Material presets</CardTitle>
              </CardHeader>
              <CardContent>
                <Select
                  onValueChange={(v) => loadPresetMut.mutate(v)}
                >
                  <SelectTrigger>
                    <SelectValue placeholder="Select a preset…" />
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
              </CardContent>
            </Card>

            <Button size="lg" className={"w-full" + (!fitResults?.success ? " guide-glow" : "")} onClick={() => fitMut.mutate()} disabled={fitMut.isPending}>
              {fitMut.isPending ? (
                <><Loader2 className="mr-2 h-4 w-4 animate-spin" /> Fitting…</>
              ) : (
                <><Play className="mr-2 h-4 w-4" /> Fit peaks</>
              )}
            </Button>

            <Button
              size="sm"
              variant="outline"
              className="w-full"
              onClick={() => compareMut.mutate()}
              disabled={compareMut.isPending}
            >
              <Scale className="mr-2 h-3.5 w-3.5" />
              {compareMut.isPending ? "Comparing…" : "Compare lmfit vs curve_fit"}
            </Button>
          </div>

          <div className="space-y-4">
            {comparison && (
              <Card>
                <CardHeader>
                  <CardTitle className="flex items-center gap-2 text-base">
                    <Scale className="h-4 w-4" /> Method comparison
                  </CardTitle>
                  <CardDescription>
                    Side-by-side results from <code>curve_fit</code> (3-tier multi-start) and{" "}
                    <code>lmfit</code> (5 algorithms). Pick the winner and click "Fit peaks" again
                    to make it the active result.
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="grid gap-3 md:grid-cols-2">
                    {["curve_fit", "lmfit"].map((key) => {
                      const m = (comparison as any)[key];
                      if (!m) return null;
                      return (
                        <div
                          key={key}
                          className="rounded-md border bg-muted/20 p-3 text-sm"
                        >
                          <p className="mb-1 text-xs uppercase text-muted-foreground">{key}</p>
                          <div className="font-mono text-xs space-y-0.5">
                            <div>R² = {m.r_squared?.toFixed(4) ?? "—"}</div>
                            <div>RMSE = {m.rmse?.toFixed(3) ?? "—"}</div>
                            <div>time = {m.time?.toFixed(2) ?? "—"} s</div>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </CardContent>
              </Card>
            )}
            {fitResults?.success ? (
              <>
                <Card>
                  <CardHeader>
                    <div className="flex items-center justify-between">
                      <CardTitle className="flex items-center gap-2 text-base">
                        <CheckCircle2 className="h-4 w-4 text-green-500" />
                        Fit results
                      </CardTitle>
                      <div className="flex flex-wrap items-center justify-end gap-x-4 gap-y-2">
                        <div className="flex gap-4 text-sm">
                          <span className="font-mono">R² = {fitResults.r_squared?.toFixed(4) ?? "—"}</span>
                          {fitResults.redchi && (
                            <span className="font-mono text-muted-foreground">
                              χ² = {fitResults.redchi.toFixed(3)}
                            </span>
                          )}
                        </div>
                        <div className="flex gap-1.5">
                          <Button
                            size="sm"
                            variant="outline"
                            title="Save the fit results table (one row per peak) as CSV"
                            disabled={exportResultsMut.isPending}
                            onClick={() => exportResultsMut.mutate("csv")}
                          >
                            <FileSpreadsheet className="h-3.5 w-3.5 mr-1" /> CSV
                          </Button>
                          <Button
                            size="sm"
                            variant="outline"
                            title="Save the fit results (peaks, statistics, raw parameters) as JSON"
                            disabled={exportResultsMut.isPending}
                            onClick={() => exportResultsMut.mutate("json")}
                          >
                            <FileJson className="h-3.5 w-3.5 mr-1" /> JSON
                          </Button>
                          <Button
                            size="sm"
                            variant="outline"
                            title="Save the fit results as an Excel workbook (sheets: Peaks, Fit info). Opens correctly whatever your regional decimal / list separators are — use it if the CSV shows up in a single column."
                            disabled={exportResultsMut.isPending}
                            onClick={() => exportResultsMut.mutate("xlsx")}
                          >
                            <Sheet className="h-3.5 w-3.5 mr-1" /> XLSX
                          </Button>
                        </div>
                        {/* The separator is a global, persisted preference, so it has to be
                            visible and changeable here too — a user who never runs a map
                            analysis never sees the Map ▸ Export panel. */}
                        <CsvDialectSelect compact />
                      </div>
                    </div>
                  </CardHeader>
                  <CardContent>
                    {fitResults.peaks.length > 0 && (
                      <div className="overflow-x-auto">
                        <table className="w-full text-sm">
                          <thead className="border-b text-xs uppercase text-muted-foreground">
                            <tr>
                              <th className="pb-2 text-left">Peak</th>
                              <th className="pb-2 text-right">Position (cm⁻¹)</th>
                              <th className="pb-2 text-right">Amplitude</th>
                              <th className="pb-2 text-right">FWHM (cm⁻¹)</th>
                            </tr>
                          </thead>
                          <tbody className="font-mono">
                            {fitResults.peaks.map((pk, i) => (
                              <tr key={i} className="border-b border-border/40">
                                <td className="py-1.5 font-sans">{i + 1}</td>
                                <td className="py-1.5 text-right">{pk.position.toFixed(2)}</td>
                                <td className="py-1.5 text-right">{pk.amplitude.toFixed(2)}</td>
                                <td className="py-1.5 text-right">{pk.fwhm.toFixed(2)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                    {fitResults.stats && (
                      <details className="mt-3 rounded-md bg-muted/20 p-3 text-xs">
                        <summary className="cursor-pointer">Fit statistics</summary>
                        <div className="mt-2 grid grid-cols-2 gap-1 font-mono">
                          {Object.entries(fitResults.stats).map(([k, v]) => (
                            <div key={k}>
                              <span className="text-muted-foreground">{k}: </span>
                              <span>{typeof v === "number" ? v.toFixed(4) : String(v)}</span>
                            </div>
                          ))}
                        </div>
                      </details>
                    )}
                  </CardContent>
                </Card>

                <Card>
                  <CardHeader className="flex-row items-center justify-between">
                    <div>
                      <CardTitle className="text-base">Publication figure</CardTitle>
                      <CardDescription>Customize labels, fonts and colors then export.</CardDescription>
                    </div>
                    <div className="flex gap-1.5">
                      <Button
                        size="sm"
                        variant="outline"
                        disabled={!fitPlot || exportMut.isPending}
                        onClick={() => exportMut.mutate({ format: "png" })}
                      >
                        {exportMut.isPending ? (
                          <Loader2 className="h-3.5 w-3.5 mr-1 animate-spin" />
                        ) : (
                          <Download className="h-3.5 w-3.5 mr-1" />
                        )}{" "}
                        PNG
                      </Button>
                      <Button
                        size="sm"
                        variant="outline"
                        disabled={!fitPlot || exportMut.isPending}
                        onClick={() => exportMut.mutate({ format: "svg" })}
                      >
                        SVG
                      </Button>
                      <Button
                        size="sm"
                        variant="outline"
                        disabled={!fitPlot || exportMut.isPending}
                        onClick={() => exportMut.mutate({ format: "html" })}
                      >
                        HTML
                      </Button>
                    </div>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <div className="grid grid-cols-3 gap-3">
                      <div>
                        <Label className="text-xs">Title</Label>
                        <Input value={pubLabels.title} onChange={(e) => setPubLabels({ title: e.target.value })} placeholder="e.g. $I_D/I_G$" />
                      </div>
                      <div>
                        <Label className="text-xs">X label</Label>
                        <Input value={pubLabels.xLabel} onChange={(e) => setPubLabels({ xLabel: e.target.value })} />
                      </div>
                      <div>
                        <Label className="text-xs">Y label</Label>
                        <Input value={pubLabels.yLabel} onChange={(e) => setPubLabels({ yLabel: e.target.value })} />
                      </div>
                    </div>
                    <FontSlidersRow fonts={pubFonts} onChange={setPubFonts} />
                    <div className="flex items-center gap-4">
                      <div className="flex items-center gap-2">
                        <Label className="text-xs">Data</Label>
                        <input
                          type="color"
                          value={pubColors.data}
                          onChange={(e) => setPubColors({ data: e.target.value })}
                          className="h-7 w-10 rounded border cursor-pointer"
                        />
                      </div>
                      <div className="flex items-center gap-2">
                        <Label className="text-xs">Fit</Label>
                        <input
                          type="color"
                          value={pubColors.fit}
                          onChange={(e) => setPubColors({ fit: e.target.value })}
                          className="h-7 w-10 rounded border cursor-pointer"
                        />
                      </div>
                      <div className="ml-auto flex items-center gap-2">
                        <Checkbox
                          id="fit-show-residuals"
                          checked={showResiduals}
                          onCheckedChange={(v) => setShowResiduals(v === true)}
                        />
                        <Label htmlFor="fit-show-residuals" className="text-xs cursor-pointer">
                          Show residuals (data − fit)
                        </Label>
                      </div>
                    </div>

                    {/* Legend names */}
                    <details className="rounded-md border bg-muted/10 p-3">
                      <summary className="cursor-pointer text-sm font-medium">
                        Legend names
                      </summary>
                      <div className="mt-3 grid grid-cols-2 gap-2">
                        <div>
                          <Label className="text-xs">Data trace</Label>
                          <Input
                            value={pubLegends.data}
                            onChange={(e) => setPubLegends({ data: e.target.value })}
                          />
                        </div>
                        <div>
                          <Label className="text-xs">Fit trace</Label>
                          <Input
                            value={pubLegends.fit}
                            onChange={(e) => setPubLegends({ fit: e.target.value })}
                          />
                        </div>
                        <div className="col-span-2">
                          <Label className="text-xs">Background trace</Label>
                          <Input
                            value={pubLegends.background}
                            onChange={(e) => setPubLegends({ background: e.target.value })}
                          />
                        </div>
                      </div>
                    </details>

                    {/* Peak colors + fill style — palette presets & per-peak picker */}
                    <PeakColorPicker numPeaks={fitResults?.peaks?.length ?? numPeaks} />

                    {/* Peak assignments */}
                    {fitResults?.peaks?.length > 0 && (
                      <details className="rounded-md border bg-muted/10 p-3">
                        <summary className="cursor-pointer text-sm font-medium flex items-center gap-2">
                          <Tag className="h-3.5 w-3.5" />
                          Peak assignments
                        </summary>
                        <div className="mt-3 space-y-2">
                          {fitResults.peaks.map((pk, i) => (
                            <div key={i} className="flex items-center gap-2">
                              <Label className="w-28 text-xs">
                                Peak {i + 1}
                                <span className="text-muted-foreground">
                                  {" "}
                                  ({pk.position.toFixed(0)} cm⁻¹)
                                </span>
                              </Label>
                              <Input
                                value={peakAssignments[i] ?? ""}
                                placeholder={`e.g. ${i === 0 ? "D band" : i === 1 ? "G band" : ""}`}
                                onChange={(e) => setPeakAssignment(i, e.target.value)}
                              />
                            </div>
                          ))}
                        </div>
                      </details>
                    )}

                    <PlotlyChart
                      figure={fitPlot}
                      height={fitPlot?.layout?.yaxis2 ? 680 : 560}
                      graphDivRef={fitGraphDivRef}
                    />
                  </CardContent>
                </Card>
              </>
            ) : (
              <div className="space-y-4">
                {augmentedPreview ? (
                  <Card>
                    <CardHeader>
                      <CardTitle className="text-base">Spectrum preview</CardTitle>
                      <CardDescription>
                        {mode === "manual"
                          ? `Click on the spectrum to place peaks (${manualPeaks.length} of ${numPeaks})`
                          : detectedPeaks.length > 0
                            ? `${detectedPeaks.length} peaks detected. Select below to include in fit.`
                            : "Configure parameters on the left and detect or place peaks."}
                      </CardDescription>
                    </CardHeader>
                    <CardContent>
                      <PlotlyChart
                        figure={(() => {
                          if (mode !== "manual" || manualPeaks.length === 0) return augmentedPreview;
                          const fig = structuredClone(augmentedPreview) as any;
                          fig.data.push({
                            type: "scatter", mode: "markers",
                            x: manualPeaks.map((p) => p.position),
                            y: manualPeaks.map((p) => p.amplitude),
                            marker: { symbol: "diamond", size: 12, color: "#8b5cf6",
                                      line: { width: 1.5, color: "#5b21b6" } },
                            name: "Manual peaks",
                            showlegend: true,
                          });
                          return fig;
                        })()}
                        height={440}
                        onPointClick={mode === "manual" ? (pt) => {
                          const idx = manualPeaks.findIndex(
                            (p) => p.amplitude === 1000 && Math.abs(p.position - (info?.shift_range?.[0] ?? 100) - ((manualPeaks.indexOf(p) + 1) * ((info?.shift_range?.[1] ?? 2000) - (info?.shift_range?.[0] ?? 100)) / (numPeaks + 1))) < 1
                          );
                          const targetIdx = idx >= 0 ? idx : manualPeaks.length < numPeaks ? manualPeaks.length : manualPeaks.length - 1;
                          const next = [...manualPeaks];
                          next[targetIdx] = { amplitude: pt.y, position: pt.x, width: 5 };
                          setManualPeaks(next);
                        } : undefined}
                      />
                    </CardContent>
                  </Card>
                ) : (
                  <EmptyState
                    icon={AlertTriangle}
                    title="No fit yet"
                    description="Configure parameters on the left and hit 'Fit peaks'."
                  />
                )}
                {detectedPeaks.length > 0 && (
                  <Card>
                    <CardHeader>
                      <div className="flex items-center justify-between">
                        <div>
                          <CardTitle className="text-base">Detected peaks</CardTitle>
                          <CardDescription>
                            Select which peaks to include. Stars on the plot mark selected peaks.
                          </CardDescription>
                        </div>
                        <Button
                          variant="ghost"
                          size="sm"
                          onClick={() => {
                            if (selectedPeakIndices.size === detectedPeaks.length) {
                              setSelectedPeakIndices(new Set());
                            } else {
                              setSelectedPeakIndices(new Set(detectedPeaks.map((_, i) => i)));
                            }
                          }}
                        >
                          {selectedPeakIndices.size === detectedPeaks.length
                            ? "Deselect all"
                            : "Select all"}
                        </Button>
                      </div>
                    </CardHeader>
                    <CardContent className="space-y-3">
                      <div className="space-y-1">
                        {detectedPeaks.map((peak, i) => {
                          const checked = selectedPeakIndices.has(i);
                          return (
                            <div
                              key={i}
                              className={`flex items-center justify-between rounded px-3 py-2 cursor-pointer transition-colors ${
                                checked
                                  ? "bg-amber-50 dark:bg-amber-900/20"
                                  : "hover:bg-muted/50 opacity-60"
                              }`}
                              onClick={() => {
                                const next = new Set(selectedPeakIndices);
                                if (next.has(i)) next.delete(i);
                                else next.add(i);
                                setSelectedPeakIndices(next);
                              }}
                            >
                              <div className="flex items-center gap-2">
                                <Checkbox
                                  checked={checked}
                                  onCheckedChange={() => {
                                    const next = new Set(selectedPeakIndices);
                                    if (next.has(i)) next.delete(i);
                                    else next.add(i);
                                    setSelectedPeakIndices(next);
                                  }}
                                />
                                {checked && (
                                  <Star className="h-3.5 w-3.5 text-amber-500 fill-amber-500" />
                                )}
                                <span className="font-mono text-sm">
                                  {peak.position.toFixed(1)} cm⁻¹
                                </span>
                              </div>
                              <span className="text-xs text-muted-foreground">
                                h={peak.height.toFixed(0)} w={peak.width.toFixed(1)}
                              </span>
                            </div>
                          );
                        })}
                      </div>
                      <div className="flex gap-2 pt-1">
                        <Button
                          size="sm"
                          className="flex-1"
                          onClick={() => fitSelectedMut.mutate()}
                          disabled={
                            selectedPeakIndices.size === 0 ||
                            fitSelectedMut.isPending
                          }
                        >
                          <Play className="mr-1.5 h-3.5 w-3.5" />
                          {fitSelectedMut.isPending
                            ? "Fitting…"
                            : `Fit selected (${selectedPeakIndices.size})`}
                        </Button>
                        <Button
                          size="sm"
                          variant="outline"
                          className="flex-1"
                          onClick={() => {
                            const selected = detectedPeaks.filter((_, i) =>
                              selectedPeakIndices.has(i),
                            );
                            if (selected.length === 0) {
                              toast.error("Select at least one peak");
                              return;
                            }
                            setNumPeaks(selected.length);
                            setManualPeaks(
                              selected.map((p) => ({
                                amplitude: p.height,
                                position: p.position,
                                width: p.width,
                              })),
                            );
                            setMode("manual");
                          }}
                          disabled={selectedPeakIndices.size === 0}
                        >
                          Send to manual
                        </Button>
                      </div>
                    </CardContent>
                  </Card>
                )}
              </div>
            )}
          </div>
        </div>
    </div>
  );
}

function ManualPeakRow({
  index,
  peak,
  onChange,
}: {
  index: number;
  peak: ManualPeak;
  onChange: (p: ManualPeak) => void;
}) {
  return (
    <div className="rounded-md border bg-background p-2">
      <p className="mb-1 text-xs font-semibold text-muted-foreground">Peak {index + 1}</p>
      <div className="grid grid-cols-3 gap-2">
        <div>
          <Label className="text-xs">Amp</Label>
          <NumberInput
            value={peak.amplitude}
            onChange={(amplitude) => onChange({ ...peak, amplitude })}
            min={0}
          />
        </div>
        <div>
          <Label className="text-xs">Position</Label>
          <NumberInput
            value={peak.position}
            onChange={(position) => onChange({ ...peak, position })}
          />
        </div>
        <div>
          <Label className="text-xs">Width</Label>
          <NumberInput
            value={peak.width}
            onChange={(width) => onChange({ ...peak, width })}
            min={0.1}
          />
        </div>
      </div>
    </div>
  );
}

function LabeledRange({
  label,
  value,
  onChange,
}: {
  label: string;
  value: [number, number];
  onChange: (v: [number, number]) => void;
}) {
  return (
    <div className="col-span-2">
      <Label className="text-xs">{label}</Label>
      <div className="flex items-center gap-1">
        <NumberInput
          value={value[0]}
          onChange={(v) => onChange([v, value[1]])}
          className="text-xs"
        />
        <span className="text-xs text-muted-foreground">–</span>
        <NumberInput
          value={value[1]}
          onChange={(v) => onChange([value[0], v])}
          className="text-xs"
        />
      </div>
    </div>
  );
}

function FontSlidersRow({
  fonts,
  onChange,
}: {
  fonts: FontSizes;
  onChange: (f: Partial<FontSizes>) => void;
}) {
  return (
    <div className="grid grid-cols-2 gap-4">
      <SliderWithValue
        label="Title font"
        value={fonts.title}
        onChange={(title) => onChange({ title })}
        min={8}
        max={48}
      />
      <SliderWithValue
        label="Axes font"
        value={fonts.axes}
        onChange={(axes) => onChange({ axes })}
        min={8}
        max={32}
      />
      <SliderWithValue
        label="Ticks font"
        value={fonts.ticks}
        onChange={(ticks) => onChange({ ticks })}
        min={6}
        max={24}
      />
      <SliderWithValue
        label="Legend font"
        value={fonts.legend}
        onChange={(legend) => onChange({ legend })}
        min={8}
        max={24}
      />
    </div>
  );
}

function rigidConstraintsPayload(rc: Record<number, any>): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(rc).map(([k, v]) => [k, v]),
  );
}
