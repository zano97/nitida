import { useMemo, useRef, useState, type ReactNode } from "react";
import axios from "axios";
import { keepPreviousData, useQuery } from "@tanstack/react-query";

import { Checkbox } from "@/components/ui/checkbox";
import { Panel } from "@/components/ui/Panel";
import { Segmented } from "@/components/ui/Segmented";
import { FigureExportButtons } from "@/components/charts/FigureExportButtons";
import { PlotlyChart } from "@/components/charts/PlotlyChart";
import { FigureStyle } from "@/components/fit/FigureStyle";
import { useFitFigure } from "@/components/fit/useFitFigure";
import { reasonOf } from "@/api/client";
import { detectPeaks, previewFit } from "@/api/fitting";
import { getSpectrumPlot } from "@/api/visualization";
import {
  finalFitFigure, fitLegend, withoutHidden, withStartCurves, workingFitFigure,
  workingSpectrumFigure, type LegendEntry, type StartCurve,
} from "@/lib/fitFigure";
import {
  buildPeakModel, enabledPeaks, MAX_PEAKS, peakColor, peaksOutside, widthAt,
} from "@/lib/peakModel";
import { EXPORT_PRESETS, type PlotlyGraphDivLike } from "@/lib/plotlyExport";
import { useAppStore } from "@/store/appStore";
import type { FitResultResponse } from "@/types/api";

export type FitView = "spectrum" | "fit";

interface FitChartProps {
  fit: FitResultResponse | null | undefined;
  view: FitView;
  onViewChange: (view: FitView) => void;
  /** Clicks on the spectrum add peaks to the table. */
  adding: boolean;
  /** Row of the peak table being edited. */
  activePeak: string | null;
  /** The part of the spectrum that is fitted. */
  range: [number, number] | undefined;
  /** The spectrum on the chart: the one the fit was made on, or the one that is fitted next. */
  sample?: string;
  /** Button in the header, which stays in view while the table beside the chart scrolls. */
  action: ReactNode;
}

/** The spectrum with the curves a fit would start from, or the last fit. */
export function FitChart({ fit, view, onViewChange, adding, activePeak, range, sample, action }: FitChartProps) {
  const state = useAppStore();
  const { peaks, peakColors } = state;
  const [residuals, setResiduals] = useState(true);
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());
  // While its style is being edited, the chart is the figure as it will be saved.
  const [styling, setStyling] = useState(false);
  // The exports read the view on screen (zoom, hidden traces) from the live chart.
  const graphDiv = useRef<PlotlyGraphDivLike | null>(null);
  const onFit = view === "fit" && !!fit;

  const { data: spectrum } = useQuery({
    queryKey: ["viz", "spectrum-plot", "fit-preview"],
    queryFn: () => getSpectrumPlot({ show_processed: true }),
  });
  const { raw: rawFit, names, figure: styled } = useFitFigure(fit, residuals);

  // The curves of the table as it is, without the peaks that the table says are outside the spectrum.
  const active = enabledPeaks(peaks);
  const outside = range ? peaksOutside(state, range) : [];
  const drawn = active.filter((row) => !outside.includes(row));
  const model = buildPeakModel({ ...state, peaks: drawn });
  const rows = drawn.map((row) => active.indexOf(row));
  // Under "viz": whatever changes the spectrum (background, crop, sample point) refreshes them too.
  const start = useQuery({
    queryKey: ["viz", "fit-start", model, rows],
    queryFn: async () => ({ model, rows, preview: await previewFit(model) }),
    enabled: model.num_peaks > 0,
    placeholderData: keepPreviousData,
    retry: false,
  });
  const preview = model.num_peaks > 0 ? start.data : undefined;
  const refused = model.num_peaks > 0 && axios.isAxiosError(start.error) && start.error.response;
  const problem = refused ? reasonOf(start.error) : null;
  const activeIndex = active.findIndex((row) => row.id === activePeak);
  const curves = useMemo(() => (preview?.model.peaks ?? []).map((p, component): StartCurve => {
    const row = preview!.rows[component];
    return { component, number: row + 1, position: p.position, color: peakColor(row, peakColors), emphasis: row === activeIndex };
  }), [preview, peakColors, activeIndex]);

  const spectrumFigure = useMemo(() => {
    if (!spectrum) return undefined;
    const figure = workingSpectrumFigure(spectrum);
    return preview ? withStartCurves(figure, preview.preview, curves, { total: true, original: false }) : figure;
  }, [spectrum, preview, curves]);

  const legend = useMemo(() => (styled ? fitLegend(styled) : []), [styled]);
  const fitFigure = useMemo(() => styled && withoutHidden(styled, hidden), [styled, hidden]);
  // Peaks moved or added after the fit are drawn over it, where the next fit would start.
  const shownFit = useMemo(() => {
    if (!fitFigure) return undefined;
    if (styling) return finalFitFigure(fitFigure);
    const figure = workingFitFigure(fitFigure);
    if (!fit || fit.stale || !preview) return figure;
    const fitted = new Set(fit.spec.peaks.map((p) => `${p.position}/${p.width}`));
    const moved = curves.filter(({ component }) => {
      const { position, width } = preview.model.peaks![component];
      return !fitted.has(`${position}/${width}`);
    });
    return moved.length ? withStartCurves(figure, preview.preview, moved, { total: false, original: true }) : figure;
  }, [fitFigure, styling, fit, preview, curves]);

  const { data: bands } = useQuery({
    queryKey: ["viz", "bands", state.peakShape],
    queryFn: () => detectPeaks({ prominence: 0.02, width: 0, peak_shape: state.peakShape }, { silent: true }),
    enabled: adding,
    staleTime: Infinity,
    retry: false,
  });
  const addAt = ({ x, reach }: { x: number; reach: number }) => {
    const { peaks: rows, addPeak } = useAppStore.getState();
    if (rows.length < MAX_PEAKS) addPeak({ position: x, width: widthAt(x, reach, bands?.peaks ?? [], rows) });
  };

  return (
    <Panel
      title={onFit ? "Fit" : "Spectrum"}
      sub={sample && <span className="normal-case">{sample}</span>}
      right={
        <>
          <Segmented value={onFit ? "fit" : "spectrum"} onChange={onViewChange}
            options={[{ value: "spectrum", label: "Start" }, { value: "fit", label: "Fit", disabled: !fit }]} />
          {action}
        </>
      }
      className="panel-pinned"
      bodyClassName="space-y-3"
    >
      <p className="text-xs" style={{ color: problem || adding ? "var(--accent-ink)" : "var(--ink-muted)" }} role={problem ? "alert" : undefined}>
        {problem ? problem
          : adding ? "Click on the spectrum where a peak is. Drag to zoom, double-click to zoom out, Esc when you are done."
          : onFit ? (styling ? "This is the figure as it will be saved." : "Click a name under the chart to hide what it stands for.")
          : model.num_peaks > 0 ? "Dashed: where the fit starts, one curve per peak of the table. The fit finds the heights by itself."
          : "Auto-detect the peaks, click them on the spectrum, or type their positions."}
      </p>
      {onFit ? (
        <PlotlyChart key={styling ? "final" : "fit"} figure={shownFit} loading graphDivRef={graphDiv}
          height={styling ? "clamp(560px, calc(100vh - 300px), 760px)" : "clamp(440px, calc(100vh - 430px), 700px)"} />
      ) : (
        <PlotlyChart key="spectrum" figure={spectrumFigure} loading height="clamp(400px, calc(100vh - 400px), 640px)"
          onCursorClick={adding ? addAt : undefined} />
      )}
      {onFit && (
        <>
          <FitLegend entries={legend} hidden={hidden} onToggle={(key) => setHidden((was) => {
            const next = new Set(was);
            if (!next.delete(key)) next.add(key);
            return next;
          })} />
          <div className="flex flex-wrap items-center gap-3 border-t pt-3">
            <label className="flex cursor-pointer items-center gap-2 text-xs">
              <Checkbox checked={residuals} onCheckedChange={(v) => setResiduals(v === true)} />
              Residuals (data − fit)
            </label>
            <FigureExportButtons className="ml-auto" figure={fitFigure} basename="nitida_fit" graphDivRef={graphDiv}
              options={residuals ? EXPORT_PRESETS.fitWithResiduals : EXPORT_PRESETS.fit} />
          </div>
          <FigureStyle peakNames={names} onOpenChange={setStyling}
            backgroundName={(rawFit?.data as { name?: string; meta?: { role?: string } }[] | undefined)
              ?.find((trace) => trace.meta?.role === "background")?.name} />
        </>
      )}
    </Panel>
  );
}

/** The legend of the chart: small enough for a dozen peaks, and each entry hides its curve. */
function FitLegend({ entries, hidden, onToggle }: {
  entries: LegendEntry[];
  hidden: ReadonlySet<string>;
  onToggle: (key: string) => void;
}) {
  return (
    <div className="flex flex-wrap gap-1" role="group" aria-label="Curves on the chart">
      {entries.map(({ key, name, color, peak }) => {
        const off = hidden.has(key);
        const named = peak ? name !== `Peak ${peak}` : true;
        return (
          <button key={key} type="button" aria-pressed={!off} onClick={() => onToggle(key)}
            title={`${off ? "Show" : "Hide"} ${name}`} aria-label={name}
            className="inline-flex h-6 items-center gap-1.5 rounded border px-1.5 text-xs transition-opacity hover:bg-muted/40"
            style={{ opacity: off ? 0.4 : 1, textDecoration: off ? "line-through" : undefined }}>
            <span className="h-2.5 w-2.5 rounded-sm" style={{ background: color }} />
            {peak && <span className="mono">{peak}</span>}
            {named && name}
          </button>
        );
      })}
    </div>
  );
}
