import type { ReactNode } from "react";
import { useMutation } from "@tanstack/react-query";
import { AlertTriangle, ArrowLeftToLine, CheckCircle2, FileJson, FileSpreadsheet, Sheet } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import { Panel } from "@/components/ui/Panel";
import { CsvDialectSelect } from "@/components/common/CsvDialectSelect";
import { toastExportError } from "@/components/charts/FigureExportButtons";
import { exportFitResultsXlsx } from "@/api/fitting";
import { resolveCsvDialect } from "@/lib/csvDialect";
import { adoptFit, fitPeakNames, peakColor } from "@/lib/peakModel";
import { saveBlob, saveText } from "@/lib/saveFile";
import { useAppStore } from "@/store/appStore";
import {
  buildFitResultsCsv, buildFitResultsJson, buildFitResultsXlsxRequest, fitExportFilename, fitExportMeta,
} from "@/utils/fitExport";
import { fixed, formatRSquared } from "@/utils/format";
import type { FitResultResponse } from "@/types/api";

const show = (value: number | null | undefined, digits = 2) =>
  value === null || value === undefined || !Number.isFinite(value) ? "—"
    : Math.abs(value) >= 1000 ? value.toFixed(0) : value.toFixed(digits);
/** Positions, widths and their errors: shifts of a tenth of a cm⁻¹ matter, also at 2700. */
const showPlace = (value: number | null | undefined) =>
  value === null || value === undefined || !Number.isFinite(value) ? "—" : fixed(value, 2);
/** Heights and areas: those of a normalised spectrum may all be smaller than 0.01. */
const showSize = (value: number | null | undefined) =>
  value && Math.abs(value) < 1 ? value.toPrecision(3) : show(value);

/** The fitted peaks, what to watch out for, and the table as a file. */
export function FitResults({ fit, changed, action }: {
  fit: FitResultResponse;
  /** The peak table is not the one of this fit any more. */
  changed: boolean;
  /** Button that fits again. */
  action: ReactNode;
}) {
  const peaks = useAppStore((s) => s.peaks);
  const lastFit = useAppStore((s) => s.lastFit);
  const custom = useAppStore((s) => s.peakColors);
  const setPeaks = useAppStore((s) => s.setPeaks);
  const names = fitPeakNames(fit, lastFit, peaks);

  // CSV and JSON are written here, so they work for single spectra too; the workbook
  // comes from the server, with real numeric cells: a comma CSV opens as ONE column in
  // an Excel whose list separator is ";" (Belgium, Italy, …).
  const exportMut = useMutation({
    mutationFn: async (kind: "csv" | "json" | "xlsx") => {
      const { csvDialect, materialName } = useAppStore.getState();
      const meta = fitExportMeta(fit, names);
      const filename = fitExportFilename(meta, kind);
      if (kind === "xlsx") {
        return saveBlob(await exportFitResultsXlsx(buildFitResultsXlsxRequest(fit, meta, materialName)), filename);
      }
      return kind === "csv"
        ? saveText(buildFitResultsCsv(fit, meta, resolveCsvDialect(csvDialect)), filename, "text/csv;charset=utf-8")
        : saveText(buildFitResultsJson(fit, meta), filename, "application/json");
    },
    onSuccess: (result, kind) => {
      if (result === "saved") toast.success(`Fit results saved (${kind.toUpperCase()})`);
    },
    onError: (e) => toastExportError("Fit results export", e),
  });

  const outdated = fit.stale || changed;
  const notices = [
    ...(fit.stale ? ["The background, the crop or the sample changed after this fit."] : []),
    ...(changed ? ["The peaks or the options changed after this fit."] : []),
    ...fit.warnings,
  ];
  const value = (
    pk: FitResultResponse["peaks"][number], quantity: "position" | "fwhm" | "amplitude",
  ) => {
    const error = pk.stderr?.[quantity];
    const text = quantity === "amplitude" ? showSize : showPlace;
    const stopped = pk.at_limit?.includes(quantity);
    return (
      <td className="py-1.5 pl-3 text-right" title={stopped ? "Stopped at one of its limits" : undefined}
        style={stopped ? { color: "var(--viz-err)" } : undefined}>
        {text(pk[quantity])}
        <span className="ml-1 text-muted-foreground" style={{ fontSize: "var(--fs-xxs)" }}>
          {stopped ? "at limit" : error != null ? `± ${text(error)}` : ""}
        </span>
      </td>
    );
  };

  return (
    <Panel
      title={
        <span className="inline-flex items-center gap-2">
          <CheckCircle2 className="h-4 w-4" style={{ color: "var(--viz-ok)" }} /> Fit results
        </span>
      }
      sub={<span className="normal-case">R² {formatRSquared(fit.r_squared)} · reduced χ² {show(fit.redchi, 3)}</span>}
      right={
        <Button size="sm" variant="outline" onClick={() => setPeaks(adoptFit(fit, lastFit, peaks))}
          title="Put the fitted positions and widths in the peak table, as the start of the next fit">
          <ArrowLeftToLine className="h-3.5 w-3.5" /> Use as start values
        </Button>
      }
      bodyClassName="space-y-3"
    >
      {notices.length > 0 && (
        <div className="flex flex-wrap items-center gap-3 rounded-md border px-3 py-2 text-xs"
          style={{ borderColor: "var(--viz-warn)", background: "color-mix(in oklch, var(--viz-warn) 10%, transparent)" }}>
          <ul className="min-w-0 flex-1 space-y-1.5">
            {notices.map((notice) => (
              <li key={notice} className="flex gap-2">
                <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" style={{ color: "var(--viz-warn)" }} />
                {notice}
              </li>
            ))}
          </ul>
          {outdated && action}
        </div>
      )}

      <div className="overflow-x-auto">
        <table className="w-full whitespace-nowrap text-sm">
          <thead className="mono border-b" style={{ fontSize: "var(--fs-xxs)", color: "var(--ink-muted)" }}>
            <tr>
              <th className="pb-2 text-left font-normal">Peak</th>
              <th className="pb-2 pl-3 text-right font-normal">Position (cm⁻¹)</th>
              <th className="pb-2 pl-3 text-right font-normal">FWHM (cm⁻¹)</th>
              <th className="pb-2 pl-3 text-right font-normal">Height</th>
              <th className="pb-2 pl-3 text-right font-normal">Area</th>
            </tr>
          </thead>
          <tbody className="mono text-xs">
            {fit.peaks.map((pk, i) => (
              <tr key={i} className="border-b border-border/40 last:border-b-0">
                <td className="py-1.5 font-sans">
                  <span className="mr-2 inline-block h-2.5 w-2.5 rounded-sm" style={{ background: peakColor(i, custom) }} />
                  {i + 1}{names[i] && ` · ${names[i]}`}
                  {pk.above_noise === false && (
                    <span className="chip warn ml-2" title="Not taller than the noise of the spectrum">noise?</span>
                  )}
                </td>
                {value(pk, "position")}
                {value(pk, "fwhm")}
                {value(pk, "amplitude")}
                <td className="py-1.5 pl-3 text-right">{showSize(pk.area)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {fit.stats && (
        <details className="rounded-md bg-muted/20 px-3 py-2 text-xs">
          <summary className="cursor-pointer">Fit statistics</summary>
          <div className="mono mt-2 grid grid-cols-2 gap-1">
            {Object.entries(fit.stats).map(([name, v]) => (
              <div key={name}>
                <span className="text-muted-foreground">{name}: </span>
                {typeof v === "number" ? Number(v.toPrecision(6)) : String(v)}
              </div>
            ))}
          </div>
        </details>
      )}

      <div className="flex flex-wrap items-center gap-2 border-t pt-3">
        {([["csv", FileSpreadsheet], ["json", FileJson], ["xlsx", Sheet]] as const).map(([kind, Icon]) => (
          <Button key={kind} size="sm" variant="outline" disabled={exportMut.isPending} onClick={() => exportMut.mutate(kind)}
            title={kind === "xlsx"
              ? "Excel workbook with the peaks and the conditions of the fit"
              : `The table as ${kind.toUpperCase()}, one entry per peak`}>
            <Icon className="h-3.5 w-3.5" /> {kind.toUpperCase()}
          </Button>
        ))}
        <div className="ml-auto"><CsvDialectSelect compact /></div>
      </div>
    </Panel>
  );
}
