/* Single-spectrum fit results → CSV / JSON, built in the browser from the fit
 * response the Fit page already holds. No backend call, so it works for single
 * spectra, collections and maps alike — the only tabular export used to live
 * behind Map Analysis, which is unavailable for non-map data.
 * (The .xlsx variant is built by the backend — POST /fitting/export-results — and
 * gets the same metadata through `buildFitResultsXlsxRequest`.)
 */
import type { FitMethod, FitResultResponse, FitResultsExportRequest, PeakShape } from "@/types/api";

export interface FitExportMeta {
  method: FitMethod;
  peakShape: PeakShape;
  /** (x, y) of the fitted spectrum, when known. */
  sampleCoords?: [number, number] | null;
  dataMode?: string | null;
  /** User-entered peak labels, indexed like `fit.peaks`. */
  assignments?: Record<number, string | undefined> | (string | undefined)[];
}

/** What the page knows right now — used ONLY when the fit carries no `fit_context`. */
export interface FitExportFallback {
  method: FitMethod;
  peakShape: PeakShape;
  sampleCoords?: [number, number] | null;
  dataMode?: string | null;
}

function coordPair(value: unknown): [number, number] | null {
  if (!Array.isArray(value) || value.length < 2) return null;
  const [x, y] = value;
  return typeof x === "number" && Number.isFinite(x) && typeof y === "number" && Number.isFinite(y)
    ? [x, y]
    : null;
}

/**
 * Metadata that labels an export: what the fit was ACTUALLY run on and with.
 *
 * The backend records method, peak shape and the fitted sample point when the fit
 * runs and returns them with every fit result (`fit.fit_context`), so they travel
 * with the result through the react-query cache, a page unmount and an app reload,
 * and vanish with the fit when a new dataset is loaded. The page's live selectors
 * and the currently selected sample point can all change after a fit without a
 * refit, so they are only a fallback for a result that has no context.
 */
export function fitExportMeta(
  fit: Pick<FitResultResponse, "fit_context">,
  fallback: FitExportFallback,
  assignments?: FitExportMeta["assignments"],
): FitExportMeta {
  const ctx = fit.fit_context;
  if (ctx) {
    return {
      method: ctx.method ?? fallback.method,
      peakShape: ctx.peak_shape ?? fallback.peakShape,
      // A context without coordinates means "unknown" — never the live selection.
      sampleCoords: coordPair(ctx.sample_coords),
      dataMode: ctx.data_mode ?? fallback.dataMode ?? null,
      assignments,
    };
  }
  return {
    method: fallback.method,
    peakShape: fallback.peakShape,
    sampleCoords: coordPair(fallback.sampleCoords),
    dataMode: fallback.dataMode ?? null,
    assignments,
  };
}

const EOL = "\r\n";

function num(value: unknown): string {
  return typeof value === "number" && Number.isFinite(value) ? String(value) : "";
}

function finiteOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** RFC 4180 quoting — only free text (assignments) can need it. */
function cell(value: string): string {
  return /[",\r\n]/.test(value) ? `"${value.replace(/"/g, '""')}"` : value;
}

function assignmentOf(meta: FitExportMeta, fitPeak: FitResultResponse["peaks"][number], i: number): string {
  const fromUser = meta.assignments?.[i];
  return (fromUser ?? fitPeak.assignment ?? "").trim();
}

/** Global baseline offset: the last popt slot (layout = 4 per peak + 1). */
function globalBaseline(fit: FitResultResponse): number | null {
  const n = fit.peaks.length;
  return fit.popt.length > n * 4 ? finiteOrNull(fit.popt[fit.popt.length - 1]) : null;
}

/** Name of the raw width parameter for the shape (voigt fits the FWHM directly). */
function widthColumn(shape: PeakShape): string | null {
  if (shape === "lorentzian") return "hwhm_cm-1";
  if (shape === "gaussian") return "sigma_cm-1";
  return null;
}

/**
 * One rectangular table, one row per peak; fit-level values are repeated on every
 * row so files from several samples can simply be concatenated.
 * Numbers keep full precision; missing / non-finite values are empty cells.
 */
export function buildFitResultsCsv(fit: FitResultResponse, meta: FitExportMeta): string {
  const voigt = meta.peakShape === "voigt";
  const widthCol = widthColumn(meta.peakShape);
  const stats = (fit.stats ?? {}) as Record<string, unknown>;

  const header = [
    "peak",
    "assignment",
    "position_cm-1",
    "amplitude",
    "fwhm_cm-1",
    ...(voigt ? ["eta"] : []),
    ...(widthCol ? [widthCol] : []),
    "baseline",
    "r_squared",
    "reduced_chi2",
    "chi2",
    "aic",
    "bic",
    "method",
    "peak_shape",
    "sample_x",
    "sample_y",
  ];

  const shared = [
    num(globalBaseline(fit)),
    num(fit.r_squared ?? stats.r_squared),
    num(fit.redchi ?? stats.redchi),
    num(stats.chisqr),
    num(stats.aic),
    num(stats.bic),
    meta.method,
    meta.peakShape,
    num(meta.sampleCoords?.[0]),
    num(meta.sampleCoords?.[1]),
  ];

  const rows = fit.peaks.map((pk, i) =>
    [
      String(i + 1),
      cell(assignmentOf(meta, pk, i)),
      num(pk.position),
      num(pk.amplitude),
      num(pk.fwhm),
      ...(voigt ? [num(pk.eta)] : []),
      ...(widthCol ? [num(pk.sigma)] : []),
      ...shared,
    ].join(","),
  );

  return [header.join(","), ...rows].join(EOL) + EOL;
}

/** Same content as the CSV, nested, plus the raw optimiser vector. */
export function buildFitResultsJson(fit: FitResultResponse, meta: FitExportMeta): string {
  const stats: Record<string, number | boolean | null> = {};
  for (const [k, v] of Object.entries((fit.stats ?? {}) as Record<string, unknown>)) {
    stats[k] = typeof v === "boolean" ? v : finiteOrNull(v);
  }
  const voigt = meta.peakShape === "voigt";

  return JSON.stringify(
    {
      exported_at: new Date().toISOString(),
      method: meta.method,
      peak_shape: meta.peakShape,
      data_mode: meta.dataMode ?? null,
      sample_coords: meta.sampleCoords ?? null,
      num_peaks: fit.peaks.length,
      r_squared: finiteOrNull(fit.r_squared),
      reduced_chi2: finiteOrNull(fit.redchi),
      baseline: globalBaseline(fit),
      stats,
      peaks: fit.peaks.map((pk, i) => ({
        peak: i + 1,
        assignment: assignmentOf(meta, pk, i) || null,
        position: finiteOrNull(pk.position),
        amplitude: finiteOrNull(pk.amplitude),
        fwhm: finiteOrNull(pk.fwhm),
        ...(voigt ? { eta: finiteOrNull(pk.eta) } : {}),
      })),
      // [amplitude, position, width, extra] × N + [baseline] — see backend/core/fitting.py
      popt: fit.popt.map(finiteOrNull),
    },
    null,
    2,
  );
}

/** Body for POST /fitting/export-results — the same labels / metadata as the CSV. */
export function buildFitResultsXlsxRequest(
  fit: FitResultResponse,
  meta: FitExportMeta,
  dataLabel?: string | null,
): FitResultsExportRequest {
  return {
    labels: fit.peaks.map((pk, i) => assignmentOf(meta, pk, i) || null),
    method: meta.method,
    peak_shape: meta.peakShape,
    sample_coords: coordPair(meta.sampleCoords),
    ...(dataLabel?.trim() ? { data_label: dataLabel.trim() } : {}),
  };
}

function coordTag(value: number): string {
  return String(Number(value.toFixed(3))).replace("-", "m").replace(".", "p");
}

/** `nitida_fit_results_x12p5_y3.csv` when the fitted point is known. */
export function fitExportFilename(
  meta: Pick<FitExportMeta, "sampleCoords">,
  ext: "csv" | "json" | "xlsx",
): string {
  const c = meta.sampleCoords;
  if (c && Number.isFinite(c[0]) && Number.isFinite(c[1])) {
    return `nitida_fit_results_x${coordTag(c[0])}_y${coordTag(c[1])}.${ext}`;
  }
  return `nitida_fit_results.${ext}`;
}
