/* Single-spectrum fit results → CSV / JSON, built in the browser from the fit
 * response the Fit page already holds. No backend call, so it works for single
 * spectra, collections and maps alike — the only tabular export used to live
 * behind Map Analysis, which is unavailable for non-map data.
 * (The .xlsx variant is built by the backend — POST /fitting/export-results — and
 * gets the same metadata through `buildFitResultsXlsxRequest`.)
 */
import { COMMA_DIALECT, isDefaultCsvDialect, type CsvDialect } from "@/lib/csvDialect";
import type { FitMethod, FitResultResponse, FitResultsExportRequest, PeakShape } from "@/types/api";

export interface FitExportMeta {
  method: FitMethod;
  peakShape: PeakShape;
  /** (x, y) of the fitted spectrum, when known. */
  sampleCoords?: [number, number] | null;
  dataMode?: string | null;
  /** Peak names, indexed like `fit.peaks`. */
  assignments?: Record<number, string | undefined> | (string | undefined)[];
}

function coordPair(value: unknown): [number, number] | null {
  if (!Array.isArray(value) || value.length < 2) return null;
  const [x, y] = value;
  return typeof x === "number" && Number.isFinite(x) && typeof y === "number" && Number.isFinite(y)
    ? [x, y]
    : null;
}

/**
 * Metadata that labels an export: what the fit was ACTUALLY run on and with, as the
 * server recorded it. The selectors of the page and the selected sample point can all
 * change after a fit, so they are never used here.
 */
export function fitExportMeta(
  fit: Pick<FitResultResponse, "fit_context">,
  assignments?: FitExportMeta["assignments"],
): FitExportMeta {
  const ctx = fit.fit_context;
  return {
    method: ctx.method,
    peakShape: ctx.peak_shape,
    sampleCoords: coordPair(ctx.sample_coords),
    dataMode: ctx.data_mode ?? null,
    assignments,
  };
}

const EOL = "\r\n";

/* Byte-order mark. Windows Excel assumes the local ANSI code page for a CSV that
 * has none, so a peak the user labelled "Γ band" arrives as mojibake. It is written
 * only for a non-default dialect, because a BOM is not free either: stdlib
 * `csv.DictReader` then reports the first column as "\ufeffpeak" and R's read.csv
 * as "ï..peak". The comma file is the one those scripts already read, and it must
 * keep arriving byte for byte as before. The backend CSV exports follow the same
 * rule — see routes_visualization._csv_response. */
const BOM = "\ufeff";

function num(value: unknown, decimal: CsvDialect["decimal"]): string {
  if (!(typeof value === "number" && Number.isFinite(value))) return "";
  const text = String(value);
  // JS always prints a point; only the mark changes, never the digits.
  return decimal === "," ? text.replace(".", ",") : text;
}

function finiteOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** RFC 4180 quoting — only free text (assignments) can need it. The trigger is
 *  THIS file's delimiter: in the ";" dialect a comma is ordinary text (it is the
 *  decimal mark), and quoting every number would be wrong as well as ugly. */
function cell(value: string, delimiter: CsvDialect["delimiter"]): string {
  const needsQuotes = value.includes(delimiter) || /["\r\n]/.test(value);
  return needsQuotes ? `"${value.replace(/"/g, '""')}"` : value;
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

/** The standard errors: column of the CSV and quantity. */
const errorColumns = (shape: PeakShape) => [
  ["position_se_cm-1", "position"],
  ["amplitude_se", "amplitude"],
  ["fwhm_se_cm-1", "fwhm"],
  ...(shape === "voigt" ? [["eta_se", "eta"] as const] : []),
] as const;

/**
 * One rectangular table, one row per peak; fit-level values are repeated on every
 * row so files from several samples can simply be concatenated.
 * Numbers keep full precision; missing / non-finite values are empty cells.
 * The errors, the limits and the notices come last: what reads the other columns by their place still finds them.
 * `dialect` decides the separator AND the decimal mark — they always travel
 * together, see lib/csvDialect.ts.
 */
export function buildFitResultsCsv(
  fit: FitResultResponse,
  meta: FitExportMeta,
  dialect: CsvDialect = COMMA_DIALECT,
): string {
  const voigt = meta.peakShape === "voigt";
  const widthCol = widthColumn(meta.peakShape);
  const errors = errorColumns(meta.peakShape);
  const stats = (fit.stats ?? {}) as Record<string, unknown>;
  const n = (value: unknown) => num(value, dialect.decimal);
  const c = (value: string) => cell(value, dialect.delimiter);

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
    ...errors.map(([column]) => column),
    "at_limit",
    "notes",
  ];

  const shared = [
    n(globalBaseline(fit)),
    n(fit.r_squared ?? stats.r_squared),
    n(fit.redchi ?? stats.redchi),
    n(stats.chisqr),
    n(stats.aic),
    n(stats.bic),
    meta.method,
    meta.peakShape,
    n(meta.sampleCoords?.[0]),
    n(meta.sampleCoords?.[1]),
  ];

  // Written as in the header: most of these files have no byte-order mark.
  const notes = c(fit.warnings.join(" ").replace(/cm⁻¹/g, "cm-1"));

  const rows = fit.peaks.map((pk, i) =>
    [
      String(i + 1),
      c(assignmentOf(meta, pk, i)),
      n(pk.position),
      n(pk.amplitude),
      n(pk.fwhm),
      ...(voigt ? [n(pk.eta)] : []),
      ...(widthCol ? [n(pk.sigma)] : []),
      ...shared,
      ...errors.map(([, quantity]) => n(pk.stderr?.[quantity])),
      (pk.at_limit ?? []).join(" "),
      notes,
    ].join(dialect.delimiter),
  );

  const bom = isDefaultCsvDialect(dialect) ? "" : BOM;
  return bom + [header.join(dialect.delimiter), ...rows].join(EOL) + EOL;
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
        standard_errors: Object.fromEntries(
          errorColumns(meta.peakShape).map(([, quantity]) => [quantity, finiteOrNull(pk.stderr?.[quantity])]),
        ),
        // A value that stopped there is not a measured one, and has no error.
        at_limit: pk.at_limit ?? [],
      })),
      // Start values, limits and options of the fit, as in the "Fit conditions" sheet.
      conditions: fit.spec,
      warnings: fit.warnings,
      // [amplitude, position, width, extra] × N + [baseline] — see backend/core/fitting.py
      popt: fit.popt.map(finiteOrNull),
    },
    null,
    2,
  );
}

/** Body for POST /fitting/export-results — the same peak names as the CSV. */
export function buildFitResultsXlsxRequest(
  fit: FitResultResponse,
  meta: FitExportMeta,
  dataLabel?: string | null,
): FitResultsExportRequest {
  return {
    labels: fit.peaks.map((pk, i) => assignmentOf(meta, pk, i) || null),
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
