import { api } from "./client";
import type {
  PeakDetectionRequest,
  DetectedPeak,
  FitMethod,
  FitPreview,
  FitResultResponse,
  FitResultsExportRequest,
  PeakModel,
} from "@/types/api";

export function detectPeaks(body: PeakDetectionRequest, options?: { silent: boolean }) {
  return api.post<{ peaks: DetectedPeak[] }>("/fitting/detect", body, options);
}

/** The curve a fit of `body` would start from. Changes nothing on the server. */
export function previewFit(body: PeakModel) {
  return api.post<FitPreview>("/fitting/preview", body, { silent: true });
}

export function runFit(body: PeakModel) {
  return api.post<FitResultResponse>("/fitting/fit", body);
}

export interface FitComparison {
  /** seconds */
  time: number;
  r_squared: number;
  rmse: number;
  peaks: { amplitude: number; position: number; fwhm: number }[];
}

/** The same fit with every engine. The stored fit does not change. */
export function compareFits(body: PeakModel) {
  return api.post<Partial<Record<FitMethod, FitComparison>>>("/fitting/compare", body);
}

/** The stored fit, or null. */
export function getFitResults() {
  return api
    .get<FitResultResponse | { has_fit: false }>("/fitting/results")
    .then((r) => ("has_fit" in r ? null : r));
}

/**
 * The session's current fit as an Excel workbook (sheets "Peaks" + "Fit conditions").
 * Real numeric cells, so it opens correctly whatever the locale's list / decimal
 * separators are — unlike a comma CSV in e.g. a Belgian or Italian Excel.
 * HTTP 400 when there is no fit. The file name is chosen by the caller: the
 * Content-Disposition header is not CORS-exposed to the desktop webview.
 */
export function exportFitResultsXlsx(body: FitResultsExportRequest = {}): Promise<Blob> {
  return api.postBlob("/fitting/export-results", body, "nitida_fit_results.xlsx").then((r) => r.blob);
}

export function setCrop(min_shift: number, max_shift: number) {
  return api.post<{ success: boolean }>(`/fitting/crop?min_shift=${min_shift}&max_shift=${max_shift}`);
}

export function clearCrop() {
  return api.del<{ success: boolean }>("/fitting/crop");
}
