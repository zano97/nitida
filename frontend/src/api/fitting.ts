import { api } from "./client";
import type {
  PeakDetectionRequest,
  DetectedPeak,
  FitRequest,
  FitResultResponse,
  FitResultsExportRequest,
} from "@/types/api";

export function detectPeaks(body: PeakDetectionRequest) {
  return api.post<{ peaks: DetectedPeak[] }>("/fitting/detect", body);
}

export function runFit(body: FitRequest) {
  return api.post<FitResultResponse>("/fitting/fit", body);
}

export function compareFits(body: FitRequest) {
  return api.post<Record<string, unknown>>("/fitting/compare", body);
}

export function getFitResults() {
  return api.get<FitResultResponse>("/fitting/results");
}

/**
 * The session's current fit as an Excel workbook (sheets "Peaks" + "Fit info").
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
