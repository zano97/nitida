import { api } from "./client";
import type { PeakDetectionRequest, DetectedPeak, FitRequest, FitResultResponse } from "@/types/api";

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

export function setCrop(min_shift: number, max_shift: number) {
  return api.post<{ success: boolean }>(`/fitting/crop?min_shift=${min_shift}&max_shift=${max_shift}`);
}

export function clearCrop() {
  return api.del<{ success: boolean }>("/fitting/crop");
}
