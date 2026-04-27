import { api } from "./client";
import type {
  MapAnalysisRequest,
  MapStatusResponse,
  MapResultsResponse,
  CustomParameterRequest,
  RefitPointRequest,
} from "@/types/api";

export function startMapAnalysis(body: MapAnalysisRequest) {
  return api.post<{ job_id: string; message: string }>("/map/analyze", body);
}

export function getMapStatus(jobId: string) {
  return api.get<MapStatusResponse>(`/map/status/${jobId}`);
}

export function getMapResults() {
  return api.get<MapResultsResponse>("/map/results");
}

export function getHeatmapRaw(body: { parameter: string; colorscale: string }) {
  return api.post<{ x: number[]; y: number[]; z: (number | null)[][] }>("/map/heatmap", body);
}

export function getProfileCut(body: {
  parameter: string;
  points: [number, number][];
  num_samples: number;
}) {
  return api.post<{ distances: number[]; values: number[]; coordinates: [number, number][] }>(
    "/map/profile-cut",
    body,
  );
}

export function calculateCustomParameter(body: CustomParameterRequest) {
  return api.post<{
    parameter: string;
    x: number[];
    y: number[];
    z: (number | null)[][];
    map_results_version?: number;
  }>("/map/custom-parameter", body);
}

export function getPointParams(x: number, y: number) {
  return api.get<{
    popt: number[];
    num_peaks: number;
    peaks: Array<{ amplitude: number; position: number; fwhm: number; sigma: number }>;
    r_squared: number;
    refitted: boolean;
    original: Record<string, number> | null;
  }>(`/map/point-params?x=${x}&y=${y}`);
}

export function revertPoint(x: number, y: number) {
  return api.post<{ success: boolean; message: string; map_results_version?: number }>(
    `/map/revert-point?x=${x}&y=${y}`,
  );
}

export function refitPoint(body: RefitPointRequest) {
  return api.post<{
    success: boolean;
    popt: number[];
    peaks: Array<Record<string, number>>;
    r_squared?: number;
    raman_shift: number[];
    intensity: number[];
    fitted: number[];
    map_results_version?: number;
  }>("/map/refit-point", body);
}
