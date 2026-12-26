import { api } from "./client";
import type {
  MapAnalysisRequest,
  MapPointParams,
  MapStatusResponse,
  MapResultsResponse,
  CustomParameterRequest,
  RefitPointRequest,
  RefitPointResponse,
} from "@/types/api";

/** Without a peak model the map repeats the last fit of the Fit page. */
export function startMapAnalysis(body: MapAnalysisRequest | { use_reference_point?: boolean }) {
  return api.post<{ job_id: string; message: string }>("/map/analyze", body);
}

export function cancelMapAnalysis() {
  return api.post<{ cancelled: boolean }>("/map/cancel");
}

/** The last analysis started on this dataset. */
export function getMapStatus() {
  return api.get<MapStatusResponse>("/map/status");
}

export function getMapResults() {
  return api.get<MapResultsResponse>("/map/results");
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

export function removeCustomParameter(name: string) {
  return api.del<{ map_results_version: number }>(`/map/custom-parameter?name=${encodeURIComponent(name)}`);
}

export function getPointParams(x: number, y: number) {
  return api.get<MapPointParams>("/map/point-params", { x, y });
}

export function revertPoint(x: number, y: number) {
  return api.post<{ success: boolean; message: string; map_results_version?: number }>(
    `/map/revert-point?x=${x}&y=${y}`,
  );
}

export function refitPoint(body: RefitPointRequest) {
  return api.post<RefitPointResponse>("/map/refit-point", body);
}
