import { api } from "./client";
import type {
  PlotlyJSON,
  HeatmapPlotRequest,
  Surface3DPlotRequest,
  ProfileCutPlotRequest,
  FontSizes,
} from "@/types/api";

export interface SpectrumPlotRequest {
  x?: number;
  y?: number;
  show_processed?: boolean;
  title?: string;
  x_label?: string;
  y_label?: string;
  fonts?: FontSizes;
}

export interface BackgroundPlotRequest {
  params: Record<string, unknown>;
  excluded_regions: [number, number][];
  spectrum_x?: number;
  spectrum_y?: number;
}

export interface FitPlotRequest {
  title?: string;
  x_label?: string;
  y_label?: string;
  fonts?: FontSizes;
  data_color?: string;
  fit_color?: string;
  component_colors?: string[];
  show_components?: boolean;
  show_residuals?: boolean;
  variant?: "standard" | "publication";
}

export interface FittedSpectrumRequest {
  x: number;
  y: number;
  num_peaks: number;
  popt_override?: number[];
  mode: "original" | "processed" | "fitted";
}

export function getSpectrumPlot(body: SpectrumPlotRequest) {
  return api.post<PlotlyJSON>("/viz/spectrum-plot", body);
}

export function getBackgroundPlot(body: BackgroundPlotRequest) {
  return api.post<PlotlyJSON>("/viz/background-plot", body);
}

export function getFitPlot(body: FitPlotRequest) {
  return api.post<PlotlyJSON>("/viz/fit-plot", body);
}

export function getHeatmapPlot(body: HeatmapPlotRequest) {
  return api.post<PlotlyJSON>("/viz/heatmap-plot", body);
}

export function getSurfacePlot(body: Surface3DPlotRequest) {
  return api.post<PlotlyJSON>("/viz/surface-plot", body);
}

export function getProfileCutPlot(body: ProfileCutPlotRequest) {
  return api.post<PlotlyJSON>("/viz/profile-cut-plot", body);
}

export function getFittedSpectrumPlot(body: FittedSpectrumRequest) {
  return api.post<PlotlyJSON>("/viz/fitted-spectrum-plot", body);
}

export function exportFigure(plot_type: string, format: "png" | "svg" | "html", request_body: Record<string, unknown>, width = 1200, height = 800, scale = 2.0) {
  return api.postBlob(
    "/viz/export-figure",
    { plot_type, format, width, height, scale, request_body },
    `ramanlab_${plot_type}.${format}`,
  );
}

export function exportData(format: "csv" | "excel" | "json", scope: "current" | "all" = "current", parameter?: string) {
  return api.postBlob(
    "/viz/export-data",
    { format, scope, parameter },
    `ramanlab_export.${format === "excel" ? "xlsx" : format}`,
  );
}

export function getColorscales() {
  return api.get<{ heatmap: string[]; surface: string[]; smart_defaults: Record<string, string> }>(
    "/viz/colorscales",
  );
}

export function getCameraPresets() {
  return api.get<{ presets: Record<string, { x: number; y: number; z: number }> }>("/viz/camera-presets");
}
