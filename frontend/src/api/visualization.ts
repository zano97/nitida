import { api } from "./client";
import type { CsvDialect } from "@/lib/csvDialect";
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

/**
 * Server-side figure export — interactive HTML only.
 *
 * PNG/SVG are rendered in the webview with `figureToBlob` from
 * "@/lib/plotlyExport" (or the <FigureExportButtons> component): on the server
 * they need kaleido's headless Chromium, which fails to start inside the bundled
 * desktop backend (HTTP 500 on customer PCs). The `"html"`-only type is the
 * compile-time guard against reintroducing that path.
 * Hand the resulting blob to `saveBlob` from "@/lib/saveFile".
 */
export function exportFigure(plot_type: string, format: "html", request_body: Record<string, unknown>) {
  return api.postBlob(
    "/viz/export-figure",
    { plot_type, format, request_body },
    `nitida_${plot_type}.${format}`,
  );
}

/**
 * Tabular export of the map results (hand the blob to `saveBlob`).
 *  - scope "all": ONE file with every parameter — CSV/JSON: x, y, then a column
 *    per parameter, one row per pixel; XLSX: that table as the first sheet
 *    ("All parameters") plus one y × x grid sheet per parameter.
 *  - scope "current" (CSV): the y × x grid of `parameter` only.
 *
 * `dialect` is a CSV concept and is sent for CSV only: the backend default is
 * comma + point, so omitting it reproduces the file every existing script reads.
 */
export function exportData(
  format: "csv" | "excel" | "json",
  scope: "current" | "all" = "current",
  parameter?: string,
  dialect?: CsvDialect,
) {
  const ext = format === "excel" ? "xlsx" : format;
  return api.postBlob(
    "/viz/export-data",
    {
      format, scope, parameter,
      ...(format === "csv" && dialect
        ? { delimiter: dialect.delimiter, decimal: dialect.decimal }
        : {}),
    },
    // Fallback only — the backend names the file via Content-Disposition.
    `nitida_map_${scope === "all" ? "all_parameters" : (parameter ?? "export")}.${ext}`,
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
