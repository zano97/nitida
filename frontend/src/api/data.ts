import type { AxiosProgressEvent, AxiosRequestConfig } from "axios";
import { api, apiClient, SESSION_HEADER } from "./client";
import type { AppSettings, DataInfoResponse, SpectrumResponse, DataFormat } from "@/types/api";

/**
 * How the spectra of a file without stage coordinates are laid out: a Renishaw / WiRE
 * "Frame N" export (text or CSV), or a table with one spectrum per column.
 *  - "auto" (backend default): equal-length frames whose count is a perfect square
 *    of side ≥ 4 (≥ 16 frames) → a square map, row-major; anything else → a
 *    spectrum collection;
 *  - "collection": always a collection (time series, depth profile, …);
 *  - "map": a map — `frame_map_width` columns (must divide the frame count), or a
 *    perfect square without it. The backend answers HTTP 400 with the usable
 *    widths when it does not fit.
 * Ignored by the backend for every other file.
 */
export type FrameLayout = "auto" | "collection" | "map";

export interface FrameSeriesOptions {
  frame_layout?: FrameLayout;
  /** Map width in columns (integer ≥ 1). Only meaningful with `frame_layout: "map"`. */
  frame_map_width?: number;
}

/**
 * The request fields for this override. "auto" is the backend default
 * and is NOT sent — nothing at all is, so plain loads stay byte-identical to what
 * older backends expect. The width goes out only with "map", and only when it is
 * a usable integer (empty / invalid → square map).
 */
export function frameSeriesFields(
  options: FrameSeriesOptions,
): { frame_layout?: "collection" | "map"; frame_map_width?: number } {
  const layout = options.frame_layout;
  if (layout === "collection") return { frame_layout: "collection" };
  if (layout !== "map") return {};
  const width = options.frame_map_width;
  return typeof width === "number" && Number.isInteger(width) && width >= 1
    ? { frame_layout: "map", frame_map_width: width }
    : { frame_layout: "map" };
}

export interface UploadOptions extends FrameSeriesOptions {
  data_format: DataFormat;
  max_lines?: number;
  downsample?: number;
  /** Called by axios as bytes are sent — used for real progress bars. */
  onUploadProgress?: (event: AxiosProgressEvent) => void;
  /** AbortSignal to cancel an in-flight upload (e.g. user clicks "Cancel"). */
  signal?: AbortSignal;
  /** The workspace that gets the file; by default the one on screen. */
  session?: string;
}

export interface UploadResponse {
  success: boolean;
  message: string;
  num_points: number;
  num_spectra: number;
  data_format?: DataFormat;
  data_mode?: string;
  /** The settings that were waiting for this file and are now applied to it. */
  applied_settings?: AppSettings | null;
}

export function uploadFile(file: File, options: UploadOptions): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("data_format", options.data_format);
  if (options.max_lines) form.append("max_lines", String(options.max_lines));
  if (options.downsample) form.append("downsample", String(options.downsample));
  for (const [key, value] of Object.entries(frameSeriesFields(options))) {
    form.append(key, String(value));
  }
  return apiClient
    .post<UploadResponse>("/data/upload", form, {
      headers: {
        "Content-Type": "multipart/form-data",
        ...(options.session ? { [SESSION_HEADER]: options.session } : {}),
      },
      onUploadProgress: options.onUploadProgress,
      signal: options.signal,
      skipErrorToast: true, // shown where the file was chosen
    } as AxiosRequestConfig)
    .then((r) => r.data);
}

export interface LoadPathRequest extends FrameSeriesOptions {
  file_path: string;
  data_format: DataFormat;
  max_lines?: number;
  downsample?: number;
}

export function loadFromPath(body: LoadPathRequest, session?: string) {
  const { frame_layout, frame_map_width, ...rest } = body;
  return api.post<UploadResponse>(
    "/data/load-path",
    { ...rest, ...frameSeriesFields({ frame_layout, frame_map_width }) },
    { session, silent: true },
  );
}

export function getDataInfo() {
  return api.get<DataInfoResponse>("/data/info");
}

/** The same about another workspace than the one on screen. */
export function getDataInfoOf(session: string) {
  return api.get<DataInfoResponse>("/data/info", undefined, { session });
}

export function getSpectrum(x: number, y: number) {
  return api.get<SpectrumResponse>("/data/spectrum", { x, y });
}

export function getInitialSpectrum() {
  return api.get<SpectrumResponse>("/data/initial-spectrum");
}

export function setSample(x: number, y: number) {
  return api.post<{ success: boolean; message: string; x?: number; y?: number }>("/data/set-sample", { x, y });
}
