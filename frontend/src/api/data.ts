import type { AxiosProgressEvent } from "axios";
import { api, apiClient } from "./client";
import type { DataInfoResponse, SpectrumResponse, DataFormat } from "@/types/api";

export interface UploadOptions {
  data_format: DataFormat;
  max_lines?: number;
  downsample?: number;
  /** Called by axios as bytes are sent — used for real progress bars. */
  onUploadProgress?: (event: AxiosProgressEvent) => void;
  /** AbortSignal to cancel an in-flight upload (e.g. user clicks "Cancel"). */
  signal?: AbortSignal;
}

export interface UploadResponse {
  success: boolean;
  message: string;
  num_points: number;
  num_spectra: number;
  data_format?: DataFormat;
  data_mode?: string;
}

export function uploadFile(file: File, options: UploadOptions): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("data_format", options.data_format);
  if (options.max_lines) form.append("max_lines", String(options.max_lines));
  if (options.downsample) form.append("downsample", String(options.downsample));
  return apiClient
    .post<UploadResponse>("/data/upload", form, {
      headers: { "Content-Type": "multipart/form-data" },
      onUploadProgress: options.onUploadProgress,
      signal: options.signal,
    })
    .then((r) => r.data);
}

export interface LoadPathRequest {
  file_path: string;
  data_format: DataFormat;
  max_lines?: number;
  downsample?: number;
}

export function loadFromPath(body: LoadPathRequest) {
  return api.post<UploadResponse>("/data/load-path", body);
}

export function getDataInfo() {
  return api.get<DataInfoResponse>("/data/info");
}

export function clearData() {
  return api.post<{ success: boolean }>("/data/clear", {});
}

export function getSpectrum(x: number, y: number) {
  return api.get<SpectrumResponse>("/data/spectrum", { x, y });
}

export function getInitialSpectrum() {
  return api.get<SpectrumResponse>("/data/initial-spectrum");
}

export function setSample(x: number, y: number) {
  return api.post<{ success: boolean; message: string }>("/data/set-sample", { x, y });
}
