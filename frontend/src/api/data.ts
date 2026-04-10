import { api } from "./client";
import type { DataInfoResponse, SpectrumResponse, DataFormat } from "@/types/api";

export interface UploadOptions {
  data_format: DataFormat;
  max_lines?: number;
  downsample?: number;
}

export function uploadFile(file: File, options: UploadOptions) {
  const form = new FormData();
  form.append("file", file);
  form.append("data_format", options.data_format);
  if (options.max_lines) form.append("max_lines", String(options.max_lines));
  if (options.downsample) form.append("downsample", String(options.downsample));
  return api.postForm<{ success: boolean; message: string; num_points: number; num_spectra: number }>(
    "/data/upload",
    form,
  );
}

export interface LoadPathRequest {
  file_path: string;
  data_format: DataFormat;
  max_lines?: number;
  downsample?: number;
}

export function loadFromPath(body: LoadPathRequest) {
  return api.post<{ success: boolean; message: string; num_points: number; num_spectra: number }>(
    "/data/load-path",
    body,
  );
}

export function getDataInfo() {
  return api.get<DataInfoResponse>("/data/info");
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
