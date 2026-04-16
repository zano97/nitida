import { api } from "./client";
import type { BackgroundParams } from "@/types/api";

export interface BackgroundRequest {
  params: BackgroundParams;
  excluded_regions: [number, number][];
  spectrum_x?: number;
  spectrum_y?: number;
  cosmic_ray_removal?: boolean;
}

export interface BackgroundResponse {
  raman_shift: number[];
  original: number[];
  background: number[];
  subtracted: number[];
}

export function getBackgroundMethods() {
  return api.get<Record<string, unknown>>("/background/methods");
}

export function previewBackground(body: BackgroundRequest) {
  return api.post<BackgroundResponse>("/background/preview", body);
}

export function applyBackground(body: BackgroundRequest) {
  return api.post<{ success: boolean; message: string }>("/background/apply", body);
}
