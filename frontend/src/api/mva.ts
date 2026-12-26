import type { PlotlyJSON } from "@/types/api";
import { api } from "./client";

/* Spectra are always counted by pixel number: the order in which they come in the file, from 0. */

/** The methods that need a library of their own. */
export interface MvaCapabilities {
  umap: boolean;
  pymcr: boolean;
  hdbscan: boolean;
}

/** The table that the methods work on: a row per spectrum. */
export interface MvaFeatures {
  feature_matrix_id: string;
  n_rows: number;
  n_cols: number;
  /** The spectra have a place on a map. */
  has_xy: boolean;
  n_left_out: number;
  left_out: { reason: string; count: number }[];
  notes: string[];
}

export interface MvaJob {
  status: "running" | "completed" | "cancelled" | "error";
  /** What is being done right now. */
  message: string;
  error: string | null;
}

export interface MvaResult {
  /** The figures it has, in the order of the tabs. */
  views: string[];
  facts: { label: string; value: string }[];
  notes: string[];
}

export interface MvaPixel {
  shifts: number[];
  intensities: number[];
  values: { name: string; value: number | string }[];
  /** Why the spectrum has no part in the result. */
  left_out: string | null;
}

/** By pixel number; null when the file is not a map. */
interface MvaPositions {
  x: number[] | null;
  y: number[] | null;
}

type Table = (number | null)[][];

/** The tables have a row per feature and a column per target; null where there is no value. */
export interface MvaCorrelation {
  feature_names: string[];
  target_names: string[];
  /** The Raman shifts, when the features are the points of the spectra. */
  feature_axis: number[] | null;
  correlation: Table;
  p_values: Table;
  q_values: Table | null;
  /** Spectra with a value, for every target. */
  n: number[];
}

export function getCapabilities() {
  return api.get<MvaCapabilities>("/mva/capabilities");
}

/** The mean of all spectra. */
export function getReferenceSpectrum() {
  return api.get<{ shifts: number[]; intensities: number[] }>("/mva/reference-spectrum");
}

export function getPositions() {
  return api.get<MvaPositions>("/mva/positions");
}

/** A parameter of the map, by pixel number. */
export function getValues(parameter: string) {
  return api.get<{ values: (number | null)[] }>("/mva/values", { parameter });
}

export function buildFeatures(body: object) {
  return api.post<MvaFeatures>("/mva/feature-matrix/build", body);
}

/** Starts a method. Its result will have the number of the job. */
export function runMethod(path: string, body: object) {
  return api.post<{ job_id: string }>(`/mva/${path}/run`, body);
}

export function stopJob(id: string) {
  return api.post<{ stopped: boolean }>(`/mva/stop/${id}`);
}

// What goes wrong with these is shown where the result would be.

export function getJob(id: string) {
  return api.get<MvaJob>(`/mva/status/${id}`, undefined, { silent: true });
}

export function getResult(id: string) {
  return api.get<MvaResult>(`/mva/model/${id}`, undefined, { silent: true });
}

export function getFigure(id: string, view: string) {
  return api.get<PlotlyJSON>(`/mva/figure/${id}`, { view }, { silent: true });
}

/** A correlation has numbers instead of figures. */
export function getCorrelation(id: string) {
  return api.get<MvaCorrelation>(`/mva/correlation/${id}`, undefined, { silent: true });
}

/** The numbers of a result as an Excel workbook. */
export function exportResult(id: string) {
  return api.postBlob(`/mva/model/${id}/export`);
}

export function getPixel(id: string, pixel: number) {
  return api.get<MvaPixel>(`/mva/model/${id}/pixel/${pixel}`, undefined, { silent: true });
}
